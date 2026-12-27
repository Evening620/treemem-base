"""Offline diagnostics and frozen hybrid evaluation for existing TreeMem V1 runs."""

import argparse
import fcntl
import hashlib
import json
import math
from collections import defaultdict
from dataclasses import asdict
from itertools import combinations
from pathlib import Path
from statistics import mean

import torch
import torch.nn.functional as F

from comparison.__main__ import METHOD, evaluation_config
from comparison.agents import ACTIONS, Branch
from comparison.data import datasets
from comparison.experiment import Config, backend_for, phase, write
from comparison.sandbox import check_runtime
from pilot.runtime import STOP


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def key(state, final):
    stage = "final" if final else ("mid" if state.history else "root")
    # The same triple can have different masks, e.g. malformed vs no answer.
    mask = tuple(a for a in ACTIONS if a in state.legal(final))
    return (bool(state.answer), state.verdict, stage, mask)


def replay(row, log):
    if row["id"] != log["id"]:
        raise ValueError("Training order mismatch")
    states = {-1: Branch(row["problem"], aime=True)}
    children = defaultdict(dict)
    edges = log["edges"]
    for i, e in enumerate(edges):
        parent, action = e["parent"], e["action"]
        if action in children[parent]:
            raise ValueError("Expected without-replacement sampling")
        children[parent][action] = e["value"]
        if action != STOP:
            state = states[parent].after(action, e["output"])
            if (state.answer, state.verdict) != (e["answer"], e["verdict"]):
                raise ValueError(f"Replay mismatch {row['id']} edge {i}")
            states[i] = state
    # Recompute correctness without the token penalty to distinguish cost-only gaps.
    success = {leaf["path"][-1]: leaf["ok"] for leaf in log["leaves"]}
    child_scores = defaultdict(list)
    for i in reversed(range(len(edges))):
        if i not in success:
            success[i] = mean(child_scores[i])
        child_scores[edges[i]["parent"]].append(success[i])
    for d in log["decisions"]:
        parent = d["parent"]
        state = states[parent]
        k = key(state, d["final"])
        values = children[parent]
        if (
            list(values) != d["selected"]
            or not set(values) <= set(k[-1])
            or len(k[-1]) != d["legal_count"]
            or len(state.history) != d["depth"]
        ):
            raise ValueError(f"Decision mismatch {row['id']} parent {parent}")
        center = mean(values.values())
        yield {
            "q": row["id"],
            "parent": parent,
            "key": k,
            "state": state,
            "adv": {a: v - center for a, v in values.items()},
            "correctness_gap": max(child_scores[parent]) - min(child_scores[parent]),
        }


def predict(rows):
    # Each problem gets one vote per action, avoiding overweighting bushy trees.
    groups = defaultdict(list)
    for r in rows:
        for a, v in r["adv"].items():
            groups[a, r["q"]].append(v)
    result = defaultdict(list)
    for (a, _), v in groups.items():
        result[a].append(mean(v))
    return {a: sum(v) / (len(v) + 3) for a, v in result.items()}


def diagnose(nodes):
    forks = [r for r in nodes if len(r["adv"]) > 1]
    buckets = defaultdict(list)
    for r in forks:
        buckets[r["key"]].append(r)
    scores = defaultdict(list)
    possible = 0
    for q in sorted({r["q"] for r in forks}):
        global_pred = predict(r for r in forks if r["q"] != q)
        for group in buckets.values():
            pred = predict(r for r in group if r["q"] != q)
            for r in group:
                if r["q"] != q:
                    continue
                for a, b in combinations(r["adv"], 2):
                    gap = r["adv"][a] - r["adv"][b]
                    if abs(gap) < 1e-8:
                        continue
                    possible += 1
                    if a in pred and b in pred:
                        for name, estimates in (
                            ("bucket", pred),
                            ("global", global_pred),
                        ):
                            diff = (estimates[a] - estimates[b]) * gap
                            scores[name, q].append(
                                1 if diff > 0 else 0 if diff < 0 else 0.5
                            )

    def summary(group):
        return {
            "forks": len(group),
            "questions": len({r["q"] for r in group}),
            "value_signal": sum(
                max(r["adv"].values()) - min(r["adv"].values()) > 1e-8 for r in group
            ),
            "correctness_signal": sum(r["correctness_gap"] > 1e-8 for r in group),
        }

    def avg(name):
        values = [mean(v) for (m, _), v in scores.items() if m == name]
        return mean(values) if values else None

    return dict(
        decisions=len(nodes),
        **summary(forks),
        unequal_pairs=possible,
        covered_pairs=sum(len(v) for (m, _), v in scores.items() if m == "bucket"),
        covered_questions=len(scores) // 2,
        loo_bucket=avg("bucket"),
        loo_global=avg("global"),
        buckets=[dict(key=k, **summary(g)) for k, g in buckets.items()],
    )


class Hybrid:
    """Reuse the exact encoder result for each frontier node in V1's memory hook."""

    def __init__(self, entries, args, backend):
        self.args = args
        self.groups = {}
        buckets = defaultdict(list)
        for r in entries:
            buckets[r["key"]].append(r)
        for k, rows in buckets.items():
            self.groups[k] = (rows, torch.stack([r["z"] for r in rows]))
        self.backend = backend
        self.pending = {}

    def __getattr__(self, name):
        return getattr(self.backend, name)

    def encode(self, state):
        x = self.backend.encode(state)
        self.pending[id(state)] = x
        return x

    def apply(self, p, state, final):
        x = self.pending.pop(id(state))
        return self.retrieve(p, x, key(state, final))

    def retrieve(self, p, x, k, exclude=None):
        info = {"base_prob": p.tolist(), "key": k, "neighbors": [], "best": None}
        if k not in self.groups:
            return p, info
        rows, matrix = self.groups[k]
        sims = (matrix @ F.normalize(x, dim=0)).clamp(-1, 1)
        if exclude is not None:
            for i, row in enumerate(rows):
                if row["q"] == exclude:
                    sims[i] = -2
            if sims.max() < -1:
                return p, info
        info["best"] = float(sims.max())
        ids = [
            i
            for i in sims.argsort(descending=True, stable=True).tolist()
            if float(sims[i]) >= self.args.tau
        ][: self.args.k]
        if not ids:
            return p, info
        weights = torch.softmax(sims[ids].double() / self.args.temperature, dim=0)
        sums, mass = defaultdict(float), defaultdict(float)
        for i, w in zip(ids, weights.tolist()):
            r = rows[i]
            info["neighbors"].append([r["q"], r["parent"], float(sims[i]), w])
            for a, v in r["adv"].items():
                sums[a] += w * v
                mass[a] += w
        bias = [sums[a] / mass[a] if mass[a] else 0.0 for a in ACTIONS]
        info["bias"] = bias
        if not any(bias) or not self.args.strength:
            return p, info
        scores = p * (p.new_tensor(bias) * self.args.strength).exp()
        return scores / scores.sum(), info


def calibration(entries, args):
    """Cross-problem support and ranking on logged training forks only."""
    index = Hybrid(entries, args, None)
    best, scores = [], defaultdict(list)
    hits = 0
    for r in entries:
        p = torch.tensor([float(a in r["key"][-1]) for a in ACTIONS])
        _, info = index.retrieve(p / p.sum(), r["z"], r["key"], exclude=r["q"])
        if info["best"] is not None:
            best.append(info["best"])
        if not info["neighbors"]:
            continue
        hits += 1
        pred = dict(zip(ACTIONS, info["bias"]))
        for a, b in combinations(r["adv"], 2):
            gap = r["adv"][a] - r["adv"][b]
            if abs(gap) > 1e-8:
                sign = (pred[a] - pred[b]) * gap
                scores[r["q"]].append(1 if sign > 0 else 0 if sign < 0 else 0.5)
    return {
        "k": args.k,
        "tau": args.tau,
        "temperature": args.temperature,
        "forks": len(entries),
        "cross_question_candidates": len(best),
        "best_cosine_p10_p50_p90": torch.quantile(
            torch.tensor(best), torch.tensor([0.1, 0.5, 0.9])
        ).tolist()
        if best
        else None,
        "hits": hits,
        "ranked_questions": len(scores),
        "ranked_pairs": sum(map(len, scores.values())),
        "loo_hit_ranking": mean(mean(v) for v in scores.values()) if scores else None,
    }


def data(manifest, cfg):
    if manifest["mode"] == "mock":
        toy = [
            {
                "id": f"toy-{i}",
                "problem": f"{i} + 2",
                "answer": str(i + 2),
                "hash": str(i),
            }
            for i in range(8)
        ]
        train, test = toy[:5], toy[5:]
    else:
        train, test = datasets(cfg.data_seed)

    def select(split, rows):
        index = {(r["id"], r["hash"]): r for r in rows}
        return [index[tuple(pair)] for pair in manifest["splits"][split]]

    return select("train", train), select("aime25", test)


def build(nodes, backend, folder, signature):
    path = folder / "bank.pt"
    if path.exists():
        obj = torch.load(path, map_location="cpu", weights_only=True)
        if obj["signature"] != signature:
            raise ValueError("Stale bank")
        return obj["entries"]
    cache = folder / "vectors"
    cache.mkdir(exist_ok=True)
    entries = []
    for i, r in enumerate(nodes):
        if len(r["adv"]) < 2:
            continue
        target = cache / f"{i}.pt"
        if target.exists():
            z = torch.load(target, map_location="cpu", weights_only=True)
        else:
            z = F.normalize(backend.encode(r["state"]), dim=0)
            tmp = target.with_suffix(".tmp")
            torch.save(z, tmp)
            tmp.replace(target)
        entries.append({**{k: v for k, v in r.items() if k != "state"}, "z": z})
        if len(entries) % 20 == 0:
            print("Encoded", len(entries))
    tmp = path.with_suffix(".tmp")
    torch.save({"signature": signature, "entries": entries}, tmp)
    tmp.replace(path)
    return entries


def compare(base, rows):
    decisions = [d for r in rows for d in r["decisions"]]
    hits = [d for d in decisions if d["memory"]["neighbors"]]

    def changed(d):
        return any(
            abs(a - b) > 1e-6 for a, b in zip(d["prob"], d["memory"]["base_prob"])
        )

    def stats(group):
        return {
            "correct": sum(r["ok"] for r in group),
            "n": len(group),
            "any_correct": sum(r["any_correct"] for r in group),
            "mean_calls": mean(r["usage"]["calls"] for r in group),
            "mean_tokens": mean(r["agent_tokens"] for r in group),
        }

    pairs = list(zip(base, rows, strict=True))
    return {
        "off": stats(base),
        "hybrid": stats(rows),
        "decisions": len(decisions),
        "hits": len(hits),
        "empty_bucket": sum(d["memory"]["best"] is None for d in decisions),
        "below_threshold": sum(
            d["memory"]["best"] is not None and not d["memory"]["neighbors"]
            for d in decisions
        ),
        "changed_prob": sum(map(changed, hits)),
        "wins": [y["id"] for x, y in pairs if y["ok"] > x["ok"]],
        "losses": [y["id"] for x, y in pairs if y["ok"] < x["ok"]],
        "changed_sequences": sum(
            [e["action"] for e in x["edges"]] != [e["action"] for e in y["edges"]]
            for x, y in pairs
        ),
    }


def run(args):
    root = args.run
    manifest = read(root / "config.json")
    if manifest["method"] != METHOD or manifest["actions"] != list(ACTIONS):
        raise ValueError("Wrong method or action order")
    cfg = Config(**manifest["config"])
    train, test = data(manifest, cfg)
    files = [root / "train" / f"{i:03d}.json" for i in range(len(train))]
    if not (root / "train.json").exists() or not all(f.exists() for f in files):
        raise SystemExit("训练未完成，请等待 train.json 和全部逐题日志生成")
    nodes = [r for row, f in zip(train, files) for r in replay(row, read(f))]
    source = [digest(f) for f in [root / "config.json", Path(__file__), *files]]
    signature = hashlib.sha256(json.dumps(source).encode()).hexdigest()
    folder = root / "hybrid" / signature[:16]
    folder.mkdir(parents=True, exist_ok=True)
    print("Output:", folder)
    report = diagnose(nodes)
    write(folder / "structure.json", report)
    print(
        json.dumps(report, indent=2)
        if args.command == "inspect"
        else {k: v for k, v in report.items() if k != "buckets"}
    )
    if args.command == "inspect":
        return
    for name, expected in manifest["sources"].items():
        if digest(Path(name)) != expected:
            raise SystemExit(f"训练源码不一致，请使用原实验代码: {name}")
    backend, meta = backend_for(cfg, manifest["mode"] == "mock")
    if any(meta.get(k) != v for k, v in manifest["service"].items()):
        raise SystemExit("服务配置与训练不符")
    entries = build(nodes, backend, folder, signature)
    print("Bank:", len(entries), "forks", folder / "bank.pt")
    diagnostic = calibration(entries, args)
    print("Train-only retrieval:", diagnostic)
    write(
        folder / f"calibration-k{args.k}-tau{args.tau}-t{args.temperature}.json",
        diagnostic,
    )
    if args.command == "build":
        return
    check_runtime()
    weights = root / "router.pt"
    checkpoint = root / "checkpoint.pt"
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    net = torch.load(weights, map_location="cpu", weights_only=True)
    if (
        saved["done"] != len(train)
        or saved["model"].keys() != net.keys()
        or not all(torch.equal(v, saved["model"][k]) for k, v in net.items())
    ):
        raise ValueError("Incomplete or mismatched checkpoint")
    ev = evaluation_config(cfg, args.width)
    name = f"eval-w{args.width}-b{ev.budget}"
    config = {"config": asdict(ev), "checkpoint_sha256": digest(checkpoint)}
    original = root / name
    if (original / "aime25.json").exists():
        old = read(original / "config.json")
        if any(old.get(k) != v for k, v in config.items()) or old.get("memory"):
            raise ValueError("Baseline mismatch")
        base = [read(original / "aime25" / f"{i:03d}.json") for i in range(len(test))]
        if [r["id"] for r in base] != [r["id"] for r in test]:
            raise ValueError("Baseline question mismatch")
    else:
        print("No completed baseline, running frozen off evaluation")
        base = evaluate(folder / (name + "-off"), config, backend, ev, test, weights)
    params = {
        "k": args.k,
        "tau": args.tau,
        "temperature": args.temperature,
        "strength": args.strength,
    }
    out = folder / (name + "-" + "-".join(f"{k}{v}" for k, v in params.items()))
    memory = Hybrid(entries, args, backend)
    rows = evaluate(
        out,
        dict(**config, **params, bank_sha256=digest(folder / "bank.pt")),
        memory,
        ev,
        test,
        weights,
        memory,
    )
    result = compare(base, rows)
    write(out / "paired.json", result)
    print(out / "paired.json", json.dumps(result, indent=2))


def evaluate(folder, config, backend, ev, test, weights, memory=None):
    folder.mkdir(exist_ok=True)
    path = folder / "config.json"
    if path.exists():
        if read(path) != config:
            raise ValueError("Incompatible evaluation")
    elif any(folder.iterdir()):
        raise ValueError("Missing evaluation config")
    else:
        write(path, config)
    return phase(
        folder, METHOD, backend, ev, test, False, weights=weights, memory=memory
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["inspect", "build", "eval"])
    parser.add_argument("run", type=Path)
    parser.add_argument("--width", type=int, default=4)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--tau", type=float, default=0.75)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--strength", type=float, default=1.0)
    args = parser.parse_args()
    if not (
        args.width >= 0
        and args.k >= 1
        and -1 <= args.tau <= 1
        and 0 < args.temperature < math.inf
        and 0 <= args.strength <= 30
    ):
        parser.error(
            "Require width>=0, k>=1, tau in [-1,1], positive temperature, strength in [0,30]"
        )
    torch.set_num_threads(1)
    with (args.run / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("原实验仍在运行，请等其结束再执行") from None
        run(args)
