"""Paired router training, frozen evaluation and resumable question logs."""

import json
import os
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from statistics import mean

import torch

from pilot import dual
from pilot.runtime import SKYWORK

from .agents import OfflineBackend
from .rollout import METHODS, network, run_question
from .routing import WINDOW, csv_row, routing_stats, write_csv


@dataclass(frozen=True)
class Config:
    seed: int = 7
    data_seed: int = 2025
    budget: int = 32
    depth: int = 5
    layer_width: int = 0  # 0 means budget-only layer capacity
    low: float = 0.8
    high: float = 0.9
    recover: float = 0.05
    detect: float = 0.10
    fix: float = 0.20
    lr: float = 0.0001
    entropy: float = 0.01
    stable_lr: float = 0.00001
    stable_entropy: float = 0.05
    epochs: int = 2
    scale: int = 24000
    penalty: float = 0.1
    max_tokens: int = 3072
    workers: int = 2


def method_config(cfg, method):
    if METHODS[method][1]:
        return replace(cfg, lr=cfg.stable_lr, entropy=cfg.stable_entropy)
    return cfg


def method_metadata(cfg, method):
    effective = method_config(cfg, method)
    algorithm, stable = METHODS[method]
    return {
        "algorithm": algorithm,
        "input_norm": "LayerNorm(affine=False)" if stable else "identity",
        "lr": effective.lr,
        "entropy": effective.entropy,
        "clip_grad_norm": 1.0,
        "optimizer_steps_per_question": 1 if algorithm == "puppeteer" else cfg.epochs,
    }


def write(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    temp.replace(path)


def backend_for(cfg, mock):
    opts = {
        "max_tokens": cfg.max_tokens,
        "workers": cfg.workers,
    }
    if mock:
        return OfflineBackend(mock=True, **opts), {}
    marker = Path("logs/skywork-ready.json")
    if not marker.exists():
        raise SystemExit("Run bash 01_serve.sh first and wait for SKYWORK READY.")
    meta = json.loads(marker.read_text())
    try:
        os.kill(meta["pid"], 0)
    except ProcessLookupError:
        raise SystemExit(
            "旧服务记录已失效。请重新运行 bash 01_serve.sh 并等待 SKYWORK READY。"
        ) from None
    if (meta["encoder"], meta["agent"], meta["endpoints"]) != (
        SKYWORK,
        dual.MODELS["agent"],
        dual.endpoints(0),
    ):
        raise SystemExit("Wrong model or endpoint in service record")
    for key in ("agent", "encoder"):
        url = meta["endpoints"]["AGENT_URL" if key == "agent" else "EMBED_URL"]
        if not dual.ready(url, meta[key]):
            raise SystemExit("Model not ready at " + url)
    os.environ.update(
        meta["endpoints"],
        AGENT_MODEL=meta["agent"],
        EMBED_MODEL=SKYWORK,
        EMBED_DIM="4096",
    )
    context = meta["context"]
    if context - cfg.max_tokens < 4096:
        raise SystemExit("Leave at least 4096 tokens for the prompt")
    return OfflineBackend(context=context, **opts), meta


def summarize(rows):
    usage, actions, events, forks, wanted = (
        Counter(),
        Counter(),
        Counter(),
        Counter(),
        Counter(),
    )
    informative = 0
    for r in rows:
        usage.update(r["usage"])
        actions.update(e["action"] for e in r["edges"])
        events.update(e["event"] for e in r["edges"] if e.get("event"))
        values = defaultdict(list)
        for leaf in r["leaves"]:
            for i in leaf["path"]:
                values[i].append(leaf["ok"])
        for d in r["decisions"]:
            forks[d["actual"]] += 1
            wanted[d["wanted"]] += 1
            if d["actual"] > 1:
                child = [
                    (e["action"], mean(values[i]))
                    for i, e in enumerate(r["edges"])
                    if e["parent"] == d["parent"]
                ]
                informative += int(
                    len({a for a, _ in child}) > 1 and len({v for _, v in child}) > 1
                )
    tools = [
        e["attempts"] for r in rows for e in r["edges"] if e["action"] == "run_python"
    ]
    tokens = sum(r["agent_tokens"] for r in rows)
    logical = sum(r["logical_tokens"] for r in rows)
    return {
        "vote": {
            "method": "one_per_root",
            "flat_correct": sum(r["flat_ok"] for r in rows),
            "root_correct": sum(r["ok"] for r in rows),
            "changed": sum(
                r["prediction"] != r["ballot"]["flat_prediction"] for r in rows
            ),
            "ties": sum(r["ballot"]["tie"] for r in rows),
            "abstaining_roots": sum(
                not b["answer"] for r in rows for b in r["ballot"]["roots"]
            ),
        },
        "conflict_decisions": sum(
            d["answer_conflict"] for r in rows for d in r["decisions"]
        ),
        "python": {
            "edges": len(tools),
            "followups": usage["followups"],
            "followup_valid": usage["followup_valid"],
            "followup_cuts": usage["followup_cuts"],
            "first_ok": sum(t[0]["ok"] for t in tools),
            "repairs": sum(len(t) > 1 for t in tools),
            "repaired": sum(len(t) > 1 and t[-1]["ok"] for t in tools),
            "final_ok": sum(t[-1]["ok"] for t in tools),
        },
        "n": len(rows),
        "routing": routing_stats(rows),
        "last5_routing": routing_stats(rows[-WINDOW:]),
        "correct": sum(r["ok"] for r in rows),
        "accuracy": mean(r["ok"] for r in rows),
        "any_correct_rate": mean(r["any_correct"] for r in rows),
        "mean_calls": usage["calls"] / len(rows),
        "max_calls": max(r["usage"]["calls"] for r in rows),
        "agent_tokens": tokens,
        "usage": dict(usage),
        "logical_tokens": logical,
        "prefix_reuse": 1 - tokens / max(1, logical),
        "actions": dict(actions),
        "actual_widths": dict(forks),
        "requested_widths": dict(wanted),
        "events": dict(events),
        "informative_forks": informative,
        "total_forks": sum(n for k, n in forks.items() if k > 1),
        "wall_seconds": sum(r["seconds"] for r in rows),
    }


def phase(folder, method, backend, cfg, rows, train, *, weights=None):
    name = "train" if train else "aime25"
    logs = folder / name
    logs.mkdir(parents=True, exist_ok=True)
    cfg = method_config(cfg, method)
    net = network(backend.dim, cfg.seed, method)
    print(
        f"[阶段] {method} {name} lr={cfg.lr:g} entropy_coef={cfg.entropy:g} norm={net.input_norm}",
        flush=True,
    )
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr) if train else None
    checkpoint = folder / "checkpoint.pt"
    start = 0
    if train and checkpoint.exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        net.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        start = saved["done"]
    if not train:
        net.load_state_dict(
            torch.load(
                weights or folder / "router.pt", map_location="cpu", weights_only=True
            )
        )
        net.eval().requires_grad_(False)
    results, table = [], []
    for i, row in enumerate(rows):
        path = logs / f"{i:03d}.json"
        resumed = i < start or (not train and path.exists())
        if resumed:
            record = json.loads(path.read_text())
            if record["id"] != row["id"]:
                raise ValueError(f"Mismatched log {path}")
        else:
            print(f"[开始] {method} {name} {i + 1}/{len(rows)} {row['id']}", flush=True)
            begin = time.monotonic()
            record = run_question(net, opt, backend, row, method, cfg, train)
            record["seconds"] = time.monotonic() - begin
            write(path, record)
            if train:
                temp = checkpoint.with_suffix(".tmp")
                torch.save(
                    {
                        "done": i + 1,
                        "model": net.state_dict(),
                        "optimizer": opt.state_dict(),
                    },
                    temp,
                )
                temp.replace(checkpoint)
        results.append(record)
        window = routing_stats(results[-WINDOW:])
        table.append(csv_row(method, name, i + 1, record, window))
        if not resumed or i + 1 == len(rows):
            write_csv(folder / f"{name}-routing.csv", table)
        if not resumed:
            stats = record["routing"]
            print(
                f"{method} {name} {i + 1}/{len(rows)} {row['id']} calls={record['usage']['calls']} "
                f"cuts={record['usage'].get('truncated', 0)}/{record['usage']['calls']} "
                f"roots={record['ballot']['counts']} conflicts={sum(d['answer_conflict'] for d in record['decisions'])} "
                f"completion={record['usage']['completion']} "
                f"leaves={len(record['leaves'])} tokens={record['agent_tokens']} ok={record['ok']} "
                f"H={stats['mean_entropy']:.5f} pmax={stats['mean_pmax']:.5f} "
                f"root_H={stats['root_entropy']:.5f} root_pmax={stats['root_pmax']:.5f} "
                f"top={stats['dominant_agent']}({stats['dominant_agent_share']:.1%}) "
                f"paths={stats['unique_paths']}/{stats['leaves']} "
                f"last5_paths={window['unique_paths']} last5_top_share={window['dominant_path_share']:.1%} "
                f"{record['seconds']:.1f}s",
                flush=True,
            )
    if train:
        temp = folder / "router.tmp"
        torch.save(net.state_dict(), temp)
        temp.replace(folder / "router.pt")
    write(folder / f"{name}.json", summarize(results))
    return results
