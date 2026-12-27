"""One online REINFORCE pass over AIME24 followed by frozen AIME25."""

import argparse
import fcntl
import hashlib
import json
import os
import time
from collections import Counter
from pathlib import Path
from statistics import mean

import torch

from pilot import dual
from pilot.runtime import SKYWORK

from .agents import ACTIONS, OfflineBackend
from .data import datasets
from .episode import POLICY, episode
from .policy import MLP_PolicyNetwork
from .sandbox import TOOL_VERSIONS, check_runtime


def write(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    temp.replace(path)


def backend_for(cfg, mock):
    opts = {"max_tokens": cfg.max_tokens, "workers": cfg.workers}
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


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def summarize(records):
    usage = Counter()
    for r in records:
        usage.update(r["usage"])
    return {
        "n": len(records),
        "correct": sum(r["ok"] for r in records),
        "accuracy": mean(r["ok"] for r in records),
        "any_correct_rate": mean(r["any_correct"] for r in records),
        "mean_paths": mean(len(r["paths"]) for r in records),
        "mean_calls": usage["calls"] / len(records),
        "mean_agent_tokens": mean(r["agent_tokens"] for r in records),
        "actions": dict(
            Counter(a for r in records for d in r["decisions"] for a in d["executed"])
        ),
        "usage": dict(usage),
        "wall_seconds": sum(r["seconds"] for r in records),
    }


def run(root, backend, args, train, test):
    torch.manual_seed(args.seed)
    net = MLP_PolicyNetwork(backend.dim, len(ACTIONS))
    opt = torch.optim.Adam(net.parameters(), lr=POLICY["training"]["learning_rate"])
    ckpt = root / "checkpoint.pt"
    done = 0
    if ckpt.exists():
        saved = torch.load(ckpt, weights_only=True, map_location="cpu")
        net.load_state_dict(saved["model_state_dict"])
        opt.load_state_dict(saved["optimizer_state_dict"])
        done = saved["done"]
    if done != len(train) and (root / "aime25").exists():
        raise ValueError("Cannot mix test logs with incomplete training")
    for split, rows in [("train", train), ("aime25", test)]:
        training = split == "train"
        folder = root / split
        folder.mkdir(exist_ok=True)
        if not training:
            net.eval().requires_grad_(False)
            opt = None
        records = []
        for i, row in enumerate(rows):
            path = folder / f"{i:03d}.json"
            resumed = (training and i < done) or (not training and path.exists())
            if resumed:
                record = json.loads(path.read_text())
                if record["id"] != row["id"]:
                    raise ValueError(f"Wrong log {path}")
            else:
                start = time.monotonic()
                print(f"[{split}] {i + 1}/{len(rows)} {row['id']}", flush=True)
                with torch.set_grad_enabled(training):
                    record = episode(net, opt, backend, row, args)
                record["seconds"] = time.monotonic() - start
                write(path, record)
                if training:
                    save(
                        ckpt,
                        {
                            "model_state_dict": net.state_dict(),
                            "optimizer_state_dict": opt.state_dict(),
                            "done": i + 1,
                        },
                    )
                print(
                    f"ok={record['ok']} paths={len(record['paths'])} tokens={record['agent_tokens']} loss={record.get('policy_loss')}",
                    flush=True,
                )
            records.append(record)
        if training:
            save(root / "router.pt", net.state_dict())
        summary = summarize(records)
        write(root / f"{split}.json", summary)
        print(split, summary, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["check", "mock", "smoke", "full"])
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--data-seed", type=int, default=2025)
    parser.add_argument("--paths", type=int, default=4, choices=range(1, 7))
    parser.add_argument("--depth", type=int, default=5)
    parser.add_argument("--max-tokens", type=int, default=3072)
    parser.set_defaults(workers=1)
    args = parser.parse_args()
    if args.depth < 1 or args.max_tokens < 1:
        parser.error("depth and max-tokens must be positive")
    torch.set_num_threads(1)
    check_runtime()
    train, test = datasets(args.data_seed)
    if args.mode == "check":
        print("AIME24 / AIME25", len(train), len(test), "actions", ACTIONS)
        return
    mock = args.mode == "mock"
    if mock:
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
    elif args.mode == "smoke":
        train, test = train[:2], test[:1]
    backend, meta = backend_for(args, mock)
    files = [
        *Path("comparison").glob("*.py"),
        *Path("pilot").glob("*.py"),
        *Path("puppeteer").rglob("*.json*"),
        Path("upstream/puppeteer/config/policy.json"),
    ]
    config = {
        "upstream": "b24e6e6bd00bb04d317e0447cb7acb1e4973c83a",
        "args": vars(args),
        "algorithm": "ContinuousREINFORCE",
        "actions": list(ACTIONS),
        "dim": backend.dim,
        "policy": POLICY,
        "tools": TOOL_VERSIONS,
        "device": "cpu",
        "service": {
            k: meta.get(k) for k in ["encoder", "agent", "context", "vllm", "verified"]
        },
        "splits": {
            k: [[r["id"], r["hash"]] for r in rows]
            for k, rows in [("train", train), ("aime25", test)]
        },
        "sources": {str(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
    }
    root = (
        Path("runs") / f"reinforce-{args.mode}-p{args.paths}-d{args.depth}-s{args.seed}"
    )
    root.mkdir(parents=True, exist_ok=True)
    print("Experiment", root, flush=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cfg = root / "config.json"
        if cfg.exists():
            if json.loads(cfg.read_text()) != config:
                raise SystemExit("配置、数据或代码不一致，请保留原结果后使用新目录")
        elif any(p.name != ".lock" for p in root.iterdir()):
            raise SystemExit("已有结果但没有配置")
        else:
            write(cfg, config)
        run(root, backend, args, train, test)


if __name__ == "__main__":
    main()
