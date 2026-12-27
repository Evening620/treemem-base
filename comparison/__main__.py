"""TreeMem baseline. Fresh Stable router per configuration, frozen AIME25 test."""

import argparse
import fcntl
import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path

import torch

from .agents import ACTIONS
from .data import datasets
from .experiment import Config, backend_for, method_metadata, phase, write
from .memory import RoutingMemory
from .sandbox import TOOL_VERSIONS, check_runtime

METHOD = "tree_grpo_stable"


def evaluation_config(cfg, width):
    if width == 0:
        return cfg
    return replace(cfg, layer_width=width, budget=min(cfg.budget, width * cfg.depth))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "mode", choices=["check", "mock", "smoke", "full"], nargs="?", default="check"
    )
    parser.add_argument("--budget", type=int, default=32)
    parser.add_argument("--depth", type=int, default=5)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--test-width",
        type=int,
        default=4,
        help="Maximum total children per test layer; 0 uses the training limits",
    )
    parser.add_argument("--memory", choices=["off", "global", "state"], default="off")
    args = parser.parse_args()
    if args.test_width < 0:
        parser.error("test-width must be nonnegative")
    if min(args.budget, args.depth) < 1:
        parser.error("budget and depth must be positive")
    cfg = Config(seed=args.seed, budget=args.budget, depth=args.depth)
    evaluation = evaluation_config(cfg, args.test_width)
    check_runtime()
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
    else:
        train, test = datasets(cfg.data_seed)
    if args.mode == "smoke":
        train, test = train[:2], test[:1]
    root = (
        Path("runs")
        / f"treemem-base-wor-{args.mode}-b{cfg.budget}-d{cfg.depth}-s{cfg.seed}"
    )
    test_root = root / f"eval-w{args.test_width}-b{evaluation.budget}"
    if args.memory != "off":
        test_root = root / f"{test_root.name}-mem-{args.memory}"
    print("test output", test_root, flush=True)
    print(
        METHOD,
        root,
        "train",
        len(train),
        "test",
        len(test),
        "actions",
        ACTIONS,
        flush=True,
    )
    if args.mode == "check":
        return
    backend, service = backend_for(cfg, mock)
    files = sorted(
        [
            *Path("pilot").glob("*.py"),
            *Path("comparison").glob("*.py"),
            Path("puppeteer/personas/personas.jsonl"),
            Path("puppeteer/inference/policy/policy_core.py"),
        ]
    )
    manifest = {
        "method": METHOD,
        "sampling": "without_replacement_per_parent",
        "actions": list(ACTIONS),
        "config": asdict(cfg),
        "effective": method_metadata(cfg, METHOD),
        "memory": False,
        "tools": TOOL_VERSIONS,
        "max_repairs": 1,
        "mode": args.mode,
        "service": {k: service.get(k) for k in ("agent", "encoder", "context", "vllm")},
        "splits": {
            k: [[r["id"], r["hash"]] for r in rows]
            for k, rows in [("train", train), ("aime25", test)]
        },
        "sources": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
    }
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = root / "config.json"
        if path.exists():
            if json.loads(path.read_text()) != manifest:
                raise SystemExit("配置、代码或数据已变化，请先移走旧输出目录")
        elif any(p.name != ".lock" for p in root.iterdir()):
            raise SystemExit("已有结果但缺少配置")
        else:
            write(path, manifest)
        checkpoint = root / "checkpoint.pt"
        if any(root.glob("eval-*")) and not checkpoint.exists():
            raise SystemExit("缺少训练检查点，不能混用旧测试结果")
        training = phase(root, METHOD, backend, cfg, train, True)
        print("train", sum(r["ok"] for r in training), "/", len(train))
        test_root.mkdir(exist_ok=True)
        test_manifest = {
            "config": asdict(evaluation),
            "train_config": "../config.json",
            "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        }
        memory = None
        if args.memory != "off":
            memory = RoutingMemory(training, args.memory)
            test_manifest["memory"] = args.memory
            test_manifest["memory_sha256"] = hashlib.sha256(
                json.dumps(sorted(memory.table.items(), key=repr)).encode()
            ).hexdigest()
        test_path = test_root / "config.json"
        if test_path.exists():
            if json.loads(test_path.read_text()) != test_manifest:
                raise SystemExit("测试配置或权重已变化，请移走旧测试结果")
        elif any(test_root.iterdir()):
            raise SystemExit("已有测试结果但缺少配置")
        else:
            write(test_path, test_manifest)
        result = phase(
            test_root,
            METHOD,
            backend,
            evaluation,
            test,
            False,
            memory=memory,
            weights=root / "router.pt",
        )
        print("test", sum(r["ok"] for r in result), "/", len(test))


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
