"""Compare paired evaluations from one training run, using only the standard library."""

import json
import sys
from pathlib import Path
from statistics import mean


def read(path):
    return json.loads(path.read_text())


def compare(base):
    expected = read(base / "config.json")
    ids = [row[0] for row in read(base.parent / "config.json")["splits"]["aime25"]]
    results = {}
    for mode in ("off", "global", "state"):
        folder = base if mode == "off" else base.with_name(f"{base.name}-mem-{mode}")
        cfg = read(folder / "config.json")
        if cfg.get("memory", "off") != mode or any(
            cfg[k] != v for k, v in expected.items()
        ):
            raise ValueError(f"Experiment mismatch in {folder}")
        rows = [read(folder / "aime25" / f"{i:03d}.json") for i in range(len(ids))]
        if [r["id"] for r in rows] != ids:
            raise ValueError(f"Question mismatch in {folder}")
        results[mode] = rows
        decisions = [d for r in rows for d in r["decisions"]]
        shifts = [
            sum(abs(x - y) for x, y in zip(d["prob"], d["memory"]["base_prob"])) / 2
            for d in decisions
            if "memory" in d
        ]
        print(
            mode,
            {
                "correct": sum(r["ok"] for r in rows),
                "n": len(rows),
                "any_correct": sum(r["any_correct"] for r in rows),
                "calls": mean(r["usage"]["calls"] for r in rows),
                "tokens": mean(r["agent_tokens"] for r in rows),
                "decisions": len(decisions),
                "changed_prob": sum(x > 1e-6 for x in shifts),
                "mean_tv": mean(shifts) if shifts else 0,
            },
        )
    for a, b in (("state", "off"), ("state", "global"), ("global", "off")):
        pairs = list(zip(results[a], results[b]))
        print(
            a,
            "vs",
            b,
            {
                "wins": [x["id"] for x, y in pairs if x["ok"] > y["ok"]],
                "losses": [x["id"] for x, y in pairs if x["ok"] < y["ok"]],
                "changed_trees": sum(
                    [e["action"] for e in x["edges"]]
                    != [e["action"] for e in y["edges"]]
                    for x, y in pairs
                ),
            },
        )


if __name__ == "__main__":
    compare(Path(sys.argv[1]))
