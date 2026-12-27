"""Read a running Puppeteer experiment without loading models or writing to it."""

import json
import math
import sys
from pathlib import Path

import torch


def audit(root):
    config = json.loads((root / "config.json").read_text())
    gamma = config["policy"]["training"]["gamma"]
    saved = torch.load(root / "checkpoint.pt", map_location="cpu", weights_only=True)
    steps = {int(v["step"]) for v in saved["optimizer_state_dict"]["state"].values()}
    finite = all(torch.isfinite(t).all() for t in saved["model_state_dict"].values())
    print(
        f"committed={saved['done']} Adam_steps={sorted(steps)} finite_weights={finite}"
    )
    if steps != {saved["done"]} or not finite:
        print("WARNING: checkpoint mismatch or nonfinite weights")
    for i in range(saved["done"]):
        r = json.loads((root / "train" / f"{i:03}.json").read_text())
        usage, paths, ds = r["usage"], r["paths"], r["decisions"]
        entropy = sum(d["entropy"] for d in ds)
        loss = r["policy_loss"]
        print(
            f"{i + 1} {r['id']} vote_ok={r['ok']} path_ok={sum(p['ok'] for p in paths)}/{len(paths)} "
            f"loss={loss:.3f} policy_term={loss + entropy:.3f} entropy_sum={entropy:.3f} "
            f"root_pmax={max(ds[0]['prob']):.4f}"
        )
        print(
            " ",
            {
                k: usage.get(k, 0)
                for k in (
                    "calls",
                    "prompt",
                    "completion",
                    "truncated",
                    "aggregations",
                    "json_reformats",
                    "followups",
                )
            },
        )
        if (
            not math.isfinite(loss)
            or usage.get("prompt", 0) + usage.get("completion", 0) != r["agent_tokens"]
        ):
            print("WARNING: nonfinite loss or token mismatch")
        for path in paths:
            rewards, returns = path["rewards"], path["returns"]
            expected = 0
            valid = len(rewards) == len(returns) == len(path["policy_actions"])
            for reward, logged in zip(reversed(rewards), reversed(returns)):
                expected = reward + gamma * expected
                valid &= math.isclose(expected, logged, abs_tol=1e-5)
            valid &= (rewards[-1] > 0) == bool(path["ok"])
            print(
                " ",
                " -> ".join(s["action"] for s in path["steps"]),
                f"answer={path['answer']!r} ok={path['ok']} terminal={rewards[-1]:+.3f} G0={returns[0]:+.3f}",
                "" if valid else "WARNING: return or sign mismatch",
            )


if __name__ == "__main__":
    audit(Path(sys.argv[1] if len(sys.argv) > 1 else "runs/reinforce-full-p4-d5-s7"))
