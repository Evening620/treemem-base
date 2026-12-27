"""Frozen action preferences learned only from sibling comparisons in train logs."""

from collections import defaultdict
from statistics import mean

from .agents import ACTIONS


def context(previous, answer, verdict, final):
    return (previous, bool(answer), verdict, final)


class RoutingMemory:
    def __init__(self, records, mode):
        if mode not in ("global", "state"):
            raise ValueError(mode)
        self.mode = mode
        evidence = defaultdict(list)
        for record in records:
            by_parent = defaultdict(list)
            for edge in record["edges"]:
                by_parent[edge["parent"]].append(edge)
            # Count each problem at most once per key and action.
            samples = defaultdict(list)
            for d in record["decisions"]:
                parent = d["parent"]
                siblings = by_parent[parent]
                if len(siblings) < 2:
                    continue
                prev = record["edges"][parent] if parent >= 0 else {}
                key = context(
                    prev.get("action"),
                    prev.get("answer"),
                    prev.get("verdict", ""),
                    d["final"],
                )
                center = mean(e["value"] for e in siblings)
                for e in siblings:
                    samples[key if mode == "state" else None, e["action"]].append(
                        e["value"] - center
                    )
            for pair, values in samples.items():
                evidence[pair].append(mean(values))
        # Shrink sparse evidence toward zero with three neutral pseudo-observations.
        self.table = {
            pair: (sum(v) / (len(v) + 3), len(v)) for pair, v in evidence.items()
        }

    def apply(self, p, state, final):
        key = None
        if self.mode == "state":
            key = context(
                state.history[-1][0] if state.history else None,
                state.answer,
                state.verdict,
                final,
            )
        bias, support = zip(*(self.table.get((key, a), (0.0, 0)) for a in ACTIONS))
        scores = p * p.new_tensor(bias).exp()
        adjusted = scores / scores.sum() if any(bias) else p
        return adjusted, {"base_prob": p.tolist(), "bias": bias, "support": support}
