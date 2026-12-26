"""Validate local vLLM endpoints."""

import torch

from .skywork_model import PROBES


def check_backend(backend, reference=None):
    if not backend.raw_hidden:
        raise ValueError("Skywork hidden-state backend required")
    vectors, stats = [], []
    for i, state in enumerate(PROBES):
        before = backend.usage["encoder_tokens"]
        x = backend.encode(state)
        vectors.append(x)
        tokens = backend.usage["encoder_tokens"] - before
        summary = {"tokens": tokens, "norm": x.norm().item(), "dim": x.numel()}
        if reference is not None:
            expected = torch.tensor(reference[i]["hidden"])
            cosine = torch.cosine_similarity(x, expected, dim=0).item()
            error = ((x - expected).norm() / expected.norm()).item()
            summary.update(cosine=cosine, relative_error=error)
            if tokens != reference[i]["tokens"] or not (
                cosine >= 0.99 and error <= 0.15
            ):
                raise ValueError(
                    f"vLLM/HF hidden mismatch at probe {i}: {summary}, "
                    f"expected tokens={reference[i]['tokens']}"
                )
        stats.append(summary)
    if torch.equal(vectors[1], vectors[2]):
        raise ValueError("Skywork returned identical features for different solutions")
    backend.call(PROBES[0], "reasoning", 7)
    print("Skywork and agent checks passed:", stats, flush=True)
    return stats
