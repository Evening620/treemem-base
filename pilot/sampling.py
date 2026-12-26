"""One immutable state per node, one gradient record per executed policy edge."""

from dataclasses import dataclass

import torch

from .runtime import State


def masked(net, x, mask):
    p = net(x) * mask
    return p / p.sum(-1, keepdim=True)


@dataclass
class Edge:
    parent: int
    state: State
    x: torch.Tensor
    mask: torch.Tensor
    a: int
    old: float
    tokens: int
    policy_mask: torch.Tensor | None = None
    weight: float = 0.0
    advantage: float = 0.0
    leaf_adv: float = 0.0
    local_adv: float = 0.0
    value: float = 0.0


def update(net, optimizer, edges, method, cfg):
    x = torch.stack([e.x for e in edges])
    masks = torch.stack([e.mask for e in edges])
    full_masks = torch.stack(
        [e.policy_mask if e.policy_mask is not None else e.mask for e in edges]
    )
    actions = torch.tensor([e.a for e in edges])
    old = torch.tensor([e.old for e in edges])
    adv = torch.tensor([e.advantage for e in edges])
    weight = torch.tensor([e.weight for e in edges])
    for _ in range(1 if method in ("reinforce", "puppeteer") else cfg.epochs):
        # Keep entropy regularization on the original legal distribution.
        full = masked(net, x, full_masks)
        remaining = full * masks
        p = remaining / remaining.sum(-1, keepdim=True)
        chosen = p[torch.arange(len(edges)), actions]
        if method in ("reinforce", "puppeteer"):
            gain = chosen.log() * adv
        else:
            ratio = chosen / old
            gain = torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv)
        entropy = -(full * full.clamp_min(1e-10).log()).sum(-1)
        loss = -((gain + cfg.entropy * entropy) * weight).sum()
        optimizer.zero_grad()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            net.parameters(), 1.0, error_if_nonfinite=True
        )
        optimizer.step()
    return {"loss": loss.item(), "grad_norm": norm.item()}
