import unittest
from collections import Counter
from unittest.mock import patch

import torch

from .__main__ import evaluation_config
from .agents import ACTIONS, Branch, OfflineBackend
from .experiment import Config
from .prompts import messages
from .rollout import network, pick, rollout

METHOD = "tree_grpo_stable"


class Sampling(unittest.TestCase):
    def setUp(self):
        self.backend = OfflineBackend(mock=True)
        self.net = network(self.backend.dim, 7, METHOD)
        with torch.no_grad():
            self.net.fc4.weight.zero_()
            self.net.fc4.bias.zero_()

    def test_unique_and_conditional(self):
        p = torch.tensor([0.0, 0.2, 0.8, 0.0])
        self.assertEqual(set(pick(p, 4, 12, False)), {1, 2})
        with patch("comparison.agents.execute", return_value=("bad", False, "failed")):
            edges, _, _, decisions, usage = rollout(
                self.net, self.backend, "2 + 3", METHOD, 7, Config()
            )
        self.assertLessEqual(usage["calls"], 32)
        self.assertGreater(max(Counter(d["depth"] for d in decisions).values()), 4)
        for d in decisions:
            self.assertEqual(len(set(d["selected"])), d["actual"])
            left = torch.tensor(d["prob"]) > 0
            for e in [e for e in edges if e.parent == d["parent"]]:
                self.assertTrue(torch.equal(e.mask, left))
                self.assertAlmostEqual(e.old, 1 / int(left.sum()), places=5)
                self.assertAlmostEqual(e.policy_prob, 1 / d["legal_count"], places=5)
                left[e.a] = False

    def test_repeat_across_steps_and_test_width(self):
        cfg = Config()
        self.assertEqual(evaluation_config(cfg, 0), cfg)
        self.assertEqual(cfg.layer_width, 0)
        self.assertEqual(cfg.budget, 32)
        with torch.no_grad():
            self.net.fc4.bias[ACTIONS.index("reasoning")] = 12
        with patch("comparison.agents.execute", return_value=("bad", False, "failed")):
            for w in (1, 2, 4):
                for seed in range(8):
                    edges, leaves, _, decisions, usage = rollout(
                        self.net,
                        self.backend,
                        "2 + 3",
                        METHOD,
                        seed,
                        evaluation_config(cfg, w),
                    )
                    self.assertTrue(
                        any(
                            e.parent >= 0
                            and e.role == edges[e.parent].role == "reasoning"
                            for e in edges
                        )
                    )
                    self.assertLessEqual(usage["calls"], w * 5)
                    self.assertLessEqual(max(len(l["path"]) for l in leaves), 5)
                    for depth in range(5):
                        self.assertLessEqual(
                            sum(d["actual"] for d in decisions if d["depth"] == depth),
                            w,
                        )

    def test_summarize_is_path_local(self):
        parent = Branch("2 + 3", aime=True).after("reasoning", "earlier value 16")
        branch = parent.after("reflect", "later value 25")
        sibling = parent.after("modify", "other value 37")
        text = messages(branch, "summarize", 6528)[1]["content"]
        self.assertIn("earlier value 16", text)
        self.assertIn("later value 25", text)
        self.assertNotIn(sibling.history[-1][1], text)

    def test_frozen_memory(self):
        from .memory import RoutingMemory

        record = {
            "decisions": [{"parent": -1, "final": False}],
            "edges": [
                {"parent": -1, "action": "reasoning", "value": 1},
                {"parent": -1, "action": "reflect", "value": 0},
            ],
        }
        memory = RoutingMemory([record], "state")
        state = Branch("2 + 3", aime=True)
        p = torch.tensor([float(a in state.legal()) for a in ACTIONS])
        p /= p.sum()
        q, info = memory.apply(p, state, False)
        i = ACTIONS.index("reasoning")
        self.assertEqual(info["support"][i], 1)
        self.assertGreater(q[i], p[i])
        self.assertTrue(torch.equal(q == 0, p == 0))
        self.assertTrue(torch.equal(memory.apply(p, state, True)[0], p))
        with patch("comparison.agents.execute", return_value=("bad", False, "failed")):
            edges, _, _, decisions, _ = rollout(
                self.net, self.backend, state.problem, METHOD, 7, Config(), memory
            )
        root = decisions[0]
        self.assertEqual(root["wanted"], 4)
        self.assertLess(root["entropy"], root["base_entropy"])
        self.assertTrue(torch.allclose(q, torch.tensor(root["prob"])))
        for edge in edges:
            if edge.parent == -1:
                self.assertAlmostEqual(edge.old, float(q[edge.a] / q[edge.mask].sum()))
