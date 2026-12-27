import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch

from .__main__ import run
from .agents import ACTIONS, OfflineBackend
from .data import datasets
from .episode import Policy, episode, vote
from .policy import MLP_PolicyNetwork


class Reproduction(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(11)
        self.net = MLP_PolicyNetwork(32, len(ACTIONS))
        self.backend = OfflineBackend(mock=True)
        self.args = SimpleNamespace(seed=7, depth=5, paths=4)
        self.rows = [
            {"id": str(i), "problem": f"{i} + 2", "answer": str(i + 2)}
            for i in range(5)
        ]

    def test_data_vote(self):
        train, test = datasets(2025)
        self.assertEqual((len(train), len(test)), (30, 30))
        self.assertEqual(vote(["", "0", "1", "0", "1"]), "1")
        self.assertEqual(vote([""]), "")

    def test_sampling(self):
        policy = Policy(self.net, None, self.backend, None, 5)
        p = torch.tensor([[0.21, 0.4, 0.39] + [0.0] * 7])
        self.assertEqual(policy.select_agents_by_threshold(p).tolist(), [[1, 2, 0]])
        self.assertEqual(
            len(
                set(
                    policy.select_agents_by_threshold(torch.full((1, 10), 0.1))
                    .flatten()
                    .tolist()
                )
            ),
            3,
        )
        self.assertTrue(
            torch.allclose(
                policy.calculate_returns([{"reward": -0.1}, {"reward": 1}]),
                torch.tensor([0.89, 1.0]),
            )
        )

    def test_reinforce_loss(self):
        # Force one high-probability reasoning action, followed by implicit stop.
        self.args.depth = 1
        with torch.no_grad():
            self.net.fc4.weight.zero_()
            self.net.fc4.bias.zero_()
            self.net.fc4.bias[ACTIONS.index("reasoning")] = 2
            p = self.net.fc4.bias.softmax(0)
        opt = torch.optim.Adam(self.net.parameters(), lr=0.0001)
        prior = self.net.fc4.bias.detach().clone()
        record = episode(self.net, opt, self.backend, self.rows[0], self.args)
        (leaf,) = record["paths"]
        self.assertEqual(leaf["policy_actions"], ["reasoning", "terminate"])
        self.assertAlmostEqual(
            leaf["rewards"][-1], 1.05 if leaf["ok"] else -1.05, places=5
        )
        expected = sum(
            -float(p[ACTIONS.index(a)].log()) * r
            for a, r in zip(leaf["policy_actions"], leaf["returns"])
        ) + float((p * p.log()).sum())
        self.assertAlmostEqual(record["policy_loss"], expected, places=5)
        self.assertFalse(torch.equal(prior, self.net.fc4.bias))

    def test_no_label_leakage(self):
        self.net.eval().requires_grad_(False)
        row = self.rows[0]
        a, b = [
            episode(self.net, None, self.backend, dict(row, answer=y), self.args)
            for y in ("2", "999")
        ]
        self.assertEqual(a["prediction"], b["prediction"])
        self.assertEqual(a["decisions"], b["decisions"])
        self.assertNotIn("policy_loss", a)
        self.assertLessEqual(len(a["paths"]), 4)

    def test_resume_and_freeze(self):
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            root = Path(tmp)
            run(root, self.backend, self.args, self.rows[:3], self.rows[3:])
            before = self.backend.usage.copy()
            run(root, self.backend, self.args, self.rows[:3], self.rows[3:])
            self.assertEqual(before, self.backend.usage)
            checkpoint = torch.load(root / "checkpoint.pt", weights_only=True)
            self.assertEqual(checkpoint["done"], 3)
            weights = torch.load(root / "router.pt", weights_only=True)
            self.assertTrue(
                all(
                    torch.equal(w, weights[k])
                    for k, w in checkpoint["model_state_dict"].items()
                )
            )
            self.assertEqual(json.loads((root / "aime25.json").read_text())["n"], 2)

    def test_skywork_contract(self):
        import os
        from unittest.mock import patch

        from pilot.runtime import SKYWORK, Backend

        def reply(kind, body):
            self.assertTrue(body["messages"])
            if kind == "EMBED":
                self.assertEqual(body["model"], SKYWORK)
                self.assertFalse(body["normalize"])
                self.assertFalse(body["add_generation_prompt"])
                return {
                    "data": [{"embedding": [0.25] * 4096}],
                    "usage": {"prompt_tokens": 12},
                }
            self.assertEqual(body["model"], "Qwen/Qwen3-4B-Instruct-2507")
            return {
                "choices": [
                    {"message": {"content": "FINAL ANSWER: 2"}, "finish_reason": "stop"}
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 5},
            }

        with (
            patch.dict(
                os.environ,
                {
                    "EMBED_MODEL": SKYWORK,
                    "EMBED_DIM": "4096",
                    "AGENT_MODEL": "Qwen/Qwen3-4B-Instruct-2507",
                },
            ),
            patch.object(Backend, "post", side_effect=reply),
        ):
            backend = OfflineBackend()
            net = MLP_PolicyNetwork(4096, len(ACTIONS))
            with torch.no_grad():
                net.fc4.weight.zero_()
                net.fc4.bias.zero_()
                net.fc4.bias[ACTIONS.index("reasoning")] = 3
            record = episode(
                net,
                torch.optim.Adam(net.parameters()),
                backend,
                self.rows[0],
                self.args,
            )
            self.assertEqual(record["ok"], 1)
            self.assertEqual(record["usage"]["encoder_calls"], self.args.depth + 1)
            self.assertEqual(record["usage"]["aggregations"], 1)
