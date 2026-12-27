"""CPU regression checks. No model service or archived training runs required."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from .__main__ import METHOD
from .agents import ACTIONS, Branch, OfflineBackend
from .data import datasets
from .experiment import Config, phase
from .prompts import SOLVE, TASKS, messages
from .rollout import network, run_question
from .sandbox import execute


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.backend = OfflineBackend(mock=True, max_tokens=3072)
        self.state = Branch("2 + 3", aime=True)

    def test_roles(self):
        self.assertEqual(len(ACTIONS), 10)
        self.assertEqual(set(ACTIONS), set(TASKS) | {"terminate"})
        self.assertEqual(len(SOLVE), 5)
        self.assertEqual(len({TASKS[x] for x in SOLVE}), 5)
        self.assertNotIn("run_python", self.state.legal(True))
        for role in TASKS:
            system, user = messages(self.state, role)
            self.assertIn(TASKS[role], user["content"])
            self.assertEqual("0 to 999" in user["content"], role in SOLVE)

    def test_context(self):
        for split in datasets(2025):
            for row in split:
                st = Branch(row["problem"], aime=True).after("reasoning", "z" * 18000)
                for role in TASKS:
                    m = messages(st, role)
                    self.assertIn(row["problem"], m[0]["content"])
                    self.assertLessEqual(
                        sum(len(x["content"]) for x in st.reward_messages()), 12000
                    )
                messages(st, "run_python", {"code": "x" * 8000, "result": "y" * 5000})

    def test_sandbox(self):
        ok = execute(
            "from functools import reduce\nfrom itertools import combinations\nfrom fractions import Fraction\nprint(reduce(lambda a,b:a+b,[Fraction(1,2),Fraction(1,4)]))"
        )
        self.assertEqual(ok[1:], (True, "3/4"))
        self.assertEqual(execute("text\n```python\n2+3\n```")[1:], (True, "5"))
        for src in (
            "x=3\nprint(6)",
            "x=7\nprint(x)\nprint(1+2)",
            "# guessed\nprint(6)",
            "x=5",
            "print(",
            "print(open('comparison/prompts.py').read())",
            "assert 2==3",
        ):
            self.assertFalse(execute(src)[1])
        self.assertFalse(execute("print(2+3)", True)[1])

    def test_repair_and_reservation(self):
        def fake(st, action, rng, chat):
            if action == "tool_answer":
                return r"\boxed{5}", dict(
                    calls=1, prompt=3, completion=4, truncated=0, cached=0
                )
            repair = "<previous_code>" in chat[-1]["content"]
            if repair:
                self.assertIn("literal", chat[-1]["content"])
                self.assertIn("print(6)", chat[-1]["content"])
            return ("print(2+3)" if repair else "print(6)"), dict(
                calls=1, prompt=3, completion=4, truncated=0, cached=0
            )

        with patch.object(self.backend, "generate", fake):
            results, repairs = self.backend.expand(
                [(self.state, "run_python", i) for i in range(2)], 2
            )
        self.assertEqual(repairs, 2)
        self.assertEqual(self.backend.usage["calls"], 4)
        (a, c), (b, d) = results
        self.assertEqual((c, d), (21, 7))
        self.assertEqual([x["ok"] for x in a.attempts], [False, True])
        self.assertEqual(len(b.attempts), 1)
        self.assertEqual(a.answer, "5")
        self.assertNotIn("print(6)", a.history[-1][1])
        self.assertTrue(a.history[-1][1].endswith("5"))

    def test_budget(self):
        net = network(self.backend.dim, 7, METHOD)
        with torch.no_grad():
            net.fc4.weight.zero_()
            net.fc4.bias.zero_()
            net.fc4.bias[ACTIONS.index("run_python")] = 15
        row = {"id": "toy", "problem": "2 + 3", "answer": "5"}
        with patch("comparison.agents.execute", return_value=("bad", False, "failure")):
            for n in (1, 2, 3, 4, 5, 8, 16, 32):
                record = run_question(
                    net, None, self.backend, row, METHOD, Config(budget=n), False
                )
                self.assertLessEqual(record["usage"]["calls"], n)
                self.assertEqual(
                    record["usage"]["calls"],
                    sum(e["usage"].get("calls", 0) for e in record["edges"]),
                )
                self.assertEqual(
                    record["agent_tokens"], sum(e["tokens"] for e in record["edges"])
                )
                self.assertTrue(all(len(e["attempts"]) <= 2 for e in record["edges"]))
                self.assertTrue(all(len(l["path"]) <= 5 for l in record["leaves"]))
            self.assertGreater(record["usage"]["tool_repairs"], 0)

    def test_train_freeze_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            cfg = Config(budget=16)
            rows = [
                dict(id=str(i), problem=f"{i} + 2", answer=str(i + 2)) for i in range(3)
            ]
            for _ in range(2):
                phase(folder, METHOD, self.backend, cfg, rows[:2], True)
                phase(folder, METHOD, self.backend, cfg, rows[2:], False)
                if _ == 0:
                    calls = self.backend.usage["calls"]
            self.assertEqual(calls, self.backend.usage["calls"])
            saved = torch.load(
                folder / "router.pt", map_location="cpu", weights_only=True
            )
            initial = network(self.backend.dim, 7, METHOD).state_dict()
            self.assertTrue(any(not torch.equal(saved[k], initial[k]) for k in saved))
