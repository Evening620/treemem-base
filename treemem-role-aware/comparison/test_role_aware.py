import unittest
from types import SimpleNamespace
from unittest.mock import patch

from .agents import ACTIONS, Branch, OfflineBackend
from .experiment import Config
from .history import TOOL_ERROR, TOOL_OK, shrink_request, verdict
from .prompts import messages
from .rollout import auxiliary, network, rollout


class RoleTests(unittest.TestCase):
    def setUp(self):
        self.root = Branch("2 + 3", aime=True)
        self.wrong = self.root.after("reasoning", r"2+3=4. \boxed{4}")

    def test_mask(self):
        plan = self.root.after("planning", "Add.")
        tool = plan.after("run_python", "print(2+3)" + TOOL_OK + "5")
        conflict = tool.after("run_python", "print(2*3)" + TOOL_OK + "6")
        self.assertTrue(conflict.answer_conflict)
        for s in (self.root, plan, tool, conflict, plan.after("reasoning", "  ")):
            for final in (False, True):
                self.assertNotIn("reflect", s.legal(final))
            with self.assertRaises(ValueError):
                s.after("reflect", "no")
        for s in (self.wrong, plan.after("question", "The last digit is 5.")):
            self.assertIn("reflect", s.legal())
            self.assertIn("reflect", s.legal(True))

    def test_mask_sampling(self):
        b = OfflineBackend(mock=True)
        with patch("comparison.agents.execute", return_value=("print(2+3)", True, "5")):
            _, _, _, ds, u = rollout(
                network(b.dim, 7, "tree_grpo"), b, "2 + 3", "tree_grpo", 7, Config()
            )
        self.assertEqual(ds[0]["prob"][ACTIONS.index("reflect")], 0)
        self.assertNotIn("reflect", ds[0]["selected"])
        self.assertLessEqual(u["calls"], 32)
        self.assertEqual(u["followups"], u["tool_success"])

    def test_verdict(self):
        for text in [
            "PASS",
            "VERDICT: FAIL",
            "VERDICT: PASS\nbecause ...",
            "PASS\ncheck\nVERDICT: PASS",
            "check\nVERDICT: FAIL\nextra",
            "check\nVERDICT: PASS\nVERDICT: FAIL",
            "check\nFAIL",
            "",
        ]:
            self.assertEqual(verdict(text), "UNKNOWN")
        self.assertEqual(verdict("2+3=5.\nVERDICT: PASS\n"), "PASS")
        raw = "2+3=5, not 4.\nVERDICT: FAIL"
        self.assertEqual(
            self.wrong.after("critique", raw, truncated=True).verdict, "UNKNOWN"
        )
        failed = self.wrong.after("critique", raw)
        self.assertEqual(failed.verdict, "FAIL")
        self.assertEqual(failed.submission, "")
        self.assertNotIn("terminate", failed.legal())
        self.assertEqual(
            auxiliary(
                SimpleNamespace(role="critique", state=self.wrong),
                failed,
                "5",
                Config(),
            ),
            ("detected", 0.1),
        )

    def test_latest_code(self):
        s = self.root.after("run_python", "print(1+4)" + TOOL_OK + "5")
        s = s.after("run_python", "print(2+3)" + TOOL_OK + "5")
        s = s.after("run_python", TOOL_ERROR + "old bug").after(
            "reasoning", r"2*3*4 \boxed{5}"
        )
        self.assertFalse(s.pending_tools)
        prompt = messages(s, "critique")[-1]["content"]
        self.assertIn("print(2+3)", prompt)
        self.assertNotIn("print(1+4)", prompt)
        self.assertNotIn("old bug", prompt)
        self.assertIn("<candidate>5</candidate>", prompt)
        self.assertTrue(prompt.endswith("</current_task>"))
        nxt = s.after("critique", "Check sum.\nVERDICT: PASS")
        view = str(nxt.reward_messages())
        self.assertIn("2*3*4", view)
        self.assertNotIn("<previous_reasoning>", view)
        self.assertNotIn("<python_code", view)
        self.assertIn("Adversarial Verifier", view)

    def test_keep_current_task(self):
        chat = messages(self.root, "run_python", {"code": "x" * 4000, "result": "bad"})
        task = chat[-1]["content"].split("<current_task>")[-1]
        self.assertTrue(shrink_request(chat))
        self.assertTrue(chat[-1]["content"].endswith(task))
        self.assertIn("2 + 3", chat[0]["content"])

    def test_repeated_role_overflow(self):
        chat = messages(self.wrong, "reasoning")
        self.assertEqual(len(chat), 4)
        last = chat[-1].copy()
        self.assertTrue(shrink_request(chat))
        self.assertEqual(len(chat), 2)
        self.assertEqual(chat[-1], last)
        follow = [
            chat[0],
            {"role": "user", "content": "write code"},
            {"role": "assistant", "content": "print(2+3)"},
            {
                "role": "user",
                "content": "<execution_result>5</execution_result><current_task>give answer</current_task>",
            },
        ]
        self.assertFalse(shrink_request(follow))
        self.assertEqual(len(follow), 4)
