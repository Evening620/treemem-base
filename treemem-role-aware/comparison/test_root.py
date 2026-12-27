import unittest
from unittest.mock import patch

from pilot.runtime import Backend

from .agents import Branch, OfflineBackend
from .experiment import Config
from .history import TOOL_ERROR, TOOL_OK, tool_candidate
from .prompts import LIMITS, SOLVE, messages
from .rollout import width
from .voting import root_vote


class TestRoot(unittest.TestCase):
    def test_width(self):
        self.assertEqual(
            [width(h, Config()) for h in (0, 0.79999, 0.8, 0.89999, 0.9, 1)],
            [2, 2, 3, 3, 4, 4],
        )

    def test_root_not_leaf(self):
        leaves = [dict(path=[0, 4, i], answer="800") for i in range(10)]
        leaves.extend(
            [
                dict(path=[1], answer="16"),
                dict(path=[2, 6], answer="16"),
                dict(path=[3, 7], answer=""),
            ]
        )
        b = root_vote(leaves)
        self.assertEqual(b["counts"], {"800": 1, "16": 2})
        self.assertEqual((b["prediction"], b["flat_prediction"]), ("16", "800"))
        self.assertFalse(b["tie"])

    def test_order_and_abstention(self):
        leaves = [
            dict(path=[2], answer="7"),
            dict(path=[1, 5], answer="0"),
            dict(path=[1, 3], answer="5"),
        ]
        b = root_vote(leaves)
        self.assertEqual(b["prediction"], "0")
        self.assertTrue(b["tie"] and b["roots"][0]["tie"])
        self.assertEqual(root_vote([dict(path=[0], answer="")])["prediction"], "")

    def test_tagged(self):
        self.assertEqual(
            tool_candidate("code" + TOOL_OK + "FINAL: 005"), ("final", "5")
        )
        self.assertEqual(tool_candidate("code" + TOOL_OK + "0"), ("untyped", "0"))
        for s in (
            "INTERMEDIATE: 7",
            "7\n9",
            "FINAL: 1000",
            "Answer 5",
            "FINAL: -1",
            "1.5",
        ):
            self.assertIsNone(tool_candidate("code" + TOOL_OK + s))
        self.assertIsNone(tool_candidate(TOOL_ERROR + "5"))

    def test_conflict(self):
        parent = (
            Branch("2 + 3", aime=True)
            .after("reasoning", r"\boxed{4}")
            .after("critique", "Check agrees.\nVERDICT: PASS")
        )
        tool = parent.after("run_python", 'print("FINAL:",2+3)' + TOOL_OK + "FINAL: 5")
        self.assertTrue(tool.answer_conflict)
        self.assertFalse(parent.answer_conflict)
        self.assertEqual(tool.legal(True), set(SOLVE))
        self.assertEqual(tool.legal(), set(SOLVE))
        self.assertIn("answer_conflict=true", str(tool.reward_messages()))
        for a in SOLVE:
            prompt = messages(tool, a)[-1]["content"]
            for t in ("candidate=4", "final=5", "2+3", "discrepancy"):
                self.assertIn(t, prompt)
        revised = tool.after("modify", r"\boxed{5}")
        self.assertEqual(revised.submission, "5")
        self.assertFalse(revised.answer_conflict)
        self.assertNotIn("terminate", tool.legal())

    def test_caps(self):
        response = {
            "choices": [{"message": {"content": "x"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 2, "completion_tokens": 1},
        }
        state = Branch("2 + 3", aime=True)
        backend = OfflineBackend(mock=True, max_tokens=3072)
        backend.mock = False
        with patch.object(Backend, "post", return_value=response) as post:
            for role in LIMITS:
                backend.generate(state, role, 1, messages(state, role))
                self.assertEqual(post.call_args.args[1]["max_tokens"], LIMITS[role])
        self.assertEqual(
            LIMITS,
            {
                "reasoning": 3072,
                "reflect": 3072,
                "modify": 3072,
                "planning": 1500,
                "question": 1500,
                "conclude": 3072,
                "summarize": 3072,
                "critique": 1500,
                "run_python": 1500,
            },
        )

    def test_role_budgets(self):
        from .prompts import FOLLOWUP, FORMAT, SOFT_BUDGETS

        root = Branch("2 + 3", aime=True)
        for role in LIMITS:
            text = messages(root, role)[-1]["content"]
            if role in SOLVE:
                self.assertIn(SOFT_BUDGETS[role], text)
            self.assertEqual(FORMAT.strip() in text, role in SOLVE)
        self.assertIn(FORMAT, FOLLOWUP)
        self.assertIn("Do not repeat completed calculations.", FORMAT)

    def test_actual_followup_request(self):
        state = Branch("2 + 3", aime=True).after("reasoning", r"\boxed{4}")
        backend = OfflineBackend(mock=True, max_tokens=3072)
        backend.mock = False

        def response(txt):
            return {
                "choices": [{"message": {"content": txt}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 2, "completion_tokens": 1},
            }

        with (
            patch.object(
                Backend,
                "post",
                side_effect=[response("print(2+3)"), response(r"\boxed{5}")],
            ) as post,
            patch("comparison.agents.execute", return_value=("print(2+3)", True, "5")),
        ):
            result, cost = backend.call(state, "run_python", 1)
            body = post.call_args.args[1]
            self.assertEqual(post.call_count, 2)
            self.assertEqual(body["max_tokens"], 3072)
            self.assertIn("1800 tokens", body["messages"][-1]["content"])
            self.assertIn("run_python: 5", body["messages"][-1]["content"])
            self.assertTrue(result.answer_conflict)
            self.assertNotIn("terminate", result.legal())
            self.assertEqual(result.generation["calls"], 2)
            self.assertEqual(cost, 6)
            self.assertEqual(result.attempts[0]["followup"]["answer"], "5")
            self.assertEqual(dict(result.dialogs)["run_python"][-1][0], "assistant")

    def test_followup_vs_output(self):
        root = Branch("2 + 3", aime=True)
        backend = OfflineBackend(mock=True)

        def fake(st, role, rng, chat):
            return ("print(2+3)" if role == "run_python" else r"\boxed{6}"), dict(
                calls=1, prompt=2, completion=2, truncated=0
            )

        with (
            patch.object(backend, "generate", fake),
            patch("comparison.agents.execute", return_value=("print(2+3)", True, "5")),
        ):
            new, _ = backend.call(root, "run_python", 1)
        self.assertTrue(new.answer_conflict)
        self.assertIn("followup=6", new.evidence)
