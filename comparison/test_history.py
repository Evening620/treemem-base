import unittest
from dataclasses import replace

from .agents import Branch, OfflineBackend
from .history import TOOL_OK, context_for, workflow
from .prompts import TASKS, messages, task_for


class HistoryTests(unittest.TestCase):
    def setUp(self):
        self.root = Branch("2 + 3", aime=True)
        self.start = self.root.after("reasoning", r"First attempt: \boxed{4}")

    def test_siblings_and_repeated_agent(self):
        left = self.start.after("critique", "FAIL missed one")
        right = self.start.after("reflect", r"Sibling only \boxed{7}")
        body = context_for(left, "reasoning", 1500)
        self.assertIn("your previous attempt", body)
        self.assertEqual(body.count("First attempt"), 1)
        self.assertIn("FAIL on #1", body)
        self.assertNotIn("Sibling only", body)
        self.assertNotIn("missed one", context_for(right, "summarize", 1500))
        self.assertEqual(self.start.submission, "4")
        self.assertEqual(left.submission, "")

    def test_reviews_follow_steps_not_numbers(self):
        state = self.start.after("run_python", "print(2+3)" + TOOL_OK + "5")
        state = state.after("critique", "FAIL wrong").after(
            "modify", r"retry \boxed{4}"
        )
        state = state.after("critique", "UNKNOWN verify again")
        entries = workflow(state)
        self.assertEqual([e.target for e in entries if e.target], [1, 4])
        for role in ("summarize", "conclude"):
            body = context_for(state, role, 1500)
            self.assertIn("#1 reasoning: 4 (FAIL)", body)
            self.assertIn("#4 modify: 4 (UNKNOWN)", body)
        self.assertNotIn("First attempt", context_for(state, "reflect", 1500))
        self.assertNotIn("FAIL wrong", context_for(state, "reflect", 1500))

    def test_compaction_and_malformed_answer(self):
        state = self.start.after("critique", "FAIL " + "错" * 5000)
        state = state.after("modify", "start" + "长" * 6000 + "end")
        self.assertEqual(state.submission, "")
        for role in TASKS:
            body = context_for(state, role, 850)
            self.assertLessEqual(len(body.encode()), 850)
        body = context_for(state, "summarize", 850)
        for item in ("4 (FAIL)", "invalid format", "start", "end", "trimmed"):
            self.assertIn(item, body)

    def test_role_views(self):
        state = self.root.after("planning", "PLAN").after(
            "run_python", "CODE" + TOOL_OK + "RESULT"
        )
        state = state.after("reasoning", r"derive \boxed{5}")
        self.assertEqual(context_for(state, "planning", 900), "Problem:\n2 + 3")
        reasoning = context_for(state, "reasoning", 900)
        self.assertIn("RESULT", reasoning)
        self.assertNotIn("CODE", reasoning)
        critique = context_for(state, "critique", 900)
        self.assertNotIn("PLAN", critique)
        self.assertIn("CODE", critique)
        self.assertIn("math unverified", critique)

    def test_flat_and_router_compatibility(self):
        task = task_for(self.start, "reflect")
        original = replace(
            self.start.compact(6528 - len(task.encode())), aime=False
        ).context()
        flat = messages(self.start, "reflect", 6528, history_mode="flat")
        self.assertEqual(flat[1]["content"], original + "\n\nCurrent task:\n" + task)
        self.assertNotEqual(flat, messages(self.start, "reflect", 6528))
        vectors = [
            OfflineBackend(mock=True, history_mode=m).encode(self.start)
            for m in ("flat", "structured")
        ]
        self.assertTrue(vectors[0].equal(vectors[1]))

    def test_solver_state_and_support(self):
        cut = self.root.after("reasoning", r"intermediate \boxed{5}", truncated=True)
        support = cut.after("question", "check parity")
        self.assertIn("cut off", task_for(support, "modify"))
        self.assertNotIn("cut off", task_for(self.start, "modify"))
        fixed = support.after("modify", r"done \boxed{5}")
        self.assertIn("existing candidate", task_for(fixed, "reflect"))
        failed = fixed.after("critique", "FAIL counterexample")
        self.assertIn("reported flaw", task_for(failed, "modify"))
        self.assertNotIn("cut off", task_for(fixed, "reflect"))
        self.assertIn("one short solution", task_for(self.root, "reflect"))
        tool = self.root.after("run_python", "print(2+3)" + TOOL_OK + "5")
        self.assertIn("use its result directly", task_for(tool, "conclude"))
        self.assertNotIn("600 tokens", task_for(tool, "question"))
        self.assertNotIn(
            "cut off",
            task_for(self.root.after("planning", "plan", truncated=True), "reasoning"),
        )

    def test_generation_length_signal(self):
        from unittest.mock import patch

        backend = OfflineBackend(mock=True)
        with patch.object(
            backend,
            "generate",
            return_value=(
                "partial",
                dict(calls=1, prompt=20, completion=3072, truncated=1),
            ),
        ):
            branch, _ = backend.call(self.root, "reasoning", 7)
        self.assertIn("cut off", messages(branch, "summarize", 6528)[1]["content"])
