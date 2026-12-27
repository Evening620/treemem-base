import unittest
from unittest.mock import patch

from pilot.runtime import SKYWORK, Backend

from .agents import Branch, OfflineBackend
from .history import TOOL_ERROR, TOOL_OK, query
from .prompts import messages, task_for


class HistoryTests(unittest.TestCase):
    def setUp(self):
        self.root = Branch("2 + 3", aime=True)
        self.start = self.root.after("reasoning", r"First attempt: \boxed{4}")

    def test_solver_state_and_support(self):
        cut = self.root.after("reasoning", r"intermediate \boxed{5}", truncated=True)
        support = cut.after("question", "check parity")
        self.assertIn("cut off", task_for(support, "modify"))
        self.assertNotIn("cut off", task_for(self.start, "modify"))
        fixed = support.after("modify", r"done \boxed{5}")
        self.assertIn("unverified candidate", task_for(fixed, "reflect"))
        failed = fixed.after("critique", "Counterexample.\nVERDICT: FAIL")
        self.assertIn("reported flaw", task_for(failed, "modify"))
        self.assertNotIn("cut off", task_for(fixed, "reflect"))
        self.assertNotIn("reflect", self.root.legal())
        tool = self.root.after("run_python", "print(2+3)" + TOOL_OK + "5")
        self.assertIn("untyped=5", messages(tool, "conclude")[-1]["content"])
        self.assertNotIn("2000 tokens", task_for(tool, "question"))
        self.assertNotIn(
            "cut off",
            task_for(self.root.after("planning", "plan", truncated=True), "reasoning"),
        )

    def test_generation_length_signal(self):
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
        self.assertIn("cut off", messages(branch, "summarize")[1]["content"])

    def test_root_and_tool_workflow(self):
        self.assertEqual(
            self.root.reward_messages(),
            [
                {
                    "role": "system",
                    "content": "You are an assistant. Your task is to 2 + 3",
                }
            ],
        )
        plan = self.root.after("planning", "Use addition.")
        self.assertNotIn("Use addition.", messages(plan, "run_python")[-1]["content"])
        tool = plan.after("run_python", "print(2+3)" + TOOL_OK + "5")
        system, user = messages(tool, "conclude")
        self.assertIn("Now your question is: 2 + 3", system["content"])
        self.assertIn(r"Successful Action: run_python\nResult: 5", system["content"])
        self.assertNotIn("print(2+3)", system["content"])
        self.assertNotIn("print(2+3)", user["content"])
        self.assertNotIn("Use addition.", system["content"])
        self.assertIn(
            r"['Successful Action: planning\nResult: Use addition.']",
            user["content"],
        )
        self.assertNotIn("run_python", user["content"])
        failed = plan.after("run_python", TOOL_ERROR + "exception")
        self.assertNotIn("exception", str(messages(failed, "reflect")))
        self.assertIn(
            "You have get results from run_python: 5", str(tool.reward_messages())
        )

    def test_role_reactivation_and_repeated_router_role(self):
        mid = self.start.after("run_python", "code" + TOOL_OK + "5")
        chat = messages(mid, "reasoning")
        self.assertEqual(
            [m["role"] for m in chat], ["system", "user", "assistant", "user"]
        )
        self.assertIn("Result: 5", chat[0]["content"])
        self.assertEqual(chat[2]["content"], str((self.start.history[0][1], 0)))
        self.assertIn("First attempt", chat[-1]["content"])
        self.assertTrue(mid.answer_conflict)
        end = mid.after("reasoning", r"Final computation \boxed{5}")
        router = end.reward_messages()
        self.assertEqual(router[:5], router[-5:])
        self.assertEqual(len(router), 14)
        self.assertTrue(
            all(
                "<previous_reasoning>" not in m["content"]
                for m in router
                if m["role"] == "user"
            )
        )
        self.assertEqual(
            router[-1]["content"], str((r"Final computation \boxed{5}", 0))
        )
        self.assertNotIn("Final computation", str(mid.reward_messages()))
        sibling = mid.after("reflect", "unrelated")
        self.assertIn("unrelated", str(sibling.reward_messages()))
        self.assertNotIn("unrelated", str(end.reward_messages()))
        self.assertEqual(len(messages(mid, "reflect")), 2)

    def test_exact_mask_and_tail(self):
        chat = [{"role": "system", "content": "sys"}]
        query(chat, "abc")
        query(chat, "abc")
        query(chat, "def")
        self.assertEqual(chat[-1]["content"], "abcdef")
        sample = [
            {"role": "system", "content": "SYS *keep*"},
            {
                "role": "user",
                "content": "a*b*c<previous_reasoning>old\nsteps</previous_reasoning>",
            },
        ]
        raw = self.root.after("reasoning", "short", chat=sample).reward_messages()
        state = self.root.after("reasoning", "a" * 16000 + "END", chat=sample)
        self.assertEqual(raw[1]["content"], "a*b*c")
        self.assertIn("*keep*", raw[0]["content"])
        limited = state.reward_messages()
        self.assertEqual(len(limited[2]["content"]), int(int(16010 * 0.75) * 0.75))
        self.assertTrue(limited[2]["content"].endswith("END', 0)"))
        self.assertEqual(state.reward_messages(), limited)
        self.assertEqual(len(dict(state.dialogs)["reasoning"][-1][1]), 16010)

    def test_real_request_boundary(self):
        with patch.dict("os.environ", {"EMBED_MODEL": SKYWORK, "EMBED_DIM": "4096"}):
            backend = OfflineBackend()
        data = {
            "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 1},
        }
        with patch.object(Backend, "post", return_value=data) as send:
            nxt, _ = backend.call(self.start, "reflect", 1)
            kind, body = send.call_args.args
            self.assertEqual(kind, "AGENT")
            self.assertEqual(body["messages"], messages(self.start, "reflect"))
        vec = {"usage": {"prompt_tokens": 42}, "data": [{"embedding": [2.0] * 4096}]}
        with patch.object(Backend, "post", return_value=vec) as send:
            backend.encode(nxt)
            kind, body = send.call_args.args
            self.assertEqual(kind, "EMBED")
            self.assertEqual(body["messages"], nxt.reward_messages())
            self.assertFalse(body["add_generation_prompt"])
            self.assertFalse(body["normalize"])
            self.assertEqual(body["messages"][-1]["content"], str(("ok", 4)))
            self.assertNotIn("<previous_reasoning>", str(body))

    def test_overflow_retry_is_local(self):
        backend = OfflineBackend(mock=True)
        before = self.start.reward_messages()
        chat = messages(self.root.after("reasoning", "x" * 6000), "reflect")
        task = chat[-1]["content"].split("<current_task>")[-1]
        length = max(len(m["content"]) for m in chat)
        with patch.object(
            Backend,
            "post",
            side_effect=[RuntimeError("HTTP 400 maximum context length"), {}],
        ) as post:
            backend.post("AGENT", {"messages": chat})
            self.assertEqual(post.call_count, 2)
        self.assertLess(max(len(m["content"]) for m in chat), length)
        self.assertTrue(chat[-1]["content"].endswith(task))
        self.assertIn("2 + 3", chat[0]["content"])
        self.assertEqual(self.start.reward_messages(), before)
        with patch.object(Backend, "post", side_effect=RuntimeError("HTTP 400 other")):
            with self.assertRaises(RuntimeError):
                backend.post("AGENT", {"messages": chat})

    def test_graph_trimming_does_not_shorten_agent_memory(self):
        first = self.root.after("reasoning", "a" * 10000, tokens=12)
        second = first.after("reflect", "b" * 8000, tokens=12)
        third = second.after("conclude", "ok", tokens=12)
        self.assertEqual(
            [
                len(x["content"])
                for x in third.reward_messages()
                if x["role"] == "assistant"
            ],
            [4221, 3378, 7],
        )
        self.assertEqual(len(messages(third, "reasoning")[2]["content"]), 10008)
