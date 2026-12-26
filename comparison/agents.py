"""Shared, offline Puppeteer action space and one-generation transitions."""

import re
from collections import Counter
from dataclasses import dataclass, field, replace
from functools import cached_property

from pilot.runtime import PERSONAS, STOP, Backend, State, seed

from .history import (
    TOOL_ERROR,
    TOOL_OK,
    candidate,
    complete_dialog,
    router_snapshot,
    verdict,
)
from .prompts import SOLVE, TASKS, messages
from .sandbox import execute

ACTIONS = tuple(PERSONAS)
ONLINE = frozenset()
TOOLS = {"run_python"}
assert set(ACTIONS) == TASKS.keys() | {STOP}


@dataclass(frozen=True)
class Branch(State):
    dialogs: tuple = field(default=(), repr=False)
    graph_dialogs: tuple = field(default=(), repr=False)
    malformed: bool = False
    # Keep the solver finish reason across intervening tool and support calls.
    solution_truncated: bool = False
    generation: dict = field(default_factory=dict, compare=False, repr=False)

    attempts: tuple = field(default=(), compare=False, repr=False)

    def legal(self, final=False):
        valid = {"reasoning", "reflect"}
        if self.history:
            valid.update(("conclude", "summarize"))
        if self.answer or self.malformed:
            valid.add("modify")
        if self.answer and self.verdict != "FAIL":
            valid.add(STOP)
        if not final:
            valid.update(TOOLS | {"question"})
            if not self.history:
                valid.add("planning")
            if self.answer and not self.verdict:
                valid.add("critique")
        return valid

    def after(
        self, action, text, *, truncated=False, chat=None, tool_code=None, tokens=0
    ):
        if action not in self.legal() or action == STOP:
            raise ValueError(action)
        if chat is None:
            chat = messages(self, action)
        dialogs, graph = complete_dialog(self, chat, action, text, tool_code, tokens)
        nxt = replace(
            self,
            history=self.history + ((action, text),),
            dialogs=dialogs,
            graph_dialogs=graph,
        )
        if action == "critique":
            return replace(nxt, verdict=verdict(text))
        if action in SOLVE:
            ans = candidate(text, self.aime)
            return replace(
                nxt,
                answer=ans,
                verdict="",
                malformed=not ans,
                solution_truncated=truncated,
            )
        return nxt

    @cached_property
    def router_snapshot(self):
        return router_snapshot(self)

    def reward_messages(self):
        return [
            {"role": role, "content": text} for role, text in self.router_snapshot[0]
        ]


class OfflineBackend(Backend):
    def __init__(self, *, context=10240, **kwargs):
        super().__init__(**kwargs)
        if not self.mock and not self.raw_hidden:
            raise ValueError("Expected Skywork Reward V2 encoder")

    def encode(self, state):
        self.usage.update(trimmed_states=int(state.router_snapshot[2]))
        return super().encode(state, chat=state.reward_messages())

    def post(self, kind, body):
        # Preserve the complete prompt whenever vLLM accepts it. Mirror
        # Puppeteer's longest-message retry only on explicit length errors.
        chat = body["messages"]
        for retry in range(10):
            try:
                return super().post(kind, body)
            except RuntimeError as exc:
                error = str(exc).lower()
                if (
                    retry == 9
                    or "http 400" not in error
                    or not any(
                        key in error
                        for key in (
                            "maximum context length",
                            "max_model_len",
                            "maximum model length",
                            "context_length_exceeded",
                            "input tokens",
                            "maximum number of tokens",
                        )
                    )
                ):
                    raise
                if kind == "EMBED":
                    for message in chat:
                        text = message["content"]
                        message["content"] = text[-int(len(text) * 0.75) :]
                else:
                    longest = max(chat, key=lambda m: len(m["content"]))
                    text = longest["content"]
                    longest["content"] = text[: len(text) // (2 ** (retry + 1))]
                with self._usage_lock:
                    self.usage.update(context_retries=1)

    def generate(self, state, action, rng, chat):
        if self.mock:
            x, y = map(int, re.findall(r"\d+", state.problem))
            text = {
                "run_python": f"print({x}+{y})",
                "critique": "PASS"
                if state.answer == str(x + y)
                else "FAIL: arithmetic error",
                "planning": "Add the integers.",
                "question": "What is the first term?",
            }.get(
                action,
                "missing box"
                if rng % 7 == 0
                else r"\boxed{" + str(x + y + (rng % 3 == 0)) + "}",
            )
            p, c, cached, cut = len(str(chat).split()), len(text.split()), 0, 0
        else:
            response = self.post(
                "AGENT",
                {
                    "model": self.agent,
                    "seed": rng,
                    "temperature": 0.7,
                    "top_p": 0.9,
                    "max_tokens": self.max_tokens,
                    "messages": chat,
                },
            )
            choice, u = response["choices"][0], response["usage"]
            text = choice["message"]["content"] or ""
            p, c = u["prompt_tokens"], u["completion_tokens"]
            cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0
            cut = int(choice.get("finish_reason") == "length")
        return text, dict(calls=1, prompt=p, completion=c, cached=cached, truncated=cut)

    def call(self, state, action, rng, previous=None):
        repair = previous.attempts[-1] if previous is not None else None
        chat = messages(state, action, repair)
        text, usage = self.generate(state, action, rng, chat)
        attempts = ()
        if action == "run_python":
            code, ok, result = execute(text, usage["truncated"])
            usage.update(
                tool_calls=1,
                tool_success=int(ok),
                tool_repairs=int(repair is not None),
                repair_success=int(repair is not None and ok),
            )
            attempts = (previous.attempts if previous else ()) + (
                dict(
                    raw=text,
                    code=code,
                    ok=ok,
                    result=result,
                    usage=usage.copy(),
                    seed=rng,
                ),
            )
            # Failed drafts stay in the audit log, never expose their guesses as evidence.
            text = code + TOOL_OK + result if ok else TOOL_ERROR + result[-500:]
        with self._usage_lock:
            self.usage.update(usage)
        if previous:
            usage = dict(Counter(previous.generation) + Counter(usage)) | {
                "tool_success": usage["tool_success"],
                "repair_success": usage["repair_success"],
                "truncated": previous.generation["truncated"] + usage["truncated"],
            }
        return replace(
            state.after(
                action,
                text,
                truncated=bool(usage["truncated"]),
                chat=chat,
                tokens=usage["prompt"] + usage["completion"],
                tool_code=attempts[-1]["code"] if attempts else None,
            ),
            generation=usage,
            attempts=attempts,
        ), usage["prompt"] + usage["completion"]

    def expand(self, requests, spare):
        # All scheduled edges and a continuation per live child are paid for first.
        results = self.call_level(requests)
        used = 0
        for i, (state, action, rng) in enumerate(requests):
            nxt, _ = results[i]
            if action == "run_python" and not nxt.attempts[-1]["ok"] and used < spare:
                results[i] = self.call(state, action, seed(rng, "repair"), nxt)
                used += 1
        return results, used
