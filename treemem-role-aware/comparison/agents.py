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
    shrink_request,
    tool_candidate,
    verdict,
)
from .prompts import FOLLOWUP, FOLLOWUP_LIMIT, LIMITS, SOLVE, TASKS, messages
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

    pending_tools: tuple = ()

    @property
    def answer_conflict(self):
        candidates = {v for _, _, v in self.pending_tools}
        if self.answer:
            candidates.add(self.answer)
        return len(candidates) > 1

    @property
    def evidence(self):
        if not self.pending_tools:
            return ""
        values = ", ".join(f"{kind}={value}" for _, kind, value in self.pending_tools)
        return f"answer_conflict={str(self.answer_conflict).lower()} candidate={self.answer or 'none'} Python evidence: {values}. Untyped results may be intermediate."

    def legal(self, final=False):
        # A plan, tool observation or verdict alone is not a derivation.
        auditable = any(
            (a in SOLVE or a == "question") and t.strip() for a, t in self.history
        )
        if self.answer_conflict:
            return set(SOLVE) if auditable else set(SOLVE) - {"reflect"}

        valid = {"reasoning"}
        if auditable:
            valid.add("reflect")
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
        self,
        action,
        text,
        *,
        truncated=False,
        chat=None,
        tool_code=None,
        tokens=0,
        followup=None,
    ):
        if action not in self.legal() or action == STOP:
            raise ValueError(action)
        if chat is None:
            chat = messages(self, action)
        dialogs, graph = complete_dialog(
            self, chat, action, text, tool_code, tokens, followup
        )
        nxt = replace(
            self,
            history=self.history + ((action, text),),
            dialogs=dialogs,
            graph_dialogs=graph,
        )
        if action == "run_python":
            tool = tool_candidate(text)
            evidence = self.pending_tools
            index = len(self.history)
            if tool:
                evidence += ((index, *tool),)
            answer = followup["answer"] if followup else ""
            if answer and (not tool or tool[1] != answer):
                evidence += ((index, "followup", answer),)
            # Do not erase the old candidate before comparing all three values.
            return replace(
                nxt,
                pending_tools=evidence,
                answer=self.answer or answer,
                verdict=self.verdict if self.answer else "",
                malformed=self.malformed and not answer,
            )
        if action == "critique":
            return replace(nxt, verdict=verdict(text, truncated))
        if action in SOLVE:
            ans = candidate(text, self.aime)
            return replace(
                nxt,
                answer=ans,
                # An explicit review consumes pending evidence. If the tool came
                # first and the first submission disagrees, flag the next step.
                pending_tools=()
                if ans
                and (
                    self.answer_conflict
                    or all(v == ans for _, _, v in self.pending_tools)
                )
                else self.pending_tools,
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
        # Keep the final task and original question intact during retries.
        chat = body["messages"]
        for retry in range(16):
            try:
                return super().post(kind, body)
            except RuntimeError as exc:
                error = str(exc).lower()
                if (
                    retry == 15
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
                elif not shrink_request(chat):
                    raise
                with self._usage_lock:
                    self.usage.update(context_retries=1)

    def generate(self, state, action, rng, chat):
        if self.mock:
            x, y = map(int, re.findall(r"\d+", state.problem))
            text = {
                "run_python": f"print({x}+{y})",
                "critique": "The sum agrees.\nVERDICT: PASS"
                if state.answer == str(x + y)
                else "The sum differs.\nVERDICT: FAIL",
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
                    "max_tokens": min(
                        self.max_tokens,
                        FOLLOWUP_LIMIT if action == "tool_answer" else LIMITS[action],
                    ),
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
        followup = None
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
            if ok:
                prompt = (
                    "<execution_result>\nResult from run_python: "
                    + result[:5000]
                    + "\n</execution_result>\n<current_task>\n"
                    + FOLLOWUP
                    + "\n</current_task>"
                )
                dialog = [
                    *(m.copy() for m in chat),
                    {
                        "role": "assistant",
                        "content": str({"action": "run_python", "parameter": code}),
                    },
                    {"role": "user", "content": prompt},
                ]
                answer_seed = seed(rng, "tool_answer")
                reply, stats = self.generate(state, "tool_answer", answer_seed, dialog)
                value = candidate(reply, state.aime) if not stats["truncated"] else ""
                followup = dict(
                    reply=reply,
                    answer=value,
                    usage=stats,
                    seed=answer_seed,
                    prompt=dialog[-1]["content"],
                )
                attempts[-1]["followup"] = followup
                usage = dict(Counter(usage) + Counter(stats))
                usage.update(
                    followups=1,
                    followup_valid=int(bool(value)),
                    followup_cuts=stats["truncated"],
                    truncated=stats["truncated"],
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
                followup=followup,
            ),
            generation=usage,
            attempts=attempts,
        ), usage["prompt"] + usage["completion"]

    def expand(self, requests, spare):
        # All scheduled edges and a continuation per live child are paid for first.
        assert sum(action == "run_python" for _, action, _ in requests) <= spare
        results = self.call_level(requests)
        used = sum(
            st.generation.get("followups", 0)
            for (_, a, _), (st, _) in zip(requests, results)
            if a == "run_python"
        )
        for i, (state, action, rng) in enumerate(requests):
            nxt, _ = results[i]
            if (
                action == "run_python"
                and not nxt.attempts[-1]["ok"]
                and spare - used >= 2
            ):
                results[i] = self.call(state, action, seed(rng, "repair"), nxt)
                used += 1 + results[i][0].generation.get("followups", 0)
        return results, used
