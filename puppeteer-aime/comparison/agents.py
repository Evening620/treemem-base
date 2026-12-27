"""AIME generation backend with question-scoped Puppeteer role objects."""

import json
import re
from collections import Counter
from dataclasses import dataclass, field, replace

from pilot.runtime import PERSONAS, STOP, Backend, State, seed

from .history import candidate, query
from .prompts import ANSWER, REFORMAT, SOLVE, TASKS
from .sandbox import execute

ACTIONS = tuple(PERSONAS)
ONLINE = frozenset()
TOOLS = {"run_python"}
assert set(ACTIONS) == TASKS.keys() | {STOP}


@dataclass(frozen=True)
class Branch(State):
    success: tuple = ()
    malformed: bool = False
    generation: dict = field(default_factory=dict, compare=False, repr=False)
    attempts: tuple = field(default=(), compare=False, repr=False)
    trace: dict = field(default_factory=dict, compare=False, repr=False)
    router_chat: tuple = field(default=(), compare=False, repr=False)
    router_trimmed: bool = False

    def reward_messages(self):
        if not self.history:
            return [
                {
                    "role": "system",
                    "content": "You are an assistant. Your task is to " + self.problem,
                }
            ]
        return [{"role": r, "content": t} for r, t in self.router_chat]


class OfflineBackend(Backend):
    def __init__(self, *, context=10240, **kwargs):
        super().__init__(**kwargs)
        if not self.mock and not self.raw_hidden:
            raise ValueError("Expected Skywork Reward V2 encoder")

    def encode(self, state):
        self.usage.update(trimmed_states=int(state.router_trimmed))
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
                "run_python": json.dumps(
                    {"action": "run_python", "parameter": f"print({x}+{y})"}
                ),
                "planning": "REASONING RESULT: Add the integers.",
                "aggregate": (
                    re.findall(r"\d+", chat[0]["content"].split("Choose")[0]) or [""]
                )[-1]
                if action == "aggregate"
                else "",
                "json_reformat": json.dumps(
                    {"action": "run_python", "parameter": f"print({x}+{y})"}
                ),
            }.get(action, "FINAL ANSWER: " + str(x + y + (rng % 3 == 0)))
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

    def act(self, registry, state, role, rng, extra, need_router):
        """One workflow step. All auxiliary LLM calls consume generation budget."""
        usage = Counter()
        original = registry.origins.get(role)
        chat = registry.request(state, role)
        trace = {
            "order": registry.steps + 1,
            "previous_role_order": original,
            "turns": len(chat),
        }

        def ask(kind, body, call_seed):
            raw, stats = self.generate(state, kind, call_seed, body)
            usage.update(stats)
            body.append(
                {
                    "role": "assistant",
                    "content": str((raw, stats["prompt"] + stats["completion"])),
                }
            )
            return raw

        raw = ask(role, chat, rng)
        text = reply = raw
        success = True
        attempts = ()
        if role == "run_python":
            formatted = raw
            action = None
            formats = []
            for i in range(1 + min(2, extra)):
                cleaned = (
                    formatted.replace("null", '"Error"')
                    .replace("None", '"Error"')
                    .replace("```json", "")
                    .replace("```", "")
                )
                try:
                    obj = json.loads(re.sub(r"(?<!\\)\n", " ", cleaned.strip()))
                except (ValueError, RecursionError):
                    obj = None
                if isinstance(obj, dict) and obj.get("action") != "Error":
                    action = obj
                    break
                if i < min(2, extra):
                    fix = [
                        {"role": "system", "content": "You are an assistant"},
                        {"role": "user", "content": REFORMAT.format(cleaned)},
                    ]
                    formatted = ask("json_reformat", fix, seed(rng, "format", i))
                    formats.append(formatted)
                    usage["json_reformats"] += 1
            if action is None:
                action = {"action": "run_python", "parameter": "Error"}
            action["action"] = "run_python"
            chat[-1] = {"role": "assistant", "content": str(action)}
            parameter = action.get("parameter")
            code, success, result = execute(
                parameter if isinstance(parameter, str) else "", False
            )
            text = result[:5000]
            usage.update(tool_calls=1, tool_success=int(success))
            reply = ""
            if success:
                chat.append(
                    {
                        "role": "user",
                        "content": "You have get results from run_python: " + text,
                    }
                )
                query(chat, ANSWER)
                reply = ask("tool_answer", chat, seed(rng, "answer"))
                usage["followups"] += 1
            attempts = (
                dict(
                    raw=raw,
                    code=code,
                    result=text,
                    ok=success,
                    formats=formats,
                    answer_reply=reply,
                    usage=dict(usage),
                    seed=rng,
                ),
            )
        registry.finish(role)
        self.usage.update(usage)
        # Original Workflow keeps successful reasoning verbatim. Answers are
        # separate and AIME accepts only numeric FINAL ANSWER submissions.
        value = candidate(reply)
        next_state = replace(
            state,
            history=state.history + ((role, text),),
            success=state.success + (success,),
            generation=dict(usage),
            attempts=attempts,
            trace=trace,
            router_chat=(),
            router_trimmed=False,
            answer=value or state.answer,
            verdict="" if value else state.verdict,
            malformed=False
            if value
            else (state.malformed or (role in SOLVE and not state.answer)),
        )
        if role == "critique" and not value:
            tag = re.match(r"^[*#\s]*(PASS|FAIL|UNKNOWN)\b", raw, re.I)
            next_state = replace(
                next_state, verdict=tag[1].upper() if tag else "UNKNOWN"
            )
        if need_router:
            view, trimmed = registry.router(next_state)
            trace["router_role_orders"] = [
                registry.origins[a] for a, _ in next_state.history
            ]
            next_state = replace(
                next_state,
                router_chat=tuple((m["role"], m["content"]) for m in view),
                router_trimmed=trimmed,
            )
        return next_state, usage["prompt"] + usage["completion"]
