"""Puppeteer role objects shared for one question, with branch-local workflow."""

import re
from copy import deepcopy

from pilot.runtime import PERSONAS

from .data import boxed, integer
from .prompts import SYSTEM, TASKS


def candidate(text):
    # Only an explicit FINAL ANSWER is a submission; never mine other numbers.
    match = re.search(r"FINAL ANSWER:([\s\S]*)", text)
    if not match:
        return ""
    raw = match[1].strip().strip("[]$*. \n")
    return integer(boxed(raw) or raw)


def query(chat, prompt):
    item = {"role": "user", "content": prompt}
    if chat[-1]["role"] != "user":
        chat.append(item)
    elif chat[-1] != item:
        chat[-1]["content"] += prompt
    return chat


class Registry:
    def __init__(self, problem):
        self.problem = problem
        self.active = set()
        self.saved = {}
        self.dialog = {}
        self.origins = {}
        self.steps = 0

    def activate(self, state, role):
        if role in self.active:
            return
        tools = [
            ("Successful Action: run_python\nResult: " + v)[:5000]
            for (a, v), ok in zip(state.history, state.success, strict=True)
            if ok and a == "run_python"
        ]
        prompt = SYSTEM.format(PERSONAS[role], self.problem, str(tools))
        previous = deepcopy(self.saved.get(role, []))
        self.dialog[role] = [{"role": "system", "content": prompt}] + previous[1:]
        self.active.add(role)

    def request(self, state, role):
        chat = self.dialog[role]
        prompt = TASKS[role]
        if role != "run_python":
            reasoning = [
                f"Successful Action: {a}\nResult: {v}"
                for (a, v), ok in zip(state.history, state.success, strict=True)
                if ok and a != "run_python"
            ]
            prompt = prompt.format(reasoning)
        return query(chat, prompt)

    def finish(self, role):
        self.saved[role] = deepcopy(self.dialog[role])
        self.active.discard(role)
        self.steps += 1
        self.origins[role] = self.steps

    def router(self, state):
        if not state.history:
            return [
                {
                    "role": "system",
                    "content": "You are an assistant. Your task is to " + self.problem,
                }
            ], False
        result = []
        for role, _ in state.history:
            for m in self.dialog[role]:
                if m["role"] == "user":
                    result.append(
                        {
                            "role": "user",
                            "content": re.sub(r"\*.*?\*", "", m["content"]),
                        }
                    )
                else:
                    result.append(m.copy())
        trimmed = False
        while sum(len(m["content"]) for m in result) > 12000:
            trimmed = True
            for m in result:
                m["content"] = m["content"][-int(len(m["content"]) * 0.75) :]
        return deepcopy(result), trimmed
