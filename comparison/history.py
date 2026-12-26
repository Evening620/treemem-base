"""Read-only views of a single path. No global agent state or extra model calls."""

import re
from dataclasses import dataclass, replace

from pilot.data import boxed

from .data import integer

SOLVE = frozenset(("reasoning", "reflect", "summarize", "conclude", "modify"))
TOOL_OK = "\n[tool ok; verify mathematical assumptions]\n"
TOOL_ERROR = "[tool error; no verified result]\n"


def candidate(text, aime):
    value = boxed(text)
    return integer(value) if aime else value


def verdict(text):
    tag = re.match(r"^[*#\s]*(PASS|FAIL|UNKNOWN)\b", text, re.IGNORECASE)
    return tag[1].upper() if tag else "UNKNOWN"


@dataclass(frozen=True)
class Entry:
    step: int
    role: str
    text: str
    answer: str = ""
    review: str = ""
    target: int = 0


def workflow(state):
    # Derive from the untrimmed path so truncation never changes step references.
    entries = []
    latest = None
    for step, (role, text) in enumerate(state.history, 1):
        item = Entry(step, role, text)
        if role in SOLVE:
            item = replace(item, answer=candidate(text, state.aime))
            latest = step if item.answer else None
        elif role == "critique" and latest:
            result = verdict(text)
            item = replace(item, target=latest, review=result)
            entries[latest - 1] = replace(entries[latest - 1], review=result)
        entries.append(item)
    return tuple(entries)


# Priority order for allocating space. Repeated agents also see their own last
# attempt, without duplicating it if it already appears in another category.
PRIORITY = {
    "planning": (),
    "reasoning": ("feedback", "tool", "plan", "question", "solution"),
    "reflect": ("solution", "tool", "feedback", "question", "plan"),
    "critique": ("solution", "tool", "question"),
    "modify": ("solution", "feedback", "tool", "question"),
    "question": ("solution", "question", "feedback", "plan", "tool"),
    "run_python": ("question", "plan", "tool", "feedback", "solution"),
    "summarize": ("feedback", "tool", "solution", "question", "plan"),
    "conclude": ("solution", "feedback", "tool", "question"),
}


def category(role):
    if role in SOLVE:
        return "solution"
    return {"planning": "plan", "critique": "feedback", "run_python": "tool"}.get(
        role, role
    )


def clip(text, space):
    raw = text.encode()
    if len(raw) <= space:
        return text
    marker = "\n[...trimmed...]\n"
    keep = space - len(marker)
    if keep < 2:
        return raw[:space].decode(errors="ignore")
    return (
        raw[: keep // 2].decode(errors="ignore")
        + marker
        + raw[-(keep - keep // 2) :].decode(errors="ignore")
    )


def evidence(entry, action):
    label = f"#{entry.step} {entry.role}"
    if entry.role == action:
        label += " | your previous attempt"
    if entry.target:
        label += f" | {entry.review} on #{entry.target}"
    text = entry.text
    if entry.role == "run_python":
        code, ok, output = text.rpartition(TOOL_OK)
        if ok:
            label += " | executed, math unverified"
            text = output
            if action in {
                "run_python",
                "critique",
                "reflect",
                "modify",
                "summarize",
                "conclude",
            }:
                text += "\nCode:\n" + code
        else:
            label += " | execution failed"
            text = text.removeprefix(TOOL_ERROR)
    return f"\n\n[{label}]\n", text


def context_for(state, action, budget):
    context = "Problem:\n" + state.problem
    remaining = budget - len(context.encode())
    if remaining < 0:
        raise ValueError("Problem too long for configured context")
    if not state.history or action == "planning":
        return context
    entries = workflow(state)
    solutions = [e for e in entries if e.role in SOLVE]
    if action in SOLVE or action == "critique":
        # Keep every valid candidate for reconciliation. Other agents only
        # receive the latest attempt, even when its answer was malformed.
        pool = solutions if action in {"summarize", "conclude"} else solutions[-1:]
        lines = []
        for e in reversed(pool):
            value = e.answer or "invalid format"
            line = f"\n#{e.step} {e.role}: {value} ({e.review or 'unreviewed'})"
            if len(line.encode()) > remaining - 100:
                break
            lines.append(line)
            remaining -= len(line.encode())
        if lines:
            title = "\n\nPath answers (check independently):"
            context += title + "".join(reversed(lines))
            remaining -= len(title)

    priority = PRIORITY[action]
    own = next((e for e in reversed(entries) if e.role == action), None)
    # Focus checks and repairs on the current solution, even if several
    # attempts on this path proposed the same number.
    selected = []
    for e in entries:
        kind = category(e.role)
        if e is own:
            selected.append(e)
        elif kind not in priority:
            continue
        elif action in {"summarize", "conclude"}:
            selected.append(e)
        elif (
            kind == "solution"
            and e is not solutions[-1]
            or kind == "feedback"
            and e.target != solutions[-1].step
            and action in {"modify", "reflect"}
        ):
            continue
        else:
            selected.append(e)

    def rank(e):
        kind = category(e.role)
        order = priority.index(kind) if kind in priority else len(priority)
        return (min(order, 1) if e == own else order, -e.step)

    # Reserve space for multiple sources before spending spare bytes on long
    # derivations. Restore chronology after allocating by relevance.
    blocks = []
    for e in sorted(selected, key=rank):
        header, body = evidence(e, action)
        cost = len(header.encode())
        if remaining < cost + 48:
            continue
        remaining -= cost + min(48, len(body.encode()))
        blocks.append((e.step, header, body))
    sizes = [min(48, len(body.encode())) for _, _, body in blocks]
    for i, (_, _, body) in enumerate(blocks):
        grant = min(len(body.encode()) - sizes[i], remaining // (len(blocks) - i))
        sizes[i] += grant
        remaining -= grant
    for i, (_, _, body) in enumerate(blocks):
        grant = min(len(body.encode()) - sizes[i], remaining)
        sizes[i] += grant
        remaining -= grant
    parts = [
        (step, header + clip(body, size))
        for (step, header, body), size in zip(blocks, sizes)
    ]
    return context + "".join(part for _, part in sorted(parts))
