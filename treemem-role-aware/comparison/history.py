"""Read-only views of a single path. No global agent state or extra model calls."""

import re

from pilot.data import boxed
from pilot.runtime import PERSONAS

from .data import integer

SOLVE = frozenset(("reasoning", "reflect", "summarize", "conclude", "modify"))
TOOL_OK = "\n[tool ok; verify mathematical assumptions]\n"
TOOL_ERROR = "[tool error; no verified result]\n"


def candidate(text, aime):
    value = boxed(text)
    return integer(value) if aime else value


def verdict(text, truncated=False):
    """Only a completed check followed by a standalone verdict may pass/fail."""
    lines = text.strip().splitlines()
    if truncated or len(lines) < 2:
        return "UNKNOWN"
    marker = r"VERDICT:\s*(PASS|FAIL|UNKNOWN)"
    if any(
        re.match(r"^\s*(?:VERDICT:|(?:PASS|FAIL|UNKNOWN)\b)", line, re.I)
        for line in lines[:-1]
    ):
        return "UNKNOWN"
    tag = re.fullmatch(marker, lines[-1].strip(), re.I)
    return tag[1].upper() if tag else "UNKNOWN"


_DUPLICATE = re.compile(
    r'<previous_reasoning>.*?</previous_reasoning>|<python_code index="\d+">.*?</python_code>',
    re.S,
)


def simplify_user(text):
    return _DUPLICATE.sub("", text).strip()


def shrink_request(chat):
    """On explicit context errors preserve the question and current task."""
    # Drop completed previous user/assistant pairs before the active exchange.
    keep = 4 if chat[-1]["content"].startswith("<execution_result>") else 2
    if (
        len(chat) > keep
        and chat[1]["role"] == "user"
        and chat[2]["role"] == "assistant"
    ):
        del chat[1:3]
        return True
    msg = chat[-1]
    text = msg["content"]
    prefix, sep, task = text.rpartition("<current_task>")
    if sep:
        # Trim injected history first. Keep XML boundaries and the latest tail.
        for key in (
            "previous_reasoning",
            "python_code",
            "previous_code",
            "error",
            "execution_result",
        ):
            matches = re.finditer(
                r"<" + key + r"(?: [^>]*)?>(.*?)</" + key + r">", prefix, re.S
            )
            match = max(matches, key=lambda m: len(m[1]), default=None)
            if match and len(match[1]) > 180:
                body = match[1]
                size = len(body) // 4
                clipped = body[:size] + "\n... omitted ...\n" + body[-size:]
                msg["content"] = (
                    prefix[: match.start(1)]
                    + clipped
                    + prefix[match.end(1) :]
                    + sep
                    + task
                )
                return True
    # Only shorten the tool-results suffix of the system prompt.
    system = chat[0]
    head, mark, tail = system["content"].partition(
        "\nPreviously, you collected the some information about this question from some actions: "
    )
    if mark and len(tail) > 180:
        system["content"] = head + mark + tail[-(len(tail) // 2) :]
        return True
    if (
        len(chat) == 4
        and chat[-2]["role"] == "assistant"
        and len(chat[-2]["content"]) > 180
    ):
        body = chat[-2]["content"]
        k = len(body) // 4
        chat[-2]["content"] = body[:k] + "\n... omitted ...\n" + body[-k:]
        return True
    return False


# Puppeteer prompts/general/system_prompt.json, including original spacing.
SYSTEM = (
    "{}, and You work as a helpful AI assistant. \n"
    "I will ask you a question. Answer this question using your coding and language skills.\n"
    "Now your question is: {}\n"
    "Previously, you collected the some information about this question from some actions: {}"
)


def workflow(history):
    """Workflow.valid_reasoning_results and valid_tool_results for AIME."""
    reasoning, tools = [], []
    for action, text in history:
        prefix = f"Successful Action: {action}\nResult: "
        if action == "run_python":
            if not text.startswith(TOOL_ERROR) and TOOL_OK in text:
                # The workflow sees the sandbox output, not the Python source.
                result = text.split(TOOL_OK, 1)[1][:5000]
                tools.append((prefix + result)[:5000])
        else:
            reasoning.append(prefix + text)
    return reasoning, tools


def activate(state, action, tools):
    # Each branch carries immutable snapshots of completed agent dialogs.
    # Only the active role's system prompt is refreshed on reactivation.
    chat = [
        {
            "role": "system",
            "content": SYSTEM.format(PERSONAS[action], state.problem, tools),
        }
    ]
    previous = dict(state.dialogs).get(action, ())
    chat.extend({"role": role, "content": text} for role, text in previous[1:])
    return chat


def query(chat, prompt):
    """Puppeteer _query merges consecutive user messages without a separator."""
    user = {"role": "user", "content": prompt}
    if chat[-1]["role"] != "user":
        chat.append(user)
    elif chat[-1] != user:
        chat[-1]["content"] += prompt
    return chat


def router_history(state, dialogs):
    """AgentGraph.get_agent_dialog_history in workflow order, including repeats."""
    if not state.history:
        return [
            {
                "role": "system",
                "content": "You are an assistant. Your task is to " + state.problem,
            }
        ]
    result = []
    for action, _ in state.history:
        for message in dialogs[action]:
            if message["role"] == "user":
                result.append(
                    {
                        "role": "user",
                        "content": simplify_user(message["content"]),
                    }
                )
            else:
                result.append(message)
    return result


def truncate_router(chat, limit=12000):
    """RewardModelTokenRepresentation.truncate, on freshly assembled messages."""
    while sum(len(m["content"]) for m in chat) > limit:
        for m in chat:
            text = m["content"]
            m["content"] = text[-int(len(text) * 0.75) :]
    return chat


def router_snapshot(state):
    # Agent.simplified_dialog_history creates fresh user dicts but reuses the
    # system/assistant dicts. Upstream truncation therefore changes the graph's
    # view for the next decision, NOT the deactivated agent's deep copy.
    dialogs = {
        a: [{"role": role, "content": text} for role, text in dialog]
        for a, dialog in state.graph_dialogs
    }
    chat = router_history(state, dialogs)
    note = state.evidence
    limit = 12000 - len(note)
    trimmed = sum(len(m["content"]) for m in chat) > limit
    truncate_router(chat, limit)
    if note:
        chat.append({"role": "user", "content": note})
    graph = tuple(
        (a, tuple((m["role"], m["content"]) for m in turns))
        for a, turns in dialogs.items()
    )
    return tuple((m["role"], m["content"]) for m in chat), graph, trimmed


def complete_dialog(state, chat, action, text, tool_code, tokens, followup=None):
    """Snapshot the role after _query, prior to the next activation."""
    turns = [(m["role"], m["content"]) for m in chat]
    if action == "run_python":
        code, ok, result = text.partition(TOOL_OK)
        parameter = tool_code if tool_code is not None else (code if ok else "")
        turns.append(("assistant", str({"action": action, "parameter": parameter})))
        if ok and not text.startswith(TOOL_ERROR):
            turns.append(
                ("user", "You have get results from run_python: " + result[:5000])
            )
            if followup is not None:
                turns[-1] = ("user", followup["prompt"])
                turns.append(
                    (
                        "assistant",
                        str(
                            (
                                followup["reply"],
                                followup["usage"]["prompt"]
                                + followup["usage"]["completion"],
                            )
                        ),
                    )
                )
    else:
        # Original _query stores str(query_manager.query(...)), whose
        # return value is (text, total_tokens). Workflow stores text alone.
        turns.append(("assistant", str((text, tokens))))
    dialogs = dict(state.dialogs)
    dialogs[action] = tuple(turns)
    graph = dict(state.router_snapshot[1])
    graph[action] = dialogs[action]
    return tuple(dialogs.items()), tuple(graph.items())


def tool_candidate(text):
    """Only successful single-line output. Bare integers are uncertain evidence."""
    if text.startswith(TOOL_ERROR) or TOOL_OK not in text:
        return None
    out = text.rsplit(TOOL_OK, 1)[1].strip()
    match = re.fullmatch(r"(FINAL:[ \t]*)?([0-9]{1,3})", out, re.I)
    if match:
        return ("final" if match[1] else "untyped", integer(match[2]))
    return None
