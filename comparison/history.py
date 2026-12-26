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


def verdict(text):
    tag = re.match(r"^[*#\s]*(PASS|FAIL|UNKNOWN)\b", text, re.IGNORECASE)
    return tag[1].upper() if tag else "UNKNOWN"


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
                # Match upstream re.sub exactly, including its handling of '*' in math.
                result.append(
                    {
                        "role": "user",
                        "content": re.sub(r"\*.*?\*", "", message["content"]),
                    }
                )
            else:
                result.append(message)
    return result


def truncate_router(chat):
    """RewardModelTokenRepresentation.truncate, on freshly assembled messages."""
    while sum(len(m["content"]) for m in chat) > 12000:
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
    trimmed = sum(len(m["content"]) for m in chat) > 12000
    truncate_router(chat)
    graph = tuple(
        (a, tuple((m["role"], m["content"]) for m in turns))
        for a, turns in dialogs.items()
    )
    return tuple((m["role"], m["content"]) for m in chat), graph, trimmed


def complete_dialog(state, chat, action, text, tool_code, tokens):
    """Snapshot the role after _query, prior to the next activation."""
    turns = [(m["role"], m["content"]) for m in chat]
    if action == "run_python":
        code, ok, result = text.partition(TOOL_OK)
        parameter = tool_code if tool_code is not None else (code if ok else "")
        turns.append(("assistant", str({"action": action, "parameter": parameter})))
        if ok and not text.startswith(TOOL_ERROR):
            # No second answer generation: keep the observation for reactivation.
            turns.append(
                ("user", "You have get results from run_python: " + result[:5000])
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
