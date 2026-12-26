"""One generation contract per action. No labels or sibling state in requests."""

from dataclasses import replace

from pilot.runtime import PERSONAS

from .history import SOLVE, TOOL_OK, context_for

TASKS = {
    "reasoning": "Use one direct method. Show the key relation and only the steps needed to obtain the requested value.",
    "reflect": "Check one decisive assumption or computation and state its effect on the result. Avoid a second derivation.",
    "summarize": "Combine the strongest available evidence in 2–4 sentences. Fill only the decisive gap.",
    "conclude": "Identify the requested quantity, do the last calculation and finish in at most four short sentences or equations.",
    "modify": "Fix one specific error and its immediate consequences. If only the final format is missing, supply it with a short justification.",
    "planning": "List at most three short steps naming the key relation or algorithm. Stop before calculations or the answer.",
    "question": "Ask one useful subquestion and answer it in at most three sentences. Stop before solving the full problem.",
    "critique": "Begin with PASS, FAIL or UNKNOWN. Give one concrete check or counterexample in at most three sentences. Use UNKNOWN if inconclusive. Do not replace the answer.",
    "run_python": "Output only short executable Python. Use one direct algorithm and print the computed quantity. Prefer a compact formula, loop or recurrence. No prose, large tables, guessed constants, files, network or input().",
}
FORMAT = (
    " Finish within the token limit. Aim for under 600 tokens. Give one concise mathematical justification. "
    "Do not box intermediate results. Once the requested value is established, end immediately with exactly "
    r"one LaTeX \boxed{answer} containing an integer from 0 to 999. "
    "If you cannot justify an answer, state the unresolved step briefly and stop without guessing."
)


def solver_context(state):
    if not state.history:
        return "Use one short solution from the given constraints. Skip restating the problem."
    if state.solution_truncated:
        return (
            "The latest solution was cut off. Continue from its last sound step without restarting. "
            "Focus on finishing. Any earlier box may be intermediate."
        )
    if state.verdict == "FAIL":
        return "Address the reported flaw first. Keep unaffected steps."
    if state.answer:
        return "Check the existing candidate once. If supported, keep it and finish immediately."
    return "Reuse sound partial work. Complete only the missing steps by the shortest direct method."


def task_for(state, action):
    task = TASKS[action]
    if action not in SOLVE:
        return task
    task += " " + solver_context(state)
    if any(role == "run_python" and TOOL_OK in text for role, text in state.history):
        task += (
            " For a successful program, check what it computed. If it matches the target, "
            "use its result directly. Do not expand a table or repeat the enumeration by hand."
        )
    return task + FORMAT


def messages(state, action, limit, repair=None, history_mode="structured"):
    task = task_for(state, action)
    if repair is not None:
        if action != "run_python":
            raise ValueError("Only Python can be repaired")
        task += (
            "\nRepair the failed attempt below. Return the full corrected program, including print. "
            "Fix the reported error with minimal code. If truncated, simplify the algorithm.\n"
            f"Previous code:\n{repair['code'][-2200:]}\nError:\n{repair['result'][-650:]}"
        )
    # Reserve space for repair evidence even on a long path.
    budget = limit - len(task.encode())
    required = len(state.problem.encode()) + 350
    if budget < required:
        if repair is None or limit - len(TASKS[action].encode()) - required < 180:
            raise ValueError("Problem too long for configured context")
        room = limit - required - len(TASKS[action].encode()) - 100
        task = (
            TASKS[action]
            + "\nRewrite using this error:\n"
            + repair["result"].encode()[-room:].decode(errors="ignore")
        )
        budget = required
    if history_mode == "flat":
        context = replace(state.compact(budget), aime=False).context()
    elif history_mode == "structured":
        context = context_for(state, action, budget - len("\n\nCurrent task:\n"))
    else:
        raise ValueError(history_mode)
    return [
        {
            "role": "system",
            "content": PERSONAS[action]
            + " Follow the current task. Use earlier work as reference. Avoid repeating completed calculations.",
        },
        {"role": "user", "content": context + "\n\nCurrent task:\n" + task},
    ]
