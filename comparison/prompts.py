"""One generation contract per action. No labels or sibling state in requests."""

from dataclasses import replace

from pilot.runtime import PERSONAS

from .history import SOLVE, context_for

TASKS = {
    "reasoning": (
        "Build a derivation from the original constraints. State the key relation, "
        "work through the necessary cases and check the result by substitution or a bound. "
        "Continue useful partial work, but independently verify inherited numbers."
    ),
    "reflect": (
        "Independently audit the argument. Pick its most fragile assumption and test it "
        "using a different method, boundary case or invariant. Show the check and its outcome. "
        "If the history is empty, construct a solution and cross-check it. "
        "Resolve any disagreement before choosing a result."
    ),
    "summarize": (
        "Reconcile the work on this path. Identify what has been established and what is missing. "
        "Compare conflicting values against the original constraints, bridge the gap, and present "
        "a short coherent derivation. If no usable progress exists, derive the missing result."
    ),
    "conclude": (
        "Complete the solution efficiently. Check the exact quantity requested, signs, domain, "
        "endpoints, duplicates and any required simplification. Show why the chosen value satisfies "
        "the problem. Distinguish intermediate tool output from the requested integer."
    ),
    "modify": (
        "Locate the earliest unsupported step or missing format in the previous attempt. Explain "
        "the defect, replace that step, recompute dependent quantities and verify against the original "
        "conditions. If the result survives scrutiny, show why. Do not change it arbitrarily."
    ),
    "planning": "Outline a concise plan. Stop before numerical calculations or the final answer.",
    "question": "Ask one intermediate question and answer it with evidence. Do not solve the whole problem. Include both Question and Sub-answer.",
    "critique": (
        "Check the latest candidate against the problem independently. Begin with PASS, FAIL or UNKNOWN. "
        "PASS requires a concrete check. For FAIL give the first wrong step and evidence. "
        "Use UNKNOWN if verification is incomplete. Do not replace the candidate."
    ),
    "run_python": (
        "Write only executable Python to derive or independently verify a useful quantity. "
        "Use math, itertools, fractions, functools or sympy. No host files, input or network. "
        "Check the domain and substitute results into the original equations with assertions. For numeric roots check bracketing and residuals before rounding. Print a concise computed result. "
        "Do not print guessed constants or rely on a remembered answer."
    ),
}
FORMAT = (
    r" Give concise mathematical evidence before exactly one final LaTeX \boxed{answer}, "
    "where answer is an integer from 0 to 999. Never just repeat a number. "
    "A successful program run confirms execution only. Check that it models this problem."
)


def messages(state, action, limit, repair=None, history_mode="structured"):
    task = TASKS[action]
    if action in SOLVE:
        task += FORMAT
    if repair is not None:
        if action != "run_python":
            raise ValueError("Only Python can be repaired")
        task += (
            "\nRepair the failed attempt below. Return the full corrected program, including print. "
            "Use the error to correct the cause and check the calculation.\n"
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
            + " Follow the current task. Treat earlier outputs as unverified reference material.",
        },
        {"role": "user", "content": context + "\n\nCurrent task:\n" + task},
    ]
