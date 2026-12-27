"""One generation contract per action. No labels or sibling state in requests."""

from .history import SOLVE, TOOL_ERROR, TOOL_OK, activate, query, workflow

# 1. 严格去重的角色分工：每个 Agent 只负责一个不可替代的动作
TASKS = {
    # --- 求解类 (SOLVE) ---
    "reasoning": (
        "Role: Forward Solver. Execute ONE direct mathematical derivation to find the target value. "
        "State the key relation and only the essential steps; do not branch into multiple methods."
    ),
    "reflect": (
        "Role: Logic Auditor. Do NOT re-solve from scratch. Inspect the previous reasoning for ONE "
        "hidden assumption, misread constraint, or boundary/edge-case error, and determine whether it invalidates the candidate."
    ),
    "modify": (
        "Role: Surgical Patcher. Fix ONLY the specific flaw identified by the critique or conflict, "
        "and propagate that fix to the final value. Keep verified steps intact."
    ),
    "summarize": (
        "Role: Evidence Synthesizer. Reconcile the verified partial results and tool outputs into one "
        "clean chain (2-4 sentences). Bridge only the single missing gap; do not repeat full derivations."
    ),
    "conclude": (
        "Role: Finalizer. Assume the method is already set. Identify the exact requested quantity, "
        "perform only the final arithmetic/reduction, and finish in at most 4 short lines."
    ),
    # --- 辅助/验证类 (Non-SOLVE，禁止输出最终答案) ---
    "planning": (
        "Role: Strategist. Outline at most 3 short steps naming the exact mathematical framework, "
        "invariant, or algorithm to use. Stop before any numerical calculation or answer."
    ),
    "question": (
        "Role: Sub-problem Isolator. Formulate ONE narrow, self-contained lemma or small-case check "
        "needed to unblock the proof, and resolve it in at most 3 sentences. Do not solve the full problem."
    ),
    "critique": (
        "Role: Adversarial Verifier. Assume the candidate answer may be WRONG. Do NOT agree just because "
        "the prose looks fluent. Perform ONE concrete, independent check in at most 4 sentences: "
        "(a) test a small case (e.g., n=1,2,3), (b) verify boundary/parity/modular/magnitude bounds, or "
        "(c) audit whether any Python code actually matches the problem wording. "
        "Write the check first, without announcing a verdict. On the VERY LAST line, output exactly one of: VERDICT: PASS, VERDICT: FAIL, or VERDICT: UNKNOWN. "
        "Use UNKNOWN if your check is inconclusive. Do not write a replacement answer."
    ),
    "run_python": (
        "Role: Code Executor. Output ONLY short, executable Python using one direct algorithm and print "
        "exactly ONE computed result on a single line. Use assert for optional sanity checks. Never print diagnostics or intermediate values. Prefer compact formulas, loops, "
        "or recurrences. No prose, large tables, guessed constants, files, network, or input()."
    ),
}

# 2. 按角色细分的软预算（硬上限 3072，防止长推理截断，同时避免短角色被 2000 锚定而啰嗦）
SOFT_BUDGETS = {
    "reasoning": "Keep your response concise and finish within ~2000 tokens.",
    "reflect": "Keep your audit focused and finish within ~1200 tokens.",
    "modify": "Keep your patch focused and finish within ~1200 tokens.",
    "summarize": "Keep your synthesis tight and finish within ~500 tokens.",
    "conclude": "Keep your finalization brief and finish within ~300 tokens.",
}

FORMAT = (
    " If this task establishes or verifies the requested final value, give one concise mathematical justification. Never box intermediate results. "
    "Do not repeat completed calculations. Once the requested value is justified, end immediately with "
    r"exactly one LaTeX \boxed{answer} containing an integer from 0 to 999. "
    "If the result is unresolved, report the specific gap and stop without a box. Do not start a new full derivation solely to produce a boxed answer."
)

LIMITS = {
    **{role: 3072 for role in SOLVE},
    "planning": 1500,
    "question": 1500,
    "critique": 1500,
    "run_python": 1500,
}

FOLLOWUP_LIMIT = 3072
FOLLOWUP = (
    "Audit what the Python program actually computed against the exact problem wording—a bug-free run "
    "does NOT guarantee the math is right. Verify formulas, bounds, and off-by-one conditions. "
    "If the output is an intermediate value, complete the remaining calculation. "
    "Keep your response within ~1800 tokens." + FORMAT
)


def _clip_code(code: str, max_chars: int = 1800) -> str:
    """保留头部(import/定义)与尾部(主逻辑/print)，避免截断导致上下文残缺。"""
    if len(code) <= max_chars:
        return code
    head = int(max_chars * 0.45)
    tail = max_chars - head
    return code[:head] + "\n# ... omitted ...\n" + code[-tail:]


def solver_context(state):
    """组合关键状态信号，消除'盲目沿用已有候选答案'的错误传递。"""
    notes = []
    if state.answer_conflict:
        notes.append(
            "CONFLICT: The available candidate values or Python results disagree. "
            "Audit both sides and resolve the discrepancy before boxing any answer."
        )
    if state.verdict == "FAIL":
        notes.append(
            "PREVIOUS CANDIDATE FAILED THE CHECK: Treat the prior candidate as invalid until the reported flaw is fixed."
        )
    if state.solution_truncated:
        notes.append(
            "TRUNCATED: The latest attempt was cut off. Continue from the last verified step without restarting; "
            "treat any earlier box as unverified."
        )

    if notes:
        return " ".join(notes)
    if not state.history:
        return (
            "Start directly from the given constraints without restating the problem."
        )
    if state.answer:
        return (
            "An unverified candidate answer exists. Do NOT rubber-stamp it: independently check its "
            "decisive step or a boundary case before accepting; if flawed, discard and correct it."
        )
    return "Use the available partial work only where justified. Stay within your assigned role."


def tools_present(state):
    return any(
        role == "run_python" and TOOL_OK in text and not text.startswith(TOOL_ERROR)
        for role, text in state.history
    )


def task_for(state, action):
    task = TASKS[action]
    if action not in SOLVE:
        return task

    parts = [task, solver_context(state)]
    if tools_present(state):
        parts.append(
            "Python ran without runtime errors, but its logic is NOT automatically trustworthy. "
            "Check the available evidence against the problem constraints before adopting the output; "
            "once verified, use the value directly instead of enumerating by hand."
        )
    if action in SOFT_BUDGETS:
        parts.append(SOFT_BUDGETS[action])
    parts.append(FORMAT.strip())
    return " ".join(parts)


def messages(state, action, repair=None):
    """Puppeteer activation + role query. Place context FIRST and instructions LAST (recency effect)."""
    reasoning, tools = workflow(state.history)
    chat = activate(state, action, tools)
    task = task_for(state, action)

    if repair is not None:
        if action != "run_python":
            raise ValueError("Only Python can be repaired")
        repair_block = (
            "Repair the failed program below. Return the full corrected script including print(). "
            "Fix the error with minimal changes; if it timed out or was truncated, simplify the algorithm.\n"
            f"<previous_code>\n{_clip_code(repair['code'], 2200)}\n</previous_code>\n"
            f"<error>\n{repair['result'][-650:]}\n</error>"
        )
        return query(chat, f"{repair_block}\n\n<current_task>\n{task}\n</current_task>")

    if action == "run_python":
        return query(chat, task)

    # 非 run_python 动作：先放 XML 包裹的上下文证据，再放当前角色指令（利用近因效应提高指令遵循度）
    context_blocks = []
    if reasoning:
        context_blocks.append(
            f"<previous_reasoning>\n{reasoning}\n</previous_reasoning>"
        )

    if state.answer:
        context_blocks.append(f"<candidate>{state.answer}</candidate>")
    if state.pending_tools:
        context_blocks.append(f"<tool_evidence>\n{state.evidence}\n</tool_evidence>")
    # Only include code needed for this decision. Never attach failed drafts.
    indices = {i for i, _, _ in state.pending_tools} if state.answer_conflict else set()
    if action == "critique":
        for i in reversed(range(len(state.history))):
            role, text = state.history[i]
            if (
                role == "run_python"
                and TOOL_OK in text
                and not text.startswith(TOOL_ERROR)
            ):
                indices.add(i)
                break
    for i in sorted(indices):
        code = state.history[i][1].rsplit(TOOL_OK, 1)[0]
        context_blocks.append(
            f'<python_code index="{i}">\n{_clip_code(code, 1600)}\n</python_code>'
        )
    context_blocks.append(f"<current_task>\n{task}\n</current_task>")
    return query(chat, "\n\n".join(context_blocks))
