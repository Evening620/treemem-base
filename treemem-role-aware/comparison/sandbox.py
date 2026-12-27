"""Per-call WASI Python runtime, isolated from the host."""

import ast
import re
from pathlib import Path

CACHE = Path(__file__).resolve().parents[1] / ".comparison-tools" / "wasm-cache"
TOOL_VERSIONS = {"wasi-python": "0.1.8", "wasmtime": "51.0.0"}


def clean_code(text):
    """Keep real code intact. Display an unprinted trailing expression locally."""
    block = re.search(
        r"```(?:python|py)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE
    )
    code = (block[1] if block else text).strip()
    if not code or len(code) > 32768 or "\0" in code:
        return ""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError):
        return code
    if (
        tree.body
        and isinstance(tree.body[-1], ast.Expr)
        and not any(
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name)
            and n.func.id == "print"
            for n in ast.walk(tree)
        )
    ):
        last = tree.body[-1]
        last.value = ast.Call(
            func=ast.Name(id="print", ctx=ast.Load()), args=[last.value], keywords=[]
        )
        try:
            return ast.unparse(tree)
        except RecursionError:
            return code
    return code


def sandbox(code):
    from wasi_python import run

    # Pass source as an argument only. No host directories, environment or callbacks.
    result = run(
        ["-c", code],
        root=False,
        env={},
        memory_bytes=256 * 1024**2,
        deadline_s=10,
        output_bytes=16384,
        output_keep="tail",
        cache_dir=CACHE,
    )
    out = result.stdout.decode(errors="replace").strip()
    if result.exit_code is None:
        return False, "Sandbox interrupted. Reduce running time, memory and output."
    if result.exit_code != 0:
        err = result.stderr.decode(errors="replace").strip()
        return False, err[-1500:] or f"Sandbox stopped: {result.exit_code}"
    if not out:
        return False, "No printed output"
    if "stdout" in result.truncated or len(out) > 5000:
        # Long enumeration logs often end with the only usable answer.
        return True, "[earlier output truncated]\n" + out[-4950:]
    return True, out


def check_runtime():
    from importlib.metadata import version

    for name, wanted in TOOL_VERSIONS.items():
        if version(name) != wanted:
            raise RuntimeError(
                f"Expected {name}=={wanted}. Run bash 00_setup.sh client"
            )
    ok, text = sandbox(
        "from fractions import Fraction\nfrom itertools import combinations\nimport sympy as s\nprint(Fraction(1,3),len(list(combinations(range(4),2))),s.factorial(5))"
    )
    if not ok or text != "1/3 6 120":
        raise RuntimeError(f"Python sandbox self-check failed: {text}")
    print("[工具] Python 沙箱已验证 itertools、fractions 和 SymPy", flush=True)


if __name__ == "__main__":
    check_runtime()


def execute(text, truncated=False):
    code = clean_code(text)
    if truncated:
        return code, False, "Generation truncated. Write a shorter complete program."
    if not code:
        return "", False, "Empty or invalid Python source"
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError) as exc:
        return code, False, str(exc)[:400]
    # Reject a bare constant print (including a long comment followed by print(6)).
    body = [n for n in tree.body if not isinstance(n, (ast.Import, ast.ImportFrom))]
    if body and isinstance(body[-1], ast.Expr):
        call = body[-1].value
        if (
            isinstance(call, ast.Call)
            and getattr(call.func, "id", "") == "print"
            and (
                all(isinstance(a, ast.Constant) for a in call.args)
                or (
                    len(body) > 1
                    and not any(
                        isinstance(node, ast.Name)
                        for arg in call.args
                        for node in ast.walk(arg)
                    )
                )
            )
            and not any(isinstance(node, ast.Assert) for node in body)
        ):
            return (
                code,
                False,
                "Final print uses only literal values. Print a derived variable or verify it with an assertion.",
            )
    try:
        ok, result = sandbox(code)
    except (TimeoutError, RuntimeError, ValueError, OverflowError) as exc:
        return code, False, str(exc)[-500:]
    return code, ok, result
