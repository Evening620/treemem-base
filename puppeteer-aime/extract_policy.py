"""Regenerate the CPU-independent methods from the pinned ChatDev snapshot."""

import ast
from pathlib import Path

base = Path(__file__).resolve().parent
src = (base / "upstream/puppeteer/inference/policy/REINFORCE_continuous.py").read_text()
classes = {c.name: c for c in ast.parse(src).body if isinstance(c, ast.ClassDef)}
kept = {
    "calculate_returns",
    "logarithmic_cost",
    "update_executed_trajectories",
    "init_forward",
    "iter_forward",
    "append_to_trajectory",
    "clone_trajectory",
    "update",
    "finalize_task",
    "select_agents_by_threshold",
}
policy = classes["ContinuousREINFORCE"]
policy.bases = []
policy.body = [m for m in policy.body if m.name in kept]
assert {m.name for m in policy.body} == kept
net = classes["MLP_PolicyNetwork"]
net.decorator_list = policy.decorator_list = []
# Suppress only debug output in hot loops.
for node in ast.walk(policy):
    if (
        isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call)
        and ast.unparse(node.value.func) in ("print", "logger.info")
    ):
        node.value = ast.Constant(None)
text = '"""Generated from OpenBMB/ChatDev puppeteer b24e6e6 by extract_policy.py."""\nimport torch\nimport torch.nn as nn\nimport numpy as np\n\n'
text += ast.unparse(net) + "\n\n" + ast.unparse(policy) + "\n"
text = "\n".join(line for line in text.splitlines() if line.strip() != "None") + "\n"
text = text.replace(
    "torch.tensor(returns, device=self.device).mean()", "returns.mean()"
)
compile(text, "policy.py", "exec")
(base / "comparison/policy.py").write_text(text)
