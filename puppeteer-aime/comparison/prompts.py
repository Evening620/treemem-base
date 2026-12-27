"""Original Puppeteer general prompts for the retained AIME actions."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "puppeteer/prompts/general"
SYSTEM = "\n".join(
    json.loads((ROOT / "system_prompt.json").read_text())["system_prompt"]
)
ANSWER = "\n".join(json.loads((ROOT / "answer_prompt.json").read_text())["answer"])
TASKS = {}
for name in ("actions_reasoning.jsonl", "actions_external_tools.jsonl"):
    for line in (ROOT / name).read_text().splitlines():
        row = json.loads(line)
        TASKS[row["action"]] = row["prompt"]
SOLVE = frozenset(("reasoning", "reflect", "modify", "summarize", "conclude"))
REFORMAT = """
        Please reformat the given text strictly according to the specified JSON format.
        The given text is: {}.
        The specified JSON format is: {{"action": "", "parameter": ""}}, presented in plain text.
        Only return one JSON object.
        """
