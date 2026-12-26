"""Shared AIME helpers."""
import json
import re
from pathlib import Path

BASE = Path(__file__).parent
FILES = {
    "aime25.jsonl": (
        "math-ai/aime25",
        "563bb8404243c5f09de6ec262f2db674fe5bce9b",
        "test.jsonl",
        "b4e273c02d3e7fe1b74b59eae768fc8230bfb0f79539890cb56f4361caac0331",
    ),
}


def boxed(text):
    """Last box, including nested LaTeX braces. Never fall back to an arbitrary number."""
    hits = list(re.finditer(r"\\(?:boxed|fbox)\s*\{", text))
    if not hits:
        return ""
    start = hits[-1].end()
    depth = 1
    for i in range(start, len(text)):
        if text[i - 1] == "\\":
            continue
        depth += (text[i] == "{") - (text[i] == "}")
        if not depth:
            return text[start:i].strip()
    return ""


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
