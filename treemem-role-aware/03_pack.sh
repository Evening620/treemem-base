#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3 - <<'PY'
from zipfile import ZipFile, ZIP_DEFLATED
from pathlib import Path
import json
root=Path("runs/treemem-role-aware-full-b32-d5-s7")
for sub,key in [(root,"train"),(root/"eval-w0-b32","aime25")]:
    p=sub/(key+".json")
    if not p.exists() or json.loads(p.read_text())["n"]!=30 or not all((sub/key/f"{i:03d}.json").is_file() for i in range(30)):
        raise SystemExit(f"Incomplete: {sub}/{key}")
dst=Path("../treemem-role-aware-results.zip")
with ZipFile(dst,"w",ZIP_DEFLATED) as z:
    for folder in [root,Path("comparison"),Path("pilot"),Path("puppeteer")]:
        for p in sorted(folder.rglob("*")):
            if p.is_file() and p.suffix in {".py",".json",".csv",".sh",".parquet",".jsonl"} and "__pycache__" not in p.parts:
                z.write(p)
    for p in Path(".").glob("*.sh"):
        z.write(p)
    z.write("README.md")
print(dst.resolve())
PY
