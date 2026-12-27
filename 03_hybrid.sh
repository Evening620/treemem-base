#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
unset PUPPETEER_BUDGET PUPPETEER_ALIGNED
source comparison/env.sh
comparison_python
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1
"$EXP_PYTHON" -u hybrid.py "$@"
