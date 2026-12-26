#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
unset PUPPETEER_BUDGET PUPPETEER_ALIGNED
source comparison/env.sh
comparison_python
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1
[[ -x "$EXP_PYTHON" ]] || { echo '先运行 bash 00_setup.sh client'; exit 2; }
mkdir -p logs
"$EXP_PYTHON" -u -m comparison "$@" 2>&1 | tee -a "logs/client-$(date +%Y%m%d-%H%M%S)-$$.log"
