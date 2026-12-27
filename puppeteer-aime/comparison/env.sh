# Sourced from the repository root. Reuse the previous AutoDL layout when present.
if [[ -z "${MODEL_DIR:-}" && ! -d "$PWD/models" ]]; then
    for dir in "$PWD/../treemem-base/models" /root/autodl-tmp/pupeteer-base/models /root/autodl-tmp/Puppeteer/models /root/autodl-tmp/Puppeteer/model /root/autodl-tmp/pupeteer-base/puppeteer/model; do
        if [[ -f "$dir/Qwen3-4B-Instruct-2507/config.json" ]]; then export MODEL_DIR="$dir"; break; fi
    done
fi
export MODEL_DIR="${MODEL_DIR:-$PWD/models}"
export SKYWORK_DIR="${SKYWORK_DIR:-$MODEL_DIR/skywork-Reward-Qwen3-8B}"
if [[ -z "${VLLM_VENV:-}" && -x "$PWD/../treemem-base/.vllm-venv/bin/vllm" ]]; then
    VLLM_VENV="$PWD/../treemem-base/.vllm-venv"
fi
if [[ -z "${VLLM_VENV:-}" && ! -x "$PWD/.vllm-venv/bin/vllm" && -x /root/autodl-tmp/pupeteer-base/.vllm-venv/bin/vllm ]]; then
    VLLM_VENV=/root/autodl-tmp/pupeteer-base/.vllm-venv
fi
export VLLM_VENV="${VLLM_VENV:-$PWD/.vllm-venv}"
export CONDA_BASE="${CONDA_BASE:-/root/miniconda3}"
export NO_PROXY="127.0.0.1,localhost,${NO_PROXY:-}" no_proxy="127.0.0.1,localhost,${no_proxy:-}"

comparison_python() {
    unset PYTHONHOME PYTHONPATH
    local candidate selected="" local_python="$PWD/.comparison-venv/bin/python"
    for candidate in "${EXP_PYTHON:-}" "$local_python"         "$PWD/../treemem-base/.comparison-venv/bin/python"         /root/autodl-tmp/pupeteer-base/.comparison-venv/bin/python         "$CONDA_BASE/bin/python" "$CONDA_BASE/bin/python3"; do
        [[ -n "$candidate" ]] || continue
        if [[ -x "$candidate" ]] && "$candidate" -c 'import sys; assert sys.version_info >= (3,11); import torch,numpy,modelscope' >/dev/null 2>&1; then
            selected="$candidate"
            break
        fi
        if [[ "$candidate" == "${EXP_PYTHON:-}" || -e "$candidate" || -L "$candidate" ]]; then
            echo "[跳过] $candidate 无法启动或缺少客户端依赖" >&2
        fi
    done
    # 00_setup.sh provisions the project-local environment when reuse fails.
    EXP_PYTHON="${selected:-$local_python}"
    export EXP_PYTHON PATH="$(dirname "$EXP_PYTHON"):$PATH"
    export PYTHONPATH="$PWD/.comparison-tools:$PWD/../treemem-base/.comparison-tools:/root/autodl-tmp/pupeteer-base/.comparison-tools"
}
