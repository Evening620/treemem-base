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
    if [[ -n "${EXP_PYTHON:-}" ]]; then
        :
    elif [[ -x "$PWD/.comparison-venv/bin/python" ]]; then
        EXP_PYTHON="$PWD/.comparison-venv/bin/python"
    elif [[ -x /root/autodl-tmp/pupeteer-base/.comparison-venv/bin/python ]]; then
        EXP_PYTHON=/root/autodl-tmp/pupeteer-base/.comparison-venv/bin/python
    elif [[ -x "$PWD/../treemem-base/.comparison-venv/bin/python" ]] && "$PWD/../treemem-base/.comparison-venv/bin/python" -c 'import torch' >/dev/null 2>&1; then
        EXP_PYTHON="$PWD/../treemem-base/.comparison-venv/bin/python"
    elif [[ -r "$CONDA_BASE/etc/profile.d/conda.sh" ]] &&
         "$CONDA_BASE/bin/python" -c 'import torch,modelscope' >/dev/null 2>&1; then
        source "$CONDA_BASE/etc/profile.d/conda.sh"
        conda activate base
        EXP_PYTHON="$CONDA_BASE/bin/python"
    else
        EXP_PYTHON="$PWD/.comparison-venv/bin/python"
    fi
    export EXP_PYTHON PATH="$(dirname "$EXP_PYTHON"):$PATH"
    export PYTHONPATH="$PWD/.comparison-tools:$PWD/../treemem-base/.comparison-tools:/root/autodl-tmp/pupeteer-base/.comparison-tools"
}
