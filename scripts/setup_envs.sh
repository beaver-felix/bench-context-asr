#!/usr/bin/env bash
set -euo pipefail

# Bootstrap isolated uv environments for the 5 Python ML model runtimes
# (eval, orchestrator, and Doubao-ASR run natively in the static Go binary bin/bench-asr).
# Usage:
#   ./scripts/setup_envs.sh                    # sync all 5 ML environments
#   ./scripts/setup_envs.sh copyne zipformer   # sync specific environments

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
export UV_LINK_MODE="${UV_LINK_MODE:-copy}"

if [ ! -x "$ROOT_DIR/bin/bench-asr" ]; then
    if command -v go >/dev/null 2>&1; then
        bash "$ROOT_DIR/scripts/build_go.sh"
    else
        echo "[setup_envs] WARNING: $ROOT_DIR/bin/bench-asr missing and 'go' not found in PATH." >&2
    fi
fi

if ! command -v uv >/dev/null 2>&1; then
    echo "[setup_envs] Installing uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
fi

ALL_ENVS=(copyne qwen3_asr zipformer paraformer voxtral)
if [ "$#" -gt 0 ]; then
    TARGETS=("$@")
else
    TARGETS=("${ALL_ENVS[@]}")
fi

for env_name in "${TARGETS[@]}"; do
    env_dir="$ROOT_DIR/envs/$env_name"
    if [ ! -f "$env_dir/pyproject.toml" ]; then
        echo "[setup_envs] ERROR: missing $env_dir/pyproject.toml" >&2
        exit 1
    fi
    echo "[setup_envs] Syncing uv environment: $env_name"
    uv sync --project "$env_dir"
done

echo "[setup_envs] Done: ${TARGETS[*]}"
