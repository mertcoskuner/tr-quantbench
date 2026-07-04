#!/usr/bin/env bash
# Sets up the .venv for the container environment.
# auto-gptq must be compiled from source so its CUDA kernels are built;
# pre-built wheels ship without them and inference then falls back to a very
# slow Python path.
set -euo pipefail

ROOT="${TRQB_ROOT:-$(pwd)}"
VENV="$ROOT/.venv"

export PATH="/usr/local/cuda/bin:$PATH"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
# Quadro RTX 8000 = SM 7.5. Pin so nvcc only emits one arch and the build is fast.
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-7.5}"

if [ -L "$VENV/bin/python" ] && [ ! -x "$VENV/bin/python" ] && command -v python3 >/dev/null 2>&1; then
    ln -sf "$(command -v python3)" "$VENV/bin/python"
    ln -sf python "$VENV/bin/python3"
    ln -sf python "$VENV/bin/python3.11"
fi

if [ ! -x "$VENV/bin/python" ]; then
    python3 -m venv "$VENV"
fi

PIP="$VENV/bin/pip"
PYTHON="$VENV/bin/python"

"$PIP" install --quiet --upgrade pip
"$PIP" install --quiet -r "$ROOT/requirements.txt"

# /usr/local/cuda is the runtime; CUDA *headers* (cusparse.h etc.) live in the
# nvidia/* pip packages PyTorch ships. Add every nvidia/*/include dir to CPATH
# so the auto-gptq compile resolves them.
NV_INCLUDES=""
for d in "$VENV"/lib/python*/site-packages/nvidia/*/include; do
    [ -d "$d" ] && NV_INCLUDES="$NV_INCLUDES:$d"
done
export CPATH="${NV_INCLUDES#:}${CPATH:+:$CPATH}"

# Force a from-source build of auto-gptq. We clone the git tag rather than
# `pip install auto-gptq==X.Y.Z` because BUILD_CUDA_EXT=1 mutates the package
# version to `X.Y.Z+cuABC` during metadata extraction; pip then rejects the
# build for being inconsistent with the requested version specifier.
"$PIP" uninstall -y auto-gptq autoawq 2>/dev/null || true
# Stored under the project (persisted on the host mount) so the compiled
# objects survive `docker stop`; /tmp is wiped on container restart.
AUTOGPTQ_SRC="${TRQB_AUTOGPTQ_SRC:-$ROOT/.build/AutoGPTQ}"
if [ ! -d "$AUTOGPTQ_SRC/.git" ]; then
    rm -rf "$AUTOGPTQ_SRC"
    git clone --depth 1 --branch v0.7.1 \
        https://github.com/PanQiWei/AutoGPTQ.git "$AUTOGPTQ_SRC"
fi
BUILD_CUDA_EXT=1 "$PIP" install --no-build-isolation --no-cache-dir "$AUTOGPTQ_SRC"
# Pin autoawq to the last release that does not require transformers.models.qwen3
# (peft transitively imports awq, so a broken awq breaks auto_gptq's import too).
# autoawq-kernels ships the CUDA extensions the pure-Python autoawq wheel needs.
"$PIP" install --no-build-isolation "autoawq==0.2.7.post3" autoawq-kernels

# Sanity check: both packages import AND auto-gptq's compiled CUDA kernels load.
"$PYTHON" - <<'PY'
import importlib, sys
# torch must load first so libc10.so is in the process before awq_ext.
import torch  # noqa: F401
ok = True
for mod in ("auto_gptq", "awq", "autogptq_cuda_64", "exllamav2_kernels", "awq_ext"):
    try:
        importlib.import_module(mod)
        print(f"  import {mod}: OK")
    except Exception as e:
        print(f"  import {mod}: FAIL ({e})", file=sys.stderr)
        ok = False
sys.exit(0 if ok else 1)
PY

echo "setup-env OK (nvcc=$(nvcc --version | grep release | awk '{print $5}' | tr -d ,))"
