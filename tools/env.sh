# Source this file from Git Bash before running anything in this repository:
#   source tools/env.sh
# It keeps every tool cache inside <repo>/artifacts/cache, so no shared cache on the machine is
# read or written, and puts the repository's own .venv first on PATH.
# Machine-specific settings (for example DUOS_DATA=<data>) go in tools/env.local.sh, which is not
# committed; it is sourced at the end if it exists.

_duos_here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if command -v cygpath >/dev/null 2>&1; then
  DUOS_REPO="$(cygpath -m "$_duos_here")"   # C:/... form that Windows programs understand
else
  DUOS_REPO="$_duos_here"
fi
export DUOS_REPO
export DUOS_ARTIFACTS="${DUOS_ARTIFACTS:-$DUOS_REPO/artifacts}"
export DUOS_CACHE="${DUOS_CACHE:-$DUOS_ARTIFACTS/cache}"

# Model weights and tool caches [USER 2026-12-02: HF_HOME and TORCH_HOME under artifacts/]
export HF_HOME="$DUOS_CACHE/hf"
export TORCH_HOME="$DUOS_CACHE/torch"
export HF_HUB_DISABLE_TELEMETRY=1
export PIP_CACHE_DIR="$DUOS_CACHE/pip"
export PIP_CONFIG_FILE=nul            # os.devnull on Windows: pip loads no configuration files
export PIP_DISABLE_PIP_VERSION_CHECK=1
export MPLCONFIGDIR="$DUOS_CACHE/matplotlib"
export IPYTHONDIR="$DUOS_CACHE/ipython"
export JUPYTER_CONFIG_DIR="$DUOS_CACHE/jupyter/config"
export JUPYTER_DATA_DIR="$DUOS_CACHE/jupyter/data"
export JUPYTER_RUNTIME_DIR="$DUOS_CACHE/jupyter/runtime"
export FVCORE_CACHE="$DUOS_CACHE/fvcore"
export CUDA_CACHE_PATH="$DUOS_CACHE/cuda"
export PYTHONNOUSERSITE=1
export TMP="$DUOS_ARTIFACTS/tmp"
export TEMP="$DUOS_ARTIFACTS/tmp"
mkdir -p "$HF_HOME" "$TORCH_HOME" "$PIP_CACHE_DIR" "$MPLCONFIGDIR" "$IPYTHONDIR" \
         "$JUPYTER_CONFIG_DIR" "$JUPYTER_DATA_DIR" "$JUPYTER_RUNTIME_DIR" "$FVCORE_CACHE" \
         "$CUDA_CACHE_PATH" "$TMP"

if [ -d "$_duos_here/.venv/Scripts" ]; then
  export VIRTUAL_ENV="$DUOS_REPO/.venv"
  export PATH="$_duos_here/.venv/Scripts:$PATH"
fi

if [ -f "$_duos_here/tools/env.local.sh" ]; then
  # shellcheck disable=SC1091
  source "$_duos_here/tools/env.local.sh"
fi
unset _duos_here
