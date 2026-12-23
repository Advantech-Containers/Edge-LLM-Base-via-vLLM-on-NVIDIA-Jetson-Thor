#!/usr/bin/env bash

set -euo pipefail

cat <<'BANNER'
======================================================================
  WISE-Edge WEDA-LLM-BASE — vLLM / Jetson Thor
======================================================================
BANNER

TRITON_BIN="/opt/venv/lib/python3.12/site-packages/triton/backends/nvidia/bin"
SYS_PTXAS="/usr/local/cuda/bin/ptxas"
if [[ -x "${SYS_PTXAS}" && -d "${TRITON_BIN}" ]]; then
  for variant in ptxas-blackwell ptxas; do
    target="${TRITON_BIN}/${variant}"
    if [[ -e "${target}" && ! -L "${target}" ]]; then
      mv "${target}" "${target}.orig"
    fi
    if [[ ! -e "${target}" ]]; then
      ln -s "${SYS_PTXAS}" "${target}"
    fi
  done
  echo "[entrypoint] Triton ptxas patched -> ${SYS_PTXAS} (sm_110a-aware)"
else
  echo "[entrypoint] WARN: ${SYS_PTXAS} not found - Triton JIT may fail on sm_110a."
  echo "[entrypoint]       Ensure container runs with --runtime nvidia --gpus all."
fi

if ! python3 - <<'PY'
import vllm, torch, transformers
print(f"  vLLM         {vllm.__version__}")
print(f"  PyTorch      {torch.__version__}  (CUDA {torch.version.cuda})")
print(f"  Transformers {transformers.__version__}")
if torch.cuda.is_available():
    cap = torch.cuda.get_device_capability(0)
    name = torch.cuda.get_device_name(0)
    mem  = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"  Device       {name}  cap={cap}  total={mem:.1f} GiB")
else:
    print("  Device       (no CUDA detected -- did you forget --gpus all?)")
PY
then
  echo "[entrypoint] WARN: version/device diagnostic failed to run (see traceback above)."
fi
echo

MODE="${1:-serve}"
shift || true

mkdir -p /wise-edge/weda-llm-base
# Readiness marker, polled by build.sh. In /tmp because the image runs as a
# non-root user, who cannot write the root-owned /wise-edge/weda-llm-base.
READY_FILE=/tmp/weda-llm-base.ready
echo "[entrypoint] Environment ready."
echo "======================================================================"

case "${MODE}" in
  serve)
    # Inductor tuning is controlled per-profile in config/llm_config.yaml
    # (inductor_freezing, fx_graph_cache) -- scripts/serve.py sets it from the
    # active profile right before launching vllm.
    # scripts/serve.py checks that the profile's model is in the cache.
    echo "[entrypoint] Delegating model server startup to config/loader.py via scripts/serve.py..."
    exec python3 /wise-edge/weda-llm-base/scripts/serve.py "$@"
    ;;

  bench)
    touch "${READY_FILE}"
    exec vllm bench "$@"
    ;;

  shell|bash)
    touch "${READY_FILE}"
    exec /bin/bash "$@"
    ;;

  python|python3)
    touch "${READY_FILE}"
    exec python3 "$@"
    ;;

  *)
    touch "${READY_FILE}"
    exec "${MODE}" "$@"
    ;;
esac