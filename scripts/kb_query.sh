#!/usr/bin/env bash
set -euo pipefail

ISAACLAB_ROOT="/home/xiaobaige/isaaclab/v2.3.2/IsaacLab"
QUERY_PY="${ISAACLAB_ROOT}/tools/kb/query.py"

usage() {
  echo "Usage: scripts/kb_query.sh \"<query>\" [top_k]"
}

if [[ $# -lt 1 ]]; then
  usage
  exit 1
fi

QUERY="$1"
TOP_K="${2:-10}"

if [[ ! -f "${QUERY_PY}" ]]; then
  echo "[ERROR] IsaacLab KB query script not found: ${QUERY_PY}"
  exit 2
fi

echo "[INFO] Running KB query (mode=hybrid, top-k=${TOP_K})..."
set +e
CONDA_NO_PLUGINS=true HF_HUB_OFFLINE=1 conda run --no-capture-output -n lab232 python "${QUERY_PY}" \
  "${QUERY}" \
  --mode hybrid \
  --top-k "${TOP_K}"
HYBRID_EXIT_CODE=$?
set -e

if [[ ${HYBRID_EXIT_CODE} -ne 0 ]]; then
  echo "[WARN] Hybrid query failed. Falling back to mode=lexical..."
  CONDA_NO_PLUGINS=true HF_HUB_OFFLINE=1 conda run --no-capture-output -n lab232 python "${QUERY_PY}" \
    "${QUERY}" \
    --mode lexical \
    --top-k "${TOP_K}"
fi
