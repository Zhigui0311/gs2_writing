#!/usr/bin/env bash
set -euo pipefail

ISAACLAB_ROOT="/home/xiaobaige/isaaclab/v2.3.2/IsaacLab"
BUILD_INDEX_PY="${ISAACLAB_ROOT}/tools/kb/build_index.py"
CONTEXT_PY="${ISAACLAB_ROOT}/tools/kb/context.py"
OUTPUT_FILE="/tmp/isaaclab_ctx.md"
BUDGET_TOKENS=6000

usage() {
  echo "Usage: scripts/kb_ctx.sh \"<task description>\""
}

if [[ $# -lt 1 ]]; then
  usage
  exit 1
fi

TASK_DESC="$*"

if [[ ! -f "${BUILD_INDEX_PY}" || ! -f "${CONTEXT_PY}" ]]; then
  echo "[ERROR] IsaacLab KB scripts not found under: ${ISAACLAB_ROOT}/tools/kb"
  echo "[ERROR] Please verify ISAACLAB_ROOT in scripts/kb_ctx.sh"
  exit 2
fi

echo "[INFO] Updating IsaacLab KB index (incremental)..."
CONDA_NO_PLUGINS=true conda run --no-capture-output -n lab232 python "${BUILD_INDEX_PY}" --incremental

echo "[INFO] Generating context with mode=hybrid..."
set +e
CONDA_NO_PLUGINS=true HF_HUB_OFFLINE=1 conda run --no-capture-output -n lab232 python "${CONTEXT_PY}" \
  "${TASK_DESC}" \
  --mode hybrid \
  --budget-tokens "${BUDGET_TOKENS}" \
  > "${OUTPUT_FILE}"
HYBRID_EXIT_CODE=$?
set -e

if [[ ${HYBRID_EXIT_CODE} -ne 0 ]]; then
  echo "[WARN] Hybrid retrieval failed. Falling back to mode=lexical..."
  CONDA_NO_PLUGINS=true HF_HUB_OFFLINE=1 conda run --no-capture-output -n lab232 python "${CONTEXT_PY}" \
    "${TASK_DESC}" \
    --mode lexical \
    --budget-tokens "${BUDGET_TOKENS}" \
    > "${OUTPUT_FILE}"
  echo "[INFO] Context generated with mode=lexical."
else
  echo "[INFO] Context generated with mode=hybrid."
fi

if [[ ! -s "${OUTPUT_FILE}" ]]; then
  echo "[ERROR] Context output is empty: ${OUTPUT_FILE}"
  echo "[ERROR] Suggested fix: CONDA_NO_PLUGINS=true conda run --no-capture-output -n lab232 python ${BUILD_INDEX_PY} --full"
  exit 3
fi

echo "[INFO] Context file: ${OUTPUT_FILE}"
echo "在提需求时附加：先阅读 /tmp/isaaclab_ctx.md，再在当前项目实现。"
