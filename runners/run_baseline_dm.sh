#!/usr/bin/env bash
if [ -z "${BASH_VERSION:-}" ]; then
  exec bash "$0" "$@"
fi

set -euo pipefail
#
# Usage:
#   bash runners/run_baseline_dm.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

RESULT_DIR="${RESULT_DIR:-baselines/results}"
DATASETS=(
  "UCR"
  "TSB_AD"
)

# Edit this list to choose which baseline models to evaluate.
# By default it lists every supported model in baseline_detection.py.
SELECTED_BASELINES=(
  # "SAND"
#  "KShapeAD"
#  "Sub-PCA"
#  "Series2Graph"
  # "MatrixProfile"
  "MDI"
#  "Catch22MP"
#  "HYDRA"
#  "NormA"
)

if [ "${#SELECTED_BASELINES[@]}" -eq 0 ]; then
  echo "ERROR: SELECTED_BASELINES is empty." >&2
  exit 2
fi

echo "Running baseline models on default zero-shot subsets."
echo "Datasets: ${DATASETS[*]}"
echo "Baselines: ${SELECTED_BASELINES[*]}"
echo "Result dir: ${RESULT_DIR}"

for dataset in "${DATASETS[@]}"; do
  echo ""
  echo "----- dataset=${dataset} -----"
  python dm_baseline_detection.py \
    --baselines "${SELECTED_BASELINES[@]}" \
    --eval_dataset "${dataset}" \
    --result_dir "${RESULT_DIR}" \
    --save_score \
    --fail_on_error
done
