#!/usr/bin/env bash
# Zero-shot runner for pretrained time-series anomaly detection.
#
# Pipeline:
#   1) Zero-shot detection -> zero_shot_pretrained_detection.py
#
# Runs on the UCR and TSB-AD datasets for every pretrained backend.
#
# The default evaluation subsets mirror the ones defined in meta_detection.py
# (MetaDetectionConfig.ucr_eval_groups / tsb_ad_eval_groups), so this script
# evaluates exactly the same groups as the meta-detection pipeline.
#
# Usage:
#   bash run_zero_shot_detection.sh
#
# Common overrides (environment variables):
#   DATASETS="UCR"                                  # restrict to a single dataset
#   BACKENDS="tspulse moment tirex chronos dada time_rcd"
#   DEVICE=0                                        # CUDA device id
#   INFER_BATCH=256                                 # inference batch size
#   EVAL_GROUPS="001 002"                           # override subset; only valid when DATASETS has ONE entry
set -uo pipefail

# ----------------------------- configuration --------------------------------
DATASETS="${DATASETS:-UCR TSB_AD}"
BACKENDS="${BACKENDS:-patchtst_fm}" # dada time_rcd tspulse moment tirex chronos patchtst_fm
DEVICE="${DEVICE:-0}"

# Optional subset override. Only allowed when DATASETS contains a single name
# (mirrors the constraint enforced by the Python script). When empty, the
# per-dataset defaults below (from meta_detection.py) are used.
EVAL_GROUPS="${EVAL_GROUPS:-}"

# Default evaluation subsets, copied from meta_detection.py:
#   ucr_eval_groups   = 001..250
#   tsb_ad_eval_groups= 029..139 (WSD) + 170..177 (MITDB) + 219,222,223,224 (LTDB)
#                       + 234..236 (SED) + 237..256 (SVDB)
# `seq -w` zero-pads to 3 digits to match the "%03d" group ids used everywhere.
UCR_GROUPS="${UCR_GROUPS:-$(seq -w 1 250 | tr '\n' ' ')}"
TSB_AD_GROUPS="${TSB_AD_GROUPS:-$(
  { seq -w 29 139; seq -w 170 177; printf '%s\n' 219 222 223 224; seq -w 234 236; seq -w 237 256; } | tr '\n' ' '
)}"

# Inference knob.
INFER_BATCH="${INFER_BATCH:-256}"

# Output location. Zero-shot lands in its own embed_or_epoch_zero_shot subfolders
# under the result dir.
RESULT_DIR="${RESULT_DIR:-baselines/results}"
ZERO_SHOT_RESULT_DIR="${ZERO_SHOT_RESULT_DIR:-${RESULT_DIR}}"

# Extra flag.
SAVE_FIGURE="${SAVE_FIGURE:-1}" # 1 -> pass --save_figure

# ----------------------------- helpers --------------------------------------
fail_count=0

figure_flag() {
  if [ "${SAVE_FIGURE}" = "1" ]; then echo "--save_figure"; fi
}

# Resolve the group subset for a dataset: an explicit EVAL_GROUPS override wins,
# otherwise fall back to the meta_detection.py default for that dataset.
groups_for_dataset() {
  local ds="$1"
  if [ -n "${EVAL_GROUPS}" ]; then echo "${EVAL_GROUPS}"; return; fi
  case "${ds}" in
    UCR) echo "${UCR_GROUPS}" ;;
    TSB_AD) echo "${TSB_AD_GROUPS}" ;;
    *) echo "" ;;
  esac
}

log_result() {
  # $1 = label, $2 = exit code
  if [ "$2" -eq 0 ]; then
    echo "[OK]   $1"
  else
    echo "[FAIL] $1 (exit $2)"
    fail_count=$((fail_count + 1))
  fi
}

# Guard: subset override is only meaningful for a single dataset.
dataset_count=$(echo "${DATASETS}" | wc -w)
if [ -n "${EVAL_GROUPS}" ] && [ "${dataset_count}" -ne 1 ]; then
  echo "ERROR: EVAL_GROUPS override is only valid when DATASETS contains exactly one dataset." >&2
  exit 2
fi

echo "============================================================"
echo " Zero-shot anomaly detection"
echo "   datasets : ${DATASETS}"
echo "   backends : ${BACKENDS}"
echo "   device   : ${DEVICE}"
echo "   UCR groups   : $(echo ${UCR_GROUPS} | wc -w) subsets"
echo "   TSB_AD groups: $(echo ${TSB_AD_GROUPS} | wc -w) subsets"
echo "============================================================"

# ============================ ZERO-SHOT =====================================
echo ""
echo "########## zero-shot ##########"
for dataset in ${DATASETS}; do
  groups="$(groups_for_dataset "${dataset}")"
  echo ""
  echo "----- zero-shot: dataset=${dataset} ($(echo ${groups} | wc -w) groups) -----"
  python zero_shot_pretrained_detection.py \
      --backends ${BACKENDS} \
      --eval_dataset "${dataset}" \
      --eval_groups ${groups} \
      --device "${DEVICE}" \
      --batch_size "${INFER_BATCH}" \
      --result_dir "${ZERO_SHOT_RESULT_DIR}" \
      $(figure_flag)
  log_result "zero-shot ${dataset}" "$?"
done

# ============================ summary =======================================
echo ""
echo "============================================================"
if [ "${fail_count}" -eq 0 ]; then
  echo " ALL DATASETS COMPLETED SUCCESSFULLY"
  echo "   zero-shot results : ${ZERO_SHOT_RESULT_DIR}/"
  echo "============================================================"
  exit 0
else
  echo " PIPELINE FINISHED WITH ${fail_count} FAILED DATASET(S) — see logs above"
  echo "============================================================"
  exit 1
fi
