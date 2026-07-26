#!/usr/bin/env bash
# End-to-end runner for pretrained time-series anomaly detection.
#
# Pipeline:
#   1) Zero-shot detection            -> zero_shot_pretrained_detection.py
#   2) Fine-tuned detection (2 modes) -> finetune_pretrained_detection.py
#        - head_only : trains only the output head
#        - lora      : trains injected LoRA adapters
#
# Runs on the UCR and TSB-AD datasets for MOMENT, TiRex, Chronos and PatchTST-FM.
#
# The default evaluation subsets mirror the ones defined in meta_detection.py
# (MetaDetectionConfig.ucr_eval_groups / tsb_ad_eval_groups), so this script
# evaluates exactly the same groups as the meta-detection pipeline.
#
# Usage:
#   bash run_all_detection.sh
#
# Common overrides (environment variables):
#   DATASETS="UCR"                 # restrict to a single dataset
#   BACKENDS="moment tirex chronos"
#   DEVICE=0                       # CUDA device id
#   MODES="head_only lora"         # which fine-tuning modes to run
#   MAX_EPOCHS=5
#   EVAL_GROUPS="001 002"          # override subset; only valid when DATASETS has ONE entry
set -u
if (set -o pipefail) 2>/dev/null; then set -o pipefail; fi

# ----------------------------- configuration --------------------------------
ENV_NAME="${ENV_NAME:-moment}"
PYTHON="${PYTHON:-$HOME/.conda/envs/${ENV_NAME}/python.exe}"

DATASETS="${DATASETS:-UCR}" # UCR TSB_AD
BACKENDS="${BACKENDS:-moment patchtst_fm}" # "moment", "tirex", "chronos", "tspulse", "patchtst_fm"
MODES="${MODES:-lora}" # head_only lora
DEVICE="${DEVICE:-0}"

# MOMENT model size (only affects the "moment" backend). large -> baselines/results/moment,
# base/small -> baselines/results/moment_base|moment_small. Run base/small in separate
# invocations, e.g. MOMENT_SIZE=base BACKENDS=moment bash runners/run_all_pretrain.sh
MOMENT_SIZE="${MOMENT_SIZE:-base}" # large base small
MOMENT_SIZE_ARG="--moment_size ${MOMENT_SIZE}"

# Optional subset override. Only allowed when DATASETS contains a single name
# (mirrors the constraint enforced by both Python scripts). When empty, the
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

# Training / inference knobs.
MAX_EPOCHS="${MAX_EPOCHS:-10}"
INFER_BATCH="${INFER_BATCH:-256}"          # inference batch (both scripts)
HEAD_TRAIN_BATCH="${HEAD_TRAIN_BATCH:-256}" # head-only trains only the head -> large batch ok
LORA_TRAIN_BATCH="${LORA_TRAIN_BATCH:-256}"  # LoRA backprops through the backbone -> smaller batch

# PatchTST-FM runs with an 8192-token context (every window is internally padded to the full
# context), so it needs far smaller batches than the other backends to fit in GPU memory.
PATCHTST_FM_INFER_BATCH="${PATCHTST_FM_INFER_BATCH:-256}"
PATCHTST_FM_TRAIN_BATCH="${PATCHTST_FM_TRAIN_BATCH:-128}"

# LoRA hyper-parameters.
LORA_R="${LORA_R:-8}"
LORA_ALPHA="${LORA_ALPHA:-16}"
LORA_DROPOUT="${LORA_DROPOUT:-0.0}"

# Output locations. Unified with runners/run_foundation_ucr_004_011.sh: both
# zero-shot and fine-tune results are kept under RESULT_DIR. They land in their
# own embed_or_epoch_* subfolders, so they do not collide.
RESULT_DIR="${RESULT_DIR:-baselines/results}"
ZERO_SHOT_RESULT_DIR="${RESULT_DIR}"
FINETUNE_RESULT_DIR="${RESULT_DIR}"

# Extra flags shared by both scripts.
SAVE_FIGURE="${SAVE_FIGURE:-1}"                   # 1 -> pass --save_figure
SAVE_FINETUNED_MODEL="${SAVE_FINETUNED_MODEL:-0}" # 1 -> pass --save_finetuned_model

# ----------------------------- helpers --------------------------------------
fail_count=0

figure_flag() {
  if [ "${SAVE_FIGURE}" = "1" ]; then echo "--save_figure"; fi
}

max_epochs_for_backend() {
  local backend="$1"
  if [ "${backend}" = "tspulse" ]; then
    echo 10
  else
    echo "${MAX_EPOCHS}"
  fi
}

# Inference / training batch sizes per backend. PatchTST-FM's 8192-token context makes it
# far more memory-hungry, so it gets its own (much smaller) batches.
infer_batch_for_backend() {
  local backend="$1"
  if [ "${backend}" = "patchtst_fm" ]; then
    echo "${PATCHTST_FM_INFER_BATCH}"
  else
    echo "${INFER_BATCH}"
  fi
}

train_batch_for_backend() {
  local backend="$1" mode="$2"
  if [ "${backend}" = "patchtst_fm" ]; then
    echo "${PATCHTST_FM_TRAIN_BATCH}"
  elif [ "${mode}" = "lora" ]; then
    echo "${LORA_TRAIN_BATCH}"
  else
    echo "${HEAD_TRAIN_BATCH}"
  fi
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
echo " Anomaly detection pipeline"
echo "   python   : ${PYTHON}"
echo "   datasets : ${DATASETS}"
echo "   backends : ${BACKENDS}"
echo "   modes    : ${MODES}"
echo "   device   : ${DEVICE}"
echo "   moment sz: ${MOMENT_SIZE}"
echo "   UCR groups   : $(echo ${UCR_GROUPS} | wc -w) subsets"
echo "   TSB_AD groups: $(echo ${TSB_AD_GROUPS} | wc -w) subsets"
echo "============================================================"

# ============================ 1) ZERO-SHOT ==================================
echo ""
echo "########## STEP 1: zero-shot ##########"
# Looped per backend (instead of one combined call) so each backend can use its own
# inference batch size -- PatchTST-FM needs a much smaller batch than the others.
for dataset in ${DATASETS}; do
 groups="$(groups_for_dataset "${dataset}")"
 for backend in ${BACKENDS}; do
   infer_batch="$(infer_batch_for_backend "${backend}")"
   echo ""
   echo "----- zero-shot: dataset=${dataset} backend=${backend} (batch=${infer_batch}, $(echo ${groups} | wc -w) groups) -----"
   python zero_shot_pretrained_detection.py \
       --backends "${backend}" \
       --eval_dataset "${dataset}" \
       --eval_groups ${groups} \
       --device "${DEVICE}" \
       --batch_size "${infer_batch}" \
       --result_dir "${ZERO_SHOT_RESULT_DIR}" \
       ${MOMENT_SIZE_ARG} \
       $(figure_flag)
   log_result "zero-shot ${dataset} ${backend}" "$?"
 done
done

# ============================ 2) FINE-TUNING ================================
echo ""
echo "########## STEP 2: fine-tuning ##########"
for mode in ${MODES}; do
 if [ "${mode}" = "lora" ]; then
   lora_args="--lora_r ${LORA_R} --lora_alpha ${LORA_ALPHA} --lora_dropout ${LORA_DROPOUT}"
 else
   lora_args=""
 fi

 save_model_flag=""
 if [ "${SAVE_FINETUNED_MODEL}" = "1" ]; then
   save_model_flag="--save_finetuned_model"
 fi

 # Loop per dataset so each call can pass that dataset's own subset via
 # --eval_groups (the scripts forbid --eval_groups with multiple datasets).
 for dataset in ${DATASETS}; do
   groups="$(groups_for_dataset "${dataset}")"
   for backend in ${BACKENDS}; do
     epochs="$(max_epochs_for_backend "${backend}")"
     train_batch="$(train_batch_for_backend "${backend}" "${mode}")"
     infer_batch="$(infer_batch_for_backend "${backend}")"
     echo ""
     echo "----- fine-tune: mode=${mode} dataset=${dataset} backend=${backend} (train_batch=${train_batch}, infer_batch=${infer_batch}, max_epochs=${epochs}, $(echo ${groups} | wc -w) groups) -----"
     python finetune_pretrained_detection.py \
         --backends "${backend}" \
         --eval_datasets "${dataset}" \
         --eval_groups ${groups} \
         --device "${DEVICE}" \
         --finetune_mode "${mode}" \
         --max_epochs "${epochs}" \
         --train_batch_size "${train_batch}" \
         --batch_size "${infer_batch}" \
         --result_dir "${FINETUNE_RESULT_DIR}" \
         ${MOMENT_SIZE_ARG} \
         ${lora_args} \
         ${save_model_flag} \
         $(figure_flag)
     log_result "fine-tune ${mode} ${dataset} ${backend}" "$?"
   done
 done
done

# ============================ summary =======================================
echo ""
echo "============================================================"
if [ "${fail_count}" -eq 0 ]; then
  echo " ALL STAGES COMPLETED SUCCESSFULLY"
  echo "   zero-shot results : ${ZERO_SHOT_RESULT_DIR}/"
  echo "   fine-tune results : ${FINETUNE_RESULT_DIR}/"
  echo "============================================================"
  exit 0
else
  echo " PIPELINE FINISHED WITH ${fail_count} FAILED STAGE(S) — see logs above"
  echo "============================================================"
  exit 1
fi
