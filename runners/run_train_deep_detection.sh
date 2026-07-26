#!/usr/bin/env bash
# From-scratch trainer for deep-learning time-series anomaly detection baselines.
#
# Pipeline:
#   1) Train + evaluate -> train_deep_detection.py
#
# Trains AnomalyTransformer, xLSTMAD, CutAddPaste, RedLamp, CrossAD, HHAD and
# PaAno from scratch on every evaluation group of the UCR and TSB-AD datasets,
# then scores + evaluates.
#
# The default evaluation subsets mirror the ones used by run_zero_shot_detection.sh
# (and meta_detection.py), so this trains/evaluates exactly the same groups.
#
# Usage:
#   bash run_train_deep_detection.sh
#
# Common overrides (environment variables):
#   DATASETS="UCR"                                 # restrict to a single dataset
#   MODELS="AnomalyTransformer xLSTMAD CutAddPaste RedLamp CrossAD HHAD PaAno"
#   DEVICE=0                                        # CUDA device id (pinned below)
#   BATCH=128                                       # batch size
#   EPOCHS=10                                       # AnomalyTransformer epochs only
#   WINDOW=100                                      # window size (AT / xLSTMAD)
#   REDLAMP_EPOCHS=100                              # RedLamp epochs (its native default)
#   REDLAMP_EMB=128                                 # RedLamp embedding dim
#   CROSSAD_CONFIG=1                                # CrossAD model_configs_{id}.json id
#   CROSSAD_EPOCHS=20                               # CrossAD epochs for UCR & TSB_AD (0 = each config default)
#   HHAD_WINDOW=100                                 # HHAD HMM window size
#   HHAD_MAX_STATES=10                              # HHAD max HMM states for BIC (lower = faster)
#   PAANO_PATCH=96                                  # PaAno patch size (official run scripts)
#   PAANO_ITERS=100                                 # PaAno training iterations (official run scripts)
#   PAANO_BATCH=512                                 # PaAno training batch size (native default)
#   PAANO_USE_REVIN=1                               # 1 -> RevIN on (recommended), 0 -> off
#   EVAL_GROUPS="001 002"                           # override subset; only valid when DATASETS has ONE entry
#   TRAIN_FRACTIONS="0.05 0.1 0.2 0.4 0.6 0.8"      # few-shot: train on tail fractions of each series (default "1.0" = full)
#set -u
# Enable pipefail only when the shell supports it (bash/zsh do; dash/sh do not),
# so the script also runs when invoked as `sh runners/run_train_deep_detection.sh`.
#if (set -o pipefail) 2>/dev/null; then set -o pipefail; fi

# ----------------------------- configuration --------------------------------
DATASETS="${DATASETS:-UCR TSB_AD}" #UCR TSB_AD
MODELS="${MODELS:-PaAno RedLamp}" #  CutAddPaste xLSTMAD AnomalyTransformer RedLamp CrossAD HHAD PaAno
DEVICE="${DEVICE:-0}"

# Few-shot sweep: train on the tail fraction of each series. Default "1.0" = full
# training set (unchanged behaviour). Set e.g. "0.05 0.1 0.2 0.4 0.6 0.8" to sweep.
TRAIN_FRACTIONS="${TRAIN_FRACTIONS:-1.0}"

# AnomalyTransformer and xLSTMAD self-select their CUDA device internally, so
# pin the visible GPU here to make --device effective for every model.
export CUDA_VISIBLE_DEVICES="${DEVICE}"

# Optional subset override. Only allowed when DATASETS contains a single name
# (mirrors the constraint enforced by the Python script). When empty, the
# per-dataset defaults below are used.
EVAL_GROUPS="${EVAL_GROUPS:-}"

# Default evaluation subsets:
#   ucr_eval_groups   = 001..250
#   tsb_ad_eval_groups= 029..139 (WSD) + 170..177 (MITDB) + 219,222,223,224 (LTDB)
#                       + 234..236 (SED) + 237..256 (SVDB)
# `seq -w` zero-pads to 3 digits to match the "%03d" group ids used everywhere.
UCR_GROUPS="${UCR_GROUPS:-$(seq -w 1 250 | tr '\n' ' ')}"
TSB_AD_GROUPS="${TSB_AD_GROUPS:-$(
  { seq -w 29 139; seq -w 170 177; printf '%s\n' 219 222 223 224; seq -w 234 236; seq -w 237 256; } | tr '\n' ' '
)}"

# Training knobs.
BATCH="${BATCH:-512}"
EPOCHS="${EPOCHS:-10}"
WINDOW="${WINDOW:-100}"
STRIDE="${STRIDE:-16}" # AT / xLSTMAD / CrossAD training-window stride (inference stays 1)
REDLAMP_EPOCHS="${REDLAMP_EPOCHS:-100}" # RedLamp epochs (native default)
REDLAMP_EMB="${REDLAMP_EMB:-128}"       # RedLamp embedding dim
CROSSAD_CONFIG="${CROSSAD_CONFIG:-1}"   # CrossAD model_configs_{id}.json id
CROSSAD_EPOCHS="${CROSSAD_EPOCHS:-20}"  # CrossAD epochs for UCR & TSB_AD (0 = each config default)
HHAD_WINDOW="${HHAD_WINDOW:-100}"       # HHAD HMM window size
HHAD_MAX_STATES="${HHAD_MAX_STATES:-10}" # HHAD max HMM states for BIC (lower = faster)
PAANO_PATCH="${PAANO_PATCH:-96}"        # PaAno patch size (official run scripts)
PAANO_ITERS="${PAANO_ITERS:-100}"       # PaAno training iterations (official run scripts)
PAANO_BATCH="${PAANO_BATCH:-128}"       # PaAno training batch size (native default)
PAANO_USE_REVIN="${PAANO_USE_REVIN:-1}" # 0 -> default

# Output location.
RESULT_DIR="${RESULT_DIR:-baselines/results}"

# Extra flag.
SAVE_FIGURE="${SAVE_FIGURE:-0}" # 1 -> pass --save_figure

# ----------------------------- helpers --------------------------------------
fail_count=0

figure_flag() {
  if [ "${SAVE_FIGURE}" = "1" ]; then echo "--save_figure"; fi
}

paano_revin_flag() {
  if [ "${PAANO_USE_REVIN}" = "1" ]; then
    echo "--paano_use_revin"
  else
    echo "--no-paano_use_revin"
  fi
}

# Resolve the group subset for a dataset: an explicit EVAL_GROUPS override wins,
# otherwise fall back to the default for that dataset.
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
echo " Train-from-scratch deep-learning anomaly detection"
echo "   datasets : ${DATASETS}"
echo "   models   : ${MODELS}"
echo "   train fracs : ${TRAIN_FRACTIONS}"
echo "   device   : ${DEVICE} (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES})"
echo "   UCR groups   : $(echo ${UCR_GROUPS} | wc -w) subsets"
echo "   TSB_AD groups: $(echo ${TSB_AD_GROUPS} | wc -w) subsets"
echo "============================================================"

# ============================ TRAIN + TEST ==================================
echo ""
echo "########## train + test ##########"
for dataset in ${DATASETS}; do
  groups="$(groups_for_dataset "${dataset}")"
  for frac in ${TRAIN_FRACTIONS}; do
    echo ""
    echo "----- train: dataset=${dataset} ($(echo ${groups} | wc -w) groups) train_fraction=${frac} -----"
    python train_deep_detection.py \
        --models ${MODELS} \
        --eval_datasets "${dataset}" \
        --eval_groups ${groups} \
        --device "${DEVICE}" \
        --batch_size "${BATCH}" \
        --epochs "${EPOCHS}" \
        --window_size "${WINDOW}" \
        --train_stride "${STRIDE}" \
        --train_fraction "${frac}" \
        --redlamp_epochs "${REDLAMP_EPOCHS}" \
        --redlamp_embedding_dim "${REDLAMP_EMB}" \
        --crossad_model_config "${CROSSAD_CONFIG}" \
        --crossad_epochs "${CROSSAD_EPOCHS}" \
        --hhad_window "${HHAD_WINDOW}" \
        --hhad_max_states "${HHAD_MAX_STATES}" \
        --paano_patch_size "${PAANO_PATCH}" \
        --paano_num_iters "${PAANO_ITERS}" \
        --paano_batch_size "${PAANO_BATCH}" \
        $(paano_revin_flag) \
        --result_dir "${RESULT_DIR}" \
        $(figure_flag)
    log_result "train ${dataset} fs=${frac}" "$?"
  done
done

# ============================ summary =======================================
echo ""
echo "============================================================"
if [ "${fail_count}" -eq 0 ]; then
  echo " ALL DATASETS COMPLETED SUCCESSFULLY"
  echo "   train results : ${RESULT_DIR}/"
  echo "============================================================"
  exit 0
else
  echo " PIPELINE FINISHED WITH ${fail_count} FAILED DATASET(S) — see logs above"
  echo "============================================================"
  exit 1
fi
