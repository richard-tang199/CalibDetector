PYTHON_BIN="python"

# PatchTST-FM (embedding backend, middle layer 10/20) on both UCR and TSB_AD.
# Dataset generation is skipped — the datasets are already generated.
# Activate the project env first (e.g. `conda activate moment`).
#
# residual_detection_dynamic.py and meta_detection.py store prototypes in DIFFERENT
# directories (repre_center_moment/ vs repre_meta/), so the two never collide.
#
# Prototype storage locations (compress defaults: ApproximateGreedy, stride 16, ratio 5):
#   residual  -> repre_center_moment/patchtst_fm/dynamic/<DATASET>/
#                  ApproximateGreedy_stride_16_ratio_5_weight_False/<group>_prototypes.pt
#   meta train -> repre_meta/patchtst_fm/dynamic/synthetic_large/
#                  ApproximateGreedy_stride_16_ratio_5_weight_False/<group>_prototypes.pt
#   meta eval  -> repre_meta/patchtst_fm/dynamic/<DATASET>/
#                  ApproximateGreedy_stride_16_ratio_5_weight_False/<group>_prototypes.pt
#                  (built during training's periodic eval; used as the reference set at detect)

# ============================================================================
# residual_detection_dynamic.py
#   Builds prototypes from EACH eval dataset's own data, then detects on it.
#   Results -> result_center_moment/patchtst_fm/dynamic/<DATASET>/.../embed_or_epoch_10/
# ============================================================================

# UCR: prepare prototypes + detect (baseline, no EMA), then re-detect with EMA (reuses prototypes)
#"$PYTHON_BIN" residual_detection_dynamic.py --dataset_name UCR    --eval_dataset UCR    --embedding_backend patchtst_fm --prepare
# "$PYTHON_BIN" residual_detection_dynamic.py --dataset_name UCR    --eval_dataset UCR    --embedding_backend patchtst_fm --enable_dynamic_update

# TSB_AD: prepare prototypes + detect (baseline, no EMA), then re-detect with EMA (reuses prototypes)
#"$PYTHON_BIN" residual_detection_dynamic.py --dataset_name TSB_AD --eval_dataset TSB_AD --embedding_backend patchtst_fm --prepare
# "$PYTHON_BIN" residual_detection_dynamic.py --dataset_name TSB_AD --eval_dataset TSB_AD --embedding_backend patchtst_fm --enable_dynamic_update

# ============================================================================
# meta_detection.py
#   Builds the synthetic_large TRAINING prototypes, trains the meta model, then detects.
#   NOTE: the meta checkpoint path embeds eval_<dataset> and the eval-dataset reference
#   prototypes are created during training's periodic eval, so the model must be TRAINED
#   once per eval dataset (training on UCR alone leaves no checkpoint/prototypes for TSB_AD).
#   Meta results/checkpoints -> result_meta/patchtst_fm/dynamic/synthetic_large/eval_<DATASET>/.../
#   (EMA on/off live in separate result dirs; --detect reuses the matching --train checkpoint,
#    so an EMA-off result needs a --train without --enable_dynamic_update.)

# ---- UCR ----
# train: --prepare builds synthetic_large train prototypes; fit trains the meta model and
#        builds the UCR eval prototypes during periodic eval; checkpoint saved under eval_UCR
# "$PYTHON_BIN" meta_detection.py --dataset_name synthetic_large --eval_dataset UCR --embedding_backend patchtst_fm --train --meta_use_abnormal --enable_dynamic_update --prepare --save_figure --run
# detect UCR with EMA (loads the trained checkpoint + UCR eval prototypes)
# "$PYTHON_BIN" meta_detection.py --dataset_name synthetic_large --eval_dataset UCR --embedding_backend patchtst_fm --meta_use_abnormal --enable_dynamic_update --save_figure --detect

# ---- TSB_AD ----
# train again so the checkpoint + TSB_AD eval prototypes exist (reuses synthetic_large train prototypes)
# "$PYTHON_BIN" meta_detection.py --dataset_name synthetic_large --eval_dataset TSB_AD --embedding_backend patchtst_fm --train --meta_use_abnormal --enable_dynamic_update --prepare --save_figure --run
# detect TSB_AD with EMA
 "$PYTHON_BIN" meta_detection.py --dataset_name synthetic_large --eval_dataset TSB_AD --embedding_backend patchtst_fm --meta_use_abnormal --enable_dynamic_update --save_figure --detect
