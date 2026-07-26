# 原型相关消融（detect-only，复用 baseline 已训练 Composer meta_step_4000.pth）
#   消融三：原型采样方式（ApproximateGreedy baseline -> Random / K-means）
#   消融四：原型数上限 center_num cap（默认 1024 -> 256 / 512 / 2048 / 4096）
# - --compress_method 切换采样器（同时决定 prototype 目录名与结果目录前缀）
# - --max_center_num  改原型数上限（≠1024 时目录追加 _maxc<N> 后缀，互不覆盖）
# - --meta_checkpoint_path 锁定 baseline(ApproximateGreedy) 模型，绕开派生的 checkpoint 路径
# - 首跑用 --no-detect_load_prototype 现算并保存新配置的原型到 repre_meta/moment/dynamic/<eval>/<...>
#   后续若复用已存原型，去掉该 flag 即可。
# 注意：CKPT 为相对工程根的路径，对应训练机上 /home/new/.../result_meta/... 的本机映射。

CKPT="result_meta/moment/dynamic/synthetic_large/eval_UCR/ApproximateGreedy_stride_16_test_stride_32_compress_ratio_5_weight_False_ema_True_ema_mom_0.5_sub_16_drift_0.03_warm_2/meta_heads_8_base_recon_entropy_0/checkpoints/meta_step_4000.pth"

UCR_CONFIG="--dataset_name synthetic_large --eval_dataset UCR --embedding_backend moment --detect --enable_dynamic_update --meta_checkpoint_path $CKPT --no-detect_load_prototype --val_batch_size 64"
TSB_AD_CONFIG="--dataset_name synthetic_large --eval_dataset TSB_AD --embedding_backend moment --detect --enable_dynamic_update --meta_checkpoint_path $CKPT --no-detect_load_prototype --val_batch_size 64"

# ── 消融三：采样方式 ──────────────────────────────────────────────
# 采样消融 (Random)
#python meta_detection.py $UCR_CONFIG --compress_method Random
#python meta_detection.py $TSB_AD_CONFIG --compress_method Random

# 采样消融 (K-means)
#python meta_detection.py $UCR_CONFIG --compress_method Kmeans
#python meta_detection.py $TSB_AD_CONFIG --compress_method Kmeans

# baseline = 现有 ApproximateGreedy 结果（无需重跑）。

# ── 消融四：原型数上限 center_num cap ─────────────────────────────
# 固定采样器=ApproximateGreedy，仅改 --max_center_num（默认 1024=baseline，无需重跑）。for MAXC in 256 512 2048 4096; do
for MAXC in 256 512 2048 4096; do
    python meta_detection.py $UCR_CONFIG --compress_method ApproximateGreedy --max_center_num $MAXC
    python meta_detection.py $TSB_AD_CONFIG --compress_method ApproximateGreedy --max_center_num $MAXC
done
