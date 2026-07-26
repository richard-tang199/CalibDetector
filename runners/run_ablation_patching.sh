# 消融五：分块方式（dynamic WaveletAdaptivePatching -> fixed UniformPatching）
# 固定采样器=ApproximateGreedy，仅切到 --mode fixed 并循环 --fixed_patch_size（分块粒度）。
# detect-only：复用 dynamic baseline 已训练 Composer（meta_step_4000.pth），仅改 prototype 生成与测试分块。
# - --mode fixed：valid/test 走 moment-loader，patcher=UniformPatching(patch_size=K)
# - K<8 时窗口自动收窄至 max_patches×K（如 K=4→256），避免 patch 截断
# - 不同 K 的原型/结果落在 .../fixed/.../_ps<K> 后缀目录，互不覆盖
# - --meta_checkpoint_path 锁定 dynamic baseline 模型（其 result_dir 含 dynamic，故必须显式指定）
# - 首跑用 --no-detect_load_prototype 现算并保存各 K 的原型
# 注意：CKPT 为相对工程根的路径，对应训练机上 /home/new/.../result_meta/... 的本机映射。

CKPT="result_meta/moment/dynamic/synthetic_large/eval_UCR/ApproximateGreedy_stride_16_test_stride_32_compress_ratio_5_weight_False_ema_True_ema_mom_0.5_sub_16_drift_0.03_warm_2/meta_heads_8_base_recon_entropy_0/checkpoints/meta_step_4000.pth"

UCR_CONFIG="--dataset_name synthetic_large --eval_dataset UCR --embedding_backend moment --detect --enable_dynamic_update --mode fixed --compress_method ApproximateGreedy --meta_checkpoint_path $CKPT --no-detect_load_prototype"
TSB_AD_CONFIG="--dataset_name synthetic_large --eval_dataset TSB_AD --embedding_backend moment --detect --enable_dynamic_update --mode fixed --compress_method ApproximateGreedy --meta_checkpoint_path $CKPT --no-detect_load_prototype "

for PS in 4 8 16 32 64; do
    python meta_detection.py $UCR_CONFIG --fixed_patch_size $PS
    python meta_detection.py $TSB_AD_CONFIG --fixed_patch_size $PS
done

# baseline = 现有 dynamic 结果（无需重跑）。
