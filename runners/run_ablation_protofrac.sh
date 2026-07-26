# 消融六：prototype 数据集比例（测试时构建原型的窗口数据集取 0.1/0.2/0.4/0.6/0.8）
# detect-only：复用 dynamic baseline 已训练 Composer（meta_step_4000.pth），只改构建原型的窗口数据量，
# 不动 Composer、不动测试窗口。
# - --prototype_data_fraction：窗口化后对 valid/eval_valid 窗口数据集取该比例（不截断原始序列）
# - 不同比例的原型/结果落在 .../_protofrac<f> 后缀目录，互不覆盖；全量(=1.0)为现有 baseline
# - --meta_checkpoint_path 锁定 dynamic baseline 模型
# - 首跑用 --no-detect_load_prototype 现算并保存各比例的原型
# 注意：CKPT 为相对工程根的路径，对应训练机上 /home/new/.../result_meta/... 的本机映射。

CKPT="result_meta/moment/dynamic/synthetic_large/eval_UCR/ApproximateGreedy_stride_16_test_stride_32_compress_ratio_5_weight_False_ema_True_ema_mom_0.5_sub_16_drift_0.03_warm_2/meta_heads_8_base_recon_entropy_0/checkpoints/meta_step_4000.pth"

UCR_CONFIG="--dataset_name synthetic_large --eval_dataset UCR --embedding_backend moment --detect --enable_dynamic_update --compress_method ApproximateGreedy --meta_checkpoint_path $CKPT --no-detect_load_prototype"
TSB_AD_CONFIG="--dataset_name synthetic_large --eval_dataset TSB_AD --embedding_backend moment --detect --enable_dynamic_update --compress_method ApproximateGreedy --meta_checkpoint_path $CKPT --no-detect_load_prototype"

for FRAC in 0.01 0.05; do # 0.1 0.2 0.4 0.6 0.8
    python meta_detection.py $UCR_CONFIG --prototype_data_fraction $FRAC
    python meta_detection.py $TSB_AD_CONFIG --prototype_data_fraction $FRAC
done

# baseline = 现有全量(=1.0)结果，无需重跑。
