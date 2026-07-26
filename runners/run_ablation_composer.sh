# Composer 两处单因子消融：sparsemax & 凸包约束(value projection)
# 除消融开关外，全部配置与 runners/run_meta.sh 的主实验保持一致，保证唯一变量。
UCR_CONFIG="--dataset_name synthetic_large --eval_dataset UCR --embedding_backend moment --train --enable_dynamic_update"
TSB_AD_CONFIG="--dataset_name synthetic_large --eval_dataset TSB_AD --embedding_backend moment --train --enable_dynamic_update"

# baseline: sparsemax + 无 value projection（重构 ∈ conv(P)）
python meta_detection.py --dataset_name synthetic_large --eval_dataset TSB_AD --embedding_backend moment --detect
python meta_detection.py --dataset_name synthetic_large --eval_dataset UCR --embedding_backend moment --detect

# 消融 (a): sparsemax -> softmax（保留凸组合，去掉稀疏性）
python meta_detection.py $UCR_CONFIG --meta_attention_type softmax
python meta_detection.py $TSB_AD_CONFIG --meta_attention_type softmax

# 消融 (b): 去凸包约束 -> 加回可学 value projection W_V（重构可离开 conv(P)）
python meta_detection.py $UCR_CONFIG --meta_value_projection
python meta_detection.py $TSB_AD_CONFIG --meta_value_projection

