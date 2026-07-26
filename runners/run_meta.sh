# synthetic_series
# python ./data/generated_series_new.py generate --n_samples 6000

# run all
# replace --embedding_backend with moment/chronos/tirex/patchtst_fm
python meta_detection.py --dataset_name synthetic_large --eval_dataset UCR --embedding_backend moment --prepare --train --detect --enable_dynamic_update 
python meta_detection.py --dataset_name synthetic_large --eval_dataset TSB_AD --embedding_backend moment --prepare --train --detect --enable_dynamic_update 
