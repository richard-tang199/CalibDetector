groups=()
for i in $(seq 1 250); do
    groups+=($(printf "%03d" $i))
done

for compress_method in "Kmeans", "Gaussian", "HDBSCAN", "Greedy", "Random", "ApproximateGreedy"
python residual_detection.py --prepare --compress_method
