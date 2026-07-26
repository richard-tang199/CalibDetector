# -*-coding:utf-8-*-
from scipy.signal import argrelextrema
from statsmodels.tsa.stattools import acf
from scipy.signal import periodogram
import numpy as np
import torch
import hdbscan
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA
from sklearn.datasets import make_blobs
from toolkit.sampler import (
    GreedyCoresetSampler,
    RandomSampler,
    ApproximateGreedyCoresetSampler,
    BatchGreedyApproximateGreedyCoresetSampler,
)
from typing import Union

__all__ = ["find_length", "get_segments", "SequenceWindowConversion", "Compression"]


def find_length(data):
    if len(data.shape) > 1:
        data = data.flatten()
    data = data[: min(10000, len(data))]
    base = 3
    auto_corr = acf(data, nlags=400, fft=True)[base:]
    local_max = argrelextrema(auto_corr, np.greater)[0]

    try:
        max_local_max = np.argmax([auto_corr[lcm] for lcm in local_max])
        if local_max[max_local_max] < 20 or local_max[max_local_max] > 1000:
            freq, power = periodogram(data)
            period = int(1 / freq[np.argmax(power)])
        else:
            period = local_max[max_local_max] + base
    except:
        freq, power = periodogram(data)
        period = int(1 / freq[np.argmax(power)])

    return period


def get_segments(label_data: np.ndarray) -> list:
    segments = []
    start = None
    for i in range(len(label_data)):
        if label_data[i] > 0:
            if start is None:
                start = i
        else:
            if start is not None:
                segments.append((start, i - 1))
                start = None
    if start is not None:
        segments.append((start, len(label_data) - 1))
    return segments


class SequenceWindowConversion:
    def __init__(self, window_size: int, stride_size: int = 1):
        """
        @param window_size: window size
        @param stride_size: moving size
        """

        self.windows = None
        self.pad_sequence_data = None
        self.raw_sequence_data = None
        self.pad_length = None
        self.is_converted = False
        self.window_size = window_size
        self.stride_size = stride_size
        assert stride_size <= window_size, "window size must be larger than stride size"

    def sequence_to_windows(self, sequence_data) -> np.ndarray:
        """
        @param sequence_data: (length, channels)
        @return: windows: (num_window, window_size, channels)
        """
        self.is_converted = True
        self.raw_sequence_data = sequence_data
        raw_data_length, num_channels = self.raw_sequence_data.shape
        # pad the first patch
        pad_length: int = (
            self.stride_size - (raw_data_length - self.window_size) % self.stride_size
        )
        if (
            self.stride_size == 1
            or (raw_data_length - self.window_size) % self.stride_size == 0
        ):
            pad_length = 0
        self.pad_length = pad_length
        self.pad_sequence_data = np.concatenate(
            [np.zeros([pad_length, num_channels]), sequence_data], axis=0
        )
        data_length, num_channels = self.pad_sequence_data.shape

        start_idx_list = np.arange(
            0, data_length - self.window_size + 1, self.stride_size
        )
        end_idx_list = np.arange(self.window_size, data_length + 1, self.stride_size)
        windows = []

        for start_id, end_id in zip(start_idx_list, end_idx_list):
            windows.append(self.pad_sequence_data[start_id:end_id])

        self.windows = np.array(windows, dtype=np.float32)

        return self.windows

    def windows_to_sequence(self, windows: np.ndarray) -> np.ndarray:
        """
        convert the windows back to same length sequence, where the overlapping parts take the mean value
        @param windows: (num_window, window_size, channels)
        @return: sequence_data: (length, channels)
        """
        assert self.is_converted, "please first convert to windows"
        # initialize an empty array to store the sequence data
        sequence_data = np.zeros_like(self.pad_sequence_data)
        # get the number of windows, the window size, and the number of channels
        num_window, window_size, num_channels = windows.shape
        # get the length of the original sequence data
        length = sequence_data.shape[0]
        # loop through each window
        for i in range(num_window):
            # get the start and end index of the window in the sequence data
            start = i * self.stride_size
            end = start + window_size
            # if the end index exceeds the length, truncate the window
            if end > length:
                end = length
                window = windows[i, : end - start, :]
            else:
                window = windows[i]
            # add the window to the corresponding part of the sequence data
            sequence_data[start:end, :] += window
        # get the number of times each element in the sequence data is added
        counts = np.zeros_like(sequence_data)
        # loop through each window again
        for i in range(num_window):
            # get the start and end index of the window in the sequence data
            start = i * self.stride_size
            end = start + window_size
            # if the end index exceeds the length, truncate the window
            if end > length:
                end = length
            # increment the counts by one for each element in the window
            counts[start:end, :] += 1
        # divide the sequence data by the counts to get the mean value
        sequence_data /= counts
        # return the sequence data
        return sequence_data[self.pad_length :, :]


class Compression:
    def __init__(
        self,
        compression_method: str = "Kmeans",
        compression_ratio: float = 100.0,
        use_pca: bool = True,
        max_center_num: int = 1024,
    ):

        assert compression_method in [
            "Kmeans",
            "Gaussian",
            "HDBSCAN",
            "Greedy",
            "Random",
            "ApproximateGreedy",
        ], "compression method must be Kmeans, Gaussian, HDBSCAN, Greedy, Random or ApproximateGreedy"

        compression_method_dict = {
            "Kmeans": self._kmeans_clustering,
            "Gaussian": self._gaussian_clustering,
            "HDBSCAN": self._hdbscan_clustering,
            "Greedy": self._sampling,
            "Random": self._sampling,
            "ApproximateGreedy": self._sampling,
        }
        self.method_name = compression_method
        self.compression_method = compression_method_dict[compression_method]
        self.compression_ratio = compression_ratio
        self.use_pca = use_pca
        self.max_center_num = max_center_num
        self.pca = None

    def compress(
        self, memory_bank: torch.Tensor, infer_properties: bool = False
    ) -> torch.Tensor:
        """
        :param memory_bank: [n_layers, batch_size * n_patches, hidden_dim]
        :return: center_all_layer: [n_layers, center_num, hidden_dim]
        """

        n_layers, sample_num, hidden_dim = memory_bank.shape
        if self.use_pca:
            self.pca = PCA(n_components=hidden_dim // 8)

        center_num = sample_num // self.compression_ratio
        if center_num < 128:
            center_num = 128
        elif center_num > self.max_center_num:
            center_num = self.max_center_num

        self.center_num = center_num

        # iterate over each layer
        center_all_layer = []
        for i in range(n_layers):
            memory_bank_layer = memory_bank[i]
            samples, labels, centroids = self.compression_method(
                memory_bank_layer, layer_hint=f"{i+1}/{n_layers}"
            )
            center_all_layer.append(centroids)

        # center_all_layer: [n_layers, center_num, hidden_dim]
        center_all_layer = torch.stack(center_all_layer)
        return center_all_layer

    def _kmeans_clustering(
        self, samples: torch.Tensor, layer_hint: str = ""
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        :param samples: [num_samples, hidden_dim]
        :return: samples, labels, centroids: [num_centers, dimension]
        """
        device = "cuda" if torch.cuda.is_available() else "cpu"
        X_orig = samples.detach().to(device, torch.float32)  # [N, D] 原始空间

        if self.use_pca:  # PCA 仍走 sklearn (降维后再聚类)
            feats = torch.from_numpy(
                self.pca.fit_transform(samples.detach().cpu().numpy())
            ).to(device, torch.float32)
        else:
            feats = X_orig

        labels, _ = self._torch_kmeans(feats, self.center_num)

        # 重心在「原始空间」聚合 (与原实现语义一致), 用 index_add 一次完成而非循环
        K, D = self.center_num, X_orig.shape[1]
        sums = torch.zeros(K, D, device=device).index_add_(0, labels, X_orig)
        counts = torch.zeros(K, device=device).index_add_(
            0, labels, torch.ones(X_orig.shape[0], device=device)
        )
        nonempty = counts > 0
        centroids = (sums[nonempty] / counts[nonempty].unsqueeze(1)).to(
            samples.dtype
        ).to(samples.device)

        return samples, labels.cpu().numpy(), centroids

    @torch.no_grad()
    def _torch_kmeans(
        self,
        X: torch.Tensor,
        K: int,
        n_iter: int = 100,
        tol: float = 1e-4,
        chunk: int = 20000,
        seed: int = 42,
        kpp: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """GPU 上的 Lloyd K-means。X: [N, D] (float32)。返回 (labels, centroids)。"""
        N, D = X.shape
        K = min(K, N)
        g = torch.Generator(device=X.device).manual_seed(seed)

        if kpp:  # k-means++ 播种 (对应原 init="k-means++", 重质量)
            centroids = torch.empty(K, D, device=X.device)
            centroids[0] = X[torch.randint(N, (1,), generator=g, device=X.device)]
            closest = torch.cdist(X, centroids[0:1]).squeeze(1) ** 2
            for i in range(1, K):
                nxt = torch.multinomial(closest / closest.sum(), 1, generator=g)
                centroids[i] = X[nxt]
                closest = torch.minimum(
                    closest, torch.cdist(X, centroids[i : i + 1]).squeeze(1) ** 2
                )
        else:  # 随机 init (最快)
            centroids = X[torch.randperm(N, generator=g, device=X.device)[:K]].clone()

        labels = torch.empty(N, dtype=torch.long, device=X.device)
        ones = torch.ones(N, device=X.device)
        for _ in range(n_iter):
            for s in range(0, N, chunk):  # 不一次性构造 N×K 矩阵, 分块防 OOM
                labels[s : s + chunk] = torch.cdist(
                    X[s : s + chunk], centroids
                ).argmin(dim=1)
            sums = torch.zeros(K, D, device=X.device).index_add_(0, labels, X)
            counts = torch.zeros(K, device=X.device).index_add_(0, labels, ones)
            mask = counts > 0
            new_c = centroids.clone()
            new_c[mask] = sums[mask] / counts[mask].unsqueeze(1)
            shift = (new_c - centroids).norm(dim=1).max()
            centroids = new_c
            if shift < tol:
                break
        return labels, centroids

    def _gaussian_clustering(
        self, samples: torch.Tensor, layer_hint: str = ""
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        :param samples: [num_samples, hidden_dim]
        :return: centers, center_size, center_dim
        """
        data_np = samples.detach().cpu().numpy()
        if self.use_pca:
            data_np = self.pca.fit_transform(data_np)

        gmm = GaussianMixture(
            n_components=self.center_num,
            covariance_type="diag",
            reg_covar=1e-4,
            random_state=42,
        )
        cluster_ids_x = gmm.fit_predict(data_np)
        unique_labels, counts = np.unique(cluster_ids_x, return_counts=True)

        centroids = []
        for label in unique_labels:
            mask = cluster_ids_x == label
            centroids.append(samples[mask].mean(dim=0))

        centroids = torch.stack(centroids)
        return samples, cluster_ids_x, centroids

    def _hdbscan_clustering(
        self, samples: torch.Tensor, layer_hint: str = ""
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        :param samples: [num_samples, hidden_dim]
        :return: samples: [K, D], labels: [K, ], centroids
        """

        data_np = samples.detach().cpu().numpy()
        if self.use_pca:
            data_np = self.pca.fit_transform(data_np)

        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=5,
            min_samples=3,
            metric="euclidean",
            cluster_selection_method="eom",
        )
        cluster_ids_x = clusterer.fit_predict(data_np)
        choose_samples = data_np[cluster_ids_x >= 0]
        choose_samples = torch.from_numpy(choose_samples)

        cluster_ids_x = cluster_ids_x[cluster_ids_x >= 0]
        unique_labels, counts = np.unique(cluster_ids_x, return_counts=True)

        centroids = []
        for label in unique_labels:
            mask = cluster_ids_x == label
            center = choose_samples[mask].mean(dim=0)
            centroids.append(center)

        centroids = torch.stack(centroids)
        return choose_samples, cluster_ids_x, centroids

    def _sampling(
        self, samples: torch.Tensor, layer_hint: str = ""
    ) -> tuple[torch.Tensor, Union[None, torch.Tensor], torch.Tensor]:
        """
        :param samples: [num_samples, hidden_dim]
        :return: samples, labels, centroids
        """
        num_samples, hidden_dim = samples.shape
        percentile = self.center_num / num_samples
        if percentile >= 1:
            percentile = 1

        if self.method_name == "Greedy":
            # reduce dimensionality for efficiency
            sampler = GreedyCoresetSampler(
                percentage=percentile,
                device=samples.device,
                dimension_to_project_features_to=128,
            )
        elif self.method_name == "Random":
            sampler = RandomSampler(percentage=percentile)
        elif self.method_name == "ApproximateGreedy":
            # keep dimensionality as the original one
            sampler = BatchGreedyApproximateGreedyCoresetSampler(
                percentage=percentile,
                device=samples.device,
                dimension_to_project_features_to=hidden_dim,
                layer_hint=layer_hint,
            )
        else:
            raise ValueError("Invalid compression method")
        centroids = sampler.run(samples)
        return samples, None, centroids

    def _compute_cluster_metrics_vectorized(self, samples, labels, centers):
        """
        Args:
            samples: torch.Tensor, shape (N, D)
            labels: torch.Tensor, shape (N,)
            centers: torch.Tensor, shape (K, D)

        Returns:
            dict with same keys as compute_cluster_metrics
        """
        device = samples.device
        K = centers.shape[0]
        D = centers.shape[1]

        # filter out noise samples
        valid_mask = labels >= 0
        valid_data = samples[valid_mask]
        valid_labels = labels[valid_mask]
        N_valid = valid_data.shape[0]

        if N_valid == 0:
            raise ValueError("No valid samples")

        # calculate distances to centers
        point_centers = centers[valid_labels]  # (N_valid, D)
        distances = torch.norm(valid_data - point_centers, dim=1)  # (N_valid,)

        # 1. size of clusters
        sizes = torch.bincount(valid_labels, minlength=K)  # (K,)

        # 2. support of clusters
        supports = sizes.float() / N_valid

        # 3. radius of clusters
        radii = torch.zeros(K, device=device, dtype=samples.dtype)
        radii.scatter_reduce_(
            0, valid_labels, distances, reduce="amax", include_self=False
        )
        radii = radii / D

        # 4. mean distance to cluster centers
        mean_distances = torch.zeros(K, device=device, dtype=samples.dtype)
        mean_distances.scatter_reduce_(
            0, valid_labels, distances, reduce="mean", include_self=False
        )
        mean_distances = mean_distances / D

        # 5. variance of distances to cluster centers
        point_means = mean_distances[valid_labels]
        squared_deviations = (distances - point_means) ** 2

        sum_squared_dev = torch.zeros(K, device=device, dtype=samples.dtype)
        sum_squared_dev.scatter_add_(0, valid_labels, squared_deviations)

        variances = sum_squared_dev / sizes.clamp(min=1).float()
        std_distances = torch.sqrt(variances)
        std_distances = std_distances / D

        return {
            "supports": supports,
            "radii": radii,
            "mean_distances": mean_distances,
            "std_distances": std_distances,
        }


if __name__ == "__main__":
    n_clusters_true = 30
    n_samples_list = [np.random.randint(10, 1000) for _ in range(n_clusters_true)]
    samples_std = [np.random.uniform(1.0, 5.0) for _ in range(n_clusters_true)]

    x, y_true = make_blobs(
        n_samples=n_samples_list,
        n_features=1024,
        cluster_std=samples_std,
        random_state=42,
    )
    x = torch.from_numpy(x).float()
    x = x.unsqueeze(0)
    compressor = Compression(
        compression_method="ApproximateGreedy", compression_ratio=100
    )

    prototypes = compressor.compress(x)
    print(prototypes.shape)
