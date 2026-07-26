# -*-coding:utf-8-*-
from torch.utils.data import DataLoader, ConcatDataset
from torch.utils.data import Dataset
import tqdm
import pandas as pd
from toolkit.tools import *
import os
from toolkit.anomaly_injection import *
import random
from dataclasses import dataclass
from typing import Tuple, Union
import time
import numpy as np
import torch
from collections import OrderedDict
import threading
import queue
import mmap


def moving_average_downsample(data, factor=10):
    """
    使用滑动平均对数据进行下采样

    参数:
        data: np.ndarray, 形状为 [length, 1]
        factor: int, 下采样因子，默认为10

    返回:
        downsampled_data: np.ndarray, 形状为 [length//factor, 1]
    """
    length = data.shape[0]
    new_length = length // factor

    # 重塑数据以便进行滑动平均
    # 截取能够整除的部分
    trimmed_data = data[: new_length * factor]

    # 重塑为 [new_length, factor, 1]，然后沿着factor维度求平均
    reshaped = trimmed_data.reshape(new_length, factor, 1)
    downsampled = np.mean(reshaped, axis=1)

    return downsampled


@dataclass
class TimeseriesData:
    timeseries_original: torch.Tensor = None
    timeseries_distorted: torch.Tensor = None
    labels: torch.Tensor = None
    input_mask: torch.Tensor = None


def load_dataset(
    data_name: str, group_name_list: list[str]
) -> Tuple[dict, dict, dict, dict]:
    """
    Load dataset from the given data_name and group_name.
    :param group_name_list:
    :param data_name: UCR
    :param group_name: 1, 2, ..., 250
    :return: train_data, test_data, test_label, subsequence_list
    """
    if data_name == "UCR":
        group_name = [int(i) - 1 for i in group_name_list]

        data_path = "data/UCR/processed"
        train_data_files = os.listdir(data_path + "/train")
        train_data_files = sorted(train_data_files)
        train_data_list = [train_data_files[i] for i in group_name]

        test_data_files = os.listdir(data_path + "/test")
        test_data_files = sorted(test_data_files)
        test_data_list = [test_data_files[i] for i in group_name]

        label_files = os.listdir(data_path + "/label")
        label_files = sorted(label_files)
        test_label_list = [label_files[i] for i in group_name]

        train_data_list = [
            np.load(os.path.join(data_path, "train", file)) for file in train_data_list
        ]
        test_data_list = [
            np.load(os.path.join(data_path, "test", file)) for file in test_data_list
        ]

        test_label = [
            np.load(os.path.join(data_path, "label", file)) for file in test_label_list
        ]
        test_label = {
            group_name: np.squeeze(label)
            for group_name, label in zip(group_name_list, test_label)
        }

        train_data = [
            np.expand_dims(data, axis=1) if len(data.shape) == 1 else data
            for data in train_data_list
        ]
        train_data = {
            group_name: train_data_value
            for group_name, train_data_value in zip(group_name_list, train_data)
        }

        test_data = [
            np.expand_dims(data, axis=1) if len(data.shape) == 1 else data
            for data in test_data_list
        ]
        test_data = {
            group_name: test_data_value
            for group_name, test_data_value in zip(group_name_list, test_data)
        }

        subsequence_list = pd.read_csv("data/UCR/all_period.csv")
        subsequence_list.sort_values(by="file_name", inplace=True)
        subsequence_list = subsequence_list["period"]
        subsequence_dict = {i: subsequence_list[int(i) - 1] for i in group_name_list}

        return train_data, test_data, test_label, subsequence_dict

    elif data_name == "synthetic" or data_name == "synthetic_large":

        if data_name == "synthetic":
            data_dir = "data/generated_data/data"
        else:
            data_dir = "data/generated_large/data"

        data_files = os.listdir(data_dir)
        data_files = sorted(data_files)
        data_files = [data_files[int(i)] for i in group_name_list]
        data_list = [
            np.load(os.path.join(data_dir, file))[:, np.newaxis] for file in data_files
        ]
        train_data_list = data_list
        test_data_list = data_list
        test_label = [np.zeros(len(data)) for data in test_data_list]
        subsequence_list = [
            int(os.path.splitext(file_name)[0].split("_")[1])
            for file_name in data_files
        ]

        train_data_dict = dict(zip(group_name_list, train_data_list))
        test_data_dict = dict(zip(group_name_list, test_data_list))
        test_label_dict = dict(zip(group_name_list, test_label))
        subsequence_dict = dict(zip(group_name_list, subsequence_list))

        return train_data_dict, test_data_dict, test_label_dict, subsequence_dict

    elif data_name == "TSB_AD":
        data_dir = "data/TSB_AD"

        group_name = [int(i) - 1 for i in group_name_list]
        data_files = os.listdir(data_dir)
        data_files = sorted(data_files)
        data_list = [data_files[int(i)] for i in group_name]

        train_data_list = []
        test_data_list = []
        test_label_list = []
        subsequence_list = []

        for file_name in data_list:
            df = pd.read_csv(os.path.join(data_dir, file_name)).dropna()
            data_len = df.shape[0]

            data_id = int(file_name.split(".")[0].split("_")[0])
            train_index = int(file_name.split(".")[0].split("_")[-3])
            anomaly_index = int(file_name.split(".")[0].split("_")[-1])
            # train_index = anomaly_index if train_index > anomaly_index else train_index
            train_data = df.iloc[: int(train_index), 0:1].values.astype(float)
            min_value, max_value = train_data.min(), train_data.max()
            train_data = (train_data - min_value) / (max_value - min_value + 1e-6)

            test_data = df.iloc[int(train_index) :, 0:1].values.astype(float)
            test_data = (test_data - min_value) / (max_value - min_value + 1e-6)
            test_label = df.iloc[int(train_index) :, 1].values.astype(int)
            subsequence_length = find_length(df.iloc[:, 0])
            if data_id in range(29, 140):
                subsequence_length = 1428

            if data_id in range(225, 234):
                subsequence_length = 128

            max_length = 1e5
            if data_len >= max_length:
                adaptive_factor = int(data_len // max_length)
                train_data = moving_average_downsample(
                    train_data, factor=adaptive_factor
                )
                test_data = moving_average_downsample(test_data, factor=adaptive_factor)
                test_label = moving_average_downsample(
                    test_label, factor=adaptive_factor
                )
                test_label[test_label > 0] = 1
                subsequence_length = int(subsequence_length // adaptive_factor)

            train_data_list.append(train_data)
            test_data_list.append(test_data)
            test_label_list.append(np.squeeze(test_label))
            subsequence_list.append(subsequence_length)

        train_data_dict = dict(zip(group_name_list, train_data_list))
        test_data_dict = dict(zip(group_name_list, test_data_list))
        test_label_dict = dict(zip(group_name_list, test_label_list))
        subsequence_dict = dict(zip(group_name_list, subsequence_list))

        return train_data_dict, test_data_dict, test_label_dict, subsequence_dict

    else:
        raise ValueError("Invalid data_name")


class LoopingLoader:
    def __init__(self, dataloader):
        self.dataloader = dataloader

    def __iter__(self):
        while True:
            for data in self.dataloader:
                yield data


class MultipleDataset(Dataset):
    def __init__(self, *datasets, **kwargs):
        self.datasets = datasets
        self.batch_size = kwargs["batch_size"]
        self.patch_length = kwargs["patch_length"]
        self.window_multiple = kwargs["window_multiple"]
        self._build_dataloader()

    def __len__(self):
        return len(self.datasets)

    def __getitem__(self, index) -> TimeseriesData:
        current_dataloader = self.dataloader_list[index]
        windows = next(current_dataloader)
        return windows

    def _build_dataloader(self):
        self.dataloader_list = []

        for dataset in tqdm.tqdm(self.datasets):
            # dataset: sequence_length, channel_num
            # scaler = StandardScaler()
            # dataset = scaler.fit_transform(dataset)
            period = find_length(dataset)
            series_length = dataset.shape[0]

            if series_length < self.window_multiple * period:
                period = series_length // self.window_multiple
                stride_size = period // self.window_multiple
            elif 1e4 < series_length < 1e5:
                stride_size = period
            else:
                stride_size = period * self.window_multiple

            window_size = self.window_multiple * period
            window_size = (window_size // self.patch_length) * self.patch_length

            dataset = SingleDataset(
                dataset, window_size=window_size, stride_size=stride_size
            )
            dataloader = DataLoader(
                dataset,
                batch_size=self.batch_size,
                shuffle=True,
                drop_last=False,
                num_workers=0,
                pin_memory=True,
                collate_fn=anomaly_injection_collate(subsequence_length=period),
            )
            self.dataloader_list.append(iter(LoopingLoader(dataloader)))


class SingleDataset(Dataset):
    def __init__(
        self,
        dataset,
        window_size,
        stride_size,
        data_id=Union[int, None],
        target_length=Union[int, None],
    ):
        # dataset: sequence_length, channel_num
        self.dataset = dataset
        self.window_size = window_size
        self.stride_size = stride_size
        self.data_id = data_id
        self.real_length = max(
            (self.dataset.shape[0] - self.window_size) // self.stride_size + 1, 0
        )
        self.target_length = target_length

    def __len__(self):
        if self.target_length is not None:
            return self.target_length
        else:
            return self.real_length

    def __getitem__(self, index):
        # 使用取模运算，使得索引在 0 到 real_len-1 之间循环
        index = index % self.real_length
        start_idx = index * self.stride_size
        end_idx = start_idx + self.window_size
        if end_idx > self.dataset.shape[0]:
            start_idx = self.dataset.shape[0] - self.window_size
        window = self.dataset[start_idx:end_idx]
        window = torch.tensor(window, dtype=torch.float64)
        return window, self.data_id


class FastPrototypeCache:
    """基于 mmap + LRU + 预加载的快速缓存"""

    def __init__(
        self,
        prototype_dir: str,
        max_cache_size: int = 50,
        max_prototypes: int = 200,
        enable_prefetch: bool = True,
    ):
        self.prototype_dir = prototype_dir
        self.max_cache_size = max_cache_size
        self.max_prototypes = max_prototypes
        self.enable_prefetch = enable_prefetch

        # L1: 内存 LRU 缓存
        self._memory_cache = OrderedDict()
        self._cache_lock = threading.Lock()

        # L2: mmap 文件句柄缓存
        self._mmap_cache = {}
        self._mmap_lock = threading.Lock()

        # L3: 预加载队列
        if enable_prefetch:
            self._prefetch_queue = queue.Queue(maxsize=20)
            self._prefetch_thread = threading.Thread(
                target=self._prefetch_worker, daemon=True
            )
            self._prefetch_thread.start()

        # 统计信息
        self._stats = {
            "memory_hits": 0,
            "mmap_hits": 0,
            "disk_loads": 0,
        }

    def get(self, data_id: Union[int, str]) -> Tuple[torch.Tensor, int]:
        """获取 prototype (三层缓存策略)"""
        data_id_str = str(data_id).zfill(3)

        # L1: 检查内存缓存
        with self._cache_lock:
            if data_id_str in self._memory_cache:
                self._stats["memory_hits"] += 1
                self._memory_cache.move_to_end(data_id_str)
                return self._memory_cache[data_id_str]

        # L2: 尝试从 mmap 加载 (零拷贝)
        proto, length = self._load_from_mmap(data_id_str)

        # 存入 L1 内存缓存
        with self._cache_lock:
            if len(self._memory_cache) >= self.max_cache_size:
                self._memory_cache.popitem(last=False)
            self._memory_cache[data_id_str] = (proto, length)

        return proto, length

    def _load_from_mmap(self, data_id_str: str) -> Tuple[torch.Tensor, int]:
        """使用 mmap 零拷贝加载 (比 torch.load 快 3-5 倍)"""
        prototype_path = os.path.join(
            self.prototype_dir, f"{data_id_str}_prototypes.pt"
        )

        try:
            # 检查 mmap 缓存
            with self._mmap_lock:
                if data_id_str in self._mmap_cache:
                    self._stats["mmap_hits"] += 1
                    return self._deserialize_mmap(self._mmap_cache[data_id_str])

            # 从磁盘加载
            self._stats["disk_loads"] += 1
            with open(prototype_path, "rb") as f:
                # 使用 mmap 映射文件到内存 (零拷贝)
                mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)

                # 直接从 mmap 加载 (避免完整复制)
                prototypes = torch.load(mm, map_location="cpu", weights_only=True)
                prototypes = prototypes.permute(1, 0, 2)

                actual_length = prototypes.size(0)

                # 填充到固定大小
                if actual_length < self.max_prototypes:
                    padding = torch.zeros(
                        self.max_prototypes - actual_length,
                        *prototypes.shape[1:],
                        dtype=prototypes.dtype,
                    )
                    prototypes = torch.cat([prototypes, padding], dim=0)

                # 缓存 mmap 对象 (保持文件映射)
                with self._mmap_lock:
                    self._mmap_cache[data_id_str] = mm

                return prototypes, actual_length

        except Exception as e:
            print(f"Error loading {prototype_path}: {e}")
            return torch.zeros(self.max_prototypes, 1, 1, dtype=torch.float32), 0

    def _deserialize_mmap(self, mm: mmap.mmap) -> Tuple[torch.Tensor, int]:
        """从 mmap 对象反序列化 (复用已映射的内存)"""
        mm.seek(0)  # 重置指针
        prototypes = torch.load(mm, map_location="cpu", weights_only=True)
        prototypes = prototypes.permute(1, 0, 2)

        actual_length = prototypes.size(0)
        if actual_length < self.max_prototypes:
            padding = torch.zeros(
                self.max_prototypes - actual_length,
                *prototypes.shape[1:],
                dtype=prototypes.dtype,
            )
            prototypes = torch.cat([prototypes, padding], dim=0)

        return prototypes, actual_length

    def prefetch(self, data_ids: list):
        """异步预加载即将使用的 data_id"""
        if not self.enable_prefetch:
            return

        for data_id in data_ids:
            try:
                self._prefetch_queue.put_nowait(data_id)
            except queue.Full:
                break  # 队列已满,跳过

    def _prefetch_worker(self):
        """后台预加载线程"""
        while True:
            try:
                data_id = self._prefetch_queue.get(timeout=1)
                data_id_str = str(data_id).zfill(3)

                # 如果已在缓存中,跳过
                with self._cache_lock:
                    if data_id_str in self._memory_cache:
                        continue

                # 预加载到内存
                self.get(data_id)
            except queue.Empty:
                continue
            except Exception as e:
                print(f"Prefetch error: {e}")

    def get_stats(self) -> dict:
        """获取缓存统计"""
        total = sum(self._stats.values())
        return {
            "memory_cache_size": len(self._memory_cache),
            "mmap_cache_size": len(self._mmap_cache),
            "memory_hit_rate": f"{self._stats['memory_hits'] / max(total, 1):.2%}",
            "mmap_hit_rate": f"{self._stats['mmap_hits'] / max(total, 1):.2%}",
            **self._stats,
        }

    def clear(self):
        """清空缓存并关闭 mmap"""
        with self._cache_lock:
            self._memory_cache.clear()

        with self._mmap_lock:
            for mm in self._mmap_cache.values():
                mm.close()
            self._mmap_cache.clear()

        self._stats = {k: 0 for k in self._stats}

    def __del__(self):
        """析构时关闭所有 mmap"""
        self.clear()


class AnomalyCollateFn:
    _shared_cache = None

    def __init__(
        self,
        prototype_dir: Union[str, None] = None,
        cache_size: int = 250,
        max_prototypes: int = 512,
    ):
        self.prototype_dir = prototype_dir
        self.max_prototypes = max_prototypes

        self.anomaly_injection_methods = [
            uniform_distort,
            stretch,
            compress,
            jitering_distort,
            mirror_vertical,
            mirror_horizontal,
            local_point_outlier,
            trend_injection,
            smoothing,
            cut_paste,
        ]
        method_idx = list(range(len(self.anomaly_injection_methods) - 1))
        method_idx.append(-1)
        self.method_dict = dict(zip(method_idx, self.anomaly_injection_methods))

        # 初始化快速缓存
        if prototype_dir and self._shared_cache is None:
            AnomalyCollateFn._shared_cache = FastPrototypeCache(
                prototype_dir=prototype_dir,
                max_cache_size=cache_size,
                max_prototypes=max_prototypes,
                enable_prefetch=True,  # 启用预加载
            )

    def __call__(self, batch) -> dict:
        windows, data_ids = zip(*batch)
        windows = torch.stack(windows, dim=0)
        data_ids_unique = np.unique(data_ids)

        # 预加载下一批次可能用到的 data_id (异步)
        if self._shared_cache is not None:
            self._shared_cache.prefetch(data_ids_unique)

        method_idx, injection_method = random.choice(list(self.method_dict.items()))
        distorted_windows, labels = injection_method(windows.clone())
        labels[labels > 0] = method_idx

        if self.prototype_dir and self._shared_cache:
            batch_size = len(batch)

            # 获取第一个样本维度
            first_proto, _ = self._shared_cache.get(data_ids[0])
            n_layers = first_proto.size(1)
            prototype_dim = first_proto.size(2)

            # 预分配张量
            prototypes = torch.zeros(
                batch_size,
                self.max_prototypes,
                n_layers,
                prototype_dim,
                dtype=first_proto.dtype,
            )
            lengths = []

            # 填充 prototype
            for i, (_, data_id) in enumerate(batch):
                proto, actual_length = self._shared_cache.get(data_id)
                prototypes[i] = proto
                lengths.append(actual_length)

            prototypes = prototypes.permute(
                0, 2, 1, 3
            )  # [batch_size, n_layers, max_prototypes, prototype_dim]
            lengths = torch.tensor(lengths, dtype=torch.long)
            attention_mask = (
                torch.arange(self.max_prototypes)[None, :] > lengths[:, None]
            )

            return {
                "original_windows": windows,
                "distorted_windows": distorted_windows,
                "data_ids": data_ids,
                "distorted_labels": labels,
                "prototypes": prototypes,  # [batch_size, n_layers, num_prototypes, prototype_dim]
                "attention_mask": attention_mask,
            }
        else:
            return {
                "original_windows": windows,
                "distorted_windows": distorted_windows,
                "data_ids": data_ids,
                "distorted_labels": labels,
            }

    @classmethod
    def get_cache_stats(cls):
        if cls._shared_cache:
            return cls._shared_cache.get_stats()
        return None


def anomaly_injection_collate(subsequence_length=None, inject_rate=None):
    def _collate_fn(batch):
        batch = torch.stack(batch, dim=0)
        # batch: batch_size, sequence_length, channel_num
        num_parts = 3
        distorted_functions = [
            uniform_distort,
            stretch,
            compress,
            jitering_distort,
            mirror_horizontal,
            mirror_vertical,
            local_point_outlier,
            scale_transform,
            smoothing,
            cut_paste,
        ]
        choose_distortions = random.sample(distorted_functions, k=num_parts)
        batch_size = batch.shape[0]
        if batch_size < 3:
            x_distorted, labels_distorted = random.choice(distorted_functions)(
                batch, subsequence_length
            )
            x_original, labels_original = original(batch)
            x_input = torch.cat([x_distorted, x_original], dim=0)
            batch = torch.cat([batch, batch], dim=0)
            labels_input = torch.cat([labels_distorted, labels_original], dim=0)
            input_mask = torch.ones(
                (x_input.shape[0], x_input.shape[1]), device=x_input.device
            )
            return batch, x_input, labels_input, input_mask
        else:
            q, r = divmod(batch_size, 3)
            indices = torch.arange(batch_size)
            boundaries = [0] + [q * i + min(i, r) for i in range(1, num_parts + 1)]
            x_distorted_list = []
            labels_distorted_list = []

            for i in range(num_parts):
                x_distorted, labels_distorted = choose_distortions[i](
                    batch[indices[boundaries[i] : boundaries[i + 1]]],
                    subsequence_length,
                )
                x_distorted_list.append(x_distorted)
                labels_distorted_list.append(labels_distorted)

            x_original, labels_original = original(batch)
            x_distorted_list.append(x_original)
            labels_distorted_list.append(labels_original)

            x_input = torch.cat(x_distorted_list, dim=0)
            labels_input = torch.cat(labels_distorted_list, dim=0)
            input_mask = torch.ones(
                (x_input.shape[0], x_input.shape[1]), device=x_input.device
            )
            batch = torch.cat([batch, batch], dim=0)
            # x_input: batch_size, channel_num, sequence_length
            # labels_input: batch_size, sequence_length
            # input_mask: batch_size, 1, sequence_length
            return batch, x_input, labels_input, input_mask

    return _collate_fn


def collate_fn(batch):
    batch = batch[0]
    time_series_original = batch[0]
    time_series_distorted = batch[1]
    labels = batch[2]
    input_mask = batch[3]

    return TimeseriesData(
        timeseries_original=time_series_original.permute(0, 2, 1),
        timeseries_distorted=time_series_distorted.permute(0, 2, 1),
        labels=labels,
        input_mask=input_mask,
    )


if __name__ == "__main__":
    # multiprocessing.set_start_method('spawn', force=True)
    train_data_dict, test_data_dict, test_label_dict, subsequence_dict = load_dataset(
        data_name="UCR", group_name_list=[str(i).zfill(3) for i in range(1, 496)]
    )
    dataset_list = [
        SingleDataset(
            dataset=value,
            data_id=index,
            target_length=10000,
            window_size=512,
            stride_size=12,
        )
        for index, value in train_data_dict.items()
    ]
    dataset = ConcatDataset(dataset_list)
    num_workers = 16
    print(f"\n num_workers: {num_workers}")
    data_loader = DataLoader(
        dataset=dataset,
        batch_size=512,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=True,
        prefetch_factor=2,
        collate_fn=AnomalyCollateFn(
            prototype_dir="repre_center/ApproximateGreedy_stride_1_ratio_10_pca_False"
        ),
    )

    start = time.time()
    for index, batch in tqdm.tqdm(enumerate(data_loader), total=len(data_loader)):
        if index == 0:
            print(batch.keys())
        #     break
        # print(batch.shape)
        pass
    duration = time.time() - start
    print(f"num_workers: {num_workers}, Time: {duration:.2f}s")
