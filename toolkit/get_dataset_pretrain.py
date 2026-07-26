# -*-coding:utf-8-*-
import os
import pandas as pd
import tqdm
import time
import torch
from typing import Tuple, Union
import numpy as np
from torch.utils.data import Dataset
from toolkit.dynamic_patch import WaveletAdaptivePatching, UniformPatching
from toolkit.resample import batch_interp_1d_catmull, batch_interp_1d_linear
from typing import List
from torch.utils.data import DataLoader, ConcatDataset

def load_dataset(data_name: str, group_name_list: list[str]) -> Tuple[dict, dict, dict,  dict]:
    """
    Load dataset from the given data_name and group_name.
    :param group_name_list:
    :param data_name: UCR
    :param group_name_list: [1, 2, ..., 250]
    :return: train_data, test_data, test_label, subsequence_list
    """
    if data_name == 'UCR':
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

        train_data_list = [np.load(os.path.join(data_path, "train", file)) for file in train_data_list]
        test_data_list = [np.load(os.path.join(data_path, "test", file)) for file in test_data_list]

        test_label = [np.load(os.path.join(data_path, "label", file)) for file in test_label_list]
        test_label = {group_name: label for group_name, label in zip(group_name_list, test_label)}

        train_data = [np.expand_dims(data, axis=1) if len(data.shape) == 1 else data for data in train_data_list]
        train_data = {group_name: train_data_value for group_name, train_data_value in zip(group_name_list, train_data)}

        test_data = [np.expand_dims(data, axis=1) if len(data.shape) == 1 else data for data in test_data_list]
        test_data = {group_name: test_data_value for group_name, test_data_value in zip(group_name_list, test_data)}

        subsequence_list = pd.read_csv("data/UCR/all_period.csv")
        subsequence_list.sort_values(by="file_name", inplace=True)
        subsequence_list = subsequence_list['period']
        subsequence_dict = {i: subsequence_list[int(i)-1] for i in group_name_list}

        return train_data, test_data, test_label, subsequence_dict

    elif data_name == 'synthetic':
        data_dir = "data/generated_data/data"
        data_files = os.listdir(data_dir)
        data_files = sorted(data_files)
        data_files = [data_files[int(i)] for i in group_name_list]
        data_list = [np.load(os.path.join(data_dir, file))[:, np.newaxis] for file in data_files]
        train_data_list = [data[:len(data)//2] for data in data_list]
        test_data_list = [data[len(data)//2:] for data in data_list]
        test_label = [np.zeros(len(data)) for data in test_data_list]
        subsequence_list = [int(os.path.splitext(file_name)[0].split('_')[1]) for file_name in data_files]

        train_data_dict = dict(zip(group_name_list, train_data_list))
        test_data_dict = dict(zip(group_name_list, test_data_list))
        test_label_dict = dict(zip(group_name_list, test_label))
        subsequence_dict = dict(zip(group_name_list, subsequence_list))

        return train_data_dict, test_data_dict, test_label_dict, subsequence_dict
    else:
        raise ValueError("Invalid data_name")

class SingleDataset(Dataset):
    def __init__(self, dataset, window_size, stride_size,
                 data_id: Union[int, None] = None, target_length: Union[int, None] = None):
        # dataset: sequence_length, channel_num
        if isinstance(dataset, np.ndarray):
            self.dataset = torch.from_numpy(dataset).float()
        else:
            self.dataset = dataset

        self.window_size = window_size
        self.stride_size = stride_size
        self.data_id = data_id
        self.real_length = max((self.dataset.shape[0] - self.window_size) // self.stride_size + 1, 0)
        self.real_length = int(self.real_length)
        self.target_length = target_length

    def __len__(self):
        return self.target_length if self.target_length is not None else self.real_length

    def __getitem__(self, index):
        # 使用取模运算，使得索引在 0 到 real_len-1 之间循环
        index = index % self.real_length
        start = index * self.stride_size
        end = start + self.window_size
        if end > self.dataset.shape[0]:
            start = self.dataset.shape[0] - self.window_size
            end = self.dataset.shape[0]

        window = self.dataset[start:end]
        return window, self.data_id

class SingleDatasetDynamic(SingleDataset):
    def __init__(self, dataset, window_size, stride_size, target_patch_size=16,
                 patching_mode: str = "dynamic", data_id: Union[int, None] = None, target_length: Union[int, None] = None):
        # dataset: sequence_length, channel_num
        super().__init__(dataset, window_size, stride_size, data_id, target_length)
        self.dataset = np.squeeze(dataset, axis=1)
        self.patching_mode = patching_mode

        if patching_mode == "dynamic":
            self.fap = WaveletAdaptivePatching(
                wavelet='db4',
                level=4,
                gamma=1,
                L_min=4,
                L_avg=target_patch_size,
                L_max=64,
                alpha=0.5,  # balanced: info-equality + intra homogeneity
                diff_blend=0.5,  # 50% change-point signal blended into density
                use_numba=True,
            )
        elif patching_mode == "uniform":
            self.fap = UniformPatching(patch_size=target_patch_size, drop_last=True)

    def __getitem__(self, index):
        """
        :param index:
        :return: patches: list of n patches, patch_lengths, data_id
        """
        window, data_id = super().__getitem__(index)
        patches, patch_lengths, boundaries = self.fap.get_patches(window)
        return patches, patch_lengths, data_id


class PretrainCollateFn:
    def __init__(self, target_patch_len: int):
        self.target_patch_len = target_patch_len

    # ------------------------------------------------------------------ #
    #  pad_sequence                                                        #
    #  输入: resampled_patch_list —— List[np.ndarray of shape (n_i, L)]   #
    #        由 resample() 直接产出，无需再调用 np.stack                   #
    # ------------------------------------------------------------------ #
    def pad_sequence(
            self,
            resampled_list: List[np.ndarray],  # List[(n_i, target_len)]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns
        -------
        patches_tensor      : (B, max_patches, target_len)  float32
        src_key_padding_mask: (B, max_patches)              bool  True=padding
        num_patches         : (B,)                          int64
        """
        num_patches = torch.tensor([a.shape[0] for a in resampled_list], dtype=torch.long)
        max_p = int(num_patches.max().item())
        B = len(resampled_list)

        # 一次性分配，直接 slice 写入，零额外 Python 循环开销
        out = np.zeros((B, max_p, self.target_patch_len), dtype=np.float32)
        for i, arr in enumerate(resampled_list):  # arr: (n_i, target_len)
            n = arr.shape[0]
            out[i, :n] = arr  # 单次 slice 赋值

        patches_tensor = torch.from_numpy(out)  # 零拷贝（numpy → torch 共享内存）
        src_key_padding_mask = (
                torch.arange(max_p)[None, :] >= num_patches[:, None]
        )
        return patches_tensor, src_key_padding_mask, num_patches

    def resample(
            self,
            patch_list: List[List[np.ndarray]],
    ) -> List[np.ndarray]:
        """
        Args
        ----
        patch_list: [B, [n_patches_i, patch_len_ij]]

        Returns
        -------
        resampled_list: List[np.ndarray (n_i, target_len)]  —— float64
        """
        window_patch_counts = [len(w) for w in patch_list]
        total_patches = sum(window_patch_counts)

        # ── Step 1: 一次性展平，记录 start + length ──────────────────────
        # 用预分配 + 手动写入代替 np.concatenate，避免全量中间拷贝
        total_points = sum(len(p) for w in patch_list for p in w)
        all_patches_data = np.empty(total_points, dtype=np.float64)
        all_patches_starts = np.empty(total_patches, dtype=np.int64)
        all_patches_lengths = np.empty(total_patches, dtype=np.int64)

        ptr_data = 0
        ptr_patch = 0
        for window_patches in patch_list:
            for patch in window_patches:
                p = np.asarray(patch, dtype=np.float64)
                plen = len(p)
                all_patches_data[ptr_data: ptr_data + plen] = p
                all_patches_starts[ptr_patch] = ptr_data
                all_patches_lengths[ptr_patch] = plen
                ptr_data += plen
                ptr_patch += 1

        # ── Step 2: Numba 并行批量插值 ────────────────────────────────────
        x_new = np.linspace(0.0, 1.0, self.target_patch_len, dtype=np.float64)
        result = batch_interp_1d_catmull(  # (total_patches, target_len)
            all_patches_data,
            all_patches_starts,
            all_patches_lengths,
            self.target_patch_len,
            x_new,
        )

        # ── Step 3: 按窗口切分 —— 返回 List[ndarray(n_i, target_len)] ────
        # 直接 slice result（零拷贝视图），无需 list-comprehension 逐元素取
        resampled_list = []
        idx = 0
        for count in window_patch_counts:
            resampled_list.append(result[idx: idx + count])  # ndarray view
            idx += count

        return resampled_list  # List[(n_i, target_len)]

    # ------------------------------------------------------------------ #
    #  _build_length_tensor                                               #
    #  独立处理 patch_lengths，不再滥用 pad_sequence（语义更清晰）        #
    # ------------------------------------------------------------------ #
    @staticmethod
    def _build_length_tensor(
            patch_length_list,  # [B, [n_i, [1]]]  来自 Dataset
            max_patches: int,
    ) -> torch.Tensor:
        """
        Returns
        -------
        padded_lengths: (B, max_patches, 1)  float32，padding 位填 0
        """
        B = len(patch_length_list)
        out = torch.zeros(B, max_patches, 1, dtype=torch.float32)
        for i, window_lengths in enumerate(patch_length_list):
            # window_lengths: [[l0], [l1], ...]  —— 每个元素是长度为 1 的 list
            lens = torch.tensor(
                [l[0] for l in window_lengths], dtype=torch.float32
            )
            out[i, : len(lens), 0] = lens
        return out

    def __call__(self, batch):
        patch_list, patch_length_list, data_id_list = zip(*batch)
        patch_list = [list(w) for w in patch_list]  # tuple → list（可变）

        # ── 1. 插值重采样 → List[(n_i, target_len)] ──────────────────────
        resampled_list = self.resample(patch_list)

        # ── 2. Padding → (B, max_p, target_len) ──────────────────────────
        padded_patches, src_key_padding_mask, num_patches = self.pad_sequence(
            resampled_list
        )

        # ── 3. Patch 长度 tensor（独立路径，语义明确）─────────────────────
        max_p = int(num_patches.max().item())
        padded_patch_lengths = self._build_length_tensor(patch_length_list, max_p)

        return {
            "x": padded_patches,  # (B, max_p, target_len)
            "src_key_padding_mask": src_key_padding_mask,  # (B, max_p)  True=pad
            "n_patches_per_window": num_patches,  # (B,)
            "padded_patch_lengths": padded_patch_lengths,  # (B, max_p, 1)
            "data_id": data_id_list,
        }


if __name__ == "__main__":
    train_data_dict, _, _, _ = load_dataset(
        data_name="UCR",
        group_name_list=[str(i).zfill(3) for i in range(1, 251)]
    )

    dataset_list = [
        SingleDatasetDynamic(
            dataset=value,
            data_id=int(key),
            target_length=10000,
            window_size=512,
            stride_size=12
        )
        for key, value in train_data_dict.items()
    ]

    dataset = ConcatDataset(dataset_list)

    num_workers = 8
    data_loader = DataLoader(
        dataset,
        batch_size=1024,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=PretrainCollateFn(target_patch_len=16),
        multiprocessing_context='forkserver',  # ← 关键
        persistent_workers=True,  # ← 避免反复重建 worker
    )

    start = time.time()
    for i, batch in tqdm.tqdm(enumerate(data_loader), total=len(data_loader)):
        if i == 0:
            print(batch.keys())
        # if i == 50:
        #     break
    duration = time.time() - start
    per_sample_time = duration / len(data_loader)
    print(f"num_workers: {num_workers}, Time: {duration:.2f}s, Per sample time: {per_sample_time:.4f}s")