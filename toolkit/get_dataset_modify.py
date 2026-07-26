# -*-coding:utf-8-*-
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
from torch.utils.data import Dataset
import tqdm
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler
from toolkit.tools import *
import os
import datasets
from toolkit.anomaly_injection import *
from toolkit.tools import get_segments
import random
from dataclasses import dataclass
from torch.nn.utils.rnn import pad_sequence
import time

@dataclass
class TimeseriesData:
    timeseries_original: torch.Tensor = None
    timeseries_distorted: torch.Tensor = None
    labels: torch.Tensor = None
    input_mask: torch.Tensor = None
    window_length: torch.Tensor = None


def load_dataset(data_name: str, group_name: list[int:str]):
    """
    Load dataset from the given data_name and group_name.
    :param data_name: UCR
    :param group_name: 1, 2, ..., 250
    :return: train_data, test_data, test_label, subsequence_list
    """
    if data_name == 'UCR':
        group_name = [int(i) - 1 for i in group_name]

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
        train_data = [np.expand_dims(data, axis=1) for data in train_data_list]
        test_data = [np.expand_dims(data, axis=1) for data in test_data_list]
        subsequence_list = pd.read_csv("data/UCR/all_period.csv")
        subsequence_list.sort_values(by="file_name", inplace=True)
        subsequence_list = subsequence_list['period'].tolist()
        subsequence_list = [subsequence_list[i] for i in group_name]
        return train_data, test_data, test_label, subsequence_list
    elif data_name == 'UTSD':
        subset_name = group_name[0]
        dataset = datasets.load_dataset('data/UTSD', subset_name, split='train')
        train_data = [np.array(item['target']) for item in dataset if len(item['target']) > 1000]
        return train_data, None, None, None
    elif data_name == "synthetic":
        data_path = "data//generated_data//data"
        subset_name = os.listdir(data_path)
        subset_name.sort()
        train_data = [np.load(os.path.join(data_path, file)) for file in subset_name]
        return train_data, None, None, None
    else:
        raise ValueError("Invalid data_name")

class LoopingLoader:
    def __init__(self, dataloader):
        self.dataloader = dataloader

    def __iter__(self):
        while True:
            for data in self.dataloader:
                yield data


class SingleDataset(Dataset):
    def __init__(self, dataset, patch_length, window_multiple):
        series_length = dataset.shape[0]
        # scaler = StandardScaler()
        # self.dataset = scaler.fit_transform(dataset)
        self.dataset = dataset
        period = find_length(self.dataset)

        if series_length <= window_multiple * period:
            period = series_length // window_multiple

        # if series_length < 1000:
        #     self.stride_size = 1
        # elif 1000< series_length < 10000:
        #     self.stride_size = 5
        if series_length < 1e4:
            self.stride_size = period // window_multiple
        if 1e4 <= series_length < 1e5:
            self.stride_size = period
        else:
            self.stride_size = window_multiple * period

        window_size = window_multiple * period
        self.period = period
        self.window_size = (window_size // patch_length) * patch_length

    def __len__(self):
        return max((self.dataset.shape[0] - self.window_size) // self.stride_size + 1 , 0)

    def __getitem__(self, idx):
        start_idx = idx * self.stride_size
        end_idx = start_idx + self.window_size
        if end_idx > self.dataset.shape[0]:
            start_idx = self.dataset.shape[0] - self.window_size
        window = self.dataset[start_idx:end_idx]
        window = torch.tensor(window, dtype=torch.float64)
        input_mask = torch.ones_like(window).squeeze()
        distorted_functions = [uniform_distort, stretch, compress,
                              jitering_distort, mirror_horizontal, mirror_vertical,
                              scale_transform, smoothing, cut_paste]
        choose_index = random.randint(0, len(distorted_functions)-1)
        distorted_function_choice = distorted_functions[choose_index]
        # distorted_function_choice = random.choice(distorted_functions)
        window_distorted, label_distorted = distorted_function_choice(window.unsqueeze(0), self.period)
        label_distorted[label_distorted == 1] = choose_index + 1
        return window, window_distorted.squeeze(0), label_distorted.squeeze(0), input_mask, distorted_function_choice.__name__

    def plot_window(self, idx):
        window, window_distorted, label_distorted, input_mask, distorted_function_name = self.__getitem__(idx)
        anomaly_segments = get_segments(label_distorted.squeeze().numpy())
        plt.title(f"Distorted function: {distorted_function_name}", fontsize=16)
        plt.plot(window.numpy(), label='original', color='blue')
        plt.plot(window_distorted.numpy(), label='distorted', color="red")
        for segment in anomaly_segments:
            plt.axvspan(segment[0], segment[1], alpha=0.3, color='red')
        plt.legend()
        plt.show()
        plt.savefig(f"test_{idx}.png")
        plt.close()


class MultipleDataset(Dataset):
    def __init__(self, *datasets, **kwargs):
        '''
        :param datasets:  list[np.ndarray: length, dimension]
        :param kwargs:
        '''
        self.patch_length = kwargs['patch_length']
        window_multiple = kwargs["window_multiple"]
        self.datasets = [SingleDataset(dataset, self.patch_length, window_multiple) for dataset in tqdm.tqdm(datasets)]

    def __len__(self):
        return len(self.datasets)

    def __getitem__(self, idx):
        choose_dataset = self.datasets[idx]
        choose_index = random.randint(0, len(choose_dataset))
        return self.datasets[idx][choose_index]

def collate_fn(batch):

    # if sampling_type == "interpolate":
    #     timeseries = interpolate_timeseries(timeseries, seq_len)
    # elif sampling_type == "pad" and direction == "forward":
    #     timeseries = np.pad(timeseries, (0, seq_len - timeseries_len), **kwargs)
    #     input_mask[timeseries_len:] = 0
    # elif sampling_type == "pad" and direction == "backward":
    #     timeseries = np.pad(timeseries, (seq_len - timeseries_len, 0), **kwargs)
    #     input_mask[: seq_len - timeseries_len] = 0


    windows = [item[0] for item in batch]
    # windows_length = torch.tensor([item[0].shape[0] for item in batch])
    windows_distorted = [item[1] for item in batch]
    labels_distorted = [item[2] for item in batch]
    input_masks = [item[3] for item in batch]

    windows = pad_sequence(windows, batch_first=True, padding_value=0)
    labels_original = torch.zeros(windows.shape[0], windows.shape[1])

    windows_distorted = pad_sequence(windows_distorted, batch_first=True, padding_value=0)
    windows_distorted = torch.cat([windows, windows_distorted], dim=0)

    labels_distorted = pad_sequence(labels_distorted, batch_first=True, padding_value=0)
    labels_distorted = torch.cat([labels_original, labels_distorted], dim=0)

    input_masks.extend(input_masks)
    input_masks = pad_sequence(input_masks, batch_first=True, padding_value=0)

    random_permute_indices = torch.randperm(windows_distorted.shape[0])
    # random_permute_indices = random_permute_indices[:windows.shape[0]]

    windows_all = torch.cat([windows, windows], dim=0)
    windows_all = windows_all[random_permute_indices]
    windows_distorted = windows_distorted[random_permute_indices]
    labels_distorted = labels_distorted[random_permute_indices]
    input_masks = input_masks[random_permute_indices]

    # windows_length = torch.cat([windows_length, windows_length], dim=0)
    # windows_length = windows_length[random_permute_indices]


    return TimeseriesData(
        timeseries_original=windows_all.permute(0, 2, 1),
        timeseries_distorted=windows_distorted.permute(0, 2, 1),
        labels=labels_distorted,
        input_mask=input_masks,
        # window_length=windows_length
    )


if __name__ == '__main__':
    # x = np.linspace(0, 8 * np.pi, 2048)
    # y_cos = np.cos(x)
    # y_cos = np.expand_dims(y_cos, axis=1)
    # x = np.linspace(0, 4 * np.pi, 1024)
    # y_sin = np.sin(x)
    # y_sin = np.expand_dims(y_sin, axis=1)
    # train_data = [y_cos, y_sin]
    # train_data = [np.random.rand(np.random.randint(10000, 200000), 1) for _ in range(10000)]
    train_data, test_data, test_label, subsequence_list = load_dataset(data_name="UCR", group_name=list(range(1, 251)))
    dataset = MultipleDataset(*train_data, patch_length=8, window_multiple=8)
    single_dataset = dataset.datasets[0]
    single_dataset.plot_window(0)

    dataloader = DataLoader(dataset, batch_size=250, shuffle=False, collate_fn=collate_fn, num_workers=0, pin_memory=True, drop_last=False)
    start_time = time.time()
    for epoch in tqdm.trange(100):
        for i, data in enumerate(tqdm.tqdm(dataloader)):
            # print(data.timeseries_original.shape, data.timeseries_distorted.shape, data.labels.shape, data.input_mask.shape)
            pass
    print("Time used:", time.time() - start_time)