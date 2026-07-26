from toolkit.get_dataset import load_dataset
import numpy as np
from toolkit.result_plot import recon_plot
from toolkit.utils import find_period
import os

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
    trimmed_data = data[:new_length * factor]

    # 重塑为 [new_length, factor, 1]，然后沿着factor维度求平均
    reshaped = trimmed_data.reshape(new_length, factor, 1)
    downsampled = np.mean(reshaped, axis=1)

    return downsampled


groups = ["239", "240", "241"]
train_data_dict, test_data_dict, test_label_dict, subsequence_dict = (
    load_dataset(data_name="UCR", group_name_list=groups))

for group_name in groups:
    # train_data, test_data: [length, 1]
    train_data, test_data, test_label, subsequence_length = (
        train_data_dict[group_name],
        test_data_dict[group_name],
        test_label_dict[group_name],
        subsequence_dict[group_name])

    # 采用滑动平均，将train_data, test_data长度下采样为1/10# python
    train_data = moving_average_downsample(train_data, factor=10)
    test_data  = moving_average_downsample(test_data, factor=10)
    test_label = moving_average_downsample(test_label, factor=10)

    train_data = train_data.squeeze()
    test_data  = test_data.squeeze()
    test_label = test_label.squeeze()

    test_label = (test_label > 0).astype(np.int32)
    # subsequence_length = int(subsequence_length / 10)

    plot_dir = os.path.join("data", "UCR", "new_plot")
    if not os.path.exists(plot_dir):
        os.makedirs(plot_dir)

    np.save(os.path.join(plot_dir, f"{group_name}_{subsequence_length}_train.npy"), train_data)
    np.save(os.path.join(plot_dir, f"{group_name}_{subsequence_length}_test.npy"), test_data)
    np.save(os.path.join(plot_dir, f"{group_name}_{subsequence_length}_test_label.npy"), test_label)

    recon_plot(
        save_path=os.path.join(plot_dir, f"{group_name}.png"),
        figure_width=10,
        figure_length=160,
        gap=subsequence_length * 2,
        train_data=train_data,
        test_data=test_data,
        test_label=test_label
    )




