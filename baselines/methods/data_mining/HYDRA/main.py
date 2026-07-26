import pandas as pd
import torch
import random, argparse
from sklearn.preprocessing import MinMaxScaler
from pathlib import Path
import sys
from . import HYDRA_loader as loader

ROOT = Path(__file__).resolve().parents[1]
TSB_PARENT = "TSB-AD"
sys.path.insert(0, str(TSB_PARENT))
print(sys.path)
from TSB_AD.evaluation.metrics import get_metrics
from TSB_AD.utils.slidingWindows import find_length_rank
from TSB_AD.model_wrapper import *
from TSB_AD.HP_list import Optimal_Uni_algo_HP_dict

# seeding
seed = 2024
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
np.random.seed(seed)
random.seed(seed)
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True

print("CUDA Available: ", torch.cuda.is_available())
print("cuDNN Version: ", torch.backends.cudnn.version())


if __name__ == "__main__":

    ## ArgumentParser
    parser = argparse.ArgumentParser(description="Running TSB-AD")
    parser.add_argument(
        "--filename", type=str, default="001_NAB_id_1_Facility_tr_1007_1st_2014.csv"
    )
    parser.add_argument(
        "--data_direc", type=str, default=sys.path[0] + "/Datasets/TSB-AD-U/"
    )
    parser.add_argument("--save", type=bool, default=False)
    args = parser.parse_args()

    df = pd.read_csv(args.data_direc + args.filename).dropna()
    data = df.iloc[:, 0:-1].values.astype(float)
    label = df["Label"].astype(int).to_numpy()

    if data.shape[1] == 1:
        slidingWindow = find_length_rank(data, rank=1)
    else:
        slidingWindow = 64
    train_index = args.filename.split(".")[0].split("_")[-3]
    data_train = data[: int(train_index), :]

    def run_HYDRA(data, winsize=30):
        model = loader.HYDRA(winsize, mode="approx")
        model.compress_and_score_multi(data)
        ens_score, _ = model.ensemble_maxpool_windows()
        return ens_score.ravel()

    output = run_HYDRA(data, 64)

    if isinstance(output, np.ndarray):
        output = (
            MinMaxScaler(feature_range=(0, 1))
            .fit_transform(output.reshape(-1, 1))
            .ravel()
        )
        evaluation_result = get_metrics(
            output,
            label,
            slidingWindow=slidingWindow,
            pred=output > (np.mean(output) + 3 * np.std(output)),
        )
        print("Evaluation Result: ", evaluation_result)
    else:
        print(f"At {args.filename}: " + output)
