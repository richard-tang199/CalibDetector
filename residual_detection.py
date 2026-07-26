from dataclasses import asdict
from typing import List, Union, Tuple
import torch
from torch import Tensor
from tqdm import tqdm
from moment.tasks.base import Tasks
from moment.utils.config import Config
from model.uniform_model import UniformAnomalyDetection, MantisAnomalyDetection
from moment.utils.utils import parse_config
import argparse
from argparse import Namespace
from toolkit.get_dataset import load_dataset
from toolkit.utils import get_dataloader
from toolkit.get_anomaly_score import AnomalyScoreCalculator
import numpy as np
from evaluation.evaluator import evaluate
from scipy.ndimage import zoom
from toolkit.result_plot import recon_plot, tsne_plot
from toolkit.tools import Compression
import os
import json
import logging
from datetime import datetime
import math
import matplotlib

matplotlib.use("Agg")

os.environ["HTTP_PROXY"] = "http://127.0.0.1:7890"
os.environ["HTTPS_PROXY"] = "http://127.0.0.1:7890"


class ResidualDetection(Tasks):
    def __init__(self, configs: Namespace, **kwargs):
        super(ResidualDetection, self).__init__(configs, **kwargs)
        self.compressor = Compression(
            compression_method=self.compress_method,
            compression_ratio=self.compress_ratio,
            use_pca=self.use_pca,
            max_center_num=int(getattr(self, "max_center_num", 1024)),
        )
        self._get_dataloader()
        self._setup_logging()
        self._build_model(**kwargs)

    def _build_model(self, **kwargs):
        self.model = UniformAnomalyDetection(
            configs=self.args, choose_layers=self.choose_layers, **kwargs
        )
        # self.model = MantisAnomalyDetection()
        self.model.to(self.device)

    def _setup_logging(self):
        log_dir = "logs"
        if not os.path.exists(log_dir):
            os.makedirs(log_dir)

        self.logger = logging.getLogger(self.__class__.__name__)
        self.logger.setLevel(logging.INFO)
        self.logger.propagate = False

        formatter = logging.Formatter(
            "%(asctime)s %(name)s %(levelname)s %(message)s", datefmt="%m/%d %H:%M:%S"
        )

        file_handler = logging.FileHandler(
            os.path.join(log_dir, f"{datetime.now().strftime('%m%d_%H%M%S')}.log"),
            mode="a",
            encoding="utf-8",
        )
        file_handler.setLevel(logging.INFO)
        file_handler.setFormatter(formatter)

        stream_handler = logging.StreamHandler()
        stream_handler.setLevel(logging.INFO)
        stream_handler.setFormatter(formatter)

        self.logger.addHandler(file_handler)
        self.logger.addHandler(stream_handler)

    def _get_dataset(self):
        if self.dataset_name in ("UCR", "TSB_AD"):
            train_data, test_data, test_label, subsequence_dict = load_dataset(
                data_name=self.dataset_name, group_name_list=self.groups
            )

        elif self.dataset_name == "synthetic":
            train_data, _, _, _ = load_dataset(
                data_name=self.dataset_name, group_name_list=self.groups
            )
            _, test_data, test_label, subsequence_dict = load_dataset(
                data_name="UCR", group_name_list=self.groups[:250]
            )
        else:
            raise ValueError("Invalid dataset name")

        self.train_data_dict = train_data
        self.valid_data_dict = train_data
        self.eval_valid_data_dict = train_data
        self.test_data_dict = test_data
        self.test_label_dict = test_label
        self.subsequence_dict = subsequence_dict

    def _get_dataloader(self):
        self._get_dataset()
        valid_loader_dict = {}
        test_loader_dict = {}
        label_loader_dict = {}
        patch_len_dict = {}

        valid_window_converter_dict = {}
        test_window_converter_dict = {}

        all_keys = self.valid_data_dict.keys() | self.test_data_dict.keys()
        all_keys = sorted(all_keys)
        for group_name in all_keys:
            if group_name in self.valid_data_dict.keys():
                valid_data = self.valid_data_dict[group_name]
                subsequence_length = self.subsequence_dict[group_name]
                if valid_data.shape[0] > 5e4:
                    valid_data = valid_data[int(-5e4) :]

                window_length = (
                    math.ceil(4 * subsequence_length / self.patch_len) * self.patch_len
                )
                if window_length > 512:
                    window_length = 512

                valid_loader, valid_window_converter = get_dataloader(
                    data=valid_data,
                    batch_size=self.val_batch_size,
                    window_length=window_length,
                    test_stride=self.stride,
                )

                valid_loader_dict[group_name] = valid_loader
                valid_window_converter_dict[group_name] = valid_window_converter

            if group_name in self.test_data_dict.keys():
                test_data = self.test_data_dict[group_name]
                test_label = self.test_label_dict[group_name]
                if test_label.ndim == 1:
                    test_label = test_label[:, np.newaxis]

                subsequence_length = self.subsequence_dict[group_name]
                window_length = (
                    math.ceil(4 * subsequence_length / self.patch_len) * self.patch_len
                )
                if window_length > 512:
                    window_length = 512

                patch_len = self.patch_len
                patch_len_dict[group_name] = patch_len

                test_loader, test_window_converter = get_dataloader(
                    data=test_data,
                    batch_size=self.val_batch_size,
                    window_length=window_length,
                    test_stride=patch_len,
                )
                label_loader, _ = get_dataloader(
                    data=test_label,
                    batch_size=self.val_batch_size,
                    window_length=window_length,
                    test_stride=patch_len,
                )

                test_loader_dict[group_name] = test_loader
                label_loader_dict[group_name] = label_loader
                test_window_converter_dict[group_name] = test_window_converter

        self.valid_loader_dict = valid_loader_dict
        self.valid_window_converter_dict = valid_window_converter_dict

        self.test_loader_dict = test_loader_dict
        self.label_loader_dict = label_loader_dict
        self.test_window_converter_dict = test_window_converter_dict
        self.patch_len_dict = patch_len_dict

    def get_memory_bank(self, data_loader) -> torch.Tensor:
        self.model.eval()
        with torch.no_grad():
            memory_all_layers = None
            for (window,) in tqdm(
                data_loader, total=len(data_loader), desc="Get memory bank"
            ):
                # window: [batch_size, n_channels, seq_len]
                window = window.to(self.device).float()
                input_mask = torch.ones(window.shape[0], window.shape[-1]).to(
                    self.device
                )
                # current_batch_layers : [n_layers x batch_size x n_patches x hidden_dim]
                current_batch_layers = (
                    self.model.obtain_embedding(window, input_mask).detach().cpu()
                )

                if memory_all_layers is None:
                    memory_all_layers = current_batch_layers
                else:
                    memory_all_layers = torch.cat(
                        [memory_all_layers, current_batch_layers], dim=1
                    )

        n_layers, batch_size, n_patches, hidden_dim = memory_all_layers.shape
        # memory_all_layers : [n_layers x batch_size * n_patches x hidden_dim]
        memory_all_layers = memory_all_layers.reshape(
            n_layers, batch_size * n_patches, hidden_dim
        )
        return memory_all_layers

    @staticmethod
    def get_residual_features(
        query_features: Union[torch.Tensor, np.ndarray],
        matched_ref_features: Union[torch.Tensor, np.ndarray],
    ) -> Union[torch.Tensor, np.ndarray]:
        """
        :param query_features: [n_layers x batch_size x n_patches x hidden_dim]
        :param matched_ref_features: [n_layers x batch_size x n_patches x hidden_dim]
        :return: [n_layers x batch_size x n_patches x hidden_dim]
        """
        assert (
            query_features.shape == matched_ref_features.shape
        ), "query_features and matched_ref_features must have the same shape"
        return query_features - matched_ref_features

    def get_matched_ref_features(
        self, memory_all_layers: torch.Tensor, query_window
    ) -> tuple[Tensor, Tensor]:
        """
        :param memory_all_layers: [n_layers, batch_size * n_patches, hidden_dim]
        :param query_window: [batch_size, n_channels, seq_len]
        :return: query_features: [n_layers, batch_size, n_patches, hidden_dim]
        matched_ref_features: [n_layers, batch_size, n_patches, hidden_dim]
        """
        self.model.eval()
        with torch.no_grad():
            query_window = query_window.to(self.device).float()
            input_mask = torch.ones(query_window.shape[0], query_window.shape[-1]).to(
                self.device
            )
            # query_features: [n_layers, batch_size, n_patches, hidden_dim]
            query_features = self.model(query_window, input_mask)
            n_layers, batch_size, n_patches, hidden_dim = query_features.shape

            matched_ref_features = None
            for i in range(n_layers):
                # query_features_current_layer: [batch_size * n_patches, hidden_dim]
                query_features_current_layer = query_features[i].reshape(
                    -1, hidden_dim
                )  # [N1, hidden_dim]
                memory_current_layer = memory_all_layers[i]  # [N2, hidden_dim]
                distance_current_layer = torch.cdist(
                    query_features_current_layer, memory_current_layer, p=2
                )  # [N1, N2]
                best_match_index = torch.argmin(distance_current_layer, dim=1)
                matched_ref_features_current_layer = memory_current_layer[
                    best_match_index
                ]
                matched_ref_features_current_layer = (
                    matched_ref_features_current_layer.reshape(
                        batch_size, n_patches, hidden_dim
                    )
                )
                # matched_ref_features_current_layer: [1, batch_size, n_patches, hidden_dim]
                matched_ref_features_current_layer = (
                    matched_ref_features_current_layer.unsqueeze(0)
                )
                matched_ref_features_current_layer = (
                    matched_ref_features_current_layer.detach().cpu().numpy()
                )
                if matched_ref_features is None:
                    matched_ref_features = matched_ref_features_current_layer
                else:
                    # matched_ref_features: [n_layers, batch_size, n_patches, hidden_dim]
                    matched_ref_features = np.concatenate(
                        [matched_ref_features, matched_ref_features_current_layer],
                        axis=0,
                    )

        return query_features, matched_ref_features

    def obtain_prototypes(self, use_groups: List[Union[str, int]] = None):
        # repre_path: "repre/Kmeans/ratio_100_pca_true"

        repre_path = self.repre_path

        if use_groups is None:
            use_groups = self.groups

        if not os.path.exists(repre_path):
            os.makedirs(repre_path, exist_ok=True)

        for current_group in tqdm(
            use_groups,
            total=len(use_groups),
            desc=f"Prototypes for groups",
            position=0,
            leave=True,
        ):
            valid_loader = self.valid_loader_dict[current_group]
            try:
                # memory_all_layers: [n_layers x batch_size * n_patches x hidden_dim]
                memory_all_layers = self.get_memory_bank(valid_loader)
                # prototypes: [n_layers x center_num x hidden_dim]
                prototypes = self.compressor.compress(memory_all_layers)
                torch.save(
                    prototypes,
                    os.path.join(repre_path, f"{current_group}_prototypes.pt"),
                )
                self.logger.info(
                    f"Prototypes saved {current_group} num_prototypes: {prototypes.shape[1]}"
                )
            except Exception as e:
                self.logger.error(f"Prototypes for group {current_group} {e}")

    def obtain_results(
        self,
        use_groups: List[int] = None,
        load_prototype: bool = False,
        embed_layer_list: Tuple[Union[int, str]] = (4, 8, 12, 16, 20, 24),
        agg_method: Union[str, None] = None,
    ):

        embed_layer_list = [int(embed_layer) for embed_layer in embed_layer_list]

        assert set(embed_layer_list) <= set(
            self.choose_layers
        ), "choose_layer_list must be a subset of choose_layers"
        assert agg_method in ["mean", "max", None]

        embed_layer_index = [
            self.choose_layers.index(embed_layer) for embed_layer in embed_layer_list
        ]

        if use_groups is not None:
            # assert use_groups is a subset of self.groups
            assert set(use_groups).issubset(
                set(self.groups)
            ), "use_groups is not a subset of self.groups"
        else:
            use_groups = self.groups

        self.logger.info(f"Processing groups: {use_groups}")

        for current_group in tqdm(
            use_groups, total=len(use_groups), desc="Processing groups"
        ):
            try:
                test_loader = self.test_loader_dict[current_group]
                test_window_converter = self.test_window_converter_dict[current_group]

                # TODO: load pretrained prototypes
                if load_prototype:
                    repre_path = os.path.join(
                        self.repre_dir,
                        f"{self.compress_method}_"
                        f"stride_{self.stride}_"
                        f"ratio_{int(self.compress_ratio)}_"
                        f"pca_{self.use_pca}",
                    )
                    # prototypes: [n_layers, n_prototypes, hidden_dim]
                    prototypes = torch.load(
                        os.path.join(self.repre_path, f"{current_group}_prototypes.pt"),
                        map_location=self.device,
                    )
                else:
                    # obtain valid patch embeddings
                    # valid_all_patch_embeddings: [n_layers, n_prototypes, hidden_dim]
                    valid_loader = self.valid_loader_dict[current_group]
                    prototypes = self.get_memory_bank(valid_loader)
                    prototypes = self.compressor.compress(prototypes)
                    prototypes = prototypes.to(self.device)
                    torch.save(
                        prototypes,
                        os.path.join(
                            self.repre_patch, f"{current_group}_prototypes.pt"
                        ),
                    )
                    self.logger.info(
                        f"Prototypes saved {current_group} num_prototypes: {prototypes.shape[1]}"
                    )

                test_all_window_scores = None
                for (test_window,) in tqdm(
                    test_loader, total=len(test_loader), desc="Get Test"
                ):
                    test_patch_embeddings, matched_ref_patch_embeddings = (
                        self.get_matched_ref_features(
                            memory_all_layers=prototypes, query_window=test_window
                        )
                    )

                    # test_patch_residual_embeddings: [n_layers, batch_size, n_patches, hidden_dim]
                    test_patch_residual_embeddings = self.get_residual_features(
                        query_features=test_patch_embeddings,
                        matched_ref_features=matched_ref_patch_embeddings,
                    )

                    # test_patch_residual_distances: [n_layers, batch_size, n_patches]
                    test_patch_residual_distances = np.linalg.norm(
                        test_patch_residual_embeddings, ord=2, axis=-1
                    )
                    # test_patch_residual_distances: [n_layers, batch_size, win_len]
                    test_patch_residual_distances = zoom(
                        test_patch_residual_distances, (1, 1, self.patch_len), order=1
                    )

                    if agg_method == "mean":
                        # test_patch_residual_distances: [batch_size, win_len]
                        test_patch_residual_distances = (
                            test_patch_residual_distances.mean(axis=0)
                        )
                    elif agg_method == "max":
                        # test_patch_residual_distances: [batch_size, win_len]
                        test_patch_residual_distances = (
                            test_patch_residual_distances.max(axis=0)
                        )
                    elif agg_method is None:
                        # test_patch_residual_distances: [n_layers, batch_size, win_len]
                        test_patch_residual_distances = test_patch_residual_distances[
                            embed_layer_index
                        ]

                    # test_patch_residual_distances: [n_layers, batch_size, win_len, channels]
                    test_patch_residual_distances = np.expand_dims(
                        test_patch_residual_distances, axis=-1
                    )

                    if test_all_window_scores is None:
                        test_all_window_scores = test_patch_residual_distances
                    else:
                        if agg_method is None:
                            # test_patch_residual_distances: [n_layers, num_windows, win_len, channels]
                            test_all_window_scores = np.concatenate(
                                [test_all_window_scores, test_patch_residual_distances],
                                axis=1,
                            )
                        else:
                            # test_patch_residual_distances: [num_windows, win_len, channels]
                            test_all_window_scores = np.concatenate(
                                [test_all_window_scores, test_patch_residual_distances],
                                axis=0,
                            )

                if agg_method is None:
                    for index, choose_layer in enumerate(embed_layer_list):
                        print(f"Processing layer: {choose_layer}")
                        # current_layer_anomaly_scores: [num_windows, win_len, channels]
                        current_layer_anomaly_scores = test_all_window_scores[index]
                        current_layer_anomaly_scores = (
                            test_window_converter.windows_to_sequence(
                                current_layer_anomaly_scores
                            )
                        )
                        current_layer_anomaly_scores[
                            : test_window_converter.pad_length
                        ] = 0
                        self.evaluate(
                            group=current_group,
                            choose_layer=choose_layer,
                            anomaly_scores=current_layer_anomaly_scores,
                            save_score=True,
                            save_figure=True,
                        )
                else:
                    current_layer_anomaly_scores = test_all_window_scores
                    current_layer_anomaly_scores = (
                        test_window_converter.windows_to_sequence(
                            current_layer_anomaly_scores
                        )
                    )
                    current_layer_anomaly_scores[: test_window_converter.pad_length] = 0
                    self.evaluate(
                        group=current_group,
                        choose_layer=agg_method,
                        anomaly_scores=current_layer_anomaly_scores,
                        save_score=True,
                        save_figure=True,
                    )

                self.logger.info("Finished processing group: {}".format(current_group))
            except Exception as e:
                self.logger.error(f"group: {current_group} error: {e}")

    def obtain_tsne_plot(
        self,
        load_prototype: bool = False,
        tsne_groups: Tuple[Union[int, str]] = (
            "001",
            "004",
            "005",
            "011",
            "013",
            "015",
        ),
    ):

        initial_embeddings_dict = {}
        residual_embeddings_dict = {}
        test_patch_label_dict = {}

        for current_group in tqdm(
            tsne_groups, total=len(tsne_groups), desc="Tsne groups"
        ):
            test_loader = self.test_loader_dict[current_group]
            label_loader = self.label_loader_dict[current_group]

            if load_prototype:
                repre_path = os.path.join(
                    self.repre_dir,
                    f"{self.compress_method}_"
                    f"stride_{self.stride}_"
                    f"ratio_{int(self.compress_ratio)}_"
                    f"pca_{self.use_pca}",
                )
                prototypes = torch.load(
                    os.path.join(repre_path, f"{current_group}_prototypes.pt"),
                    map_location=self.device,
                )
            else:
                valid_loader = self.valid_loader_dict[current_group]
                prototypes = self.get_memory_bank(valid_loader)

            test_all_patch_embeddings = None
            test_all_patch_residual_embeddings = None
            test_all_patch_labels = None

            for (test_window,), (label_window,) in tqdm(
                zip(test_loader, label_loader),
                total=len(test_loader),
                desc="Current Tsne Dataset",
            ):
                # label_window: [batch_size, channels, window_length]
                label_window = label_window.squeeze(dim=1).unfold(
                    dimension=-1, size=self.patch_len, step=self.patch_len
                )  # [batch_size, n_patches, patch_size]
                label_window = (
                    label_window.sum(dim=-1) > 0
                ).float()  # [batch_size, n_patches]

                # test_patch_embeddings: [n_layers, batch_size, n_patches, hidden_dim]
                test_patch_embeddings, matched_ref_patch_embeddings = (
                    self.get_matched_ref_features(
                        memory_all_layers=prototypes, query_window=test_window
                    )
                )

                # test_patch_residual_embeddings: [n_layers, batch_size, n_patches, hidden_dim]
                test_patch_residual_embeddings = self.get_residual_features(
                    query_features=test_patch_embeddings,
                    matched_ref_features=matched_ref_patch_embeddings,
                )

                test_patch_embeddings = test_patch_embeddings.detach().cpu().numpy()
                test_patch_residual_embeddings = (
                    test_patch_residual_embeddings.detach().cpu().numpy()
                )
                label_window = label_window.detach().cpu().numpy()

                if test_all_patch_embeddings is None:
                    test_all_patch_embeddings = test_patch_embeddings
                    test_all_patch_residual_embeddings = test_patch_residual_embeddings
                    test_all_patch_labels = label_window
                else:
                    # test_all_patch_embeddings: [n_layers, batch_size, n_patches, hidden_dim]
                    test_all_patch_embeddings = np.concatenate(
                        [test_all_patch_embeddings, test_patch_embeddings], axis=1
                    )
                    test_all_patch_residual_embeddings = np.concatenate(
                        [
                            test_all_patch_residual_embeddings,
                            test_patch_residual_embeddings,
                        ],
                        axis=1,
                    )
                    test_all_patch_labels = np.concatenate(
                        [test_all_patch_labels, label_window], axis=0
                    )

            initial_embeddings_dict[current_group] = test_all_patch_embeddings
            residual_embeddings_dict[current_group] = test_all_patch_residual_embeddings
            test_patch_label_dict[current_group] = test_all_patch_labels

        for i, layer in enumerate(self.choose_layers):
            print(f"Plotting layer {layer} t-SNE")
            initial_embeddings_current_layer = {
                key: value[i] for key, value in initial_embeddings_dict.items()
            }
            residual_embeddings_current_layer = {
                key: value[i] for key, value in residual_embeddings_dict.items()
            }
            save_path = os.path.join(self.result_dir, "tsne", f"embed_{layer}")

            tsne_plot(
                initial_feature_dict=initial_embeddings_current_layer,
                residual_feature_dict=residual_embeddings_current_layer,
                test_label_dict=test_patch_label_dict,
                save_type="png",
                save_dir=save_path,
            )

    def evaluate(
        self,
        group,
        choose_layer,
        anomaly_scores,
        save_score=True,
        save_figure=True,
        inference_time=None,
        prototype_prepare_time=None,
        eval_subsequence_dict=None,
    ):
        train_data = self.eval_valid_data_dict[group]
        test_data = self.test_data_dict[group]
        test_label = self.test_label_dict[group]

        subsequence_dict = (
            self.subsequence_dict
            if eval_subsequence_dict is None
            else eval_subsequence_dict
        )
        subsequence = subsequence_dict[group]
        result_dir = self.result_dir

        anomaly_score_calculator = AnomalyScoreCalculator(
            mode="error",
            if_normalize=False,
            average_window=subsequence if self.eval_dataset == "UCR" else None,
            add_average=True,
        )
        anomaly_score_smoothed = anomaly_score_calculator.calculate_anomaly_score(
            raw_train_data=np.zeros_like(anomaly_scores),
            raw_test_data=np.zeros_like(anomaly_scores),
            recon_train_data=np.zeros_like(anomaly_scores),
            recon_test_data=anomaly_scores,
        )
        anomaly_score_smoothed = anomaly_score_smoothed.test_score_all
        # anomaly_score_smoothed = np.squeeze(anomaly_scores)

        eval_result = evaluate(
            ground_truth=test_label,
            anomaly_scores=anomaly_score_smoothed,
            subsequence=subsequence,
            use_ucr=True if self.eval_dataset == "UCR" else False,
            mode="test",
        )

        if inference_time is not None:
            eval_result.test_duration = inference_time
        if prototype_prepare_time is not None:
            eval_result.train_duration = prototype_prepare_time

        result_dir = os.path.join(result_dir, f"embed_or_epoch_{choose_layer}")
        if not os.path.exists(result_dir):
            os.makedirs(result_dir, exist_ok=True)

        eval_dir = os.path.join(result_dir, "result")
        if not os.path.exists(eval_dir):
            os.makedirs(eval_dir, exist_ok=True)

        with open(
            os.path.join(eval_dir, f"{group}_result.json"), "w", encoding="utf-8"
        ) as f:
            json.dump(asdict(eval_result), f, indent=4)

        if save_score:
            score_dir = os.path.join(result_dir, "score")
            if not os.path.exists(score_dir):
                os.makedirs(score_dir, exist_ok=True)
            np.save(
                os.path.join(score_dir, f"{group}_score.npy"), anomaly_score_smoothed
            )

        if save_figure:
            figure_dir = os.path.join(result_dir, "figure")
            if not os.path.exists(figure_dir):
                os.makedirs(figure_dir, exist_ok=True)
            recon_plot(
                save_path=os.path.join(figure_dir, f"{group}_score.png"),
                gap=512,
                figure_width=10,
                figure_length=120,
                train_data=train_data,
                test_data=test_data,
                test_label=test_label,
                test_anomaly_score=anomaly_score_smoothed,
            )

        return eval_result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config_path",
        type=str,
        default="configs/pretraining/pretrain_anomaly.yaml",
        help="Path to config file",
    )
    parser.add_argument("--device", type=int, default=0, help="GPU ID to use")
    parser.add_argument("--dataset_name", type=str, default="UCR", help="Dataset name")
    parser.add_argument(
        "--groups",
        type=str,
        nargs="+",
        help="groups to use",
        default=["001", "004", "005", "011", "013", "015"],
    )
    parser.add_argument(
        "--window_multiple", type=int, default=4, help="window multiple of period"
    )
    parser.add_argument(
        "--choose_layers", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6]
    )
    parser.add_argument(
        "--embedding_layer", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6]
    )
    parser.add_argument("--agg_method", type=str, default=None, help="agg_method")
    parser.add_argument("--prepare", action="store_true", help="prepare")
    parser.add_argument(
        "--compress_method",
        type=str,
        default="ApproximateGreedy",
        help="compression_method",
    )
    parser.add_argument(
        "--compress_ratio", type=int, default=10, help="compression_ratio"
    )
    parser.add_argument("--use_pca", type=bool, default=False, help="use_pca")
    parser.add_argument("--repre_dir", type=str, default="repre", help="repre_dir")
    parser.add_argument("--patch_len", type=int, default=8, help="patch_len")

    args = parser.parse_args()
    args.groups = [str(i).zfill(3) for i in range(1, 251)]
    args_dict = vars(args)
    configs = Config(args.config_path).parse()
    configs.update(args_dict)
    configs = parse_config(configs)
    # init trainer
    trainer = ResidualDetection(configs, result_dir="results")

    if args.prepare:
        trainer.obtain_prototypes(use_groups=args.groups)

    trainer.obtain_tsne_plot(tsne_groups=("001", "004", "005", "011", "013"))

    trainer.obtain_results(
        use_groups=args.groups,
        load_prototype=True,
        embed_layer_list=[16],
        agg_method=None,
    )
