import os
import torch
import numpy as np
from tqdm import tqdm
from torch import Tensor
from typing import List, Union, Tuple
from argparse import Namespace
import hydra
import wandb
from omegaconf import DictConfig, OmegaConf
from residual_detection import ResidualDetection
from moment.utils.config import Config
from moment.utils.utils import parse_config

# 仅在需要时设置代理
def setup_proxy_for_wandb():
    os.environ['HTTP_PROXY'] = "http://127.0.0.1:7890"
    os.environ['HTTPS_PROXY'] = "http://127.0.0.1:7890"

def clear_proxy():
    if 'HTTP_PROXY' in os.environ:
        del os.environ['HTTP_PROXY']
    if 'HTTPS_PROXY' in os.environ:
        del os.environ['HTTPS_PROXY']

class ResidualDetectionCenter(ResidualDetection):
    def __init__(self, configs: Namespace, **kwargs):
        super().__init__(configs, **kwargs)

    def get_memory_bank(self, data_loader) -> torch.Tensor:
        self.model.eval()
        with torch.no_grad():
            memory_all_layers = None
            for (window,) in tqdm(data_loader, total=len(data_loader),
                                  desc="Get memory for batches", position=1, leave=False):
                window = window.to(self.device).float()
                input_mask = torch.ones(window.shape[0], window.shape[-1]).to(self.device)
                current_batch_layers = self.model(window, input_mask)
                current_batch_layers = current_batch_layers[:, :, self.feature_index, :]

                if memory_all_layers is None:
                    memory_all_layers = current_batch_layers
                else:
                    memory_all_layers = torch.cat([memory_all_layers, current_batch_layers], dim=1)
        return memory_all_layers

    def get_matched_ref_features(self, memory_all_layers: torch.Tensor, query_window) -> tuple[Tensor, Tensor]:
        self.model.eval()
        with torch.no_grad():
            query_window = query_window.to(self.device).float()
            input_mask = torch.ones(query_window.shape[0], query_window.shape[-1]).to(self.device)
            query_features = self.model(query_window, input_mask)
            _, _, self.n_patches, _ = query_features.shape
            query_features = query_features[:, :, self.feature_index, :]
            n_layers, batch_size, hidden_dim = query_features.shape

            matched_ref_features = None
            for i in range(n_layers):
                query_features_current_layer = query_features[i]
                memory_current_layer = memory_all_layers[i]
                distance_current_layer = torch.cdist(query_features_current_layer, memory_current_layer, p=2)
                best_match_index = torch.argmin(distance_current_layer, dim=1)
                matched_ref_features_current_layer = memory_current_layer[best_match_index]
                matched_ref_features_current_layer = matched_ref_features_current_layer.unsqueeze(0)
                matched_ref_features_current_layer = matched_ref_features_current_layer.detach().cpu().numpy()

                if matched_ref_features is None:
                    matched_ref_features = matched_ref_features_current_layer
                else:
                    matched_ref_features = np.concatenate([matched_ref_features, matched_ref_features_current_layer],
                                                          axis=0)

        return query_features.detach().cpu().numpy(), matched_ref_features

    def obtain_results(self, use_groups: List[int] = None, load_prototype: bool = False,
                       embed_layer_list: Tuple[Union[int, str]] = (4, 8, 12, 16, 20, 24),
                       agg_method: Union[str, None] = None):

        embed_layer_list = [int(embed_layer) for embed_layer in embed_layer_list]
        assert set(embed_layer_list) <= set(self.choose_layers), "choose_layer_list must be a subset of choose_layers"
        assert agg_method in ['mean', 'max', None]

        embed_layer_index = [self.choose_layers.index(embed_layer) for embed_layer in embed_layer_list]

        if use_groups is None:
            use_groups = self.groups

        self.logger.info(f"Testing groups: {use_groups}")

        # initialize result table
        results_table = wandb.Table(columns=["group", "layer", "ucr_01", "auc_prc", "f1_score"], log_mode="INCREMENTAL")

        for current_group in tqdm(use_groups, total=len(use_groups),
                                  desc="Processing groups", position=0, leave=True):
            try:
                test_loader = self.test_loader_dict[current_group]
                test_window_converter = self.test_window_converter_dict[current_group]

                if load_prototype:
                    repre_path = os.path.join(self.repre_dir, self.compress_method,
                                              f"ratio_{int(self.compress_ratio)}_pca_{self.use_pca}")
                    prototypes = torch.load(os.path.join(repre_path, f"{current_group}_prototypes.pt"),
                                            map_location=self.device)
                else:
                    valid_loader = self.valid_loader_dict[current_group]
                    prototypes = self.get_memory_bank(valid_loader)
                    prototypes = self.compressor.compress(prototypes)

                test_all_window_scores = None
                for (test_window,) in tqdm(test_loader, total=len(test_loader),
                                           desc="Get Test batches", position=1, leave=False):
                    test_patch_embeddings, matched_ref_patch_embeddings = (
                        self.get_matched_ref_features(memory_all_layers=prototypes, query_window=test_window))

                    test_patch_residual_embeddings = (
                        self.get_residual_features(query_features=test_patch_embeddings,
                                                   matched_ref_features=matched_ref_patch_embeddings))

                    test_patch_residual_distances = np.linalg.norm(test_patch_residual_embeddings, ord=2, axis=-1)
                    test_patch_residual_distances = np.expand_dims(test_patch_residual_distances, axis=-1)
                    test_patch_residual_distances = np.repeat(test_patch_residual_distances, axis=-1,
                                                              repeats=self.patch_len)

                    if agg_method == 'mean':
                        test_patch_residual_distances = test_patch_residual_distances.mean(axis=0)
                    elif agg_method == 'max':
                        test_patch_residual_distances = test_patch_residual_distances.max(axis=0)
                    elif agg_method is None:
                        test_patch_residual_distances = test_patch_residual_distances[embed_layer_index]

                    test_patch_residual_distances = np.expand_dims(test_patch_residual_distances, axis=-1)

                    if test_all_window_scores is None:
                        test_all_window_scores = test_patch_residual_distances
                    else:
                        if agg_method is None:
                            test_all_window_scores = np.concatenate(
                                [test_all_window_scores, test_patch_residual_distances], axis=1)
                        else:
                            test_all_window_scores = np.concatenate(
                                [test_all_window_scores, test_patch_residual_distances], axis=0)

                if agg_method is None:
                    for index, choose_layer in enumerate(embed_layer_list):
                        current_layer_anomaly_scores = test_all_window_scores[index]
                        num_patches, patch_len, channels = current_layer_anomaly_scores.shape
                        current_layer_anomaly_scores = current_layer_anomaly_scores.reshape(num_patches * patch_len,
                                                                                            channels)
                        current_layer_anomaly_scores_length = current_layer_anomaly_scores.shape[0]
                        test_data_length = test_window_converter.raw_sequence_data.shape[0]

                        pad_after_length = (self.n_patches - self.feature_index) * self.patch_len
                        pad_before_length = test_data_length - current_layer_anomaly_scores_length - pad_after_length
                        if pad_before_length < 0:
                            pad_before_length = 0

                        current_layer_anomaly_scores = np.pad(current_layer_anomaly_scores,
                                                              pad_width=((pad_before_length, pad_after_length), (0, 0)),
                                                              mode="minimum")

                        metrics = self.evaluate(
                            group=current_group,
                            choose_layer=choose_layer,
                            anomaly_scores=current_layer_anomaly_scores,
                            save_score=True,
                            save_figure=True
                        )
                        results_table.add_data(
                            current_group,
                            choose_layer,
                            metrics.ucr["ucr_01"],
                            metrics.point_wise["auc_prc"],
                            metrics.point_wise["f1_score"]
                        )
                        wandb.log({"results_table": results_table})
                else:
                    current_layer_anomaly_scores = test_all_window_scores
                    num_patches, patch_len, channels = current_layer_anomaly_scores.shape
                    current_layer_anomaly_scores = current_layer_anomaly_scores.reshape(num_patches * patch_len,
                                                                                        channels)
                    current_layer_anomaly_scores_length = current_layer_anomaly_scores.shape[0]
                    test_data_length = len(test_loader.dataset)

                    pad_after_length = (self.n_patches - self.feature_index) * self.patch_len
                    pad_before_length = test_data_length - current_layer_anomaly_scores_length - pad_after_length
                    if pad_before_length < 0:
                        pad_before_length = 0
                    current_layer_anomaly_scores = np.pad(current_layer_anomaly_scores,
                                                          pad_width=((pad_before_length, pad_after_length), (0, 0)),
                                                          mode="minimum")
                    metrics = self.evaluate(
                        group=current_group,
                        choose_layer=agg_method,
                        anomaly_scores=current_layer_anomaly_scores,
                        save_score=True,
                        save_figure=True
                    )
                    results_table.add_data(
                        current_group,
                        agg_method,
                        metrics.ucr["ucr_01"],
                        metrics.point_wise["auc_prc"],
                        metrics.point_wise["f1_score"]
                    )
                    wandb.log({"results_table": results_table})

                self.logger.info("Finished processing group: {}".format(current_group))
            except Exception as e:
                self.logger.error(f"group: {current_group} error: {e}")
                import traceback
                traceback.print_exc()

@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig):
    setup_proxy_for_wandb()
    config_dict = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)

    run = wandb.init(
        project=cfg.wandb.project,
        name=cfg.wandb.name,
        mode=cfg.wandb.mode,
        config=config_dict,
        save_code=True
    )

    if cfg.process_all_groups:
        groups = [str(i).zfill(3) for i in range(1, 251)]
        print(f"Overwriting groups to process all {len(groups)} datasets.")
    else:
        groups = cfg.groups

    configs = Config(cfg.config_path).parse()
    configs.update(config_dict)
    configs["groups"] = groups
    configs = parse_config(configs)

    print(f"Initializing Trainer on device {cfg.device}...")
    trainer = ResidualDetectionCenter(configs)

    if cfg.prepare:
        print("Running preparation (obtain_prototypes)...")
        trainer.obtain_prototypes()

    print("Starting evaluation...")
    trainer.obtain_results(
        use_groups=groups,
        load_prototype=cfg.load_prototype,
        embed_layer_list=cfg.embedding_layer,
        agg_method=cfg.agg_method
    )

    wandb.finish()

if __name__ == "__main__":
    main()