# -*- coding: utf-8 -*-
import re
from torch import nn as nn
from residual_detection_center import ResidualDetectionCenter
from model.uniform_model import PrototypeAnomalyDetection
from argparse import Namespace
import os
import numpy as np
import matplotlib.pyplot as plt
import json
from toolkit.get_dataset_proto import SingleDataset, AnomalyCollateFn
from torch.utils.data import DataLoader, ConcatDataset
from torchinfo import summary
import torch
from tqdm import tqdm, trange
import swanlab
import argparse
import datetime
from moment.utils.config import Config
from moment.utils.utils import parse_config
import multiprocessing
import warnings
warnings.filterwarnings("ignore")
import matplotlib
matplotlib.use('Agg')

class PrototypeDetection(ResidualDetectionCenter):
    def __init__(self, configs: Namespace, **kwargs):
        super().__init__(configs, **kwargs)
        self.result_dir = os.path.join(configs.result_dir, self.dataset_name, "prototype")
        self.checkpoint_path = None

    def load_checkpoint_if_exists(self):
        if os.path.exists(self.result_dir):
            saved_models = [d for d in os.listdir(self.result_dir)
                            if os.path.isdir(os.path.join(self.result_dir, d))
                            and d.startswith("embed_or_epoch_")]

            if saved_models:
                # 提取数字部分并找到最大的epoch
                epochs = []
                for model_dir in saved_models:
                    match = re.search(r'embed_or_epoch_(\d+)', model_dir)
                    if match:
                        epochs.append(int(match.group(1)))

                if epochs:
                    latest_epoch = max(epochs)
                    checkpoint_path = os.path.join(self.result_dir, f"embed_or_epoch_{latest_epoch}", "checkpoint.pth")

                    if os.path.exists(checkpoint_path):
                        self.checkpoint_path = checkpoint_path
                        print(f"发现已保存的检查点: {checkpoint_path}")
                        return True

        print("未发现已保存的检查点，开始新的训练")
        return False

    def _build_model(self, **kwargs):
        self.model = PrototypeAnomalyDetection(configs=self.args,
                                               choose_layers=self.choose_layers,
                                               **kwargs)
        self._freeze_parameters(self.model.cross_attn)
        self.model.to(self.device)
        summary(self.model, col_names=["trainable"])

    @staticmethod
    def _freeze_parameters(model):
        """
        Freeze parameters of the model
        """
        # Freeze the parameters
        for name, param in model.named_parameters():
            param.requires_grad = False

        return model

    def _get_dataloader(self):
        super()._get_dataloader()
        train_dataset_list = [
            SingleDataset(
                dataset=value,
                data_id=index,
                window_size=512,
                target_length=10000,
                stride_size=8 if len(value) < 80000 else 12
            )
            for index, value in self.train_data_dict.items() if index in self.train_groups
        ]
        train_dataset = ConcatDataset(train_dataset_list)
        self.prototype_dir = f"repre_center/{self.dataset_name}/ApproximateGreedy_stride_1_ratio_10_pca_False"
        self.train_loader = DataLoader(dataset=train_dataset,
                                       batch_size=self.train_batch_size,
                                       shuffle=True,
                                       num_workers= 4 if self.run else 0,
                                       persistent_workers=True if self.run else False,
                                       pin_memory=True,
                                       drop_last=True,
                                       # prefetch_factor=3 if self.run else None,
                                       collate_fn=AnomalyCollateFn(prototype_dir=self.prototype_dir))

    def fit(self):
        checkpoint_exists = self.load_checkpoint_if_exists()
        train_loader = iter(self.train_loader)
        # TODO:显示设置训练哪些层
        optimizer = torch.optim.AdamW(self.model.gate_net.parameters(), lr=1e-3, weight_decay=1e-3)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer,
                                                                         T_0=200,
                                                                         T_mult=2,
                                                                         eta_min=1e-6)

        current_step = 0

        if checkpoint_exists:
            checkpoint = torch.load(self.checkpoint_path, map_location=self.device)
            self.model.load_state_dict(checkpoint["model_state_dict"], strict=False)
            try:
                current_step = checkpoint["opt_steps"]
                optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
                scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
                print(f"从步骤 {current_step} 恢复训练")
            except (KeyError, ValueError) as e:
                print(f"{current_step} 优化器或调度器状态无法加载: {e}，开始新的训练")
        else:
            print("开始新的训练")

        self.model.train()
        progressbar = tqdm(total=self.max_train_step, initial=current_step, desc="Training Progress", dynamic_ncols=True)
        loss_dict = {"total_loss": 0, "normal_loss": 0, "abnormal_loss": 0}

        gradient_accumulation_steps = 4  # 设置累积步数
        accumulated_loss = 0  # 累积的总损失

        while current_step < self.max_train_step:
            try:
                batch_data = next(train_loader)
            except StopIteration:
                train_loader = iter(self.train_loader)
                batch_data = next(train_loader)

            # if current_step < 6015 and not self.run:
            #     self.plot_batch(**batch_data, current_step = current_step)
            #     current_step += 1
            #     continue

            for key in batch_data:
                if isinstance(batch_data[key], torch.Tensor):
                    batch_data[key] = batch_data[key].to(self.device)

            loss, normal_loss, abnormal_loss, _ = self.model(**batch_data)
            scaled_loss = loss / gradient_accumulation_steps
            scaled_loss.backward()

            accumulated_loss += loss.item()
            loss_dict["total_loss"] += loss.item()
            loss_dict["normal_loss"] += normal_loss.item()
            loss_dict["abnormal_loss"] += abnormal_loss.item()

            if (current_step + 1) % gradient_accumulation_steps == 0:
                optimizer.step()
                optimizer.zero_grad()
                scheduler.step()
                progressbar.set_postfix({"Accumulated Loss": f"{accumulated_loss / gradient_accumulation_steps:.4f}",
                                         "Normal Loss": f"{normal_loss.item():.4f}",
                                         "Abnormal Loss": f"{abnormal_loss.item():.4f}"})
                accumulated_loss = 0

            current_step += 1
            progressbar.update(1)

            log_interval = 2 * gradient_accumulation_steps
            if current_step % log_interval == 0:
                swanlab.log({
                    "loss/total": loss_dict["total_loss"] / log_interval,
                    "loss/normal": loss_dict["normal_loss"] / log_interval,
                    "loss/abnormal": loss_dict["abnormal_loss"] / log_interval,
                    "lr/lr": scheduler.get_last_lr()[0]}, step=current_step)
                loss_dict = {"total_loss": 0, "normal_loss": 0, "abnormal_loss": 0}

            if current_step % self.eval_interval == 0:
                self.save_model(model=self.model,
                                path=os.path.join(self.result_dir, f"embed_or_epoch_{current_step}"),
                                opt_steps=current_step,
                                optimizer=optimizer,
                                scheduler=scheduler)

                metrics_list = self.predict(current_step=current_step,
                                            use_groups=[str(i).zfill(3) for i in range(1, 251)])

                ucr_01_mean = np.mean([metrics.ucr["ucr_01"] for metrics in metrics_list])
                ucr_03_mean = np.mean([metrics.ucr["ucr_03"] for metrics in metrics_list])
                ucr_05_mean = np.mean([metrics.ucr["ucr_05"] for metrics in metrics_list])
                prc_auc_mean = np.mean([metrics.point_wise["auc_prc"] for metrics in metrics_list])
                f1_score_mean = np.mean([metrics.point_wise["f1_score"] for metrics in metrics_list])

                swanlab.log({
                    "metrics/ucr_01": ucr_01_mean,
                    "metrics/ucr_03": ucr_03_mean,
                    "metrics/ucr_05": ucr_05_mean,
                    "metrics/prc_auc": prc_auc_mean,
                    "metrics/f1_score": f1_score_mean}, step=current_step)

                result_dict = {
                    "UCR@0.1": ucr_01_mean,
                    "UCR@0.3": ucr_03_mean,
                    "UCR@0.5": ucr_05_mean,
                    "AUC-PRC": prc_auc_mean,
                    "F1-score": f1_score_mean
                }
                json.dump(result_dict, open(os.path.join(self.result_dir,
                                                         f"embed_or_epoch_{current_step}",
                                                         "result.json"), "w"), indent=4)

                self.model.train()

        progressbar.close()


    def predict(self, use_groups: list = None, current_step: int = None):
        self.model.eval()
        checkpoint_exists = self.load_checkpoint_if_exists()
        if checkpoint_exists:
            checkpoint = torch.load(self.checkpoint_path, map_location=self.device)
            self.model.load_state_dict(checkpoint["model_state_dict"], strict=False)
            current_step = checkpoint["opt_steps"]
            print(f"从步骤 {current_step} 加载模型")

        if use_groups is None:
            use_groups = self.groups

        if current_step is None:
            current_step = self.max_train_step

        self.logger.info(f"Current Step: {current_step}, Testing on groups: {use_groups}...")

        metrics_list = []
        for current_group in tqdm(use_groups, total=len(use_groups),
                                  desc="Processing groups", position=0, leave=True):

            test_loader = self.test_loader_dict[current_group]
            test_window_converter = self.test_window_converter_dict[current_group]
            test_label_loader = self.label_loader_dict[current_group]

            prototype_dir = self.prototype_dir.replace("synthetic", "UCR") if self.dataset_name == "synthetic" else self.prototype_dir
            prototypes = torch.load(os.path.join(prototype_dir, f"{current_group}_prototypes.pt"), map_location=self.device)

            test_all_window_scores = None
            for (test_window,), (test_label,) in tqdm(zip(test_loader, test_label_loader), total=len(test_loader),
                                       desc="Get Test batches", position=1, leave=False):
                test_window = test_window.to(self.device)
                window_length = test_window.shape[-1]
                # test_patch_score: [batch_size, patch_len]
                test_patch_score = self.model.inference(test_window, prototypes)
                test_patch_score = test_patch_score.detach().cpu().numpy()

                if test_all_window_scores is None:
                    test_all_window_scores = test_patch_score
                else:
                    # test_all_window_scores: [num_patches, patch_len]
                    test_all_window_scores = np.concatenate((test_all_window_scores, test_patch_score), axis=0)

            num_patches, patch_length = test_all_window_scores.shape
            test_all_window_scores = test_all_window_scores.reshape(num_patches * patch_length, 1)
            test_all_window_scores_length = test_all_window_scores.shape[0]
            test_data_length = test_window_converter.raw_sequence_data.shape[0]

            pad_after_length = (window_length // patch_length - self.feature_index) * patch_length
            pad_before_length = test_data_length - test_all_window_scores_length - pad_after_length

            if pad_before_length < 0:
                pad_before_length = 0

            test_all_window_scores = np.pad(test_all_window_scores,
                                            pad_width=((pad_before_length, pad_after_length), (0, 0)),
                                            mode="minimum")
            # evaluate
            metrics = self.evaluate(
                group=current_group,
                choose_layer=current_step,
                anomaly_scores=test_all_window_scores,
                save_score=True,
                save_figure=True
            )
            metrics_list.append(metrics)

        return metrics_list

    def save_model(
        self,
        model: nn.Module,
        path: str,
        opt_steps: int,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler._LRScheduler,
    ):
        self.logger.info(f"\nSaving model to {path}...")
        if not os.path.exists(path):
            os.makedirs(path)

        with open(os.path.join(path, "checkpoint.pth"), "wb") as f:
            torch.save({
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "opt_steps": opt_steps
            }, f)

    def plot_batch(self, data_ids, original_windows, distorted_windows, distorted_labels, **kwargs):
        """
        :param data_ids: batch_size, 1
        :param original_windows: batch_size, length, 1
        :param distorted_windows: batch_size, length, 1
        :param distorted_labels: batch_size, length
        """
        current_step = kwargs["current_step"]
        current_step = str(current_step).zfill(4)
        original_windows, distorted_windows, label = (original_windows.detach().cpu().numpy(),
                                                      distorted_windows.detach().cpu().numpy(),
                                                      distorted_labels.detach().cpu().numpy())
        batch_size, length, _ = original_windows.shape
        fig, axes = plt.subplots(batch_size, 1, figsize=(15, 3 * batch_size),
                                 constrained_layout=True)
        time_points = np.arange(length)

        for idx in trange(batch_size, desc="Plotting", leave=True, position=1):

            ax = axes[idx]
            # plot original data
            ax.plot(original_windows[idx, :, 0],
                    label="original",
                    color="gray",
                    alpha=0.5,
                    linestyle="--",
                    linewidth=1)

            # plot modified data
            ax.plot(distorted_windows[idx, :, 0],
                    label="modified",
                    color="blue",
                    linestyle="-",
                    linewidth=1.5)

            # highlight anomaly
            anomaly_indices = np.where(label[idx, :] != 0)[0]
            if len(anomaly_indices) > 0:
                anomaly_id = label[idx, anomaly_indices[0]]
                ax.fill_between(time_points,
                                distorted_windows[idx, :, 0].min(), distorted_windows[idx, :, 0].max(),
                                where=label[idx, :] != 0, label="anomaly",
                                alpha=0.2, color="red")
            else:
                anomaly_id = 0

            # plot anomaly index
            start_pos = len(time_points) // 2
            end_pos = len(time_points) // 2 + 8
            ax.axvline(x=time_points[start_pos], color='black', linestyle='-', label='patch boundaries')
            ax.axvline(x=time_points[end_pos - 1], color='black', linestyle='-')

            # add title and legend
            ax.set_title(f"Data id: {data_ids[idx]}, injection id: {int(anomaly_id)}", fontsize=14, fontweight="bold")
            ax.set_xlabel("Time Step", fontsize=10)
            ax.set_ylabel("Value", fontsize=10)
            ax.legend(loc="upper right", fontsize=9)
            ax.set_xlim(0, len(time_points))
            ax.set_ylim(distorted_windows[idx, :, 0].min() - 0.1,
                        distorted_windows[idx, :, 0].max() + 0.1)
            # ax.grid(True)

            # add anomaly information
            anomaly_ratio = np.sum(label[idx, :] != 0) / length * 100
            anomaly_length = np.sum(label[idx, :] != 0)
            ax.text(0.05, 0.95, f'anomaly ratio: {anomaly_ratio:.1f}%\nanomaly length: {anomaly_length}',
                    transform=ax.transAxes, fontsize=9, verticalalignment='top',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        save_dir = os.path.join(self.result_dir, "anomaly_injection")
        if not os.path.exists(save_dir):
            os.makedirs(save_dir)

        plt.savefig(os.path.join(save_dir, f"{current_step}_step.png"),
                    dpi=80)
        plt.close()


if __name__ == "__main__":
    multiprocessing.set_start_method("spawn")
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_path", type=str, default="configs/pretraining/pretrain_anomaly.yaml",
                        help="Path to config file")
    parser.add_argument("--device", type=int, default=0, help="GPU ID to use")
    parser.add_argument("--dataset_name", type=str, default="UCR", help="Dataset name")
    parser.add_argument("--groups", type=str, nargs="+", help="groups to use", default=["001", "004", "005", "011", "013", "015"])
    parser.add_argument("--train_groups", type=str, nargs="+", help="groups to use", default=["001", "004", "005", "011", "013", "015"])
    parser.add_argument("--choose_layers", type=int, nargs="+", default=[4, 8, 12, 16, 20, 24])
    parser.add_argument("--embedding_layers", type=int, nargs="+", default=[12])
    parser.add_argument("--feature_index", type=int, default=32, help="feature_index")
    parser.add_argument("--prepare", action="store_true", help="prepare")
    parser.add_argument("--process_all_groups", action="store_true", help="process_all_groups")
    parser.add_argument("--compress_method", type=str, default="ApproximateGreedy", help="compression_method")
    parser.add_argument("--compress_ratio", type=int, default=10, help="compression_ratio")
    parser.add_argument("--use_pca", type=bool, default=False, help="use_pca")
    parser.add_argument("--repre_dir", type=str, default="repre_center", help="repre_center_dir")
    parser.add_argument("--result_dir", type=str, default="result_center", help="result_center_dir")
    parser.add_argument("--stride", type=int, default=1, help="stride")
    parser.add_argument("--train_batch_size", type=int, default=512, help="train_batch_size")
    parser.add_argument("--val_batch_size", type=int, default=1024, help="test_batch_size")

    parser.add_argument("--max_train_step", type=int, default=10000)
    parser.add_argument("--eval_interval", type=int, default=100)

    parser.add_argument("--wandb_project", type=str, default="prototype-detection", help="W&B project name")
    parser.add_argument("--run", action="store_true", help="W&B run name")

    args = parser.parse_args()
    args.groups = [str(i).zfill(3) for i in range(1, 251)]
    args.train_groups = [str(i).zfill(3) for i in range(1, 251)]
    args_dict = vars(args)

    args.train_batch_size = 512 if args.run else 64

    swanlab.init(
        project=args.wandb_project,
        name=f"{args.dataset_name}_{datetime.datetime.now().strftime('%m-%d_%H-%M')}",
        mode="online" if args.run else "disabled",
        config=args_dict,
        save_code=True
    )

    configs = Config(args.config_path).parse()
    configs.update(args_dict)
    configs = parse_config(configs)

    trainer = PrototypeDetection(configs=configs)

    if args.prepare:
        trainer.obtain_prototypes()

    trainer.fit()
    trainer.predict(use_groups=[str(i).zfill(3) for i in range(1, 251)])

    swanlab.finish()