import logging

import numpy as np
import torch
import torchinfo
import tqdm
from utils.dataset import ReconstructDataset
from torch import nn, optim
from torch.nn import MSELoss
from torch.nn.functional import mse_loss
from torch.utils.data import DataLoader, Subset
from xlstm import xLSTMBlockStackConfig, mLSTMBlockConfig, mLSTMLayerConfig, sLSTMBlockConfig, sLSTMLayerConfig, \
    FeedForwardConfig, xLSTMBlockStack

logger = logging.getLogger(__name__)

def create_config(window_size, embedding_dim=55):
    return xLSTMBlockStackConfig(
        mlstm_block=mLSTMBlockConfig(
            mlstm=mLSTMLayerConfig(
                conv1d_kernel_size=8, qkv_proj_blocksize=5, num_heads=4, round_proj_up_dim_up=False,
                round_proj_up_to_multiple_of=5, embedding_dim=embedding_dim,
            )
        ),
        slstm_block=sLSTMBlockConfig(
            slstm=sLSTMLayerConfig(
                # Pure-PyTorch sLSTM backend: avoids xlstm's CUDA-kernel JIT compile
                # (cuda_init.include_paths(...)), which breaks across torch versions
                # (e.g. torch>=2.5 dropped include_paths' `cuda` kwarg). Slower than the
                # "cuda" backend but portable; still runs on GPU.
                backend="vanilla",
                num_heads=4,
                conv1d_kernel_size=4,
                bias_init="powerlaw_blockdependent",
            ),
            feedforward=FeedForwardConfig(proj_factor=1.3, act_fn="gelu", embedding_dim=embedding_dim),
        ),
        context_length=window_size,
        num_blocks=3,
        embedding_dim=embedding_dim,
        slstm_at=[1],
    )


class xLSTMADModule(nn.Module):
    """
    Anomaly detection model based on xLSTM architecture.
    The model consists of an encoder and a decoder, both implemented as stacks of xLSTM blocks.
    The input data is projected to the embedding dimension before being passed through the encoder,
    and the output from the decoder is projected back to the original feature space.
    The model is trained using mean squared error loss.

    This is a plain ``torch.nn.Module`` implementation: the original authors built it
    on PyTorch Lightning, but the training/validation/prediction loops have been moved
    into the :class:`xLSTMAD` wrapper below so the model runs without the ``lightning``
    dependency (only ``xlstm`` + a CUDA device are required).

    xLSTMAD was published at the ICDM 2025 (IEEE International Conference on Data Mining).
    When using, please cite the xLSTMAD paper (preprint available here: https://arxiv.org/abs/2506.22837 )
    ```
        @INPROCEEDINGS{xlstmad,
          author={Faber, Kamil and Pietron, Marcin and Zurek, Dominik and Corizzo, Roberto},
          booktitle={2025 IEEE International Conference on Data Mining (ICDM)},
          title={xLSTMAD: A Powerful xLSTM-based Method for Anomaly Detection},
          year={2025},
          volume={},
          number={},
          pages={247-256},
          doi={10.1109/ICDM65498.2025.00032}}
    }
    ```

    Parameters:
    - embedding_dim: The dimension of the embedding space used in the xLSTM blocks.
    - features_no: The number of features in the input data.
    - window_size: The size of the input window for the model.
    - lr: The learning rate for the optimizer.
    """
    def __init__(self, embedding_dim: int, features_no: int, window_size: int, lr: float = 0.001):
        super(xLSTMADModule, self).__init__()
        self.window_size = window_size
        self.features_no = features_no
        self.lr = lr

        xlstm_cfg = create_config(window_size=window_size, embedding_dim=embedding_dim)
        self.encoder = xLSTMBlockStack(xlstm_cfg)
        self.decoder = xLSTMBlockStack(xlstm_cfg)

        self.input_projection = nn.Linear(features_no, embedding_dim)
        self.output_projection = nn.Linear(embedding_dim, features_no)
        self.gelu = nn.GELU()

    def forward(self, x):
        projected_input = self.input_projection(x)
        encoder_output = self.encoder(projected_input)
        decoder_output = self.decoder(encoder_output)
        outputs = self.output_projection(self.gelu(decoder_output))
        return outputs


class xLSTMAD:
    """Train / score wrapper around :class:`xLSTMADModule` using a plain PyTorch loop.

    The training loop keeps the original behaviour: an Adam optimiser, an 80/20
    train/validation split, best-by-validation-loss checkpointing held in memory,
    and early stopping (patience 3, min_delta 1e-3) over at most 50 epochs.
    """

    def __init__(self, model: nn.Module, window_size: int = 100, validation_size: float = 0.2,
                 batch_size: int = 128, max_epochs: int = 50, patience: int = 3,
                 min_delta: float = 1e-3, train_stride: int = 1, device=None):
        self.window_size = window_size
        self.validation_size = validation_size
        self.batch_size = batch_size
        self.train_stride = max(1, int(train_stride))
        self.max_epochs = max_epochs
        self.patience = patience
        self.min_delta = min_delta
        self.model = model
        self.lr = getattr(model, "lr", 1e-3)
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    def _run_epoch(self, loader, optimizer, criterion):
        is_train = optimizer is not None
        self.model.train(is_train)
        losses = []
        with torch.set_grad_enabled(is_train):
            for x, _ in loader:
                x = x.float().to(self.device)
                if is_train:
                    optimizer.zero_grad()
                output = self.model(x)
                loss = criterion(output, x)
                if is_train:
                    loss.backward()
                    optimizer.step()
                losses.append(loss.item())
        return float(np.mean(losses)) if losses else float("inf")

    def fit(self, data):
        self.model = self.model.to(self.device)

        full_train_dataset = ReconstructDataset(
            data, window_size=self.window_size, stride=self.train_stride
        )
        split_index = int((1 - self.validation_size) * len(full_train_dataset))

        train_data = Subset(full_train_dataset, range(split_index))
        valid_data = Subset(full_train_dataset, range(split_index, len(full_train_dataset)))

        logger.debug(f'train data size: {len(train_data)}')
        logger.debug(f'valid data size: {len(valid_data)}')

        train_loader = DataLoader(
            train_data,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=0,
        )
        valid_loader = DataLoader(
            valid_data,
            batch_size=4 * self.batch_size,
            shuffle=False,
            num_workers=0,
        )

        optimizer = optim.Adam(self.model.parameters(), lr=self.lr)
        criterion = MSELoss()

        best_val_loss = float("inf")
        best_state = None
        patience_counter = 0

        epoch_bar = tqdm.trange(self.max_epochs, desc="xLSTMAD epochs", leave=False)
        for _ in epoch_bar:
            train_loss = self._run_epoch(train_loader, optimizer, criterion)
            val_loss = self._run_epoch(valid_loader, None, criterion)
            epoch_bar.set_postfix(train_loss=f"{train_loss:.6f}", val_loss=f"{val_loss:.6f}")

            if best_state is None or val_loss < best_val_loss - self.min_delta:
                best_val_loss = val_loss
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in self.model.state_dict().items()
                }
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= self.patience:
                    logger.debug("Early stopping xLSTMAD training.")
                    break

        if best_state is not None:
            self.model.load_state_dict(best_state)

    def decision_function(self, data):
        self.model = self.model.to(self.device)
        data_loader = DataLoader(
            ReconstructDataset(data, window_size=self.window_size),
            batch_size=4 * self.batch_size,
            shuffle=False,
            num_workers=0,
        )

        self.model.eval()
        score_chunks = []
        with torch.no_grad():
            for x, target in data_loader:
                x = x.float().to(self.device)
                target = target.float().to(self.device)
                reconstruction = self.model(x)
                anomaly_scores = torch.mean(
                    mse_loss(reconstruction, target, reduction="none"), dim=(1, 2)
                )
                score_chunks.append(anomaly_scores.cpu())

        scores = torch.concat(score_chunks)
        if scores.shape[0] < len(data):
            logging.info("Adjusting anomaly scores length to match data length.")
            padded_decision_scores = np.zeros(len(data))
            padded_decision_scores[: self.window_size - 1] = scores[0]
            padded_decision_scores[self.window_size - 1:] = scores
            return padded_decision_scores

        return scores.numpy()

    def param_statistic(self, save_file):
        model_stats = torchinfo.summary(self.model, (self.batch_size, self.window_size), verbose=0)
        with open(save_file, 'w') as f:
            f.write(str(model_stats))
