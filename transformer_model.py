# -*-coding:utf-8-*-
import torch.nn as nn
import torch
from torch.nn.modules.transformer import TransformerDecoderLayer, TransformerEncoderLayer
from dataclasses import dataclass
from typing import Optional
import math
import torch.nn.functional as F

@dataclass
class AnomalyDetectionOutput:
    predictions_patch: torch.Tensor
    predictions: torch.Tensor
    input_mask: torch.Tensor
    loss: torch.Tensor = None

class PositionalEmbedding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEmbedding, self).__init__()
        # Compute the positional encodings once in log space.
        pe = torch.zeros(max_len, d_model).float()
        pe.require_grad = False

        position = torch.arange(0, max_len).float().unsqueeze(1)
        div_term = (torch.arange(0, d_model, 2).float()
                    * -(math.log(10000.0) / d_model)).exp()

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return self.pe[:, :x.size(1)]

class LearnablePositionalEmbedding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        self.pos_embedding = nn.Embedding(max_len, d_model)

    def forward(self, x):
        """
        x: Tensor of shape (batch_size, seq_len, embedding_dim)
        returns: x + positional_embedding of same shape
        """
        seq_len = x.size(1)
        device = x.device
        # formulate positions as (0, 1, ..., seq_len - 1)
        positions = torch.arange(seq_len, device=device).unsqueeze(0)  # shape: (1, seq_len)
        pos_embed = self.pos_embedding(positions)  # shape: (1, seq_len, embedding_dim)
        return pos_embed

def convert_seq_to_patch_view(
        mask: torch.Tensor, patch_len: int = 8, stride: Optional[int] = None
):
    """
    Input:
        mask : torch.Tensor of shape [batch_size x seq_len]
    Output
        mask : torch.Tensor of shape [batch_size x n_patches]
    """
    stride = patch_len if stride is None else stride
    mask = mask.unfold(dimension=-1, size=patch_len, step=stride)
    # mask : [batch_size x n_patches x patch_len]
    return (mask.sum(dim=-1) == patch_len).long()

def time_to_timefreq(x: torch.Tensor, n_fft=4, C=1):
    """
    x: (Batch_size * channel_num, time_length)
    """
    x = torch.stft(x, n_fft, normalized=True,
                   return_complex=True, window=torch.hann_window(n_fft,
                                                                 device=x.device), hop_length=None)
    # x: (Batch_size * channel_num, H, W, 2)
    x = torch.view_as_real(x)
    # x: (Batch_size * channel_num, W, H, 2)
    x = x.permute(0, 2, 1, 3)
    # x: (Batch_size * channel_num, W, H * 2)
    x = x.reshape(x.shape[0], x.shape[1], x.shape[2] * x.shape[3])
    return x

class TransformerEncoder(nn.Module):
    def __init__(self, hidden_dim, num_layers, num_heads, dropout=0.1):
        super().__init__()
        self.layers = nn.ModuleList([
            TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=num_heads,
                dim_feedforward=hidden_dim,
                dropout=dropout,
                activation=F.gelu,
                batch_first=True,
                norm_first=True
            ) for _ in range(num_layers)
        ])
        self.pos_embedding = PositionalEmbedding(d_model=hidden_dim)

    def forward(self, x, input_mask):
        # x: (batch_size, seq_len, hidden_dim)
        seq_len = x.shape[1]
        casual_mask = torch.triu(torch.ones(seq_len, seq_len, device=x.device), diagonal=1)
        casual_mask = casual_mask.masked_fill(casual_mask == 1, float('-inf'))

        hidden_list = []
        for layer in self.layers:
            # x = x + self.pos_embedding(x)
            x = layer(
                src=x,
                # src_mask=input_mask,
                # src_key_padding_mask=input_mask
            )
            hidden_list.append(x)

            # x = x + self.pos_embedding(x)
        return x, hidden_list

class PatchFrequencyTransformer(nn.Module):
    def __init__(self, patch_size, hidden_dim=512, n_fft=4, num_layers=8, num_heads=8, dropout=0.1):
        super().__init__()
        self.patch_size = patch_size
        self.n_fft = n_fft
        self.proj_size = patch_size * (2 * (self.n_fft // 2 + 1) + 1)
        self.proj = nn.Linear(self.proj_size, hidden_dim)
        self.act = nn.GELU()
        # self.pos_embedding = PositionalEmbedding(d_model=hidden_dim)
        self.pos_embedding = LearnablePositionalEmbedding(d_model=hidden_dim)
        self.encoder = TransformerEncoder(
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            dropout=dropout
        )

        self.classification_head = nn.Linear(hidden_dim, 11)

        # self.loss_fn = nn.BCEWithLogitsLoss(reduction='none')
        self.loss_fn = nn.CrossEntropyLoss(reduction='none')
        self.pos_embedding = LearnablePositionalEmbedding(d_model=hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim, eps=1e-5, bias=True)

        nn.init.xavier_uniform_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        nn.init.xavier_uniform_(self.classification_head.weight)
        nn.init.zeros_(self.classification_head.bias)

    def forward(self,
                input_window: torch.Tensor,
                input_mask: torch.Tensor,
                labels: torch.Tensor = None):
        """
        Parameters
        ----------
        input_window: (batch_size, num_channels, seq_len)
        input_mask: (batch_size, seq_len)
        labels: (batch_size, length)
        Returns
        -------
        """
        batch_size, num_channels, seq_length = input_window.shape
        # input_mask_patch_view: [batch_size x n_patches]
        input_mask_patch_view = convert_seq_to_patch_view(input_mask, patch_len=self.patch_size, stride=self.patch_size)
        _, patch_num = input_mask_patch_view.shape

        # (batch_size * num_channels, seq_len)
        input_window = input_window.reshape(batch_size * num_channels, seq_length)
        # x_distorted_freq: (batch_size * num_channels, seq_len, n_fft // 2 + 1)
        x_distorted_freq = time_to_timefreq(input_window, n_fft=self.n_fft, C=1)
        x_distorted_freq = x_distorted_freq[:, :seq_length, :]
        x_distorted_freq = torch.cat([input_window.unsqueeze(-1), x_distorted_freq], dim=-1)
        # (batch_size, n_patches, feature_dim)
        patch_distorted_freq = x_distorted_freq.view(batch_size, patch_num, -1)
        proj_freq = self.proj(patch_distorted_freq)
        # (batch_size, n_patches, hidden_dim)
        proj_freq = proj_freq + self.pos_embedding(proj_freq)
        proj_freq = self.act(proj_freq)

        patch_output, hidden_list = self.encoder(proj_freq, ~input_mask_patch_view.bool())
        # residual_list = [hidden_state - proj_freq for hidden_state in hidden_list]
        # residual_output = torch.sum(torch.stack(residual_list, dim=0), dim=0)
        # residual_output = self.norm(residual_output)

        classify_result = self.classification_head(patch_output) # batch_size, n_patches, num_classes
        classify_result = classify_result.permute(0, 2, 1) # (batch_size, num_classes, n_patches)
        classify_result = F.interpolate(classify_result, size=seq_length, mode='linear', align_corners=False) # (batch_size, num_classes, seq_len)
        # classify_result = classify_result.permute(0, 2, 1) # (batch_size, seq_len, num_classes)

        if self.training:
            # classify_result:(batch_size, num_classes, seq_len); labels: (batch_size, seq_length)
            classify_loss = self.loss_fn(classify_result, labels.long()) # classify_loss: (batch_size, seq_len)
            classify_loss = (classify_loss * input_mask).sum() / (torch.sum(input_mask) + 1e-5)
            # labels: [batch_size x n_patches x patch_len]
            # patch_labels = labels.unfold(dimension=-1, size=self.patch_size, step=self.patch_size).sum(dim=-1)
            # patch_labels = (patch_labels > 0).float()

            # _, patch_num = patch_labels.shape
            # classify_loss: (batch_size, n_patches)
            # classify_loss = self.loss_fn(classify_result.reshape(batch_size * patch_num, -1),
            #                              patch_labels.reshape(batch_size * patch_num, -1)).reshape(batch_size, patch_num)
            # classify_loss = (classify_loss * input_mask_patch_view).sum() / (torch.sum(input_mask_patch_view) + 1e-5)

        # Inference stage
        # classify_patch_logits: (batch_size, n_patches, 1)
        prediction_logits = F.softmax(classify_result, dim=1).permute(0, 2, 1) # (batch_size, seq_len, num_classes)
        prediction_logits = torch.sum(prediction_logits[:, :, 1:], dim=-1) # (batch_size, seq_len)
        prediction_logits = prediction_logits.reshape(batch_size, seq_length, num_channels)
        # classify_patch_logits = torch.nn.Sigmoid()(classify_result)
        # prediction_logits: (batch_size, n_patches, patch_size)
        # prediction_logits = classify_patch_logits.repeat(1, 1, self.patch_size)
        # prediction_logits: (batch_size, seq_len, num_channels)
        # prediction_logits = prediction_logits.reshape(batch_size, seq_length, num_channels)

        return AnomalyDetectionOutput(
            predictions=prediction_logits,
            predictions_patch=None,
            input_mask=input_mask,
            loss=classify_loss if self.training else None
        )

if __name__ == '__main__':
    pass
