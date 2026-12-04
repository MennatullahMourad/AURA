"""
Model architectures, defined once and imported by training and inference.
Attribute names match the original scripts, so previously trained
state_dicts still load.
"""
import torch
import torch.nn as nn
from torchvision import models

from .config import ET_N_FEATURES, ET_WINDOW_SIZE


class ImageModel(nn.Module):
    """Model 2: EfficientNet-B4 backbone + Transformer encoder, 4 severity classes."""

    def __init__(self, num_classes: int = 4, pretrained: bool = False):
        super().__init__()
        weights = models.EfficientNet_B4_Weights.IMAGENET1K_V1 if pretrained else None
        efficientnet = models.efficientnet_b4(weights=weights)
        self.cnn = nn.Sequential(*list(efficientnet.children())[:-1])  # -> [B, 1792, 1, 1]

        self.projection = nn.Sequential(
            nn.Linear(1792, 512), nn.LayerNorm(512), nn.GELU()
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=512, nhead=8, dim_feedforward=1024, dropout=0.1, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=3)
        self.classifier = nn.Sequential(
            nn.Dropout(0.3), nn.Linear(512, 128), nn.GELU(),
            nn.Dropout(0.2), nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.cnn(x).flatten(1)               # [B, 1792]
        f = self.projection(f).unsqueeze(1)      # [B, 1, 512]
        f = self.transformer(f).squeeze(1)       # [B, 512]
        return self.classifier(f)                # [B, num_classes] (logits)


class EyeTrackingModel(nn.Module):
    """Model 3: BiLSTM + Pre-LN Transformer encoder, binary ASD probability."""

    def __init__(self, input_dim: int = ET_N_FEATURES, seq_len: int = ET_WINDOW_SIZE,
                 num_heads: int = 4, num_layers: int = 4, hidden_dim: int = 128):
        super().__init__()
        self.bilstm = nn.LSTM(
            input_size=input_dim, hidden_size=hidden_dim // 2, num_layers=2,
            batch_first=True, bidirectional=True, dropout=0.2,
        )
        self.lstm_norm = nn.LayerNorm(hidden_dim)
        self.pos_embedding = nn.Parameter(torch.zeros(1, seq_len, hidden_dim))
        nn.init.trunc_normal_(self.pos_embedding, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=num_heads, dim_feedforward=hidden_dim * 4,
            dropout=0.1, batch_first=True, norm_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, 64), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(64, 32), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(32, 1), nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.bilstm(x)
        h = self.lstm_norm(h) + self.pos_embedding
        h = self.transformer_encoder(h).mean(dim=1)
        return self.classifier(h)                # [B, 1] probability
