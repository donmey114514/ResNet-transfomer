import math
import math
import torch
import torch.nn as nn
from torchvision import models


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=500):
        super().__init__()

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)   # [1, max_len, d_model]
        self.register_buffer("pe", pe)

    def forward(self, x):
        # x: [B, T, d_model]
        return x + self.pe[:, :x.size(1), :]


class FormulaModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg

        # ResNet 编码器
        backbone = models.resnet18(weights=None)
        self.encoder = nn.Sequential(*list(backbone.children())[:-2])

        # 把 ResNet 输出通道 512 映射到 d_model
        self.feature_proj = nn.Linear(512, self.cfg.d_model)

        # token embedding
        self.token_embedding = nn.Embedding(
            self.cfg.vocab_size,
            self.cfg.d_model
        )

        self.pos_encoding = PositionalEncoding(
            self.cfg.d_model,
            max_len=self.cfg.max_seq_len
        )

        # Transformer Decoder
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=self.cfg.d_model,
            nhead=self.cfg.nhead,
            batch_first=True
        )
        self.decoder = nn.TransformerDecoder(
            decoder_layer,
            num_layers=self.cfg.num_decoder_layers
        )

        # 输出层
        self.output_fc = nn.Linear(self.cfg.d_model, self.cfg.vocab_size)

    def forward(self, img, tgt):
        x = self.encoder(img)               # [B, 512, H', W']
        x = x.flatten(2).transpose(1, 2)    # [B, L, 512]
        memory = self.feature_proj(x)       # [B, L, d_model]

        tgt_embed = self.token_embedding(tgt)
        tgt_embed = self.pos_encoding(tgt_embed)   # [B, T, d_model]

        T = tgt.size(1)
        tgt_mask = torch.triu(
            torch.ones(T, T, device=tgt.device),
            diagonal=1
        ).bool()

        decoded = self.decoder(
            tgt=tgt_embed,
            memory=memory,
            tgt_mask=tgt_mask
        )

        logits = self.output_fc(decoded)    # [B, T, vocab_size]
        return logits