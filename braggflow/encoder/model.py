"""Overlapping-patch PXRD encoder."""
from __future__ import annotations

import math
from types import SimpleNamespace

import torch
from torch import nn
import torch.nn.functional as F


class SpectrumBlock(nn.TransformerEncoderLayer):
    def forward(self, tokens):
        normalized = self.norm1(tokens)
        query, key, value = F.linear(normalized, self.self_attn.in_proj_weight,
                                     self.self_attn.in_proj_bias).unflatten(
                                         -1, (3, self.self_attn.num_heads, -1)).unbind(-3)
        attended = F.scaled_dot_product_attention(
            query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2),
            dropout_p=self.self_attn.dropout if self.training else 0.0)
        tokens = tokens + self.dropout1(self.self_attn.out_proj(attended.transpose(1, 2).flatten(2)))
        return tokens + self._ff_block(self.norm2(tokens))


def positions(count, width):
    position = torch.arange(count, dtype=torch.float32)[:, None]
    frequency = torch.exp(torch.arange(0, width, 2).float() * (-math.log(10000.0) / width))
    encoding = torch.empty(1, count, width)
    encoding[0, :, 0::2] = (position * frequency).sin()
    encoding[0, :, 1::2] = (position * frequency[:width // 2]).cos()
    return encoding


class PXRDEncoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.patch_size, self.stride = cfg.patch_size, cfg.patch_stride
        self.padding = cfg.patch_size // 2
        count = (cfg.spectrum_bins + 2 * self.padding - cfg.patch_size) // cfg.patch_stride + 1
        self.patch = nn.Conv1d(1, cfg.encoder_width, cfg.patch_size, cfg.patch_stride, self.padding)
        self.patch_norm = nn.LayerNorm(cfg.encoder_width)
        self.register_buffer("position", positions(count, cfg.encoder_width))
        self.blocks = nn.ModuleList([
            SpectrumBlock(cfg.encoder_width, cfg.encoder_heads, cfg.feedforward_dim,
                                       dropout=cfg.dropout, activation="gelu", batch_first=True,
                                       norm_first=True)
            for _ in range(cfg.encoder_depth)
        ])

    def forward(self, profile):
        profile = profile / profile.amax(-1, keepdim=True).clamp_min(1e-8)
        patched = self.patch(profile[:, None]).transpose(1, 2)
        tokens = self.patch_norm(patched).to(dtype=patched.dtype)
        tokens = tokens + self.position.to(dtype=tokens.dtype)
        for block in self.blocks:
            tokens = block(tokens)
        return tokens


def load_spectrum(path, device):
    saved = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    encoder = PXRDEncoder(SimpleNamespace(**saved["config"]["encoder_config"]))
    encoder.load_state_dict(saved["encoder_ema"])
    return encoder.to(device).requires_grad_(False).eval()
