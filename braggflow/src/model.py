"""Transformer projections for crystal and atomic tokens."""

from torch import nn


def project_sites(layer, tokens, site_index):
    if site_index is None:
        return layer(tokens)
    batch, slots, _ = tokens.shape
    values = layer(tokens.flatten(0, 1).index_select(0, site_index))
    dense = values.new_zeros(batch * slots, values.shape[-1])
    return dense.index_copy_(0, site_index, values).view(batch, slots, -1)


class Modality(nn.Module):
    def __init__(self, width, mlp_ratio=4):
        super().__init__()
        self.norm1 = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.qkv = nn.Linear(width, width * 3)
        self.norm2 = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.output = nn.Linear(width, width)
        self.mlp = nn.Sequential(nn.Linear(width, width * mlp_ratio), nn.GELU(approximate="tanh"),
                                 nn.Linear(width * mlp_ratio, width))

    def prepare(self, tokens, modulation, heads, site_index=None):
        shift, scale = modulation[:2]
        normalized = self.norm1(tokens.float()) * (1 + scale[:, None]) + shift[:, None]
        qkv = project_sites(self.qkv, normalized, site_index)
        qkv = qkv.reshape(len(tokens), tokens.shape[1], 3, heads, -1)
        return qkv.permute(2, 0, 3, 1, 4), modulation[2:]

    def finish(self, tokens, attended, modulation, site_index=None):
        gate, shift, scale, mlp_gate = modulation
        tokens = tokens + gate[:, None] * project_sites(self.output, attended, site_index)
        normalized = self.norm2(tokens.float()) * (1 + scale[:, None]) + shift[:, None]
        return tokens + mlp_gate[:, None] * project_sites(self.mlp, normalized, site_index)
