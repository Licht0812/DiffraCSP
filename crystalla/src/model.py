"""Transformer projections for crystal and atomic tokens."""

import torch
from torch import nn


@torch.library.custom_op("crystalla::unique_gather", mutates_args=())
def _unique_gather_op(x: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    return x.index_select(0, index)


@_unique_gather_op.register_fake
def _(x, index):
    return x.new_empty((index.shape[0], *x.shape[1:]))


@torch.library.custom_op("crystalla::unique_scatter", mutates_args=())
def _unique_scatter_op(values: torch.Tensor, index: torch.Tensor, total: int) -> torch.Tensor:
    out = values.new_zeros((total, *values.shape[1:]))
    return out.index_copy_(0, index, values)


@_unique_scatter_op.register_fake
def _(values, index, total):
    return values.new_empty((total, *values.shape[1:]))


def _unique_gather_setup(ctx, inputs, output):
    ctx.save_for_backward(inputs[1])
    ctx.total = inputs[0].shape[0]


def _unique_gather_bwd(ctx, grad):
    (index,) = ctx.saved_tensors
    return _unique_scatter_op(grad.contiguous(), index, ctx.total), None


torch.library.register_autograd("crystalla::unique_gather", _unique_gather_bwd, setup_context=_unique_gather_setup)


def _unique_scatter_setup(ctx, inputs, output):
    ctx.save_for_backward(inputs[1])


def _unique_scatter_bwd(ctx, grad):
    (index,) = ctx.saved_tensors
    return _unique_gather_op(grad.contiguous(), index), None, None


torch.library.register_autograd("crystalla::unique_scatter", _unique_scatter_bwd, setup_context=_unique_scatter_setup)


def project_sites(layer, tokens, site_index):
    if site_index is None:
        return layer(tokens)
    batch, slots, width = tokens.shape
    packed = _unique_gather_op(tokens.reshape(batch * slots, width), site_index)
    values = layer(packed)
    return _unique_scatter_op(values, site_index, batch * slots).view(batch, slots, -1)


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
        return self.prepare_normed(self.norm1(tokens.float()), modulation, heads, site_index=site_index)

    def prepare_normed(self, normed, modulation, heads, site_index=None):
        shift, scale = modulation[:2]
        normalized = normed * (1 + scale[:, None]) + shift[:, None]
        if site_index is not None:
            normalized = normalized.to(scale.dtype)
        qkv = project_sites(self.qkv, normalized, site_index)
        qkv = qkv.reshape(len(normed), normed.shape[1], 3, heads, -1)
        return qkv.permute(2, 0, 3, 1, 4), modulation[2:]

    def finish(self, tokens, attended, modulation, site_index=None):
        gate, shift, scale, mlp_gate = modulation
        tokens = tokens + gate[:, None] * project_sites(self.output, attended, site_index)
        normalized = self.norm2(tokens.float()) * (1 + scale[:, None]) + shift[:, None]
        if site_index is not None:
            normalized = normalized.to(tokens.dtype)
        return tokens + mlp_gate[:, None] * project_sites(self.mlp, normalized, site_index)
