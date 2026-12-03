"""Dense attention over spectrum and crystal tokens with a crystal-pair bias."""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _load_kv(k, v, memory, batch, h, key, d, NK, H: tl.constexpr,
            D: tl.constexpr, S: tl.constexpr, enabled):
    # Read the shared spectrum in place while retaining one softmax over both key sources.
    offset = ((batch * H + h[:, None, None]) * (NK - S) + key[None, :, None] - S) * D + d[None, None, :]
    mask = (h[:, None, None] < H) & enabled[None, :, None] & (d[None, None, :] < D)
    suffix = mask & (key[None, :, None] >= S)
    keys, values = tl.load(k + offset, suffix, 0), tl.load(v + offset, suffix, 0)
    if S > 0:
        prefix = mask & (key[None, :, None] < S)
        offset = ((batch * 2 * H + h[:, None, None]) * S + key[None, :, None]) * D + d[None, None, :]
        keys += tl.load(memory + offset, prefix, 0)
        values += tl.load(memory + offset + H * S * D, prefix, 0)
    return keys, values


@triton.jit
def _attention(q, k, v, bias, memory, output, lse, NQ, NK, H: tl.constexpr, D: tl.constexpr,
               S: tl.constexpr, Q: tl.constexpr, K: tl.constexpr, BD: tl.constexpr, BH: tl.constexpr,
               DOT_PRECISION: tl.constexpr):
    batch = tl.program_id(1)
    h = tl.program_id(2) * BH + tl.arange(0, BH)
    atom = tl.program_id(0) * Q + tl.arange(0, Q)
    d = tl.arange(0, BD)
    active = (h[:, None] < H) & (atom[None, :] < NQ)
    qo = ((batch * H + h[:, None, None]) * NQ + atom[None, :, None]) * D + d[None, None, :]
    qm = active[:, :, None] & (d[None, None, :] < D)
    qi = tl.load(q + qo, qm, 0)
    attended = tl.full((BH, Q, BD), 0., tl.float32)
    maximum = tl.full((BH, Q), -float("inf"), tl.float32)
    total = tl.full((BH, Q), 0., tl.float32)
    for start in range(tl.cdiv(NK, K)):
        key = start * K + tl.arange(0, K)
        enabled = key < NK
        keys, values = _load_kv(k, v, memory, batch, h, key, d, NK, H, D, S, enabled)
        edge = ((batch * NQ + atom[None, :, None]) * (NK - S) + key[None, None, :] - S) * H + h[:, None, None]
        mask = active[:, :, None] & enabled[None, None, :]
        logits = tl.dot(qi, tl.trans(keys.to(qi.dtype), 0, 2, 1), input_precision=DOT_PRECISION) * (D ** -.5)
        logits += tl.load(bias + edge, mask & (key[None, None, :] >= S), 0)
        logits = tl.where(mask, logits, -float("inf"))
        maximum_next = tl.maximum(maximum, tl.max(logits, 2))
        normalizer = tl.where(maximum_next == -float("inf"), 0., maximum_next)
        rescale = tl.exp(maximum - normalizer)
        p = tl.exp(logits - normalizer[:, :, None])
        attended = attended * rescale[:, :, None] + tl.dot(p.to(qi.dtype), values.to(qi.dtype), input_precision=DOT_PRECISION)
        total = total * rescale + tl.sum(p, 2)
        maximum = maximum_next
    mass = tl.where(total > 0, total, 1.)
    tl.store(lse + (batch * H + h[:, None]) * NQ + atom[None, :], maximum + tl.log(mass), active)
    tl.store(output + qo, attended / mass[:, :, None], qm)


@triton.jit
def _attention_backward(q, k, v, bias, memory, output, lse, do, dq, dk, dv, dbias, dmemory,
                        NQ, NK, H: tl.constexpr, D: tl.constexpr, S: tl.constexpr,
                        Q: tl.constexpr, K: tl.constexpr, BD: tl.constexpr, BH: tl.constexpr, DOT_PRECISION: tl.constexpr):
    batch = tl.program_id(1)
    h = tl.program_id(2) * BH + tl.arange(0, BH)
    atom = tl.program_id(0) * Q + tl.arange(0, Q)
    d = tl.arange(0, BD)
    active = (h[:, None] < H) & (atom[None, :] < NQ)
    qo = ((batch * H + h[:, None, None]) * NQ + atom[None, :, None]) * D + d[None, None, :]
    qm = active[:, :, None] & (d[None, None, :] < D)
    qi = tl.load(q + qo, qm, 0)
    grad = tl.load(do + qo, qm, 0)
    baseline = tl.sum(grad * tl.load(output + qo, qm, 0), 2)
    normalizer = tl.load(lse + (batch * H + h[:, None]) * NQ + atom[None, :], active, 0)
    normalizer = tl.where(normalizer == -float("inf"), float("inf"), normalizer)
    grad_dot = grad.to(qi.dtype)
    query_grad = tl.full((BH, Q, BD), 0., tl.float32)
    for start in range(tl.cdiv(NK, K)):
        key = start * K + tl.arange(0, K)
        enabled = key < NK
        ko = ((batch * H + h[:, None, None]) * (NK - S) + key[None, :, None] - S) * D + d[None, None, :]
        km = (h[:, None, None] < H) & enabled[None, :, None] & (d[None, None, :] < D)
        suffix = km & (key[None, :, None] >= S)
        keys, values = _load_kv(k, v, memory, batch, h, key, d, NK, H, D, S, enabled)
        keys = keys.to(qi.dtype)
        edge = ((batch * NQ + atom[None, :, None]) * (NK - S) + key[None, None, :] - S) * H + h[:, None, None]
        mask = active[:, :, None] & enabled[None, None, :]
        edge_mask = mask & (key[None, None, :] >= S)
        logits = tl.dot(qi, tl.trans(keys, 0, 2, 1), input_precision=DOT_PRECISION) * (D ** -.5)
        logits += tl.load(bias + edge, edge_mask, 0)
        p = tl.where(mask, tl.exp(logits - normalizer[:, :, None]), 0)
        dprob = tl.dot(grad_dot, tl.trans(values.to(qi.dtype), 0, 2, 1), input_precision=DOT_PRECISION)
        value_grad = tl.dot(tl.trans(p.to(qi.dtype), 0, 2, 1), grad_dot, input_precision=DOT_PRECISION)
        ds = p * (dprob - baseline[:, :, None])
        query_grad += tl.dot(ds.to(qi.dtype), keys, input_precision=DOT_PRECISION) * (D ** -.5)
        key_grad = tl.dot(tl.trans(ds.to(qi.dtype), 0, 2, 1), qi, input_precision=DOT_PRECISION) * (D ** -.5)
        prefix = km & (key[None, :, None] < S)
        mo = ((batch * 2 * H + h[:, None, None]) * S + key[None, :, None]) * D + d[None, None, :]
        if NQ <= Q:
            tl.store(dk + ko, key_grad, suffix)
            tl.store(dv + ko, value_grad, suffix)
            tl.store(dmemory + mo, key_grad, prefix)
            tl.store(dmemory + mo + H * S * D, value_grad, prefix)
        else:
            tl.atomic_add(dk + ko, key_grad, suffix, sem="relaxed")
            tl.atomic_add(dv + ko, value_grad, suffix, sem="relaxed")
            tl.atomic_add(dmemory + mo, key_grad, prefix, sem="relaxed")
            tl.atomic_add(dmemory + mo + H * S * D, value_grad, prefix, sem="relaxed")
        tl.store(dbias + edge, ds, edge_mask)
    tl.store(dq + qo, query_grad, qm)


def _attention_tiles(keys, dtype, backward=False):
    ieee = torch.get_float32_matmul_precision() == "highest"
    if ieee and dtype == torch.float32:
        return 16, 16, 1
    key_block = (64 if keys <= 64 else 128) if dtype == torch.bfloat16 and not backward else 32
    stages = 1 if keys <= key_block else 2
    return 32, key_block, stages


@torch.library.custom_op("crystalla::geometry_attn_fwd", mutates_args=())
def _attention_forward_op(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, bias: torch.Tensor,
                          memory: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    batch, heads, atoms, width = query.shape
    spectra = memory.shape[-2]
    keys = key.shape[-2] + spectra
    q_tile, k_tile, stages = _attention_tiles(keys, query.dtype)
    output = torch.empty_like(query, dtype=torch.float32)
    lse = query.new_empty((batch, heads, atoms), dtype=torch.float32)
    _attention[(triton.cdiv(atoms, q_tile), batch, triton.cdiv(heads, 4))](
        query, key, value, bias, memory, output, lse, atoms, keys, heads, width, spectra,
        q_tile, k_tile, triton.next_power_of_2(width), 4,
        DOT_PRECISION="ieee" if torch.get_float32_matmul_precision() == "highest" else "tf32x3",
        num_warps=4, num_stages=stages)
    return output, lse


@_attention_forward_op.register_fake
def _(query, key, value, bias, memory):
    return torch.empty_like(query, dtype=torch.float32), query.new_empty(query.shape[:3], dtype=torch.float32)


@torch.library.custom_op("crystalla::geometry_attn_bwd", mutates_args=())
def _attention_backward_op(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, bias: torch.Tensor,
                           memory: torch.Tensor, output: torch.Tensor, lse: torch.Tensor,
                           grad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    batch, heads, atoms, width = query.shape
    spectra = memory.shape[-2]
    keys = key.shape[-2] + spectra
    q_tile, k_tile, stages = _attention_tiles(keys, query.dtype, backward=True)
    alloc_kv = torch.empty_like if atoms <= q_tile else torch.zeros_like
    dq, dbias = torch.empty_like(query, dtype=torch.float32), torch.empty_like(bias, dtype=torch.float32)
    dk, dv, dmemory = (alloc_kv(t, dtype=torch.float32) for t in (key, value, memory))
    _attention_backward[(triton.cdiv(atoms, q_tile), batch, triton.cdiv(heads, 4))](
        query, key, value, bias, memory, output, lse, grad.contiguous(), dq, dk, dv, dbias, dmemory,
        atoms, keys, heads, width, spectra, q_tile, k_tile, triton.next_power_of_2(width), 4,
        DOT_PRECISION="ieee" if torch.get_float32_matmul_precision() == "highest" else "tf32x3",
        num_warps=4, num_stages=stages)
    return dq.to(query.dtype), dk.to(key.dtype), dv.to(value.dtype), dbias.to(bias.dtype), dmemory.to(memory.dtype)


@_attention_backward_op.register_fake
def _(query, key, value, bias, memory, output, lse, grad):
    return tuple(torch.empty_like(t) for t in (query, key, value, bias, memory))


def _attention_setup(ctx, inputs, output):
    ctx.save_for_backward(*inputs, *output)
    ctx.mark_non_differentiable(output[1])


def _attention_backward_rule(ctx, grad, _lse_grad):
    return _attention_backward_op(*ctx.saved_tensors, grad)


torch.library.register_autograd(_attention_forward_op, _attention_backward_rule, setup_context=_attention_setup)


def geometry_attention(query, key, value, bias, memory):
    return _attention_forward_op(query.contiguous(), key.contiguous(), value.contiguous(), bias.contiguous(), memory.contiguous())[0]
