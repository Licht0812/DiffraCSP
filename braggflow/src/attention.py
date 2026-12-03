"""Periodic geometry attention and its derivatives."""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _message_heads(tensor):
    # Pad the eight-head tile on chip to the tensor-core minimum of sixteen message rows.
    if tensor.shape[0] == 8:
        joined = tl.join(tensor, tl.full(tensor.shape, 0., tensor.dtype))
        return tl.reshape(tl.trans(joined, 3, 0, 1, 2), (16, tensor.shape[1], tensor.shape[2]))
    else:
        return tensor


@triton.jit
def _attention_heads(tensor, BH: tl.constexpr):
    if BH == 8:
        halves = tl.reshape(tensor, (2, BH, tensor.shape[1], tensor.shape[2]))
        first, second = tl.split(tl.trans(halves, 1, 2, 3, 0))
        return first
    else:
        return tensor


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
def _attention(q, k, v, bias, geometry, neighbors, counts, output, messages, lse,
               NQ, NK, H: tl.constexpr, D: tl.constexpr, G: tl.constexpr,
               Q: tl.constexpr, K: tl.constexpr, BD: tl.constexpr, BG: tl.constexpr,
               BH: tl.constexpr, DENSE: tl.constexpr,
               dq=None, dk=None, dv=None, dbias=None, dgeometry=None,
               primal=None, primal_messages=None, dlse=None, TANGENT: tl.constexpr = False,
               memory=None, dmemory=None, S: tl.constexpr = 0, DOT_PRECISION: tl.constexpr = "ieee"):
    batch, group = tl.program_id(1), tl.program_id(2)
    h, atom = tl.arange(0, BH), tl.program_id(0) * Q + tl.arange(0, Q)
    if G == 0:
        h += group * BH
    d, g = tl.arange(0, BD), group * BG + tl.arange(0, BG)
    active = (h[:, None] < H) & (atom[None, :] < NQ)
    qo = ((batch * H + h[:, None, None]) * NQ + atom[None, :, None]) * D + d[None, None, :]
    qm = active[:, :, None] & (d[None, None, :] < D)
    qi = tl.load(q + qo, qm, 0)
    MH: tl.constexpr = 16 if BH == 8 else BH
    attended = tl.full((BH, Q, BD), 0., tl.float32)
    message = tl.full((Q, MH, BG), 0., tl.float32)
    if TANGENT:
        normalizer = tl.load(lse + (batch * H + h[:, None]) * NQ + atom[None, :], active, 0)
        normalizer = tl.where(normalizer == -float("inf"), float("inf"), normalizer)
        dqi = tl.load(dq + qo, qm, 0).to(qi.dtype)
        total = tl.full((BH, Q), 0., tl.float32)
    else:
        maximum = tl.full((BH, Q), -float("inf"), tl.float32)
        total = tl.full((BH, Q), 0., tl.float32)
    block = batch * tl.cdiv(NQ, Q) + tl.program_id(0)
    if DENSE:
        count = NK
    else:
        count = tl.load(counts + block)
    for start in range(tl.cdiv(count, K)):
        position = start * K + tl.arange(0, K)
        enabled = position < count
        if DENSE:
            key = position
        else:
            key = tl.load(neighbors + block * NK + position, enabled, 0)
        keys, values = _load_kv(k, v, memory, batch, h, key, d, NK, H, D, S, enabled)
        keys = keys.to(qi.dtype)
        edge = ((batch * NQ + atom[None, :, None]) * (NK - S) + key[None, None, :] - S) * H + h[:, None, None]
        mask = active[:, :, None] & enabled[None, None, :]
        logits = tl.dot(qi, tl.trans(keys, 0, 2, 1), out_dtype=tl.float32, input_precision=DOT_PRECISION) * (D ** -.5)
        logits += tl.load(bias + edge, mask & (key[None, None, :] >= S), 0)
        logits = tl.where(mask, logits, -float("inf"))
        go = ((batch * NQ + atom[:, None, None]) * NK + key[None, :, None]) * G + g[None, None, :]
        gm = (atom[:, None, None] < NQ) & enabled[None, :, None] & (g[None, None, :] < G)
        if G > 0:
            feature = tl.load(geometry + go, gm, 0).to(qi.dtype)
        if TANGENT:
            p = tl.exp(logits - normalizer[:, :, None])
            dkeys, dvalues = _load_kv(dk, dv, dmemory, batch, h, key, d, NK, H, D, S, enabled)
            dkeys, dvalues = dkeys.to(qi.dtype), dvalues.to(qi.dtype)
            tangent = (tl.dot(dqi, tl.trans(keys, 0, 2, 1), out_dtype=tl.float32, input_precision=DOT_PRECISION)
                       + tl.dot(qi, tl.trans(dkeys, 0, 2, 1), out_dtype=tl.float32, input_precision=DOT_PRECISION)) * (D ** -.5)
            tangent += tl.load(dbias + edge, mask & (key[None, None, :] >= S), 0)
            weighted = (p * tangent).to(qi.dtype)
            p_dot = p.to(qi.dtype)
            if G == 0 or group == 0:
                attended += (tl.dot(p_dot, dvalues, out_dtype=tl.float32, input_precision=DOT_PRECISION)
                             + tl.dot(weighted, values.to(qi.dtype), out_dtype=tl.float32, input_precision=DOT_PRECISION))
            if G > 0:
                dp = tl.trans(_message_heads(weighted), 1, 0, 2)
                dfeature = tl.load(dgeometry + go, gm, 0).to(qi.dtype)
                message += tl.dot(dp, feature, out_dtype=tl.float32, input_precision=DOT_PRECISION)
                message += tl.dot(tl.trans(_message_heads(p_dot), 1, 0, 2), dfeature, out_dtype=tl.float32, input_precision=DOT_PRECISION)
            total += tl.sum(weighted.to(tl.float32), 2)
        else:
            maximum_next = tl.maximum(maximum, tl.max(logits, 2))
            normalizer = tl.where(maximum_next == -float("inf"), 0., maximum_next)
            rescale = tl.exp(maximum - normalizer)
            p = tl.exp(logits - normalizer[:, :, None])
            if G == 0 or group == 0:
                values = values.to(qi.dtype)
                attended = attended * rescale[:, :, None] + tl.dot(p.to(qi.dtype), values, input_precision=DOT_PRECISION)
            if G > 0:
                scale = tl.trans(tl.sum(_message_heads(rescale[:, :, None]), 2), 1, 0)
                message = message * scale[:, :, None] + tl.dot(tl.trans(_message_heads(p.to(qi.dtype)), 1, 0, 2), feature, input_precision=DOT_PRECISION)
            total = total * rescale + tl.sum(p, 2)
            maximum = maximum_next
    mh = tl.arange(0, MH)
    mo = ((batch * NQ + atom[:, None, None]) * H + mh[None, :, None]) * G + g[None, None, :]
    mm = (atom[:, None, None] < NQ) & (mh[None, :, None] < H) & (g[None, None, :] < G)
    scale = tl.trans(tl.sum(_message_heads(total[:, :, None]), 2), 1, 0)
    if TANGENT:
        message -= tl.load(primal_messages + mo, mm, 0) * scale[:, :, None]
        if G == 0 or group == 0:
            attended -= tl.load(primal + qo, qm, 0) * total[:, :, None]
            tl.store(dlse + (batch * H + h[:, None]) * NQ + atom[None, :], total, active)
    else:
        # A query with no visible key has zero attention and zero derivative.
        message /= tl.where(scale > 0, scale, 1.)[:, :, None]
        if G == 0 or group == 0:
            mass = tl.where(total > 0, total, 1.)
            attended /= mass[:, :, None]
            tl.store(lse + (batch * H + h[:, None]) * NQ + atom[None, :], maximum + tl.log(mass), active)
    if G == 0 or group == 0:
        tl.store(output + qo, attended, qm)
    tl.store(messages + mo, message, mm)


@triton.jit
def _attention_backward(q, k, v, bias, geometry, neighbors, counts, output, messages, lse, do, dm, dlse,
                       dq, dk, dv, dbias, dgeometry, NQ, NK, H: tl.constexpr,
                       D: tl.constexpr, G: tl.constexpr, Q: tl.constexpr, K: tl.constexpr,
                       BD: tl.constexpr, BG: tl.constexpr, BH: tl.constexpr, DENSE: tl.constexpr,
                       memory=None, dmemory=None, S: tl.constexpr = 0, DOT_PRECISION: tl.constexpr = "ieee"):
    batch, group = tl.program_id(1), tl.program_id(2)
    h, atom = tl.arange(0, BH), tl.program_id(0) * Q + tl.arange(0, Q)
    if G == 0:
        h += group * BH
    d, g = tl.arange(0, BD), group * BG + tl.arange(0, BG)
    active = (h[:, None] < H) & (atom[None, :] < NQ)
    qo = ((batch * H + h[:, None, None]) * NQ + atom[None, :, None]) * D + d[None, None, :]
    qm = active[:, :, None] & (d[None, None, :] < D)
    qi = tl.load(q + qo, qm, 0)
    mo = ((batch * NQ + atom[None, :, None]) * H + h[:, None, None]) * G + g[None, None, :]
    mm = active[:, :, None] & (g[None, None, :] < G)
    message_grad = tl.load(dm + mo, mm, 0)
    # Edge-channel tiles add their softmax pullbacks; AV and logsumexp contribute once.
    baseline = tl.sum(message_grad * tl.load(messages + mo, mm, 0), 2)
    grad = tl.load(do + qo, qm, 0)
    if G == 0 or group == 0:
        baseline += tl.sum(grad * tl.load(output + qo, qm, 0), 2)
        baseline -= tl.load(dlse + (batch * H + h[:, None]) * NQ + atom[None, :], active, 0)
    normalizer = tl.load(lse + (batch * H + h[:, None]) * NQ + atom[None, :], active, 0)
    normalizer = tl.where(normalizer == -float("inf"), float("inf"), normalizer)
    message_grad = tl.trans(_message_heads(message_grad.to(qi.dtype)), 1, 0, 2)
    grad_dot = grad.to(qi.dtype)
    query_grad = tl.full((BH, Q, BD), 0., tl.float32)
    block = batch * tl.cdiv(NQ, Q) + tl.program_id(0)
    if DENSE:
        count = NK
    else:
        count = tl.load(counts + block)
    for start in range(tl.cdiv(count, K)):
        position = start * K + tl.arange(0, K)
        enabled = position < count
        if DENSE:
            key = position
        else:
            key = tl.load(neighbors + block * NK + position, enabled, 0)
        ko = ((batch * H + h[:, None, None]) * (NK - S) + key[None, :, None] - S) * D + d[None, None, :]
        km = (h[:, None, None] < H) & enabled[None, :, None] & (d[None, None, :] < D)
        if S > 0:
            prefix = km & (key[None, :, None] < S)
            suffix = km & (key[None, :, None] >= S)
            memory_offset = ((batch * 2 * H + h[:, None, None]) * S + key[None, :, None]) * D + d[None, None, :]
        keys, values = _load_kv(k, v, memory, batch, h, key, d, NK, H, D, S, enabled)
        keys = keys.to(qi.dtype)
        edge = ((batch * NQ + atom[None, :, None]) * (NK - S) + key[None, None, :] - S) * H + h[:, None, None]
        mask = active[:, :, None] & enabled[None, None, :]
        logits = tl.dot(qi, tl.trans(keys, 0, 2, 1), out_dtype=tl.float32, input_precision=DOT_PRECISION) * (D ** -.5)
        logits += tl.load(bias + edge, mask & (key[None, None, :] >= S), 0)
        p = tl.where(mask, tl.exp(logits - normalizer[:, :, None]), 0)
        go = ((batch * NQ + atom[:, None, None]) * NK + key[None, :, None]) * G + g[None, None, :]
        gm = (atom[:, None, None] < NQ) & enabled[None, :, None] & (g[None, None, :] < G)
        dprob = tl.full((BH, Q, K), 0., tl.float32)
        if G > 0:
            feature = tl.load(geometry + go, gm, 0).to(qi.dtype)
            edge_grad = tl.dot(message_grad, tl.trans(feature, 0, 2, 1), input_precision=DOT_PRECISION)
            dprob = _attention_heads(tl.trans(edge_grad, 1, 0, 2), BH)
        if G == 0 or group == 0:
            values = values.to(qi.dtype)
            dprob += tl.dot(grad_dot, tl.trans(values, 0, 2, 1), input_precision=DOT_PRECISION)
            value_grad = tl.dot(tl.trans(p.to(qi.dtype), 0, 2, 1), grad_dot, input_precision=DOT_PRECISION)
            if S > 0:
                if NQ <= Q:
                    tl.store(dmemory + memory_offset + H * S * D, value_grad, prefix)
                    tl.store(dv + ko, value_grad, suffix)
                else:
                    tl.atomic_add(dmemory + memory_offset + H * S * D, value_grad, prefix, sem="relaxed")
                    tl.atomic_add(dv + ko, value_grad, suffix, sem="relaxed")
            elif NQ <= Q:
                tl.store(dv + ko, value_grad, km)
            else:
                tl.atomic_add(dv + ko, value_grad, km, sem="relaxed")
        ds = p * (dprob - baseline[:, :, None])
        query_grad += tl.dot(ds.to(qi.dtype), keys, input_precision=DOT_PRECISION) * (D ** -.5)
        key_grad = tl.dot(tl.trans(ds.to(qi.dtype), 0, 2, 1), qi, input_precision=DOT_PRECISION) * (D ** -.5)
        if S > 0:
            if NQ <= Q and G <= BG:
                tl.store(dmemory + memory_offset, key_grad, prefix)
                tl.store(dk + ko, key_grad, suffix)
            else:
                tl.atomic_add(dmemory + memory_offset, key_grad, prefix, sem="relaxed")
                tl.atomic_add(dk + ko, key_grad, suffix, sem="relaxed")
        elif NQ <= Q and G <= BG:
            tl.store(dk + ko, key_grad, km)
        else:
            tl.atomic_add(dk + ko, key_grad, km, sem="relaxed")
        edge_mask = mask & (key[None, None, :] >= S) if S > 0 else mask
        if G <= BG:
            tl.store(dbias + edge, ds, edge_mask)
        else:
            tl.atomic_add(dbias + edge, ds, edge_mask, sem="relaxed")
        if G > 0:
            compact_p = tl.trans(_message_heads(p.to(qi.dtype)), 1, 2, 0)
            tl.store(dgeometry + go, tl.dot(compact_p, message_grad, input_precision=DOT_PRECISION), gm)
    if G <= BG:
        tl.store(dq + qo, query_grad, qm)
    else:
        tl.atomic_add(dq + qo, query_grad, qm, sem="relaxed")


def _attention_tiles(atoms, keys, channels, width, dtype, memory, dense):
    if dtype == torch.float32 and torch.get_float32_matmul_precision() == "highest":
        return 16, 16
    if channels > 0 and (width > 32 or channels > 32):
        return 16, 16
    if memory is not None:
        query_block = 32
        key_block = (64 if keys <= 64 else 128) if channels == 0 and dtype == torch.bfloat16 else 32
    elif dense:
        query_block = max(16, min(32, triton.next_power_of_2(atoms)))
        key_block = max(16, min(32, triton.next_power_of_2(keys)))
    else:
        query_block = 16
        key_block = 16
    return query_block, key_block


def _edge_config(channels, width, keys, key_block, dtype):
    if channels == 0:
        ieee = dtype == torch.float32 and torch.get_float32_matmul_precision() == "highest"
        return 1, 4, (1 if ieee or keys <= key_block else 2)
    if width > 32 or channels > 32:
        edge_block = min(32 if dtype == torch.bfloat16 else 16, triton.next_power_of_2(channels))
        return max(1, edge_block), 8, 1
    edge_block = min(64 if dtype == torch.bfloat16 else 16, triton.next_power_of_2(channels))
    return max(1, edge_block), 4, (2 if keys > key_block else 1)


def _attention_forward(query, key, value, bias, geometry, neighbors, counts, tangents=None, primal=None, memory=None):
    batch, heads, atoms, width = query.shape
    spectra = memory.shape[-2] if memory is not None else 0
    keys = key.shape[-2] + spectra
    channels = geometry.shape[-1]
    dense = neighbors is None
    query_block, key_block = _attention_tiles(atoms, keys, channels, width, query.dtype, memory, dense)
    edge_block, warps, stages = _edge_config(channels, width, keys, key_block, query.dtype)
    head_block = 4 if channels == 0 else max(8, triton.next_power_of_2(heads))
    groups = triton.cdiv(heads, head_block) if channels == 0 else triton.cdiv(channels, edge_block)
    attended = torch.empty_like(query, dtype=torch.float32)
    messages = torch.empty(batch, atoms, heads, channels, device=query.device, dtype=torch.float32)
    arguments = dict(dq=None, dk=None, dv=None, dbias=None, dgeometry=None,
                     primal=None, primal_messages=None, dlse=None, dmemory=None)
    if tangents is None:
        lse = torch.empty(batch, heads, atoms, device=query.device, dtype=torch.float32)
    else:
        attended_primal, messages_primal, lse = primal
        dlse = torch.empty_like(lse)
        arguments.update(dict(zip(("dq", "dk", "dv", "dbias", "dgeometry", "dmemory"), tangents)) | {
            "dlse": dlse, "primal": attended_primal, "primal_messages": messages_primal})
    _attention[(triton.cdiv(atoms, query_block), batch, groups)](
        query, key, value, bias, geometry, neighbors, counts, attended, messages, lse,
        atoms, keys, heads, width, channels, query_block, key_block,
        triton.next_power_of_2(width), edge_block, head_block, dense,
        TANGENT=tangents is not None, memory=memory, S=spectra, **arguments,
        DOT_PRECISION="ieee" if torch.get_float32_matmul_precision() == "highest" else "tf32x3",
        num_warps=warps, num_stages=stages)
    return attended, messages, dlse if tangents is not None else lse


class _GeometryTangent(torch.autograd.Function):
    @staticmethod
    def forward(query, key, value, bias, geometry, neighbors, counts, memory, attended, messages, lse,
                dq, dk, dv, dbias, dgeometry, dmemory):
        return _attention_forward(query, key, value, bias, geometry, neighbors, counts,
                        tuple(x.contiguous() for x in (dq, dk, dv, dbias, dgeometry)) + (dmemory,),
                        (attended, messages, lse), memory)

    @staticmethod
    def setup_context(ctx, inputs, output):
        pass


class _GeometryAttention(torch.autograd.Function):
    @staticmethod
    def forward(query, key, value, bias, geometry, neighbors, counts, memory):
        return _attention_forward(query, key, value, bias, geometry, neighbors, counts, memory=memory)

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.save_for_backward(*inputs, *output)
        ctx.save_for_forward(*inputs, *output)

    @staticmethod
    def backward(ctx, attended_gradient, message_gradient, lse_gradient):
        query, key, value, bias, geometry, neighbors, counts, memory, output, messages, lse = ctx.saved_tensors
        batch, heads, atoms, width = query.shape
        spectra = memory.shape[-2] if memory is not None else 0
        keys = key.shape[-2] + spectra
        channels = geometry.shape[-1]
        dense = neighbors is None
        query_block, key_block = _attention_tiles(atoms, keys, channels, width, query.dtype, memory, dense)
        if memory is not None and key_block > 32:
            key_block = 32
        edge_block, warps, stages = _edge_config(channels, width, keys, key_block, query.dtype)
        head_block = 4 if channels == 0 else max(8, triton.next_power_of_2(heads))
        groups = triton.cdiv(heads, head_block) if channels == 0 else triton.cdiv(channels, edge_block)
        overwrite_kv = dense and atoms <= query_block and channels <= edge_block
        alloc_kv = torch.empty_like if overwrite_kv else torch.zeros_like
        dq = (torch.empty_like(query, dtype=torch.float32) if channels <= edge_block
              else torch.zeros_like(query, dtype=torch.float32))
        dk = alloc_kv(key, dtype=torch.float32)
        dv = alloc_kv(value, dtype=torch.float32)
        dmemory = alloc_kv(memory, dtype=torch.float32) if memory is not None else None
        dbias = (torch.empty_like(bias, dtype=torch.float32) if dense and channels <= edge_block
                 else torch.zeros_like(bias, dtype=torch.float32))
        dgeometry = (torch.empty_like(geometry) if dense
                     else torch.zeros_like(geometry, dtype=torch.float32))
        _attention_backward[(triton.cdiv(atoms, query_block), batch, groups)](
            query, key, value, bias, geometry, neighbors, counts, output, messages, lse,
            attended_gradient.contiguous(), message_gradient.contiguous(), lse_gradient.contiguous(),
            dq, dk, dv, dbias, dgeometry, atoms, keys, heads, width, channels,
            query_block, key_block,
            triton.next_power_of_2(width), edge_block, head_block,
            dense, memory=memory, dmemory=dmemory, S=spectra,
            DOT_PRECISION="ieee" if torch.get_float32_matmul_precision() == "highest" else "tf32x3",
            num_warps=warps, num_stages=stages)
        return (dq.to(query.dtype), dk.to(key.dtype), dv.to(value.dtype), dbias.to(bias.dtype),
                dgeometry if dgeometry.dtype == geometry.dtype else dgeometry.to(geometry.dtype),
                None, None, dmemory.to(memory.dtype) if memory is not None else None)

    @staticmethod
    def jvp(ctx, dq, dk, dv, dbias, dgeometry, dneighbors, dcounts, dmemory):
        return _GeometryTangent.apply(*ctx.saved_tensors, dq, dk, dv, dbias, dgeometry, dmemory)


@torch.library.custom_op("braggflow::geometry_attn_fwd", mutates_args=())
def _geometry_attention_forward_op(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    bias: torch.Tensor,
    geometry: torch.Tensor,
    neighbors: torch.Tensor | None,
    counts: torch.Tensor | None,
    memory: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _attention_forward(query, key, value, bias, geometry, neighbors, counts, memory=memory)


@_geometry_attention_forward_op.register_fake
def _(query, key, value, bias, geometry, neighbors, counts, memory):
    batch, heads, atoms, _ = query.shape
    channels = geometry.shape[-1]
    attended = torch.empty_like(query, dtype=torch.float32)
    messages = query.new_empty((batch, atoms, heads, channels), dtype=torch.float32)
    lse = query.new_empty((batch, heads, atoms), dtype=torch.float32)
    return attended, messages, lse


@torch.library.custom_op("braggflow::geometry_attn_bwd", mutates_args=())
def _geometry_attention_backward_op(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    bias: torch.Tensor,
    geometry: torch.Tensor,
    neighbors: torch.Tensor | None,
    counts: torch.Tensor | None,
    memory: torch.Tensor | None,
    output: torch.Tensor,
    messages: torch.Tensor,
    lse: torch.Tensor,
    attended_gradient: torch.Tensor,
    message_gradient: torch.Tensor,
    lse_gradient: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    ctx = type("_Ctx", (), {"saved_tensors": (query, key, value, bias, geometry, neighbors, counts,
                                              memory, output, messages, lse)})
    dq, dk, dv, dbias, dgeometry, _, _, dmemory = _GeometryAttention.backward(
        ctx, attended_gradient, message_gradient, lse_gradient)
    if dmemory is None:
        dmemory = query.new_empty((0,))
    return dq, dk, dv, dbias, dgeometry, dmemory


@_geometry_attention_backward_op.register_fake
def _(query, key, value, bias, geometry, neighbors, counts, memory, output, messages, lse,
      attended_gradient, message_gradient, lse_gradient):
    dmemory = torch.empty_like(memory) if memory is not None else query.new_empty((0,))
    return (torch.empty_like(query), torch.empty_like(key), torch.empty_like(value),
            torch.empty_like(bias), torch.empty_like(geometry), dmemory)


def _geometry_attention_setup(ctx, inputs, output):
    ctx.has_memory = inputs[7] is not None
    ctx.save_for_backward(*inputs, *output)


def _geometry_attention_backward_rule(ctx, attended_gradient, message_gradient, lse_gradient):
    dq, dk, dv, dbias, dgeometry, dmemory = _geometry_attention_backward_op(
        *ctx.saved_tensors, attended_gradient, message_gradient, lse_gradient)
    return dq, dk, dv, dbias, dgeometry, None, None, dmemory if ctx.has_memory else None


torch.library.register_autograd(
    "braggflow::geometry_attn_fwd", _geometry_attention_backward_rule, setup_context=_geometry_attention_setup)


def geometry_attention(query, key, value, bias, geometry, neighbors, counts, memory=None):
    if memory is not None and memory.shape[-2] == 0:
        memory = None
    if torch.compiler.is_compiling():
        return _geometry_attention_forward_op(
            query.contiguous(), key.contiguous(), value.contiguous(), bias.contiguous(),
            geometry.contiguous(), neighbors, counts, memory)
    return _GeometryAttention.apply(query.contiguous(), key.contiguous(), value.contiguous(),
                                    bias.contiguous(), geometry.contiguous(), neighbors, counts, memory)
