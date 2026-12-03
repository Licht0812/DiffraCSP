"""GPU normalization and sampling of integer counts constrained to sum to N."""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _log_sum(values, AXIS: tl.constexpr):
    maximum = tl.max(values, AXIS)
    shift = tl.where(maximum > -float("inf"), maximum, 0.)
    return shift + tl.log(tl.sum(tl.exp(values - tl.expand_dims(shift, AXIS)), AXIS))


@triton.jit
def _forward_kernel(logits, totals, alpha, partition, ELEMENTS: tl.constexpr,
             CHOICES: tl.constexpr, BLOCK: tl.constexpr, MAXIMUM: tl.constexpr):
    row = tl.program_id(0)
    index = tl.arange(0, BLOCK)
    base = row * (ELEMENTS + 1) * CHOICES
    previous = tl.where(index == 0, 0., -float("inf"))
    tl.store(alpha + base + index, previous, index < CHOICES)
    difference = index[:, None] - index[None, :]
    valid = (difference >= 0) & (index[:, None] < CHOICES) & (index[None, :] < CHOICES)
    for element in range(ELEMENTS):
        location = (row * ELEMENTS + element) * CHOICES
        weight = tl.load(logits + location + index, index < CHOICES, -float("inf"))
        if (tl.load(logits + location + 1) == -float("inf")) & (tl.load(logits + location) > -float("inf")):
            previous += tl.sum(tl.where(index == 0, weight, 0.), 0)
        else:
            expanded = tl.broadcast_to(previous[:, None], (BLOCK, BLOCK))
            value = tl.gather(expanded, tl.maximum(difference, 0), 0) + weight[None, :]
            value = tl.where(valid, value, -float("inf"))
            if MAXIMUM:
                previous = tl.max(value, 1)
            else:
                previous = _log_sum(value, 1)
        tl.store(alpha + base + (element + 1) * CHOICES + index, previous, index < CHOICES)
    total = tl.load(totals + row)
    tl.store(partition + row, tl.max(tl.where(index == total, previous, -float("inf")), 0))


@triton.jit
def _backward_kernel(logits, totals, alpha, partition, upstream, gradient,
              ELEMENTS: tl.constexpr, CHOICES: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    index = tl.arange(0, BLOCK)
    suffix = tl.where(index == tl.load(totals + row), 0., -float("inf"))
    total = tl.load(partition + row)
    derivative = tl.load(upstream + row)
    combined = index[:, None] + index[None, :]
    valid = (combined < CHOICES) & (index[:, None] < CHOICES) & (index[None, :] < CHOICES)
    for offset in range(ELEMENTS):
        element = ELEMENTS - offset - 1
        location = (row * ELEMENTS + element) * CHOICES
        weight = tl.load(logits + location + index, index < CHOICES, -float("inf"))
        if (tl.load(logits + location + 1) == -float("inf")) & (tl.load(logits + location) > -float("inf")):
            marginal = tl.where(index == 0, 1., 0.)
            suffix += tl.sum(tl.where(index == 0, weight, 0.), 0)
        else:
            expanded = tl.broadcast_to(suffix[:, None], (BLOCK, BLOCK))
            value = tl.gather(expanded, tl.minimum(combined, BLOCK - 1), 0) + weight[None, :]
            value = tl.where(valid, value, -float("inf"))
            prefix = tl.load(alpha + (row * (ELEMENTS + 1) + element) * CHOICES + index,
                             index < CHOICES, -float("inf"))
            marginal = tl.sum(tl.exp(prefix[:, None] + value - total), 0)
            marginal = marginal / tl.sum(marginal, 0)
            suffix = _log_sum(value, 1)
        tl.store(gradient + location + index, marginal * derivative, index < CHOICES)


@triton.jit
def _sample_kernel(logits, totals, alpha, seed, result, ELEMENTS: tl.constexpr,
            CHOICES: tl.constexpr, BLOCK: tl.constexpr, GREEDY: tl.constexpr):
    row = tl.program_id(0)
    index = tl.arange(0, BLOCK)
    random_seed = tl.load(seed)
    remaining = tl.load(totals + row)
    for offset in range(ELEMENTS):
        element = ELEMENTS - offset - 1
        value = remaining - index
        prefix = tl.load(alpha + (row * (ELEMENTS + 1) + element) * CHOICES + value,
                         (value >= 0) & (index < CHOICES), -float("inf"))
        weight = tl.load(logits + (row * ELEMENTS + element) * CHOICES + index,
                         index < CHOICES, -float("inf"))
        score = prefix + weight
        if not GREEDY:
            uniform = tl.maximum(tl.rand(random_seed, (row * ELEMENTS + offset) * BLOCK + index), 2.**-24)
            score -= tl.log(-tl.log(uniform))
        count = tl.argmax(score, 0)
        tl.store(result + row * ELEMENTS + element, count)
        remaining -= count


def forward_partition(logits, totals, maximum=False):
    batch, elements, choices = logits.shape
    alpha = logits.new_empty(batch, elements + 1, choices)
    partition = logits.new_empty(batch)
    _forward_kernel[(batch,)](logits, totals, alpha, partition, elements, choices,
                       triton.next_power_of_2(choices), maximum, num_warps=4)
    return partition, alpha


class Partition(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, totals):
        partition, alpha = forward_partition(logits, totals)
        ctx.save_for_backward(logits, totals, partition, alpha)
        return partition

    @staticmethod
    def backward(ctx, upstream):
        logits, totals, partition, alpha = ctx.saved_tensors
        upstream = upstream.contiguous()
        batch, elements, choices = logits.shape
        gradient = torch.empty_like(logits)
        _backward_kernel[(batch,)](logits, totals, alpha, partition, upstream, gradient,
                            elements, choices, triton.next_power_of_2(choices), num_warps=4)
        return gradient, None


def draw_counts(logits, totals, greedy):
    _, alpha = forward_partition(logits, totals, maximum=greedy)
    batch, elements, choices = logits.shape
    result = torch.empty(batch, elements, dtype=torch.int64, device=logits.device)
    seed = torch.randint(0, 2**31, (), device=logits.device)
    _sample_kernel[(batch,)](logits, totals, alpha, seed, result, elements, choices,
                      triton.next_power_of_2(choices), greedy, num_warps=4)
    return result
