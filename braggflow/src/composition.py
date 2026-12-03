"""PXRD-conditioned masked discrete flow for element counts."""
from __future__ import annotations

import math
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch import nn

from .composition_dp import draw_counts, Partition
from ..encoder.model import SpectrumBlock

COMPOSITION_LOSSES = ("loss", "count_nll", "atom_count_nll")


def composition_input(batch):
    species = batch["species"]
    counts = torch.zeros(len(species), 119, dtype=torch.long, device=species.device)
    counts.scatter_add_(1, species, species.ne(0).long())
    counts = counts[:, 1:]
    return {"counts": counts, "atom_count": counts.sum(1), "present": counts.gt(0), "pxrd": batch["pxrd"]}


def add_composition_loss(losses, nll, weight):
    return {**losses, "structure_loss": losses["loss"], "composition_nll": nll,
            "loss": losses["loss"] + weight * nll}


@torch.no_grad()
def composition_candidates(model, atom_count, present, profile, candidates):
    first = model.sample(len(atom_count), atom_count, present, profile, greedy=True)[:, None]
    if candidates == 1:
        return first
    remaining = candidates - 1
    sampled = model.sample(len(atom_count) * remaining, atom_count.repeat_interleave(remaining),
        present.repeat_interleave(remaining, 0), profile.repeat_interleave(remaining, 0))
    return torch.cat((first, sampled.reshape(len(atom_count), remaining, 119)), 1)


class CompositionModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.max_atoms = cfg.max_atoms
        self.sampling_steps, self.remask_rate = cfg.sampling_steps, cfg.remask_rate
        self.condition_dropout = cfg.condition_dropout
        self.mask_id = cfg.max_atoms + 1
        self.element = nn.Embedding(119, cfg.width, padding_idx=0)
        self.count = nn.Embedding(cfg.max_atoms + 2, cfg.width)
        self.atom_count = nn.Embedding(cfg.max_atoms + 1, cfg.width)
        self.register_buffer("elements", torch.arange(1, 119))
        frequency = torch.exp(-math.log(cfg.time_max_period) * torch.arange(cfg.time_features // 2)
                              / (cfg.time_features // 2 - 1))
        self.register_buffer("frequency", frequency)
        self.time = nn.Sequential(nn.Linear(cfg.time_features, cfg.width), nn.SiLU(),
                                  nn.Linear(cfg.width, cfg.width))
        self.membership = nn.Embedding(2, cfg.width)
        self.patch = nn.Conv1d(1, cfg.width, cfg.patch_size, cfg.patch_stride, cfg.patch_size // 2)
        self.patch_norm = nn.LayerNorm(cfg.width)
        slots = (cfg.spectrum_bins + 2 * (cfg.patch_size // 2) - cfg.patch_size) // cfg.patch_stride + 1
        self.spectrum_position = nn.Parameter(torch.randn(1, slots, cfg.width) * 0.02)
        self.null_spectrum = nn.Parameter(torch.zeros(1, 1, cfg.width))
        self.blocks = nn.ModuleList([
            SpectrumBlock(cfg.width, cfg.heads, cfg.feedforward_dim, dropout=cfg.dropout,
                          activation="gelu", batch_first=True, norm_first=True)
            for _ in range(cfg.depth)
        ])
        self.norm = nn.LayerNorm(cfg.width)
        self.count_head = nn.Linear(cfg.width, cfg.max_atoms + 1)

    def predict(self, noisy, time, atom_count, present, profile, keep):
        angle = time[:, None] * self.frequency[None] * (2 * math.pi)
        context = self.time(torch.cat((angle.sin(), angle.cos()), -1)) + self.atom_count(atom_count)
        tokens = self.element(self.elements)[None] + self.count(noisy)
        tokens = tokens + self.membership(present.long())
        profile = profile / profile.amax(-1, keepdim=True)
        spectrum = self.patch_norm(self.patch(profile[:, None]).transpose(1, 2))
        spectrum = spectrum + self.spectrum_position
        spectrum = torch.where(keep[:, None, None], spectrum, self.null_spectrum)
        tokens = torch.cat((tokens, spectrum), 1)
        tokens = tokens + context[:, None]
        for block in self.blocks:
            tokens = block(tokens)
        with torch.autocast(device_type=noisy.device.type, enabled=False):
            logits = self.count_head(self.norm(tokens[:, :118]).float())
        choices = torch.arange(self.max_atoms + 1, device=noisy.device)
        slope = (logits[:, :, 1] - logits[:, :, 0]).mean(1)
        span = logits.amax((1, 2)) - logits.amin((1, 2))
        allowed = choices[None, None] <= atom_count[:, None, None]
        allowed = allowed & torch.where(present[:, :, None], choices[None, None] > 0,
                                         choices[None, None] == 0)
        # Revealed counts are observations of the endpoint, including revealed zeros.
        allowed = allowed & (noisy[:, :, None].eq(self.mask_id) | choices[None, None].eq(noisy[:, :, None]))
        logits = logits.masked_fill(~allowed, -torch.inf)
        # Exponential tilting preserves the fixed-N law and centers its sum distribution at N.
        with torch.no_grad():
            bound = span + math.log(118 * (self.max_atoms + 1)**2 / torch.finfo(torch.float32).eps)
            lower, upper = -bound, bound
            for _ in range(24):
                middle = (lower + upper) * 0.5
                probabilities = (logits - middle[:, None, None] * choices).softmax(-1)
                expected = (probabilities * choices).sum((1, 2))
                increase = expected > atom_count
                lower = torch.where(increase, middle, lower)
                upper = torch.where(increase, upper, middle)
            tilt = (lower + upper) * 0.5
        # Project the zero-gradient common linear offset despite FP32 roundoff in the DP.
        tilt = tilt + (slope - slope.detach())
        return F.log_softmax(logits - tilt[:, None, None] * choices, dim=-1).contiguous()

    def forward(self, batch):
        target = batch["counts"]
        time = torch.rand(len(target), device=target.device)
        masked = torch.rand_like(target, dtype=torch.float32) >= time[:, None]
        present = batch["present"]
        masked = masked & present
        noisy = target.masked_fill(masked, self.mask_id)
        keep = (torch.rand_like(time) >= self.condition_dropout if self.training
                else torch.ones_like(time, dtype=torch.bool))
        logits = self.predict(noisy, time, batch["atom_count"], present, batch["pxrd"], keep)
        partition = Partition.apply(logits, batch["atom_count"])
        score = logits.gather(-1, target[:, :, None]).squeeze(-1).sum(1)
        count_nll = (partition - score).mean()
        return {"loss": count_nll, "count_nll": count_nll,
                "atom_count_nll": count_nll.new_zeros(())}

    @torch.no_grad()
    def sample(self, batch_size, atom_count, present, profile, greedy=False):
        device = self.elements.device
        noisy = torch.full((batch_size, 118), self.mask_id, dtype=torch.long, device=device)
        keep = torch.ones(batch_size, dtype=torch.bool, device=device)
        noisy = noisy.masked_fill(~present, 0)
        for step in range(self.sampling_steps):
            start, end = step / self.sampling_steps, (step + 1) / self.sampling_steps
            remask = self.remask_rate * (end - start) * (1 - end)
            noisy = noisy.masked_fill(torch.rand_like(noisy, dtype=torch.float32) < remask, self.mask_id)
            noisy = noisy.masked_fill(~present, 0)
            # Remasking moves the mask path to start*(1-remask), then advances to end.
            effective = start * (1 - remask)
            time = torch.full((batch_size,), effective, device=device)
            logits = self.predict(noisy, time, atom_count, present, profile, keep)
            completion = draw_counts(logits, atom_count, greedy)
            reveal = torch.rand_like(noisy, dtype=torch.float32) < (end - effective) / (1 - effective)
            noisy = torch.where(noisy.eq(self.mask_id) & reveal, completion, noisy)
        return F.pad(noisy, (1, 0))


def species_from_counts(counts):
    sizes = counts.sum(1)
    positions = torch.arange(int(sizes.max()), device=counts.device).expand(len(counts), -1).contiguous()
    species = torch.searchsorted(counts.cumsum(1), positions, right=True)
    return species.masked_fill(positions >= sizes[:, None], 0)


def load_composition(path, device):
    saved = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    paired = "composition" in saved
    cfg = SimpleNamespace(**saved["composition_config" if paired else "config"])
    model = CompositionModel(cfg)
    model.load_state_dict(saved["composition" if paired else "model"])
    return model.to(device).requires_grad_(False).eval(), cfg
