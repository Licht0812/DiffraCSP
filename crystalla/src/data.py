"""PXRD-Bench's official splits and aligned spectrum/structure targets."""
from __future__ import annotations

import bisect
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import BatchSampler, Dataset, Sampler

EVALUATION_SPLITS = ("iid_val", "iid_test", "polymorph_ood_val", "polymorph_ood_test",
                     "prototype_ood_val", "prototype_ood_test", "composition_ood_val", "composition_ood_test",
                     "mp20_test")


def split_directory(root, manifest, split):
    return root / ("mp20_test" if manifest["dataset"] == "mp20" and split == "iid_test" else split)


def resample_xrd(angles, intensity, num_points=3500, min_angle=10., max_angle=90.):
    angles, intensity = np.asarray(angles, np.float32), np.asarray(intensity, np.float32)
    valid = np.isfinite(angles) & np.isfinite(intensity)
    angles, intensity = angles[valid], intensity[valid]
    order = np.argsort(angles)
    angles, unique = np.unique(angles[order], return_index=True)
    intensity = intensity[order][unique]
    values = np.interp(np.linspace(min_angle, max_angle, num_points, dtype=np.float32),
                       angles, intensity, left=0., right=0.).astype(np.float32)
    values = np.maximum(values, 0.)
    return values / max(float(values.max()), 1e-8) * 100.


class AtomBatchSampler(Sampler):
    def __init__(self, counts, batch_size, bins, seed, rank, num_replicas, atom_count_power=0.0,
                 shuffle_across_counts=False):
        self.batch_size = batch_size
        self.seed, self.epoch = seed, 0
        self.rank, self.num_replicas = rank, num_replicas
        self.shuffle_across_counts = bool(shuffle_across_counts)
        self.counts = torch.as_tensor(counts)
        if self.shuffle_across_counts:
            self.local_size = math.ceil(len(self.counts) / max(1, num_replicas))
            self.num_batches = math.ceil(self.local_size / batch_size)
            self.start_batch = 0
            return
        self.order = (self.counts + 3) // 4
        _, self.groups, sizes = torch.unique(torch.bucketize(self.counts, torch.tensor(bins)),
                                             return_inverse=True, return_counts=True)
        weights = sizes.double()
        if atom_count_power != 0.0:
            sums = torch.zeros(len(sizes), dtype=torch.float64)
            sums.scatter_add_(0, self.groups, self.counts.double())
            means = (sums / sizes.double().clamp_min(1.0)).clamp_min(1.0)
            weights = weights * means.pow(float(atom_count_power))
        probabilities = weights / weights.sum()
        local_sizes = (sizes + num_replicas - 1) // num_replicas
        required = (local_sizes + batch_size - 1) // batch_size
        self.num_batches = math.ceil((required / probabilities).max().item())
        quotas = probabilities * self.num_batches
        self.batches = quotas.floor().long()
        self.batches[(quotas - self.batches).argsort(descending=True)
                     [:self.num_batches - int(self.batches.sum())]] += 1
        self.start_batch = 0

    def __len__(self):
        return self.num_batches

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        if self.shuffle_across_counts:
            total = self.local_size * self.num_replicas
            perm = torch.randperm(len(self.counts), generator=generator)
            if len(perm) < total:
                repeats = math.ceil(total / max(1, len(perm)))
                perm = perm.repeat(repeats)[:total]
            pool = perm[self.rank:total:self.num_replicas]
            needed = self.num_batches * self.batch_size
            cycles = [pool]
            for _ in range(1, math.ceil(needed / max(1, len(pool)))):
                cycles.append(pool[torch.randperm(len(pool), generator=generator)])
            indices = torch.cat(cycles)[:needed].reshape(self.num_batches, self.batch_size)
            for row in range(self.start_batch, self.num_batches):
                yield indices[row].tolist()
            return
        pools = []
        for group in range(len(self.batches)):
            pool = torch.where(self.groups == group)[0]
            pool = pool[torch.randperm(len(pool), generator=generator)]
            if len(pool) < self.num_replicas:
                pool = pool.repeat(math.ceil(self.num_replicas / len(pool)))[:self.num_replicas]
            pools.append(pool[self.rank::self.num_replicas])
        grouped = []
        for pool, count in zip(pools, self.batches.tolist()):
            needed = count * self.batch_size
            cycles = [pool]
            for _ in range(1, math.ceil(needed / len(pool))):
                cycles.append(pool[torch.randperm(len(pool), generator=generator)])
            selected = torch.cat(cycles)[:needed]
            grouped.append(selected[self.order[selected].argsort(stable=True)].reshape(count, self.batch_size))
        indices = torch.cat(grouped)
        # Every rank follows the same bucket order while drawing from its own data shard.
        generator.manual_seed(self.seed + self.epoch)
        for row in torch.randperm(len(indices), generator=generator)[self.start_batch:]:
            yield indices[row].tolist()


class PXRDProfiles(Dataset):
    def __init__(self, directory):
        directory = Path(directory)
        self.directory = directory
        self.shards = json.loads((directory / "manifest.json").read_text())["shards"]
        self.offsets = [0]
        for shard in self.shards:
            self.offsets.append(self.offsets[-1] + shard["samples"])
        self.profiles = {}

    def __len__(self):
        return self.offsets[-1]

    def __getitem__(self, index):
        shard = bisect.bisect_right(self.offsets, index) - 1
        if shard not in self.profiles:
            self.profiles[shard] = np.load(
                self.directory / "pxrd" / Path(self.shards[shard]["file"]).name, mmap_mode="r")
        return torch.from_numpy(np.array(self.profiles[shard][index - self.offsets[shard]], copy=True))


class SpectrumBatchSampler(BatchSampler):
    def __init__(self, sampler, batch_size):
        super().__init__(sampler, batch_size, drop_last=True)
        self.start_batch = 0

    def __iter__(self):
        indices = list(self.sampler)
        for start in range(self.start_batch * self.batch_size, len(self) * self.batch_size, self.batch_size):
            yield indices[start:start + self.batch_size]


class CrystalTargets(PXRDProfiles):
    def __init__(self, directory, mean, std, load_spectrum=True):
        super().__init__(directory)
        self.load_spectrum = load_spectrum
        directory = Path(directory)
        shards = []
        for shard in self.shards:
            with np.load(directory / "structures" / (Path(shard["file"]).stem + ".npz")) as arrays:
                shards.append(dict(arrays))
        # Read-only NumPy labels are shared by forked DataLoader workers.
        self.arrays = {name: np.concatenate([shard[name] for shard in shards]) for name in shards[0]}
        self.arrays["cell"] = (self.arrays["cell"] - mean) / std

    def __getitem__(self, index):
        atoms = int(self.arrays["num_atoms"][index])
        item = {"index": index,
                "species": torch.from_numpy(self.arrays["species"][index, :atoms].astype(np.int64)),
                "frac": torch.from_numpy(self.arrays["frac"][index, :atoms]),
                "cell": torch.from_numpy(self.arrays["cell"][index])}
        if self.load_spectrum:
            item["pxrd"] = super().__getitem__(index)
        return item


class CompositionTargets(PXRDProfiles):
    def __init__(self, directory):
        super().__init__(directory)
        self.counts = np.empty((len(self), 118), dtype=np.uint8)
        self.num_atoms = np.empty(len(self), dtype=np.uint8)
        for start, shard in zip(self.offsets, self.shards):
            with np.load(self.directory / "structures" / (Path(shard["file"]).stem + ".npz")) as arrays:
                species = arrays["species"]
                counts = np.zeros((len(species), 119), dtype=np.uint8)
                np.add.at(counts, (np.arange(len(species))[:, None], species), 1)
                stop = start + len(species)
                self.counts[start:stop] = counts[:, 1:]
                self.num_atoms[start:stop] = arrays["num_atoms"]

    def __getitem__(self, index):
        counts = torch.from_numpy(self.counts[index].astype(np.int64))
        return {"counts": counts, "atom_count": int(self.num_atoms[index]), "present": counts.gt(0),
                "pxrd": super().__getitem__(index)}


def collate_composition(batch):
    return {name: torch.stack([torch.as_tensor(item[name]) for item in batch])
            for name in batch[0]}


def collate(batch, pad_limit=None, bins=None):
    result = {name: pad_sequence([item[name] for item in batch], batch_first=True)
              if name in ("species", "frac") else torch.stack([torch.as_tensor(item[name]) for item in batch])
              for name in batch[0]}
    current = result["species"].shape[1]
    aligned_bins = tuple((int(b) + 3) // 4 * 4 for b in (bins or ()) if b > 0)
    target = next((b for b in aligned_bins if b >= current), (current + 7) // 8 * 8)
    if pad_limit is not None and current <= pad_limit:
        target = min(target, (pad_limit + 3) // 4 * 4)
    padding = target - current
    if padding > 0:
        result["species"] = F.pad(result["species"], (0, padding))
        result["frac"] = F.pad(result["frac"], (0, 0, 0, padding))
    flat_valid = result["species"].flatten().ne(0)
    valid_idx = flat_valid.nonzero(as_tuple=True)[0]
    total = int(flat_valid.numel())
    count = int(valid_idx.numel())
    if 0 < count < int(0.80 * total):
        granularity = 512 if total >= 4096 else 256
        capacity = min(total, max(granularity, ((count + granularity - 1) // granularity) * granularity))
        if capacity < total:
            pad = capacity - count
            if pad > 0:
                invalid_idx = (~flat_valid).nonzero(as_tuple=True)[0][:pad]
                result["site_index"] = torch.cat((valid_idx, invalid_idx), dim=0)
            else:
                result["site_index"] = valid_idx
    return result
