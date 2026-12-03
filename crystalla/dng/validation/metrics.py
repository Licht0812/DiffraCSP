"""Crystal validity and MP2020 hull energies.

Validity code: Copyright (c) Meta Platforms, Inc. and affiliates.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import smact
import torch
import triton
import triton.language as tl
from ase.data import chemical_symbols
from pymatgen.core import Structure

@lru_cache(maxsize=None)
def _oxidation_table(device):
    symbols = chemical_symbols[1:95]
    elements = smact.element_dictionary(symbols)
    options = [elements[s].oxidation_states or [] for s in symbols]
    electronegativity = [elements[s].pauling_eneg for s in symbols]
    ordered = sorted({e for e in electronegativity if e is not None})
    width = max(map(len, options))
    return tuple(torch.tensor(x, device=device, dtype=torch.int32) for x in (
        [o + [0] * (width - len(o)) for o in options], [len(o) for o in options],
        [ordered.index(e) if e is not None else -1 for e in electronegativity],
        [s in smact.metals for s in symbols]))


@triton.jit
def _charge_neutral(counts, elements, kinds, eligible, oxidation, sizes, pauling, metal, output,
                   WIDTH: tl.constexpr, STATES: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    n = tl.load(kinds + row)
    ways, all_metals, known_en = 1, True, True
    for i in range(n):
        z = tl.load(elements + row * WIDTH + i)
        ways = tl.minimum(ways * tl.load(sizes + z), 10000001)
        all_metals &= tl.load(metal + z) != 0
        known_en &= tl.load(pauling + z) >= 0
    usable = tl.load(eligible + row) & (ways > 0)
    found = usable & ((n == 1) | all_metals)
    if usable & ~found & known_en & (ways <= 10000000):
        offset = 0
        lane = tl.arange(0, BLOCK)
        while (offset < ways) & ~found:
            code = offset + lane
            charge = tl.full((BLOCK,), 0, tl.int32)
            highest_cation = tl.full((BLOCK,), -1, tl.int32)
            lowest_anion = tl.full((BLOCK,), 128, tl.int32)
            for i in range(n):
                z = tl.load(elements + row * WIDTH + i)
                radix = tl.load(sizes + z)
                state = tl.load(oxidation + z * STATES + code % radix)
                code = code // radix
                charge += state * tl.load(counts + row * WIDTH + i)
                en = tl.load(pauling + z)
                highest_cation = tl.maximum(highest_cation, tl.where(state > 0, en, -1))
                lowest_anion = tl.minimum(lowest_anion, tl.where(state < 0, en, 128))
            passed = (offset + lane < ways) & (charge == 0) & (highest_cation < lowest_anion)
            found = tl.max(passed.to(tl.int32), 0) != 0
            offset += BLOCK
    tl.store(output + row, found)


def _chemical_validity(species, eligible):
    counts = torch.zeros(len(species), 95, dtype=torch.int32, device=species.device)
    counts.scatter_add_(1, species.long().clamp(0, 94), species.ne(0).int())
    counts, elements = counts[:, 1:].topk(min(species.shape[1], 94), dim=1)
    kinds = counts.ne(0).sum(1, dtype=torch.int32)
    states, sizes, pauling, metals = _oxidation_table(species.device)
    result = torch.empty_like(eligible)
    _charge_neutral[(len(species),)](counts, elements, kinds, eligible, states, sizes, pauling, metals, result,
                                   counts.shape[1], states.shape[1], BLOCK=128)
    return result


def validity_flags(generated, device, batch_size):
    from ...src.geometry import geometry_validity

    flags = torch.empty((len(generated["species"]), 3), dtype=torch.bool, device=device)
    for start in range(0, len(generated["species"]), batch_size):
        rows = slice(start, start + batch_size)
        species, lattice, frac = (torch.as_tensor(generated[name][rows], device=device)
                                  for name in ("species", "lattice", "frac"))
        lattice = lattice.double()
        valid = species.ne(0)
        lengths = lattice.norm(dim=-1)
        cosine = (lattice * lattice.roll(1, dims=1)).sum(-1) / (lengths * lengths.roll(1, dims=1))
        angles = cosine.clamp(-1, 1).acos() * 180 / np.pi
        volume = (lattice[:, 0] * torch.linalg.cross(lattice[:, 1], lattice[:, 2])).sum(-1).abs()
        eligible = (valid.any(1) & ((species >= 0) & (species <= 94)).all(1)
                    & (torch.isfinite(frac).all(-1) | ~valid).all(1)
                    & ((angles > 50) & (angles < 130)).all(1) & (volume >= 0.1))
        # Crystalite masks the distance-matrix diagonal, including periodic images of the same site.
        structural = geometry_validity(frac, lattice, valid, .5, eligible)
        chemical = _chemical_validity(species, eligible)
        flags[rows] = torch.stack((structural, chemical, structural & chemical), dim=1)
    return flags


def build_structures(data):
    for numbers, matrix, frac in zip(data["species"], data["lattice"], data["frac"]):
        mask = numbers != 0
        species, coordinates = numbers[mask], frac[mask]
        if (mask.any() and np.all((species >= 1) & (species <= 118))
                and np.isfinite(matrix).all() and np.isfinite(coordinates).all()
                and abs(np.linalg.det(matrix)) > 1e-6):
            yield Structure(matrix, species, coordinates)
        else:
            yield None


def element_counts(species):
    counts = np.zeros((len(species), 119), dtype=np.int32)
    np.add.at(counts, (np.arange(len(species))[:, None], species), 1)
    return counts[:, 1:]
