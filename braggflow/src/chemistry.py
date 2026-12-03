"""Subatomic element tokens shared by CSP and DNG."""
from __future__ import annotations

import math
import warnings

import torch
import torch.nn.functional as F
from pymatgen.core import Element


def subatomic_token_table(
    numbers,
    pca_dim: int = 12,
    use_scalars: bool = False,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Crystalite Subatomic Tokenization + Ghost (row 0):
    7 period + 19 group (0..18, f-block -> 0) + 4 block + 4 valence (+ optional 8 scalars),
    |G|^{-1/2} group balancing, top-pca_dim PCA, L2 normalization, plus Ghost row 0.
    """
    count = len(numbers)
    splits = (7, 19, 4, 4, 8) if use_scalars else (7, 19, 4, 4)
    descriptor = torch.zeros(count, sum(splits), dtype=dtype)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        for i, z in enumerate(numbers):
            z_int = int(z)
            element = Element.from_Z(z_int)
            period = int(element.row)
            block = "s" if z_int == 2 else element.block
            group = 0 if block == "f" else int(element.group or 0)

            descriptor[i, period - 1] = 1.0
            descriptor[i, 7 + group] = 1.0
            descriptor[i, 26 + "spdf".index(block)] = 1.0

            occupancy = {
                (shell, subshell): electrons
                for shell, subshell, electrons in element.full_electronic_structure
            }
            descriptor[i, 30:34] = torch.tensor(
                (
                    occupancy.get((period, "s"), 0) / 2.0,
                    occupancy.get((period, "p"), 0) / 6.0 if period >= 2 else 0.0,
                    occupancy.get((period - 1, "d"), 0) / 10.0 if block in "df" else 0.0,
                    occupancy.get((period - 2, "f"), 0) / 14.0 if block == "f" else 0.0,
                ),
                dtype=dtype,
            )

            if use_scalars:
                radius = float(
                    element.atomic_radius
                    or element.atomic_radius_calculated
                    or element.van_der_waals_radius
                    or 1.5
                )
                x_val = element._data.get("X", math.nan)
                x_num = float(x_val) if isinstance(x_val, (int, float)) else math.nan
                mendeleev = float(element.mendeleev_no or z_int)
                ion_raw = element.ionization_energy
                ion_e = float(ion_raw) if isinstance(ion_raw, (int, float)) else math.nan
                ea_val = element._data.get("Electron affinity", math.nan)
                elec_aff = float(ea_val) if isinstance(ea_val, (int, float)) else math.nan
                mass_log = math.log(max(float(element.atomic_mass), 1.0))
                is_metal = 1.0 if element.is_metal else (0.5 if element.is_metalloid else 0.0)
                is_metalloid = 1.0 if element.is_metalloid else 0.0
                descriptor[i, 34:42] = torch.tensor(
                    (x_num, radius, mendeleev, ion_e, elec_aff, mass_log, is_metal, is_metalloid),
                    dtype=dtype,
                )

    finite = torch.isfinite(descriptor)
    valid_count = finite.sum(dim=0).clamp_min(1)
    mean = torch.where(finite, descriptor, 0.0).sum(dim=0) / valid_count
    centered = torch.where(finite, descriptor - mean, 0.0)
    spread = (centered.square().sum(dim=0) / valid_count).sqrt()
    standardized = centered / torch.where(spread > 1e-8, spread, 1.0)

    balanced = torch.cat(
        [part / math.sqrt(float(part.shape[1])) for part in standardized.split(splits, dim=1)],
        dim=1,
    )
    balanced_centered = balanced - balanced.mean(dim=0, keepdim=True)
    _, _, vh = torch.linalg.svd(balanced_centered, full_matrices=False)
    components = vh[: int(pca_dim)]
    pivots = components.abs().argmax(dim=1)
    signs = torch.where(components[torch.arange(len(components)), pivots] >= 0.0, 1.0, -1.0)
    projected = balanced_centered @ (components * signs[:, None]).T
    normalized = F.normalize(projected, p=2, dim=-1).float()
    return torch.cat((torch.zeros(1, int(pca_dim), dtype=torch.float32), normalized), dim=0)
