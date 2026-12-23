from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import numpy as np
from torch.utils.data import Dataset
from pymatgen.core.lattice import Lattice
from pymatgen.core.structure import Structure
from pymatgen.core.periodic_table import Element

MAX_ATOMS = 20
MAX_ATOMIC_NUMBER = 94


def lattice_to_Y(lengths, angles_deg):
    """
    Encode lattice parameters to Y representation.
    """
    a, b, c = lengths
    alpha, beta, gamma = angles_deg
    return np.array(
        [
            np.log(a),
            np.log(b),
            np.log(c),
            np.cos(np.deg2rad(alpha)),
            np.cos(np.deg2rad(beta)),
            np.cos(np.deg2rad(gamma)),
        ],
        dtype=np.float32,
    )


def _to_numpy(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def decode_Y1(y1):
    y1 = _to_numpy(y1)
    lengths = np.exp(y1[:3])
    angles = np.degrees(np.arccos(np.clip(y1[3:], -1.0, 1.0)))
    return lengths.astype(np.float32), angles.astype(np.float32)


def tokens_to_structure(item: dict):
    mask = ~_to_numpy(item["pad_mask"]).astype(bool)
    atom_types = _to_numpy(item["A0"])[mask]
    if (atom_types <= 0).any(): # invalid atomic numbers - PAD is 0
        raise ValueError("Found non-positive atomic number in unpadded positions.")
    species = [Element.from_Z(int(z)) for z in atom_types]
    frac_coords = _to_numpy(item["F1"])[mask]
    lengths, angles = decode_Y1(item["Y1"])
    lattice = Lattice.from_parameters(*(lengths.tolist() + angles.tolist()))
    return Structure(
        lattice=lattice,
        species=species,
        coords=frac_coords,
        coords_are_cartesian=False,
    )


def generated_structure(item):
    if item is None:
        return None
    try:
        return tokens_to_structure(item)
    except (ValueError, ArithmeticError, np.linalg.LinAlgError):
        return None


class MP20Tokens(Dataset):
    """
    Plain PyTorch dataset returning dicts with:
      A0: (NMAX,) long
      F1: (NMAX,3) float
      Y1: (6,) float
      pad_mask: (NMAX,) bool   True where padded
    """

    def __init__(self, root, split="all", nmax=MAX_ATOMS):
        root = Path(root)
        suffix = "" if nmax == MAX_ATOMS else f"_nmax{nmax}"
        processed = root / "processed" / f"mp20_tokens_{split}{suffix}.pt"
        if processed.exists():
            self.items = torch.load(processed, weights_only=False)
            return
        raw_cache = root / "raw" / f"{split}_tokens{suffix}.pt"
        if raw_cache.exists():
            records = torch.load(raw_cache, weights_only=False)
        else:
            from .preprocessing import preprocess

            records = preprocess(root / "raw" / f"{split}.csv")
        items = []
        for d in records:
            ga = d["graph_arrays"]
            atom_types = np.array(ga["atom_types"], dtype=np.int64)  # atomic numbers
            frac_coords = np.array(ga["frac_coords"], dtype=np.float32)
            lengths = np.array(ga["lengths"], dtype=np.float32)
            angles = np.array(ga["angles"], dtype=np.float32)
            n = int(ga["num_atoms"])

            if n > nmax or atom_types.max(initial=0) > MAX_ATOMIC_NUMBER:
                continue

            A0 = np.zeros((nmax,), dtype=np.int64)
            A0[:n] = atom_types

            F1 = np.zeros((nmax, 3), dtype=np.float32)
            F1[:n] = frac_coords % 1.0

            Y1 = lattice_to_Y(lengths, angles)

            pad_mask = np.ones((nmax,), dtype=np.bool_)
            pad_mask[:n] = False

            items.append(
                {
                    "mp_id": d.get("mp_id", d.get("material_id", None)),
                    "A0": torch.from_numpy(A0),
                    "F1": torch.from_numpy(F1),
                    "Y1": torch.from_numpy(Y1),
                    "pad_mask": torch.from_numpy(pad_mask),
                    "num_atoms": n,
                }
            )

        processed.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=processed.parent) as directory:
            temporary = Path(directory) / processed.name
            torch.save(items, temporary)
            temporary.replace(processed)
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]
