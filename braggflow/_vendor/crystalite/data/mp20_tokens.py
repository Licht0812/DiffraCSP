import os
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


def tokens_to_eval_dict(item: dict, sample_idx: int = 0) -> dict:
    mask = ~_to_numpy(item["pad_mask"]).astype(bool)
    atom_types = _to_numpy(item["A0"])[mask]
    frac_coords = _to_numpy(item["F1"])[mask]
    lengths, angles = decode_Y1(item["Y1"])
    return {
        "frac_coords": frac_coords,
        "atom_types": atom_types,
        "lengths": lengths,
        "angles": angles,
        "sample_idx": sample_idx,
    }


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
    try:
        return tokens_to_structure(item)
    except (ValueError, ArithmeticError, np.linalg.LinAlgError):
        return None


def translate_frac_coords(frac_coords, pad_mask, rng=None):
    coords = _to_numpy(frac_coords).copy()
    mask = ~_to_numpy(pad_mask).astype(bool)
    if mask.any():
        if rng is None:
            # Use NumPy's global RNG so caller-level seeding can control augmentation.
            delta = np.random.random(3).astype(np.float32)
        else:
            try:
                delta = rng.random(3, dtype=np.float32)
            except TypeError:
                delta = np.asarray(rng.random(3), dtype=np.float32)
        coords[mask] = (coords[mask] + delta) % 1.0
    return coords


class MP20Tokens(Dataset):
    """
    Plain PyTorch dataset returning dicts with:
      A0: (NMAX,) long
      F1: (NMAX,3) float
      Y1: (6,) float
      pad_mask: (NMAX,) bool   True where padded
    """

    def __init__(
        self,
        root: str,
        force_reprocess: bool = False,
        augment_translate: bool = False,
        prop_list: list[str] | None = None,
        split: str = "all",
        nmax: int = MAX_ATOMS,
    ):
        self.root = root
        self.augment_translate = augment_translate
        self.prop_list = prop_list or []
        self.split = split
        self.nmax = int(nmax)
        if self.nmax <= 0:
            raise ValueError(f"nmax must be > 0, got {self.nmax}.")
        os.makedirs(root, exist_ok=True)

        split_name = "all" if split is None else split
        self.split_name = split_name
        self.cache_suffix = "" if self.nmax == MAX_ATOMS else f"_nmax{self.nmax}"
        self.raw_csv = os.path.join(root, "raw", f"{split_name}.csv")
        self.proc_pt = os.path.join(
            root, "processed", f"mp20_tokens_{split_name}{self.cache_suffix}.pt"
        )
        os.makedirs(os.path.dirname(self.raw_csv), exist_ok=True)
        os.makedirs(os.path.dirname(self.proc_pt), exist_ok=True)

        if force_reprocess or (not os.path.exists(self.proc_pt)):
            self._download_if_needed()
            self._process_and_save()

        self.items = torch.load(self.proc_pt, weights_only=False)

    def _download_if_needed(self):
        if os.path.exists(self.raw_csv):
            return
        from huggingface_hub import hf_hub_download

        if self.split not in ("all", None):
            raise FileNotFoundError(
                f"Missing split CSV: {self.raw_csv}. Provide raw/{self.split}.csv."
            )

        hf_hub_download(
            repo_id="chaitjo/MP20_ADiT",
            filename="raw/all.csv",
            repo_type="dataset",
            local_dir=self.root,
        )

    def _process_and_save(self):
        raw_cache = os.path.join(
            self.root, "raw", f"{self.split_name}_tokens{self.cache_suffix}.pt"
        )
        cached_data = None
        if os.path.exists(raw_cache):
            cached_data = torch.load(raw_cache, weights_only=False)
            if self.prop_list:
                sample = cached_data[0] if cached_data else {}
                missing_props = [k for k in self.prop_list if k not in sample]
                if missing_props:
                    cached_data = None
        if cached_data is None:
            from .preprocessing import preprocess

            cached_data = preprocess(self.raw_csv, num_workers=32, prop_list=self.prop_list)
            torch.save(cached_data, raw_cache)

        items = []
        initial_total = len(cached_data)
        for d in cached_data:
            ga = d["graph_arrays"]
            atom_types = np.array(ga["atom_types"], dtype=np.int64)  # atomic numbers
            frac_coords = np.array(ga["frac_coords"], dtype=np.float32)
            lengths = np.array(ga["lengths"], dtype=np.float32)
            angles = np.array(ga["angles"], dtype=np.float32)
            n = int(ga["num_atoms"])

            # Strict filtering to match nmax.
            if n > self.nmax:
                continue
            if atom_types.max(initial=0) > MAX_ATOMIC_NUMBER:
                continue

            # Build padded tensors
            A0 = np.zeros((self.nmax,), dtype=np.int64)
            A0[:n] = atom_types

            F1 = np.zeros((self.nmax, 3), dtype=np.float32)
            F1[:n] = frac_coords % 1.0

            Y1 = lattice_to_Y(lengths, angles)

            pad_mask = np.ones((self.nmax,), dtype=np.bool_)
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
            if self.prop_list:
                for k in self.prop_list:
                    if k in d:
                        items[-1][k] = d[k]

        torch.save(items, self.proc_pt)
        self.items = items
        final_retention = len(items)

        # Write human-readable stats about filtering.
        filtered_out = initial_total - final_retention
        filtered_pct = (filtered_out / initial_total * 100.0) if initial_total else 0.0
        info_path = os.path.join(
            self.root,
            "processed",
            f"mp20_tokens_{self.split_name}{self.cache_suffix}_info.txt",
        )
        with open(info_path, "w", encoding="utf-8") as f:
            f.write(
                "MP20Tokens preprocessing summary\n"
                f"split: {self.split_name}\n"
                f"total_raw: {initial_total}\n"
                f"kept_after_filters: {final_retention}\n"
                f"filtered_out: {filtered_out}\n"
                f"filtered_pct: {filtered_pct:.2f}%\n"
                "filters:\n"
                f" - num_atoms <= NMAX ({self.nmax})\n"
                f" - max_atomic_number <= VZ ({MAX_ATOMIC_NUMBER})\n"
            )

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        item = self.items[idx]
        if not self.augment_translate:
            return item

        out = dict(item)
        out["F1"] = torch.from_numpy(translate_frac_coords(out["F1"], out["pad_mask"]))
        return out
