"""Evaluate saved DNG structures: validity, uniqueness, novelty and stability."""
from __future__ import annotations

import os
import warnings
from pathlib import Path

from crystalla.utils import PROJECT_ROOT, bind_cpus

import numpy as np
from pymatgen.core import Structure
from threadpoolctl import threadpool_limits

from crystalla._vendor.crystalite.eval.uniqueness_novelty import compute_uniqueness_novelty
from crystalla._vendor.crystalite.eval.stability import load_phase_diagram
from crystalla._vendor.crystalite.utils.relaxation import compute_e_above_hull_mp2020_like
from .metrics import build_structures, element_counts


RUNTIME = PROJECT_ROOT / "output/runtime"


def _configure_worker_env(cpus=None):
    if cpus is not None:
        bind_cpus(cpus)
    (RUNTIME / "cache" / "torch" / "kernels").mkdir(parents=True, exist_ok=True)
    os.environ.update({name: str(RUNTIME / directory) for name, directory in (
        ("TMPDIR", ""), ("TMP", ""), ("TEMP", ""), ("XDG_CACHE_HOME", "cache"),
        ("TORCHINDUCTOR_CACHE_DIR", "torchinductor"), ("TRITON_CACHE_DIR", "triton"),
        ("TORCH_EXTENSIONS_DIR", "torch-extensions"), ("CUDA_CACHE_PATH", "cuda"),
        ("WARP_CACHE_PATH", "crystalite-warp"), ("MPLCONFIGDIR", "matplotlib"))})
    os.environ["PYTHONNOUSERSITE"] = "1"
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[name] = "1"
    threadpool_limits(limits=1)


def read_reference(directory, fields=("species", "frac", "cell", "num_atoms")):
    shards = []
    for index, path in enumerate(sorted(directory.glob("structures/*.npz"))):
        with np.load(path) as arrays:
            shards.append({name: arrays[name] for name in fields})
        if (index + 1) % 500 == 0:
            print(f"reference shards={index + 1}", flush=True)
    return {name: np.concatenate([part[name] for part in shards]) for name in shards[0]}


def reference_structures(arrays):
    # Cached cells contain log(G / N**(2/3)) in orthonormal symmetric coordinates.
    cell = arrays["cell"].astype(np.float64)
    matrix = np.zeros((len(cell), 3, 3))
    matrix[:, range(3), range(3)] = cell[:, :3]
    for column, (i, j) in enumerate(((0, 1), (0, 2), (1, 2)), 3):
        matrix[:, i, j] = matrix[:, j, i] = cell[:, column] / np.sqrt(2)
    values, vectors = np.linalg.eigh(matrix)
    lattice = vectors * np.exp(values[:, None, :] / 2) * np.cbrt(arrays["num_atoms"].astype(np.float64))[:, None, None]
    return [Structure(frame, numbers[numbers != 0], frac[numbers != 0])
            for frame, numbers, frac in zip(lattice, arrays["species"], arrays["frac"])]


def match_cached_group(task):
    rows, sp_grp, lat_grp, frac_grp, key_bytes = task
    gen_structs = list(build_structures({"species": sp_grp, "lattice": lat_grp, "frac": frac_grp}))
    ref_structs = TRAIN_STRUCT_CACHE.get(key_bytes)
    if ref_structs is None:
        idxs = TRAIN_GROUP_INDICES.get(key_bytes)
        if idxs is not None:
            ref_structs = reference_structures({k: v[idxs] for k, v in TRAIN_ARRAYS.items()})
        else:
            ref_structs = ()
        TRAIN_STRUCT_CACHE[key_bytes] = ref_structs
    result = compute_uniqueness_novelty(gen_structs, ref_structs, minimum_nary=1)
    return (rows[result["sample_indices"]], result["is_unique"], result["is_novel"], result["is_un"],
            result["counts"]["total"], result["counts"]["novel_total"])


def novelty_rates(flags, evaluated, candidates):
    unique, novel, un = map(int, flags.sum(0))
    return dict(unique_rate=unique / evaluated if evaluated else 0.,
                novel_rate=novel / candidates if candidates else 0.,
                un_rate=un / candidates if candidates else 0.,
                unique_count=unique, novel_count=novel, un_count=un,
                unique_evaluated_count=evaluated, novelty_candidate_count=candidates)


def init_nequip(device, model_path, cpus=None):
    _configure_worker_env(cpus)
    os.environ["CUDA_VISIBLE_DEVICES"] = device
    import torch
    import openequivariance
    from crystalla.dng.validation.relaxation import FrechetRelaxer, make_nequip_batch_calculator

    global RELAXER
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    calculator = make_nequip_batch_calculator(model_path, "cuda")
    RELAXER = FrechetRelaxer(calculator)


def relax_batch_raw(payload, steps=200):
    from crystalla.dng.validation.relaxation import relax_raw_batch

    return relax_raw_batch(RELAXER, payload, steps)


def nequip_cutoff():
    from nequip.data.transforms import NeighborListTransform

    return next(transform.r_max for transform in RELAXER.calculator.transforms
                if isinstance(transform, NeighborListTransform))


def warm_up_phase_worker():
    return os.getpid()


def init_phase_diagram(path, train_dir, cpus=None):
    _configure_worker_env(cpus)
    from pymatgen.entries.compatibility import MaterialsProject2020Compatibility

    global PHASE_DIAGRAM, MP2020, TRAIN_ARRAYS, TRAIN_GROUP_INDICES, TRAIN_STRUCT_CACHE
    for message in ("Failed to guess oxidation states.*", "No suitable PhaseDiagrams found.*",
                    "No Pauling electronegativity for.*"):
        warnings.filterwarnings("ignore", message=message, category=UserWarning)
    PHASE_DIAGRAM = load_phase_diagram(path)
    MP2020 = MaterialsProject2020Compatibility(check_potcar=False)
    TRAIN_ARRAYS = read_reference(Path(train_dir))
    counts = element_counts(TRAIN_ARRAYS["species"])
    reduced = (counts // np.gcd.reduce(counts, axis=1, keepdims=True)).astype(np.uint8)
    keys, labels = np.unique(reduced, axis=0, return_inverse=True)
    order = np.argsort(labels, kind="stable")
    splits = np.flatnonzero(np.diff(labels[order])) + 1
    TRAIN_GROUP_INDICES = {key.tobytes(): rows for key, rows in zip(keys, np.split(order, splits), strict=True)}
    TRAIN_STRUCT_CACHE = {}


def score_relaxations_raw(packed):
    cells, numbers, positions, sizes, energies = packed
    offsets = np.r_[0, sizes.cumsum()]
    relaxed = ((Structure(cell, numbers[start:stop], positions[start:stop], coords_are_cartesian=True), energy)
               for cell, energy, start, stop in zip(cells, energies, offsets[:-1], offsets[1:], strict=True))
    stable = 0
    for structure, total_energy in relaxed:
        energy, reason = compute_e_above_hull_mp2020_like(
            PHASE_DIAGRAM, structure, float(total_energy), mp2020_compat=MP2020)
        if reason is None and energy <= 0.1:
            stable += 1
    return stable
