"""Evaluate saved DNG structures: validity, uniqueness, novelty and stability."""
from __future__ import annotations

import os
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, wait
from pathlib import Path

from braggflow.utils import PROJECT_ROOT, bind_cpus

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
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"

for _env_k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_env_k] = "1"

import numpy as np
from pymatgen.core import Structure

from braggflow._vendor.crystalite.eval.uniqueness_novelty import compute_uniqueness_novelty
from braggflow._vendor.crystalite.eval.wasserstein import distribution_distances
from braggflow._vendor.crystalite.eval.stability import load_phase_diagram
from .metrics import build_structures, element_counts, compute_e_above_hull_mp2020_like


def read_reference(directory):
    shards = []
    for index, path in enumerate(sorted(directory.glob("structures/*.npz"))):
        with np.load(path) as arrays:
            shards.append({name: arrays[name] for name in ("species", "frac", "cell", "num_atoms")})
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


def match_group(task):
    rows, generated, reference = task
    result = compute_uniqueness_novelty(generated, reference_structures(reference),
                                      minimum_nary=1)
    return (rows[result["sample_indices"]], result["is_unique"], result["is_novel"], result["is_un"],
            result["counts"]["total"], result["counts"]["novel_total"])


def match_cached_group(task):
    rows, sp_grp, lat_grp, frac_grp, key_bytes = task
    gen_structs = list(build_structures({"species": sp_grp, "lattice": lat_grp, "frac": frac_grp}))
    ref_structs = TRAIN_STRUCT_CACHE.get(key_bytes)
    if ref_structs is None:
        idxs = TRAIN_GROUP_INDICES.get(key_bytes)
        if idxs is not None and TRAIN_ARRAYS is not None:
            ref_structs = reference_structures({k: v[idxs] for k, v in TRAIN_ARRAYS.items()})
        else:
            ref_structs = ()
        TRAIN_STRUCT_CACHE[key_bytes] = ref_structs
    result = compute_uniqueness_novelty(gen_structs, ref_structs, minimum_nary=1)
    return (rows[result["sample_indices"]], result["is_unique"], result["is_novel"], result["is_un"],
            result["counts"]["total"], result["counts"]["novel_total"])


def _build_structure_chunk(task):
    species, lattice, frac = task
    return list(build_structures({"species": species, "lattice": lattice, "frac": frac}))


def parallel_structures(data, executor=None, chunk_size=512):
    total = len(data["species"])
    if executor is None or total <= chunk_size:
        return list(build_structures(data))
    tasks = [
        (data["species"][s : s + chunk_size], data["lattice"][s : s + chunk_size], data["frac"][s : s + chunk_size])
        for s in range(0, total, chunk_size)
    ]
    structures = []
    for part in executor.map(_build_structure_chunk, tasks):
        structures.extend(part)
    return structures


def novelty_tasks(structures, species, training):
    eligible = np.flatnonzero([structure is not None for structure in structures])
    if len(eligible) == 0:
        return eligible, ()
    counts = np.concatenate((element_counts(species[eligible]), element_counts(training["species"])))
    counts //= np.gcd.reduce(counts, axis=1, keepdims=True)
    _, labels = np.unique(counts, axis=0, return_inverse=True)
    gen_labels, train_labels = labels[: len(eligible)], labels[len(eligible) :]
    order = train_labels.argsort(kind="stable")
    sorted_labels = train_labels[order]

    def tasks():
        for group in np.unique(gen_labels):
            rows = eligible[gen_labels == group]
            first = np.searchsorted(sorted_labels, group, side="left")
            last = np.searchsorted(sorted_labels, group, side="right")
            selected = order[first:last]
            yield rows, [structures[row] for row in rows], {name: value[selected] for name, value in training.items()}

    return eligible, tasks()


def novelty(generated, species, training, executor):
    _, group_tasks = novelty_tasks(generated, species, training)
    flags = np.zeros((len(generated), 3), dtype=bool)
    evaluated = candidates = 0
    for index, (rows, unique, novel, un, count, novel_count) in enumerate(executor.map(match_group, group_tasks, chunksize=8)):
        flags[rows] = np.stack((unique, novel, un), axis=1)
        evaluated += count
        candidates += novel_count
        if (index + 1) % 1000 == 0:
            print(f"novelty composition groups={index + 1}", flush=True)
    return flags, evaluated, candidates


def novelty_rates(flags, evaluated, candidates):
    unique, novel, un = map(int, flags.sum(0))
    return dict(unique_rate=unique / evaluated if evaluated else 0.,
                novel_rate=novel / candidates if candidates else 0.,
                un_rate=un / candidates if candidates else 0.,
                unique_count=unique, novel_count=novel, un_count=un,
                unique_evaluated_count=evaluated, novelty_candidate_count=candidates)


def structure_metrics(data, training, reference, executor, validity):
    metrics = dict(zip(("struct_valid_rate", "comp_valid_rate", "valid_rate"), validity.mean(0).tolist()))
    structures = parallel_structures(data, executor)
    flags, evaluated, candidates = novelty(structures, data["species"], training, executor)
    metrics.update(novelty_rates(flags, evaluated, candidates))
    valid_structures = [s for valid, s in zip(validity[:, 2], structures) if valid and s is not None]
    metrics.update(distribution_distances(valid_structures, reference, max_samples=1000))
    return structures, flags, metrics


def sun_rates(stable, metastable, un_count, un_rate):
    strict = stable / un_count if un_count else 0.
    near = metastable / un_count if un_count else 0.
    disjoint_meta = max(0, metastable - stable) / un_count if un_count else 0.
    sun = un_rate * strict
    msun = un_rate * near
    return {
        "sun_0ev_rate": sun,
        "sun_0_1ev_rate": msun,
        "stable_0ev_rate_given_un": strict,
        "stable_0_1ev_rate_given_un": near,
        "SUN": sun,
        "MSUN": msun,
        "MSUN_disjoint_0_to_0_1ev": un_rate * disjoint_meta,
        "nequip_stability": strict,
        "nequip_metastability": near,
    }


def init_nequip(device, model_path, cpus=None):
    _configure_worker_env(cpus)
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None:
        devices = [x.strip() for x in visible.split(",") if x.strip()]
        if isinstance(device, int) and 0 <= device < len(devices):
            target = devices[device]
        elif str(device) in devices:
            target = str(device)
        else:
            raise ValueError(f"Device {device} is outside CUDA_VISIBLE_DEVICES={visible}")
    else:
        target = str(device)
    os.environ["CUDA_VISIBLE_DEVICES"] = target
    import torch
    import openequivariance
    from braggflow.dng.validation.relaxation import FrechetRelaxer, make_nequip_batch_calculator

    global RELAXER
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    calculator = make_nequip_batch_calculator(model_path, "cuda")
    RELAXER = FrechetRelaxer(calculator)


def relax_batch(structures, steps=200):
    from braggflow.dng.validation.relaxation import relax_batched

    return relax_batched(RELAXER, structures, steps)


def relax_batch_raw(payload, steps=200):
    from braggflow.dng.validation.relaxation import relax_raw_batch

    return relax_raw_batch(RELAXER, payload, steps)


def nequip_cutoff():
    from nequip.data.transforms import NeighborListTransform

    return next(transform.r_max for transform in RELAXER.calculator.transforms
                if isinstance(transform, NeighborListTransform))


TRAIN_ARRAYS: dict | None = None
TRAIN_GROUP_INDICES: dict[bytes, np.ndarray] = {}
TRAIN_STRUCT_CACHE: dict[bytes, list[Structure]] = {}


def warm_up_phase_worker():
    return os.getpid()


def init_phase_diagram(path, train_dir=None, cpus=None):
    _configure_worker_env(cpus)
    from pymatgen.entries.compatibility import MaterialsProject2020Compatibility

    global PHASE_DIAGRAM, MP2020, TRAIN_ARRAYS, TRAIN_GROUP_INDICES, TRAIN_STRUCT_CACHE
    PHASE_DIAGRAM = load_phase_diagram(path)
    MP2020 = MaterialsProject2020Compatibility(check_potcar=False)
    TRAIN_ARRAYS = None
    TRAIN_GROUP_INDICES = {}
    TRAIN_STRUCT_CACHE = {}
    if train_dir is not None:
        train_arrays = read_reference(Path(train_dir))
        t_counts = element_counts(train_arrays["species"])
        gcds = np.maximum(np.gcd.reduce(t_counts, axis=1, keepdims=True), 1)
        red_counts = (t_counts // gcds).astype(np.uint8)
        uniq_keys, inv = np.unique(red_counts, axis=0, return_inverse=True)
        order = np.argsort(inv, kind="stable")
        splits = np.flatnonzero(np.diff(inv[order])) + 1
        TRAIN_ARRAYS = train_arrays
        TRAIN_GROUP_INDICES = {
            uniq_keys[i].tobytes(): grp for i, grp in enumerate(np.split(order, splits))
        }


def relaxation_batches(structures, selected, un, cutoff, batch_size):
    sphere_vol = 4.1887902047863905 * (float(cutoff) ** 3)
    work = {}
    for row in selected:
        s = structures[row]
        n = len(s)
        work[row] = n + int(n * n * sphere_vol / max(float(s.volume), 10.0))
    budget = batch_size * max(1.0, float(np.median(list(work.values()))))
    batches = []
    for tag, group in (("un", selected[un[selected]]), ("other", selected[~un[selected]])):
        rows = sorted(group, key=lambda row: (len(structures[row]), work[row]))
        batch, cost = [], 0
        for row in rows:
            if batch and (len(batch) == batch_size or cost + work[row] > budget):
                batches.append((cost, tag, batch))
                batch, cost = [], 0
            batch.append(row)
            cost += work[row]
        if batch:
            batches.append((cost, tag, batch))
    return iter(sorted(batches, key=lambda job: job[0], reverse=True))


def score_relaxations_raw(tag, count, result):
    packed, failures, divergence = result
    cells, numbers, positions, sizes, energies = packed
    offsets = np.r_[0, sizes.cumsum()]
    relaxed = ((Structure(cell, numbers[start:stop], positions[start:stop], coords_are_cartesian=True), energy)
               for cell, energy, start, stop in zip(cells, energies, offsets[:-1], offsets[1:], strict=True))
    return score_relaxations(tag, count, (relaxed, failures, divergence))


def score_relaxations(tag, count, result):
    relaxations, failures, divergence = result
    failures = Counter(failures)
    stable, metastable, energies = 0, 0, []
    for structure, total_energy in relaxations:
        energy, reason = compute_e_above_hull_mp2020_like(
            PHASE_DIAGRAM, structure, float(total_energy), mp2020_compat=MP2020)
        if reason is not None:
            failures[reason] += 1
        else:
            energies.append(energy)
            stable += int(energy <= 0.0)
            metastable += int(energy <= 0.1)
    payload = {f"{tag}/thermo_checked": count, f"{tag}/thermo_success": len(energies),
        f"{tag}/thermo_failed": sum(failures.values()), f"{tag}/thermo_divergence": divergence,
        f"{tag}/thermo_stable_count": stable, f"{tag}/thermo_metastable_count": metastable,
        f"{tag}/thermo_ehull_is_mp2020_like": 1.0, f"{tag}/thermo_ehull_is_uncorrected": 0.0,
        f"{tag}/thermo_stable_rate": stable / count, f"{tag}/thermo_metastable_rate": metastable / count}
    if energies:
        payload[f"{tag}/thermo_e_above_hull_mean"] = float(np.mean(energies))
    payload.update({f"{tag}/thermo_fail/{reason}": value for reason, value in failures.items()})
    return tag, payload


def run_relaxation_pipeline(structures, selected, un, cpu, gpu_pools, batch_size, steps=200, cutoff=None):
    if cutoff is None:
        cutoff = gpu_pools[0].submit(nequip_cutoff).result()
    jobs = relaxation_batches(structures, selected, un, cutoff, batch_size)
    gpu_pending, cpu_pending = {}, {}

    def submit(pool):
        job = next(jobs, None)
        if job is not None:
            _, tag, rows = job
            future = pool.submit(relax_batch, [structures[row] for row in rows], steps)
            gpu_pending[future] = pool, tag, len(rows)

    for pool in gpu_pools:
        submit(pool)
    while gpu_pending or cpu_pending:
        ready, _ = wait((*gpu_pending, *cpu_pending), return_when=FIRST_COMPLETED)
        for future in ready:
            if future in gpu_pending:
                pool, tag, count = gpu_pending.pop(future)
                result = future.result()
                cpu_pending[cpu.submit(score_relaxations, tag, count, result)] = len(result[0])
                submit(pool)
            else:
                relaxed_count = cpu_pending.pop(future)
                tag, payload = future.result()
                yield tag, payload, relaxed_count
