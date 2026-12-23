"""Persistent S.U.N. evaluation using the existing MP2020-like benchmark."""
from __future__ import annotations

import multiprocessing as mp
import os
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import numpy as np

from ...utils import visible_gpu_ids
from ..._vendor.crystalite.eval.wasserstein import array_distributions, distribution_distances


def _constructible_masks(generated: dict) -> tuple[np.ndarray, np.ndarray]:
    species = generated["species"]
    lattice = generated["lattice"]
    frac = generated["frac"]
    has_real = (species != 0).any(axis=1)
    valid_z = ((species == 0) | ((species >= 1) & (species <= 118))).all(axis=1)
    lat_fin = np.isfinite(lattice).all(axis=(1, 2))
    det32_ok = np.abs(np.linalg.det(lattice)) > 1e-6
    det64_ok = np.abs(np.linalg.det(lattice.astype(np.float64))) > 1e-6
    frac_fin = (np.isfinite(frac).all(axis=-1) | (species == 0)).all(axis=1)
    base = has_real & valid_z & lat_fin & frac_fin
    return base & det32_ok, base & det32_ok & det64_ok


def _pack_structures(generated: dict, rows: list[int] | np.ndarray):
    rows_arr = np.asarray(rows, dtype=np.int64)
    sp = generated["species"][rows_arr]
    lat = generated["lattice"][rows_arr].astype(np.float64, copy=False)
    fr = generated["frac"][rows_arr].astype(np.float64, copy=False)
    mask = sp != 0
    counts = mask.sum(axis=1, dtype=np.int64)
    cart = np.einsum("bij,bjk->bik", fr, lat)
    z_flat = sp[mask].astype(np.int32, copy=False)
    pos_flat = cart[mask].astype(np.float64, copy=False)
    return lat, z_flat, pos_flat, counts


def _split_relaxations(packed, shard_size=32):
    cells, numbers, positions, sizes, energies = packed
    offsets = np.r_[0, sizes.cumsum()]
    for start in range(0, len(sizes), shard_size):
        stop = min(start + shard_size, len(sizes))
        atoms = slice(offsets[start], offsets[stop])
        yield cells[start:stop], numbers[atoms], positions[atoms], sizes[start:stop], energies[start:stop]


def _batch_by_cost(generated: dict, rows_arr: np.ndarray, cutoff: float, batch_size: int, budget: float | None = None):
    if len(rows_arr) == 0:
        return [], 1.0
    sphere_vol = 4.1887902047863905 * (float(cutoff) ** 3)
    n_arr = (generated["species"][rows_arr] != 0).sum(axis=1).astype(np.float64)
    vols = np.maximum(np.abs(np.linalg.det(generated["lattice"][rows_arr].astype(np.float64))), 10.0)
    work_arr = n_arr + np.floor(n_arr * n_arr * sphere_vol / vols)
    if budget is None:
        budget = batch_size * max(1.0, 1.15 * float(np.median(work_arr)))
    sort_ord = np.lexsort((work_arr, n_arr))
    ordered_rows = rows_arr[sort_ord]
    ordered_work = work_arr[sort_ord]

    jobs = []
    cur_rows, cur_cost = [], 0.0
    for r, w in zip(ordered_rows.tolist(), ordered_work.tolist()):
        if cur_rows and (len(cur_rows) == batch_size or cur_cost + w > budget):
            jobs.append((cur_cost, cur_rows))
            cur_rows, cur_cost = [], 0.0
        cur_rows.append(r)
        cur_cost += w
    if cur_rows:
        jobs.append((cur_cost, cur_rows))
    jobs.sort(key=lambda item: item[0], reverse=True)
    return jobs, budget


class SUN:
    def __init__(self, cfg):
        from .benchmark import element_counts, init_phase_diagram, nequip_cutoff, read_reference, warm_up_phase_worker

        self.cfg = cfg
        train_dir = Path(cfg.data_root) / "train"
        t_counts = element_counts(read_reference(train_dir, ("species",))["species"])
        t_gcds = np.maximum(np.gcd.reduce(t_counts, axis=1, keepdims=True), 1)
        t_red = np.unique((t_counts // t_gcds).astype(np.uint8), axis=0)
        self._train_stoich_keys = {row.tobytes() for row in t_red}
        reference = read_reference(Path(cfg.data_root) / "iid_val", ("species", "num_atoms", "cell"))
        # cell stores log(G / N**(2/3)), so volume is N exp(tr(cell) / 2).
        volume = reference["num_atoms"] * np.exp(reference["cell"][:, :3].sum(axis=1, dtype=np.float64) / 2)
        self._ref_stats = array_distributions(element_counts(reference["species"]), volume)
        ctx = mp.get_context("spawn")
        cpu_workers = max(4, min(int(cfg.sun_workers), 24))
        phase_cpus = None
        self.gpu_cpus = [None] * len(cfg.gpu_ids)
        if getattr(cfg, "cpus_per_gpu", None):
            cores = tuple(int(cpu) for cpu in os.environ["DIFFRACSP_CPU_IDS"].split(","))
            width = cfg.cpus_per_gpu
            self.gpu_cpus = [cores[i:i + width] for i in range(0, len(cores), width)]
            phase_cpus = cores[:cpu_workers]
            cpu_workers = len(phase_cpus)
        self.executor = ProcessPoolExecutor(
            max_workers=cpu_workers,
            mp_context=ctx,
            initializer=init_phase_diagram,
            initargs=(cfg.phase_diagram, str(train_dir), phase_cpus),
        )
        self._cpu_warmup = [self.executor.submit(warm_up_phase_worker) for _ in range(cpu_workers)]
        self.gpu = self._gpu_pools()
        self._warmup_futures = [pool.submit(nequip_cutoff) for pool in self.gpu]
        self._cutoff = None

    def _gpu_pools(self):
        from .benchmark import init_nequip
        return [ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn"), initializer=init_nequip,
                                    initargs=(device, self.cfg.nequip_model, cpus))
                for _ in range(max(1, int(getattr(self.cfg, "sun_procs_per_gpu", 1))))
                for device, cpus in zip(visible_gpu_ids(self.cfg.gpu_ids), self.gpu_cpus, strict=True)]

    def __call__(self, generated, validity, full=False):
        from .benchmark import element_counts, match_cached_group, novelty_rates, relax_batch_raw, score_relaxations_raw

        if not self.gpu:
            self.gpu = self._gpu_pools()
        for future in self._warmup_futures:
            self._cutoff = future.result()
        self._warmup_futures.clear()
        for future in self._cpu_warmup:
            future.result()
        self._cpu_warmup.clear()

        relax_steps = (
            self.cfg.relaxation_steps
            if full
            else int(getattr(self.cfg, "validation_relaxation_steps", self.cfg.relaxation_steps))
        )
        stable = Counter()

        metrics = dict(zip(("struct_valid_rate", "comp_valid_rate", "valid_rate"), validity.mean(0).tolist()))
        constructible, strict_finite = _constructible_masks(generated)
        eligible_rows = np.flatnonzero(constructible)
        flags = np.zeros((len(generated["species"]), 3), dtype=bool)
        evaluated = candidates = 0
        batch_size = int(self.cfg.sun_batch_size)
        job_queue = deque()
        gpu_idle = list(self.gpu)
        gpu_pending = {}
        cpu_pending = {}
        shared_budget = None

        def dispatch_idle_gpus():
            while gpu_idle and job_queue:
                pool = gpu_idle.pop(0)
                tag, b_rows = job_queue.popleft()
                payload = _pack_structures(generated, b_rows)
                fut = pool.submit(relax_batch_raw, payload, relax_steps)
                gpu_pending[fut] = pool, tag

        def enqueue(rows, tag):
            nonlocal shared_budget
            jobs, shared_budget = _batch_by_cost(generated, rows, self._cutoff, batch_size, shared_budget)
            job_queue.extend((tag, batch) for _, batch in jobs)
            dispatch_idle_gpus()

        match_tasks = []
        if len(eligible_rows):
            g_counts = element_counts(generated["species"][eligible_rows])
            g_gcds = np.maximum(np.gcd.reduce(g_counts, axis=1, keepdims=True), 1)
            red_gen = (g_counts // g_gcds).astype(np.uint8)
            uniq_keys, inv = np.unique(red_gen, axis=0, return_inverse=True)
            order = np.argsort(inv, kind="stable")
            splits = np.flatnonzero(np.diff(inv[order])) + 1
            group_chunks = np.split(order, splits)
            trivial_rows = []
            train_keys = self._train_stoich_keys
            sp_all, lat_all, fr_all = generated["species"], generated["lattice"], generated["frac"]
            for grp_idx, loc_idx in enumerate(group_chunks):
                r_grp = eligible_rows[loc_idx]
                key_bytes = uniq_keys[grp_idx].tobytes()
                if len(r_grp) == 1 and key_bytes not in train_keys and strict_finite[r_grp[0]]:
                    trivial_rows.append(int(r_grp[0]))
                else:
                    match_tasks.append((r_grp, sp_all[r_grp], lat_all[r_grp], fr_all[r_grp], key_bytes))

            if trivial_rows:
                t_arr = np.asarray(trivial_rows, dtype=np.int64)
                flags[t_arr] = True
                evaluated += len(t_arr)
                candidates += len(t_arr)
                # Isolated compositions can enter relaxation before structure matching finishes.
                enqueue(t_arr, "un")

        if match_tasks:
            match_tasks.sort(key=lambda item: len(item[0]), reverse=True)
            extra_un = []
            for rows_out, uniq_b, nov_b, un_b, cnt_tot, cnt_nov in self.executor.map(
                match_cached_group, match_tasks, chunksize=8
            ):
                flags[rows_out] = np.stack((uniq_b, nov_b, un_b), axis=1)
                evaluated += cnt_tot
                candidates += cnt_nov
                un_matched = rows_out[np.asarray(un_b, dtype=bool)]
                if len(un_matched):
                    extra_un.append(un_matched)
            if extra_un:
                enqueue(np.concatenate(extra_un), "un")

        metrics.update(novelty_rates(flags, evaluated, candidates))

        valid_rows = np.flatnonzero(validity[:, 2] & constructible)
        valid_counts = element_counts(generated["species"][valid_rows])
        volumes = np.abs(np.linalg.det(generated["lattice"][valid_rows].astype(np.float64)))
        metrics.update(distribution_distances(array_distributions(valid_counts, volumes), self._ref_stats))
        if full:
            enqueue(eligible_rows[~flags[eligible_rows, 2]], "other")

        while gpu_pending or cpu_pending or job_queue:
            dispatch_idle_gpus()
            ready, _ = wait((*gpu_pending, *cpu_pending), return_when=FIRST_COMPLETED)
            for fut in ready:
                if fut in gpu_pending:
                    pool, tag = gpu_pending.pop(fut)
                    packed, _, _ = fut.result()
                    gpu_idle.append(pool)
                    dispatch_idle_gpus()
                    for shard in _split_relaxations(packed):
                        cpu_pending[self.executor.submit(score_relaxations_raw, shard)] = tag
                else:
                    stable[cpu_pending.pop(fut)] += fut.result()

        un_count = metrics["un_count"]
        metrics["sun_0_1ev_rate"] = metrics["un_rate"] * (stable["un"] / un_count) if un_count else 0.
        if full and len(validity):
            metrics["stable_0_1ev_rate"] = stable.total() / len(validity)
        self._close_gpu_pools()
        return metrics

    def _close_gpu_pools(self):
        for pool in self.gpu:
            pool.shutdown()
        self.gpu.clear()

    def close(self):
        self._close_gpu_pools()
        self.executor.shutdown()


def main():
    import argparse
    import json

    from .metrics import validity_flags
    from ...utils.training import configure_runtime, read_config

    parser = argparse.ArgumentParser(description="Score saved DNG samples with the training SUN evaluator.")
    parser.add_argument("directory", type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/dng/mp20.yaml"))
    args = parser.parse_args()
    cfg = argparse.Namespace(**read_config(args.config))
    cfg.gpu_ids = [0]
    configure_runtime(cfg, devices=1)
    with np.load(args.directory / "generated.npz") as samples:
        generated = {name: samples[name] for name in ("species", "lattice", "frac")}
    validity = validity_flags(generated, "cuda:0", cfg.sampling_batch_size).cpu().numpy()
    evaluator = SUN(cfg)
    try:
        metrics = evaluator(generated, validity, full=False)
    finally:
        evaluator.close()
    result = json.dumps({"sun_pct": 100 * metrics["sun_0_1ev_rate"]})
    output = args.directory / "training_sun.json"
    temporary = output.with_suffix(".json.part")
    temporary.write_text(result + "\n")
    temporary.replace(output)
    print(result, flush=True)


if __name__ == "__main__":
    main()
