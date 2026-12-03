"""Persistent S.U.N. evaluation using the existing MP2020-like benchmark."""
from __future__ import annotations

import multiprocessing as mp
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import numpy as np

from ..._vendor.crystalite.eval.wasserstein import distribution_distances, structure_distributions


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


def _split_relaxations(cnt: int, raw_res: tuple, shard_size: int = 32):
    packed, failures, divergence = raw_res
    cells, z_flat, pos_flat, sys_counts, sys_energies = packed
    n_surv = int(len(sys_counts))
    if n_surv <= shard_size:
        return [(int(cnt), n_surv, raw_res)]
    offsets = np.zeros(n_surv + 1, dtype=np.int64)
    np.cumsum(sys_counts, out=offsets[1:])
    n_failed_relax = max(0, int(cnt) - n_surv)
    shards = []
    for s0 in range(0, n_surv, shard_size):
        s1 = min(s0 + shard_size, n_surv)
        a0, a1 = int(offsets[s0]), int(offsets[s1])
        m = s1 - s0
        sub_packed = (
            cells[s0:s1],
            z_flat[a0:a1],
            pos_flat[a0:a1],
            sys_counts[s0:s1],
            sys_energies[s0:s1],
        )
        if s0 == 0:
            shards.append((m + n_failed_relax, m, (sub_packed, failures, divergence)))
        else:
            shards.append((m, m, (sub_packed, {}, 0)))
    return shards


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
    def __init__(self, cfg, reference_split="iid_val"):
        from .benchmark import element_counts, init_phase_diagram, nequip_cutoff, read_reference, warm_up_phase_worker

        self.cfg = cfg
        train_dir = Path(cfg.data_root) / "train"
        self.training = read_reference(train_dir)
        t_counts = element_counts(self.training["species"])
        t_gcds = np.maximum(np.gcd.reduce(t_counts, axis=1, keepdims=True), 1)
        t_red = np.unique((t_counts // t_gcds).astype(np.uint8), axis=0)
        self._train_stoich_keys = {row.tobytes() for row in t_red}
        self.reference_split = None
        self.set_reference(reference_split)
        import os
        saved_threads = {
            k: os.environ.get(k)
            for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS")
        }
        for k in saved_threads:
            os.environ[k] = "1"
        ctx = mp.get_context("spawn")
        cpu_workers = max(4, min(int(cfg.sun_workers), 24))
        phase_cpus = None
        self.gpu_cpus = [None] * len(cfg.gpu_ids)
        if getattr(cfg, "cpus_per_gpu", None):
            cores = tuple(int(cpu) for cpu in os.environ["BRAGGFLOW_CPU_IDS"].split(","))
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
        for k, v in saved_threads.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self._warmup_futures = [pool.submit(nequip_cutoff) for pool in self.gpu]
        self._cutoff = None

    def _gpu_pools(self):
        from .benchmark import init_nequip
        return [ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn"), initializer=init_nequip,
                                    initargs=(device, self.cfg.nequip_model, cpus))
                for _ in range(max(1, int(getattr(self.cfg, "sun_procs_per_gpu", 1))))
                for device, cpus in zip(self.cfg.gpu_ids, self.gpu_cpus, strict=True)]

    def set_reference(self, split):
        if self.reference_split == split:
            return
        from .benchmark import read_reference, reference_structures

        reference = reference_structures(read_reference(Path(self.cfg.data_root) / split))
        self._ref_stats = structure_distributions(reference)
        self.reference_split = split

    def __call__(self, generated, validity, full=False):
        from .benchmark import (
            element_counts,
            match_cached_group,
            novelty_rates,
            relax_batch_raw,
            run_relaxation_pipeline,
            score_relaxations_raw,
            structure_metrics,
            sun_rates,
        )
        from .metrics import build_structures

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
        relaxed = success = 0
        stable, metastable, qualified = Counter(), Counter(), Counter()
        ehull_sum = 0.0
        failures = Counter()

        def accumulate(tag, values, batch_relaxed):
            nonlocal relaxed, success, ehull_sum
            relaxed += batch_relaxed
            batch_success = values[f"{tag}/thermo_success"]
            success += batch_success
            qualified[tag] += batch_success
            if batch_success:
                ehull_sum += values[f"{tag}/thermo_e_above_hull_mean"] * batch_success
            stable[tag] += values[f"{tag}/thermo_stable_count"]
            metastable[tag] += values[f"{tag}/thermo_metastable_count"]
            failures.update(
                {name.removeprefix(f"{tag}/"): value for name, value in values.items() if name.startswith(f"{tag}/thermo_fail/")}
            )

        if full:
            structures, flags, metrics = structure_metrics(generated, self.training, self._ref_stats, self.executor, validity)
            un = flags[:, 2]
            eligible = np.array([structure is not None for structure in structures])
            selected = np.flatnonzero(eligible)
            submitted = len(structures)
            if len(selected):
                for tag, values, batch_relaxed in run_relaxation_pipeline(
                    structures,
                    selected,
                    un,
                    self.executor,
                    self.gpu,
                    self.cfg.sun_batch_size,
                    relax_steps,
                    cutoff=self._cutoff,
                ):
                    accumulate(tag, values, batch_relaxed)
        else:
            metrics = dict(zip(("struct_valid_rate", "comp_valid_rate", "valid_rate"), validity.mean(0).tolist()))
            constructible, strict_finite = _constructible_masks(generated)
            eligible_rows = np.flatnonzero(constructible)
            flags = np.zeros((len(generated["species"]), 3), dtype=bool)
            evaluated = candidates = 0
            batch_size = int(self.cfg.sun_batch_size)
            job_queue: deque[tuple[float, list[int]]] = deque()
            gpu_idle = list(self.gpu)
            gpu_pending = {}
            cpu_pending = {}
            shared_budget = None

            def dispatch_idle_gpus():
                while gpu_idle and job_queue:
                    pool = gpu_idle.pop(0)
                    _, b_rows = job_queue.popleft()
                    payload = _pack_structures(generated, b_rows)
                    fut = pool.submit(relax_batch_raw, payload, relax_steps)
                    gpu_pending[fut] = (pool, "un", len(b_rows))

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
                    init_jobs, shared_budget = _batch_by_cost(generated, t_arr, self._cutoff, batch_size)
                    job_queue.extend(init_jobs)
                    dispatch_idle_gpus()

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
                    extra_arr = np.concatenate(extra_un).astype(np.int64, copy=False)
                    extra_jobs, _ = _batch_by_cost(generated, extra_arr, self._cutoff, batch_size, budget=shared_budget)
                    job_queue.extend(extra_jobs)
                    dispatch_idle_gpus()

            metrics.update(novelty_rates(flags, evaluated, candidates))
            submitted = int(flags[:, 2].sum())

            valid_rows = np.flatnonzero(validity[:, 2] & constructible)
            if len(valid_rows) > 1000:
                rng = np.random.default_rng(42)
                picked = valid_rows[rng.choice(len(valid_rows), size=1000, replace=False)]
            else:
                picked = valid_rows
            sub_structs = list(
                build_structures(
                    {
                        "species": generated["species"][picked],
                        "lattice": generated["lattice"][picked],
                        "frac": generated["frac"][picked],
                    }
                )
            )
            metrics.update(distribution_distances([s for s in sub_structs if s is not None], self._ref_stats))

            while gpu_pending or cpu_pending or job_queue:
                dispatch_idle_gpus()
                ready, _ = wait((*gpu_pending, *cpu_pending), return_when=FIRST_COMPLETED)
                for fut in ready:
                    if fut in gpu_pending:
                        pool, tag, cnt = gpu_pending.pop(fut)
                        raw_res = fut.result()
                        gpu_idle.append(pool)
                        dispatch_idle_gpus()
                        for sub_cnt, sub_rel, sub_raw in _split_relaxations(cnt, raw_res):
                            cpu_pending[self.executor.submit(score_relaxations_raw, tag, sub_cnt, sub_raw)] = sub_rel
                    else:
                        rel_cnt = cpu_pending.pop(fut)
                        tag, payload = fut.result()
                        accumulate(tag, payload, rel_cnt)

            structures = build_structures(generated)

        metrics.update(sun_rates(stable["un"], metastable["un"], metrics["un_count"], metrics["un_rate"]))
        metrics.update(
            thermo_success_rate=success / submitted if submitted else None,
            thermo_failed=submitted - success,
            thermo_relax_failed=submitted - relaxed,
            thermo_hull_failed=relaxed - success,
            thermo_e_above_hull_mean=ehull_sum / success if success else None,
            stable_0ev_rate_given_success=stable["un"] / qualified["un"] if qualified["un"] else None,
            stable_0_1ev_rate_given_success=metastable["un"] / qualified["un"] if qualified["un"] else None,
        )
        if full:
            metrics.update(
                stable_0ev_rate=stable.total() / submitted,
                stable_0_1ev_rate=metastable.total() / submitted,
            )
        metrics.update(failures)
        if not full:
            self._close_gpu_pools()
        return metrics, structures

    def _close_gpu_pools(self):
        for pool in self.gpu:
            pool.shutdown()
        self.gpu.clear()

    def close(self):
        self._close_gpu_pools()
        self.executor.shutdown()
