"""Crystalite thermodynamic stability metrics."""

# Copyright (c) Meta Platforms, Inc. and affiliates. (original chgnet_ portions)

from __future__ import annotations

import pickle
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from pymatgen.entries.compatibility import MaterialsProject2020Compatibility
from tqdm import tqdm

from .uniqueness_novelty import eligible_structure
from ..utils.relaxation import NequIPBatchRelaxer, RelaxationError, compute_e_above_hull_mp2020_like


def load_phase_diagram(ppd_path: Path | str):
    with open(ppd_path, "rb") as f:
        return pickle.load(f)


@dataclass
class ThermoConfig:
    batch_size: int
    relax_steps: int
    ppd_path: str
    device: str
    nequip_compile_path: str


class StabilityEvaluator:
    def __init__(self, thermo_cfg: ThermoConfig):
        self.thermo_cfg = thermo_cfg
        self.phase_diagram = load_phase_diagram(thermo_cfg.ppd_path)
        self.mp2020 = MaterialsProject2020Compatibility(check_potcar=False)
        self.relaxer = NequIPBatchRelaxer(thermo_cfg.nequip_compile_path, thermo_cfg.device)

    def score_batch(self, batch, tag):
        e_above = []
        stable_count = 0
        metastable_count = 0
        success_count = 0
        failed_count = 0
        divergence_count = 0
        fail_reasons: dict[str, int] = {}

        def record_failure(
            reason: str,
            *,
            count: int = 1,
            is_divergence: bool = False,
        ) -> None:
            nonlocal failed_count, divergence_count
            failed_count += int(count)
            fail_reasons[reason] = fail_reasons.get(reason, 0) + int(count)
            if is_divergence:
                divergence_count += int(count)

        def record_relaxation(relaxation) -> None:
            nonlocal success_count, stable_count, metastable_count
            e_relax_total = relaxation["energy"]
            hull_struct = relaxation["final_structure"]
            e_above_val, fail_reason = compute_e_above_hull_mp2020_like(
                self.phase_diagram,
                hull_struct,
                e_relax_total,
                mp2020_compat=self.mp2020,
            )
            if fail_reason is not None:
                record_failure(fail_reason)
                return
            e_above.append(e_above_val)
            success_count += 1
            stable_count += int(e_above_val <= 0.0)
            metastable_count += int(e_above_val <= 0.1)

        def relax_batched(structures: list) -> None:
            if not structures:
                return
            try:
                relaxations = self.relaxer.relax_many(structures, steps=self.thermo_cfg.relax_steps)
            except (RelaxationError, torch.OutOfMemoryError, torch.linalg.LinAlgError, np.linalg.LinAlgError) as exc:
                if len(structures) == 1 and isinstance(exc, torch.OutOfMemoryError):
                    raise
                reason = exc.reason if isinstance(exc, RelaxationError) else f"exception:{type(exc).__name__}"
                is_divergence = reason == "relax_divergence"
                if isinstance(exc, RelaxationError) and exc.indices:
                    offenders = set(exc.indices)
                    record_failure(reason, count=len(offenders), is_divergence=is_divergence)
                    relax_batched([s for i, s in enumerate(structures) if i not in offenders])
                    return
                if len(structures) <= 1:
                    record_failure(reason, is_divergence=is_divergence)
                    return
                midpoint = len(structures) // 2
                relax_batched(structures[:midpoint])
                relax_batched(structures[midpoint:])
            else:
                for relaxation in relaxations:
                    record_relaxation(relaxation)

        relax_batched(batch)

        payload: dict[str, float] = {
            f"{tag}/thermo_checked": float(len(batch)),
            f"{tag}/thermo_success": float(success_count),
            f"{tag}/thermo_failed": float(failed_count),
            f"{tag}/thermo_divergence": float(divergence_count),
            f"{tag}/thermo_stable_count": float(stable_count),
            f"{tag}/thermo_metastable_count": float(metastable_count),
        }
        if e_above:
            payload[f"{tag}/thermo_e_above_hull_mean"] = float(np.mean(e_above))
        for reason, cnt in fail_reasons.items():
            payload[f"{tag}/thermo_fail/{reason}"] = float(cnt)
        return payload


def thermo_metrics(evaluator: StabilityEvaluator, structures: list, tag: str) -> dict[str, float]:
    valid = [s for s in structures if eligible_structure(s, minimum_nary=1)]
    batch_size = evaluator.thermo_cfg.batch_size
    starts = tqdm(range(0, len(valid), batch_size), desc=f"{tag}/thermo_relax")
    batches = (evaluator.score_batch(valid[start:start + batch_size], tag) for start in starts)
    return summarize_thermodynamics(batches, tag, invalid=len(structures) - len(valid))


def summarize_thermodynamics(batches, tag, *, invalid=0):
    prefix = f"{tag}/thermo_"
    counts = Counter(checked=invalid, failed=invalid)
    failures = Counter({"invalid_structure": invalid}) if invalid else Counter()
    energy_sum = 0.0
    for record in batches:
        for key in ("checked", "success", "failed", "divergence", "stable_count", "metastable_count"):
            counts[key] += record[prefix + key]
        if record[prefix + "success"]:
            energy_sum += record[prefix + "e_above_hull_mean"] * record[prefix + "success"]
        for key, count in record.items():
            if key.startswith(prefix + "fail/"):
                failures[key.removeprefix(prefix + "fail/")] += count

    metrics = {prefix + key + "_total": float(counts[key])
               for key in ("checked", "success", "failed", "divergence")}
    if counts["checked"]:
        for name, count in (("success", "success"), ("failure", "failed"),
                            ("stable", "stable_count"), ("metastable", "metastable_count")):
            metrics[prefix + name + "_rate"] = counts[count] / counts["checked"]
    if counts["success"]:
        metrics[prefix + "e_above_hull_mean"] = energy_sum / counts["success"]
    metrics.update({prefix + "fail/" + reason: count for reason, count in failures.items()})
    for key in ("checked_total", "success_total", "failed_total", "divergence_total",
                "success_rate", "failure_rate", "e_above_hull_mean"):
        if f"{tag}/thermo_{key}" in metrics:
            metrics[f"{tag}/nequip_stability/{key}"] = metrics[f"{tag}/thermo_{key}"]
    if counts["checked"]:
        metrics[f"{tag}/nequip_stability/stability"] = metrics[f"{tag}/thermo_stable_rate"]
        metrics[f"{tag}/nequip_stability/metastability"] = metrics[f"{tag}/thermo_metastable_rate"]
    return metrics
