"""De novo crystal sampling and Crystalite-protocol DNG evaluation."""
from __future__ import annotations

import csv
import logging
import time
from pathlib import Path

import numpy as np
import torch

from .metrics import validity_flags
from .sun import SUN
from ..flow import generate, initial_states

LOGGER = logging.LoggerAdapter(logging.getLogger("braggflow"), {"section": "dng"})

DNG_METRIC_KEYS = (
    "struct_val",
    "comp_val",
    "unique",
    "novel",
    "un",
    "stable",
    "sun",
    "wdist_rho",
    "wdist_nary",
    "time_1k",
)


@torch.no_grad()
def generate_dng(fabric, model, cfg, counts, initial):
    if fabric.device.type == "cuda":
        torch.cuda.synchronize(fabric.device)
    t_start = time.perf_counter()
    with fabric.autocast():
        frac, lattice, species = generate(model, cfg, counts, initial, fabric.device)
    if fabric.device.type == "cuda":
        torch.cuda.synchronize(fabric.device)
    local_elapsed = time.perf_counter() - t_start
    gen_wall_s = float(
        fabric.all_reduce(torch.tensor(local_elapsed, device=fabric.device, dtype=torch.float64), reduce_op="max").item()
    )
    time_1k_gpu = gen_wall_s * 1000.0 / max(1, len(counts))
    LOGGER.info("dng generation local_samples=%d elapsed=%.2fs Time/1k=%.2fs", len(counts), gen_wall_s, time_1k_gpu)
    local = {"species": species.byte(), "lattice": lattice, "frac": frac}
    local["validity"] = validity_flags(local, fabric.device, cfg.sampling_batch_size)
    generated = {}
    for name, value in local.items():
        if fabric.world_size > 1:
            rows = (cfg.generation_samples + fabric.world_size - 1) // fabric.world_size
            if len(value) < rows:
                value = torch.cat((value, value.new_zeros((rows - len(value), *value.shape[1:]))))
            parts = ([torch.empty_like(value) for _ in range(fabric.world_size)] if fabric.global_rank == 0 else None)
            torch.distributed.gather(value.contiguous(), gather_list=parts, dst=0)
            if fabric.global_rank != 0:
                continue
            # Global row r was generated on rank r % world_size.
            value = torch.stack(parts, dim=1).flatten(0, 1)[:cfg.generation_samples]
        generated[name] = value.cpu().numpy()
    generated["_time_1k"] = time_1k_gpu
    return generated


def build_table2_metrics(scores: dict, time_1k_gpu: float) -> dict:
    stable_01 = scores.get("stable_0_1ev_rate", scores.get("stable_0_1ev_rate_given_un"))
    out = {
        "struct_val": 100.0 * float(scores["struct_valid_rate"]),
        "comp_val": 100.0 * float(scores["comp_valid_rate"]),
        "unique": 100.0 * float(scores["unique_rate"]),
        "novel": 100.0 * float(scores["novel_rate"]),
        "un": 100.0 * float(scores["un_rate"]),
        "stable": None if stable_01 is None else 100.0 * float(stable_01),
        "sun": 100.0 * float(scores["sun_0_1ev_rate"]),
        "wdist_rho": scores.get("sample_dist/wdist_density_mass"),
        "wdist_nary": scores.get("sample_dist/wdist_nary"),
        "time_1k": float(time_1k_gpu),
    }
    return {k: float(v) for k, v in out.items() if v is not None}


def format_table2_line(metrics: dict) -> str:
    def _fmt(key: str, spec: str, suffix: str = "") -> str:
        val = metrics.get(key)
        return "N/A" if val is None else f"{val:{spec}}{suffix}"

    return (
        f"Struct.Val.={_fmt('struct_val', '.2f', '%')} "
        f"Comp.Val.={_fmt('comp_val', '.2f', '%')} "
        f"Unique={_fmt('unique', '.2f', '%')} "
        f"Novel={_fmt('novel', '.2f', '%')} "
        f"U.N.={_fmt('un', '.2f', '%')} "
        f"Stable={_fmt('stable', '.2f', '%')} "
        f"S.U.N.={_fmt('sun', '.2f', '%')} "
        f"wdist-ρ={_fmt('wdist_rho', '.4f')} "
        f"wdistN-ary={_fmt('wdist_nary', '.4f')} "
        f"Time/1k={_fmt('time_1k', '.2f', 's')}"
    )


@torch.no_grad()
def evaluate_dng(fabric, model, inputs, cfg, output=None, formal=False, reference_split="iid_val"):
    from ...utils.evaluate import evaluate_loss

    model.eval()
    metrics = evaluate_loss(fabric, model, inputs, cfg)
    generator = torch.Generator().manual_seed(cfg.seed)
    counts, initial = initial_states(model, cfg.generation_samples, generator)
    local = slice(fabric.global_rank, None, fabric.world_size)
    counts, initial = counts[local], tuple(value[local] for value in initial)
    generated = generate_dng(fabric, model, cfg, counts, initial)
    torch.cuda.empty_cache()
    if fabric.global_rank != 0:
        return fabric.broadcast(metrics, src=0)
    if model.sun_evaluator is None:
        model.sun_evaluator = SUN(cfg, reference_split=reference_split)
    else:
        model.sun_evaluator.set_reference(reference_split)
    time_1k_gpu = generated.pop("_time_1k")
    validity = generated.pop("validity")
    if output is not None:
        directory = Path(output)
        directory.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(directory / "generated.npz", **generated)
    scores, structures = model.sun_evaluator(generated, validity, full=formal)
    metrics.update(build_table2_metrics(scores, time_1k_gpu))
    if output is not None and inputs["export_structures"]:
        with (Path(output) / "structures.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("material_id", "structure"))
            writer.writerows((index, structure.to_json()) for index, structure in enumerate(structures)
                             if structure is not None)
    return fabric.broadcast(metrics, src=0)
