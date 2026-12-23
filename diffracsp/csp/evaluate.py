"""PXRD-conditioned structure matching."""
from __future__ import annotations

import json
import logging
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import torch
import torch.nn.functional as F

from ..src.composition import composition_candidates, composition_input, species_from_counts
from ..utils import PROJECT_ROOT, project_relative
from ..utils.evaluate import evaluation_arguments, evaluation_inputs, launch_evaluation
from .model import sample
from ..src.flow import sampling_groups
from ..src.geometry import lattice_validity
from ..utils.matching import init_matcher, prefix_hits

LOGGER = logging.LoggerAdapter(logging.getLogger("diffracsp"), {"section": "csp"})


def sample_and_match(model, batch, initial, cfg, executor, composition=None):
    hidden = batch["hidden"]
    counts = batch["species"].ne(0).sum(1)
    lengths = counts.cpu().tolist()
    reference_lattice = model.decode_lattice(batch["cell"], counts).cpu().numpy()
    reference_frac = batch["frac"].cpu().numpy()
    numbers = batch["species"].cpu().numpy()
    total = len(hidden)
    progress_interval = max(1, total // 20)
    cells, coordinates = initial
    transfer = torch.cuda.Stream(device=hidden.device)
    futures, submissions = [], []

    def submit(rows, host, ready):
        ready.synchronize()
        lattice, frac, constructible = (value.numpy() for value in host[:3])
        candidate_numbers = host[-1].numpy() if composition is not None else None
        for local, row in enumerate(rows):
            count = lengths[row]
            pair = (numbers[row, :count], reference_lattice[row], reference_frac[row, :count],
                    lattice[local], frac[local, :, :count], constructible[local])
            predicted = candidate_numbers[local, :, :count] if composition is not None else None
            future = executor.submit(prefix_hits, *pair, candidate_numbers=predicted)
            futures.append(future)

    with ThreadPoolExecutor(max_workers=1) as dispatcher:
        for start, stop, atoms, rows in sampling_groups(lengths, cfg, cfg.candidates):
            indices = torch.tensor(rows, device=hidden.device)
            trajectory_rows = torch.arange(len(rows), device=hidden.device).repeat_interleave(cfg.candidates)
            if composition is None:
                species = batch["species"][indices, :atoms][trajectory_rows]
                condition = model.build_condition(hidden[indices], batch["species"][indices, :atoms])
                condition = {name: value[trajectory_rows] for name, value in condition.items()}
            else:
                inputs = composition_input({"species": batch["species"][indices], "pxrd": batch["pxrd"][indices]})
                predicted = composition_candidates(composition, inputs["atom_count"], inputs["present"],
                                                   inputs["pxrd"], cfg.candidates)
                species = species_from_counts(predicted.flatten(0, 1))
                species = F.pad(species, (0, atoms - species.shape[1]))
                condition = model.build_condition(hidden[indices][trajectory_rows], species)
            prior = (cells[indices].flatten(0, 1),
                     coordinates[indices, :, :atoms].flatten(0, 1) * species.ne(0)[..., None])
            cell, frac = sample(model, condition, cfg.sampling_steps, initial=prior)
            lattice = model.decode_lattice(cell, species.ne(0).sum(-1))
            constructible = lattice_validity(lattice) & torch.isfinite(frac).all(dim=(-2, -1))
            values = (lattice.reshape(len(rows), cfg.candidates, 3, 3),
                      frac.reshape(len(rows), cfg.candidates, atoms, 3),
                      constructible.reshape(len(rows), cfg.candidates))
            if composition is not None:
                values += (species.reshape(len(rows), cfg.candidates, atoms),)
            host = [torch.empty(value.shape, dtype=value.dtype, device="cpu", pin_memory=True) for value in values]
            ready = torch.cuda.Event()
            transfer.wait_stream(torch.cuda.current_stream(hidden.device))
            with torch.cuda.stream(transfer):
                for destination, source in zip(host, values):
                    destination.copy_(source, non_blocking=True)
                    source.record_stream(transfer)
                ready.record()
            submissions.append(dispatcher.submit(submit, rows, host, ready))
            if start // progress_interval != stop // progress_interval or stop == total:
                LOGGER.info("validation generation_queued_local_samples=%d/%d", stop, total)
        for job in submissions:
            job.result()
    return futures


@torch.no_grad()
def evaluate_structures(fabric, model, inputs, cfg, composition=None):
    model.eval()
    if composition is not None:
        composition.eval()
    batch = inputs["generation"]
    hits, rows = [], 0
    if batch is not None:
        with ProcessPoolExecutor(max_workers=cfg.matching_workers, mp_context=mp.get_context("spawn"), initializer=init_matcher,
                                 initargs=(cfg.match_ltol, cfg.match_stol, cfg.match_angle_tol, cfg.match_scale)) as executor, \
                torch.random.fork_rng(devices=[fabric.device.index]):
            torch.manual_seed(cfg.seed)
            rows, slots = batch["species"].shape
            prior = (torch.randn(rows, cfg.candidates, 6, device=fabric.device),
                     torch.rand(rows, cfg.candidates, slots, 3, device=fabric.device))
            with fabric.autocast():
                futures = sample_and_match(model, batch, prior, cfg, executor, composition=composition)
            hits = [future.result() for future in futures]
    count = torch.tensor([sum(top1 for top1, _ in hits), sum(topk for _, topk in hits), rows], device=fabric.device, dtype=torch.float64)
    top1, topk, rows = fabric.all_reduce(count, reduce_op="sum").tolist()
    return {"match_rate_top1": top1 / rows, f"match_rate_top{cfg.candidates}": topk / rows}


def evaluate(fabric, args):
    model, inputs, cfg, saved, composition = evaluation_inputs(fabric, args)
    timestamp = fabric.broadcast(datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M%S-%f"))
    checkpoint = Path(args.checkpoint).resolve()
    output_root = checkpoint.parent.parent / "evaluation"
    if checkpoint.parent == PROJECT_ROOT / "checkpoints":
        output_root = checkpoint.parent.parent / "output/csp/evaluation" / checkpoint.stem
    output = output_root / f"{args.split}-{timestamp}"
    metrics = evaluate_structures(fabric, model, inputs, cfg, composition=composition)
    metrics.update(checkpoint=project_relative(checkpoint), checkpoint_step=saved["step"],
                   data_root=str(Path(cfg.data_root).resolve()), split=args.split,
                   chemical_input="elementset+N" if composition is not None else "fixed_exact_stoichiometry",
                   candidates=cfg.candidates, sampling_method=cfg.sampling_method, sampling_steps=cfg.sampling_steps,
                   aa_rho_lattice=cfg.aa_rho_lattice, aa_rho_coords=cfg.aa_rho_coords, s_churn=cfg.s_churn,
                   seed=cfg.seed, devices=fabric.world_size)
    if fabric.global_rank == 0:
        output.mkdir(parents=True, exist_ok=True)
        (output / f"{args.split}.json").write_text(json.dumps(metrics, indent=2) + "\n")
        print(json.dumps({"output": project_relative(output), "metrics": metrics}, indent=2))


def main():
    launch_evaluation(evaluate, evaluation_arguments(__doc__))


if __name__ == "__main__":
    main()
