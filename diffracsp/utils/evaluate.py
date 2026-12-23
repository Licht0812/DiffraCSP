"""Shared validation losses and evaluation inputs for CSP and DNG."""
from __future__ import annotations

import argparse
import logging
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from . import load_checkpoint
from .training import configure_runtime, CrystalPrecision
from lightning.fabric import Fabric
from torch.utils.data import DataLoader, Subset

from ..src.composition import add_composition_loss, composition_input, load_composition
from ..src.data import collate, EVALUATION_SPLITS

LOGGER = logging.LoggerAdapter(logging.getLogger("diffracsp"), {"section": "generate"})
CSP_TEST_CANDIDATES = 20


@torch.no_grad()
def prepare_evaluation(fabric, model, encoder, loader, cfg, composition=None):
    model.sampling_graphs.clear()
    if cfg.task == "dng":
        batches = [{name: batch[name] for name in ("cell", "species", "frac")} for batch in loader]
        return {"batches": batches}
    batches = []
    with fabric.autocast():
        for batch in loader:
            if encoder is not None:
                batch["hidden"] = encoder(batch["pxrd"])
            batches.append(batch)
        if not batches:
            return {"batches": [], "generation": None}
        shapes = [(len(batch["cell"]), batch["species"].shape[1]) for batch in batches]
        max_batch_atoms = max(batch["species"].shape[1] for batch in batches)
        bins = tuple((b + 3) // 4 * 4 for b in cfg.atom_count_bins)
        atoms = next((b for b in bins if b >= max_batch_atoms), (max_batch_atoms + 7) // 8 * 8)
        names = ("index", "cell") + (("hidden",) if encoder is not None else ())
        if composition is not None or cfg.encoder_trainable:
            names += ("pxrd",)
        merged = {name: torch.cat([batch[name] for batch in batches]) for name in names}
        merged["species"] = torch.cat([F.pad(batch["species"], (0, atoms - batch["species"].shape[1]))
                                        for batch in batches])
        merged["frac"] = torch.cat([F.pad(batch["frac"], (0, 0, 0, atoms - batch["frac"].shape[1]))
                                    for batch in batches])
        batches = []
        start = 0
        for count, atoms in shapes:
            stop = start + count
            # Preserve loss-batch shapes and RNG draws while sharing the generation storage.
            batches.append({name: value[start:stop, :atoms] if name in ("species", "frac") else value[start:stop]
                            for name, value in merged.items()})
            start = stop
    if fabric.global_rank == 0:
        LOGGER.info("validation fixed inputs prepared; sampling graphs are captured on first use")
    return {"batches": batches, "generation": merged}


@torch.no_grad()
def evaluate_loss(fabric, model, inputs, cfg, composition=None):
    dng = cfg.task == "dng"
    if dng:
        from ..dng.flow import compute_loss, LOSS_NAMES as names
    else:
        from ..csp.model import compute_loss, LOSS_NAMES as names
    fp32 = dng and cfg.dtype == "float32"
    totals = torch.zeros(len(names) + 1, dtype=torch.float32 if fp32 else torch.float64, device=fabric.device)
    composition_total = totals.new_zeros(())
    if composition is not None:
        composition.eval()
    with torch.random.fork_rng(devices=[fabric.device.index]):
        eval_seed = int(cfg.seed) + 10007 * int(fabric.global_rank)
        torch.manual_seed(eval_seed)
        torch.cuda.manual_seed(eval_seed)
        for batch in inputs["batches"]:
            with fabric.autocast():
                losses = compute_loss(model, model, batch, cfg)
                if composition is not None:
                    with torch.random.fork_rng(devices=[fabric.device.index]):
                        terms = composition(composition_input(batch))
                        composition_total += terms["loss"].double() * len(batch["cell"])
            totals[:-1] += torch.stack([losses[name] for name in names]).to(totals.dtype) * len(batch["cell"])
            totals[-1] += len(batch["cell"])
    totals = fabric.all_reduce(totals, reduce_op="sum")
    metrics = dict(zip(names, (totals[:-1] / totals[-1]).tolist()))
    if composition is not None:
        value = (fabric.all_reduce(composition_total, reduce_op="sum") / totals[-1]).item()
        metrics = add_composition_loss(metrics, value, cfg.composition_loss_weight)
    return metrics


def evaluation_arguments(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", choices=EVALUATION_SPLITS, default="iid_val")
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--gpu-ids", type=int, nargs="+", default=[0])
    parser.add_argument("--workers", type=int)
    parser.add_argument("--sampling-steps", type=int)
    parser.add_argument("--aa-rho", type=float, help="AA exponent for both lattice and coordinates")
    parser.add_argument("--s-churn", type=float, help="Sampling churn strength")
    parser.add_argument("--candidates", type=int, help="Validation candidates; test splits use 20")
    parser.add_argument("--task", choices=("exact", "elementset"))
    parser.add_argument("--composition-checkpoint")
    return parser.parse_args()


def launch_evaluation(worker, args):
    saved = load_checkpoint(args.checkpoint)
    precision = CrystalPrecision("bf16-mixed", "cuda") if saved["config"]["dtype"] == "bfloat16" else None
    del saved
    Fabric(accelerator="cuda", devices=args.gpu_ids, plugins=precision).launch(worker, args)


def evaluation_inputs(fabric, args):
    from .runtime import build_model, load_datasets, load_encoder

    saved = load_checkpoint(args.checkpoint)
    cfg = SimpleNamespace(**saved["config"])
    cfg.data_root = str(args.data_root)
    cfg.gpu_ids = args.gpu_ids
    if args.split.endswith("_test"):
        cfg.candidates = CSP_TEST_CANDIDATES
    else:
        cfg.candidates = cfg.validation_candidates if args.candidates is None else args.candidates
    if args.sampling_steps is not None:
        cfg.sampling_steps = args.sampling_steps
    if args.aa_rho is not None:
        cfg.aa_rho_lattice = cfg.aa_rho_coords = args.aa_rho
    if args.s_churn is not None:
        cfg.s_churn = args.s_churn
    if args.workers is not None:
        cfg.workers = args.workers
        cfg.matching_workers = max(1, args.workers)
    configure_runtime(cfg, fabric.local_rank)
    cell_stats = saved["ema"]["cell_mean"], saved["ema"]["cell_std"]
    datasets, _, _ = load_datasets(cfg, (args.split,), cell_stats=cell_stats)
    dataset = datasets[args.split]
    local = Subset(dataset, range(fabric.global_rank, len(dataset), fabric.world_size))
    loader = DataLoader(local, batch_size=cfg.batch_size, num_workers=cfg.workers, pin_memory=True,
                        collate_fn=partial(collate, pad_limit=cfg.atom_count_bins[-1], bins=cfg.atom_count_bins),
                        generator=torch.Generator().manual_seed(cfg.seed))
    loader = fabric.setup_dataloaders(loader, use_distributed_sampler=False)
    model = build_model(cfg, fabric.device, evaluation=True)
    model.load_state_dict(saved["ema"])
    composition = None
    if args.task != "exact":
        if args.composition_checkpoint:
            composition, _ = load_composition(load_checkpoint(args.composition_checkpoint), fabric.device)
        elif "composition" in saved:
            composition, _ = load_composition(saved, fabric.device)
        elif args.task == "elementset":
            raise ValueError("elementset evaluation requires a composition checkpoint")
    encoder, _ = load_encoder(cfg, fabric.device, saved)
    inputs = prepare_evaluation(fabric, model, encoder, loader, cfg, composition=composition)
    return model, inputs, cfg, saved, composition
