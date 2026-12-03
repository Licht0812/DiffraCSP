"""Build crystal models, load the datasets and select checkpoints."""
import json
import logging
import math
import types
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from ..encoder.model import load_spectrum, PXRDEncoder
from ..src.data import AtomBatchSampler, collate, CrystalTargets, split_directory
from . import PROJECT_ROOT, project_relative
from .training import link_checkpoint, log_metrics

LOGGER = logging.LoggerAdapter(logging.getLogger("braggflow"), {"section": "generate"})


def build_model(cfg, device, evaluation=False):
    if cfg.task == "csp":
        from ..csp.model import MirageCSP
        model = MirageCSP(cfg).to(device)
    else:
        from ..dng.model import MirageCrystalFlow
        model = MirageCrystalFlow(
            cfg.width, cfg.depth, cfg.heads, cfg.cutoff, cfg.geometry_width, cfg.radial_basis_count,
            0, cfg.coarse_tokens, cfg.atom_width, cfg.atom_heads, cfg.atom_mlp_ratio,
            {"pair_width": cfg.pair_width, "atom_spectrum_layers": []},
            element_types=cfg.element_types, max_atoms=cfg.max_atoms, element_width=cfg.element_width,
            subatomic_use_scalars=cfg.subatomic_use_scalars, embed_abs_coords=cfg.embed_abs_coords,
            coord_fourier_freqs=cfg.coord_fourier_freqs, use_gaussian_splatting=cfg.use_gaussian_splatting,
            gaussian_splat_channels=cfg.gaussian_splat_channels, coarse_mlp_ratio=cfg.coarse_mlp_ratio,
            sigma_data_type=cfg.sigma_data_type, sigma_data_coord=cfg.sigma_data_coord,
            sigma_data_lattice=cfg.sigma_data_lattice,
            geometry_dtype=torch.float32 if cfg.dtype == "float32" else torch.float64,
        ).to(device)
    return model.requires_grad_(False).eval() if evaluation else model


def load_encoder(cfg, device, checkpoint=None, trainable=False):
    if cfg.task == "dng":
        return None
    joint = vars(cfg).get("encoder_trainable", False)
    saved = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=False) if checkpoint is not None else {}
    if "encoder_ema" in saved or (joint and cfg.spectrum_checkpoint is None):
        encoder = PXRDEncoder(types.SimpleNamespace(**cfg.encoder_config)).to(device)
        if checkpoint is not None:
            encoder.load_state_dict(saved["encoder" if trainable else "encoder_ema"])
    else:
        spectrum_path = PROJECT_ROOT / saved["config"]["spectrum_checkpoint"] if saved else cfg.spectrum_checkpoint
        encoder = load_spectrum(spectrum_path, device)
    dtype = (torch.bfloat16 if not joint and device.type == "cuda" and cfg.dtype == "bfloat16"
             else torch.float32)
    encoder = encoder.to(dtype=dtype).requires_grad_(trainable).train(trainable)
    if not trainable:
        encoder.compile(fullgraph=True, dynamic=True)
    return encoder


def load_datasets(cfg, splits, load_spectrum=True, *, cell_stats=None):
    root = Path(cfg.data_root)
    manifest = json.loads((root / "manifest.json").read_text())
    if cell_stats is None:
        cell_stats = manifest["cell_mean"], manifest["cell_std"]
    mean, std = (np.asarray(value, dtype=np.float32) for value in cell_stats)
    datasets = {}
    for name in splits:
        directory = split_directory(root, manifest, name)
        dataset = CrystalTargets(directory, mean, std,
                                 load_spectrum=load_spectrum)
        min_a = vars(cfg).get("min_atoms", 1)
        max_a = vars(cfg).get("max_atoms") if vars(cfg).get("task") == "dng" else None
        mask = dataset.arrays["num_atoms"] >= min_a
        if max_a is not None:
            mask &= dataset.arrays["num_atoms"] <= int(max_a)
        indices = np.flatnonzero(mask)
        if cfg.fraction < 1:
            order = torch.randperm(len(indices), generator=torch.Generator().manual_seed(cfg.seed))
            indices = indices[order[:int(len(indices) * cfg.fraction)].numpy()]
        datasets[name] = Subset(dataset, indices.tolist()) if len(indices) != len(dataset) else dataset
    return datasets, mean, std


def build_training_loaders(fabric, cfg, datasets):
    train_set, validation_set = datasets["train"], datasets["iid_val"]
    if cfg.validation_samples is not None:
        indices = torch.randperm(len(validation_set), generator=torch.Generator().manual_seed(cfg.seed))
        validation_set = Subset(validation_set, indices[:cfg.validation_samples].tolist())
    pad_limit = cfg.atom_count_bins[-1] if hasattr(cfg, "atom_count_bins") else None
    bins = getattr(cfg, "atom_count_bins", None)
    loader_args = {"num_workers": cfg.workers, "pin_memory": True,
                   "persistent_workers": cfg.workers > 0,
                   **({"prefetch_factor": 4} if cfg.workers > 0 else {}),
                   "collate_fn": partial(collate, pad_limit=pad_limit, bins=bins),
                   "generator": torch.Generator().manual_seed(cfg.seed)}
    counts = (train_set.dataset.arrays["num_atoms"][train_set.indices] if isinstance(train_set, Subset)
              else train_set.arrays["num_atoms"])
    loss_power = float(getattr(cfg, "atom_count_loss_power", 0.0))
    if loss_power > 0.0:
        cfg.atom_count_scale = float(np.mean(np.maximum(counts, 1).astype(np.float64) ** loss_power))
    sampler = AtomBatchSampler(counts, cfg.batch_size, cfg.atom_count_bins, cfg.seed,
                               fabric.global_rank, fabric.world_size,
                               atom_count_power=getattr(cfg, "atom_count_power", 0.0),
                               shuffle_across_counts=len(cfg.atom_count_bins) <= 1)
    train_loader = DataLoader(train_set, batch_sampler=sampler, **loader_args)
    local = Subset(validation_set, range(fabric.global_rank, len(validation_set), fabric.world_size))
    validation_loader = DataLoader(local, batch_size=cfg.batch_size, **loader_args)
    train_loader, validation_loader = fabric.setup_dataloaders(
        train_loader, validation_loader, use_distributed_sampler=False)
    return sampler, train_loader, validation_loader, loader_args


def validate(fabric, model, ema, inputs, cfg, step, best, composition=None, encoder=None):
    from .evaluate import evaluate_loss
    from ..csp.evaluate import evaluate_structures

    LOGGER.info("step=%d/%d validation started", step, cfg.steps)
    model.load_state_dict(ema.state_dict())
    if cfg.task == "dng":
        from ..dng.validation.score import DNG_METRIC_KEYS, evaluate_dng, format_table2_line
        generation = step % cfg.generation_every == 0 or step == cfg.steps
        output = Path(cfg.output_dir) / f"iid_val-step-{step:06d}"
        validation = (evaluate_dng(fabric, model, inputs, cfg, output=output) if generation else
                      evaluate_loss(fabric, model, inputs, cfg))
        val_losses = {k: v for k, v in validation.items() if k not in DNG_METRIC_KEYS}
        dng_metrics = {k: v for k, v in validation.items() if k in DNG_METRIC_KEYS}
        log_metrics(fabric, "val", val_losses, step)
        LOGGER.info("step=%d val_loss=%s", step, val_losses)
        if generation:
            log_metrics(fabric, "eval", dng_metrics, step)
            LOGGER.info("step=%d eval | %s", step, format_table2_line(dng_metrics))
        improved = generation and validation["sun"] > best
        return validation, validation["sun"] if improved else best, improved
    if encoder is not None:
        encoder.eval()
        with torch.no_grad(), fabric.autocast():
            for batch in inputs["batches"]:
                # Loss batches and generation share this storage, so refresh both in place.
                batch["hidden"].copy_(encoder(batch["pxrd"]))
    generation = step % cfg.generation_every == 0 or step == cfg.steps
    if generation:
        validation = evaluate_structures(fabric, model, inputs, cfg, composition=composition)
        if getattr(cfg, "csp_model", None) == "mirage":
            validation.update(evaluate_loss(fabric, model, inputs, cfg, composition=composition))
    else:
        validation = evaluate_loss(fabric, model, inputs, cfg, composition=composition)
    log_metrics(fabric, "iid_val", validation, step)
    LOGGER.info("step=%d validation=%s", step, validation)
    improved = generation and validation["match_rate_top1"] > best
    return validation, validation["match_rate_top1"] if improved else best, improved


def resume_training(fabric, cfg, training_state, selection="match_rate_top1"):
    saved = fabric.load(cfg.resume, training_state, weights_only=False)
    previous_world_size = saved["loss_totals"].shape[0]
    source_rank = fabric.global_rank % previous_world_size
    consumed = (saved["batches_in_epoch"] * previous_world_size * saved["config"]["batch_size"]
                // (fabric.world_size * cfg.batch_size))
    # CPU RNG loading mishandles state views with nonzero storage offsets.
    torch.set_rng_state(saved["random_state"]["cpu"][source_rank].clone())
    torch.cuda.set_rng_state(saved["random_state"]["cuda"][source_rank].clone(), fabric.device)
    LOGGER.info("resume_world_size=%d current_world_size=%d rng_source_rank=%d",
                previous_world_size, fabric.world_size, source_rank)
    if math.isfinite(saved[f"best_{selection}"]):
        best_checkpoint = Path(cfg.resume).parent / "best.pt"
        if saved["validation"].get(selection) == saved[f"best_{selection}"] or not best_checkpoint.exists():
            best_checkpoint = Path(cfg.resume)
        link_checkpoint(fabric, best_checkpoint, Path(cfg.checkpoint) / "best.pt")
    return saved, source_rank, consumed


def evaluate_tests(fabric, model, encoder, cfg, step, loader_args, composition=None, selected=None):
    from .evaluate import CSP_TEST_CANDIDATES, prepare_evaluation
    from ..csp.evaluate import evaluate_structures

    checkpoint = selected or Path(cfg.checkpoint) / "best.pt"
    if selected is not None and composition is None:
        saved = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=False)
        model.load_state_dict(saved["ema"])
        encoder.load_state_dict(saved["encoder_ema"])
    else:
        state = {"ema": model}
        if vars(cfg).get("encoder_trainable", False):
            state["encoder_ema"] = encoder
        if composition is not None:
            state["composition"] = composition
        saved = fabric.load(checkpoint, state, weights_only=False)
    checkpoint_step = saved["step"]
    del saved
    if encoder is not None:
        encoder.eval()
    checkpoint_name = project_relative(checkpoint)
    LOGGER.info("test checkpoint=%s checkpoint_step=%d training_step=%d", checkpoint_name, checkpoint_step, step)
    dng = cfg.task == "dng"
    if dng:
        from ..dng.validation.score import DNG_METRIC_KEYS, evaluate_dng, format_table2_line
    else:
        cfg = types.SimpleNamespace(**(vars(cfg) | {"candidates": CSP_TEST_CANDIDATES}))
    splits = json.loads((Path(cfg.data_root) / "manifest.json").read_text())["splits"]
    for split in (name for name in splits if name.endswith("_test")):
        name = "iid_test" if not dng and split == "mp20_test" else split
        # Training and earlier splits leave shape specializations that bucketed models no longer need.
        if not dng and selected is None:
            torch._dynamo.reset()
        datasets, _, _ = load_datasets(cfg, (name,), load_spectrum=not dng)
        local = Subset(datasets[name], range(fabric.global_rank, len(datasets[name]), fabric.world_size))
        loader = fabric.setup_dataloaders(DataLoader(local, batch_size=cfg.batch_size, **loader_args),
                                           use_distributed_sampler=False)
        inputs = prepare_evaluation(fabric, model, encoder, loader, cfg, composition=composition)
        if selected is not None:
            name = f"{split}-step-{step:06d}"
        if dng:
            inputs["export_structures"] = True
            metrics = evaluate_dng(fabric, model, inputs, cfg,
                                  output=Path(cfg.output_dir) / name, formal=True, reference_split=name)
        else:
            metrics = evaluate_structures(fabric, model, inputs, cfg, composition=composition)
        metrics["checkpoint_step"] = checkpoint_step
        log_metrics(fabric, name, {k: v for k, v in metrics.items() if k in DNG_METRIC_KEYS} if dng else metrics, step)
        if fabric.global_rank == 0:
            if dng:
                LOGGER.info("split=%s checkpoint=%s checkpoint_step=%d training_step=%d | %s",
                            name, checkpoint_name, checkpoint_step, step, format_table2_line(metrics))
            else:
                LOGGER.info("split=%s checkpoint=%s checkpoint_step=%d training_step=%d metrics=%s",
                            name, checkpoint_name, checkpoint_step, step, metrics)
            result = {**metrics, "checkpoint": checkpoint_name}
            if dng:
                from ..src.flow import sampling_settings
                method, nfe = sampling_settings(cfg)
                result.update(generated_samples=cfg.generation_samples, sampling_method=method, sampling_steps=cfg.sampling_steps, nfe=nfe)
            else:
                result["chemical_input"] = "elementset+N" if composition is not None else "fixed_exact_stoichiometry"
            directory = Path(cfg.output_dir)
            directory.mkdir(parents=True, exist_ok=True)
            (directory / f"{name}.json").write_text(json.dumps(result, indent=2) + "\n")
        del inputs, loader, datasets, local
    if (selected is None or step == cfg.steps) and fabric.global_rank == 0:
        for logger in fabric.loggers:
            logger.experiment.finish()
