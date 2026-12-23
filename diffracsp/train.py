"""Shared crystal structure training for CSP and DNG."""
from __future__ import annotations

import argparse
import logging
import math
from copy import deepcopy
from pathlib import Path

import torch
import yaml
from torch.utils.data import Subset

from .utils import PROJECT_ROOT, load_checkpoint, project_relative
from .utils.training import (build_scheduler, clip_grad_norm_fast, launch, link_checkpoint, log_metrics, reduce_loss_metrics, build_optimizers,
                              capture_random_state, read_arguments, recorded_config, resume_batch_position, restore_totals, resume_cosine_schedule, save_checkpoint, setup_run)
from .src.composition import add_composition_loss, composition_input, load_composition
from .utils.evaluate import prepare_evaluation
from .src.flow import sampling_settings
from .utils.runtime import build_model, load_datasets, evaluate_tests, load_encoder, resume_training, build_training_loaders, validate

LOGGER = logging.LoggerAdapter(logging.getLogger("diffracsp"), {"section": "generate"})


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--gpu-ids", type=int, nargs="+")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--data-root")
    parser.add_argument("--run-root")
    parser.add_argument("--swanlab-mode", choices=("online", "offline", "disabled"))
    start = parser.add_mutually_exclusive_group()
    start.add_argument("--resume")
    start.add_argument("--initialize")
    parser.set_defaults(validation_samples=None, encoder_trainable=False, encoder_lr=2e-6,
                        spectrum_checkpoint=None, composition_checkpoint=None)
    args = read_arguments(parser, argv)
    if args.resume:
        args.initialize = None
    if args.task == "csp":
        if args.resume or args.initialize:
            saved = load_checkpoint(args.resume or args.initialize)
            args.encoder_config = saved["config"]["encoder_config"]
            if not args.encoder_trainable:
                args.spectrum_checkpoint = saved["config"]["spectrum_checkpoint"] if args.resume else args.initialize
                if args.resume and args.spectrum_checkpoint:
                    args.spectrum_checkpoint = str(PROJECT_ROOT / args.spectrum_checkpoint)
        else:
            args.encoder_config = yaml.safe_load(Path(args.spectrum_config).read_text())["spectrum"]
    return args


def train(fabric, cfg):
    run = setup_run(fabric, cfg)
    dng = cfg.task == "dng"
    joint_encoder = not dng and cfg.encoder_trainable
    selection = "sun" if dng else "match_rate_top1"
    if dng:
        from .dng.flow import compute_loss, LOSS_NAMES as names
    else:
        from .csp.model import compute_loss, LOSS_NAMES as names
    source = cfg.resume or cfg.initialize
    saved = load_checkpoint(source) if source else None
    cell_stats = (saved["ema"]["cell_mean"], saved["ema"]["cell_std"]) if saved else None
    datasets, mean, std = load_datasets(cfg, ("train", "iid_val"), load_spectrum=not dng,
                                        cell_stats=cell_stats, fraction=cfg.fraction)
    encoder, source_encoder_weights = load_encoder(cfg, fabric.device, saved, trainable=joint_encoder)
    composition, composition_config = None, None
    if cfg.resume and "composition" in saved:
        composition, composition_cfg = load_composition(saved, fabric.device)
    elif not dng and cfg.composition_checkpoint:
        composition, composition_cfg = load_composition(load_checkpoint(cfg.composition_checkpoint), fabric.device)
    sampler, train_loader, validation_loader, loader_args = build_training_loaders(fabric, cfg, datasets)
    if composition is not None:
        composition.requires_grad_(True).train()
        composition_config = recorded_config(vars(composition_cfg), base=PROJECT_ROOT)
        composition_config.update(recorded_config({name: getattr(cfg, name) for name in
            ("steps", "lr", "batch_size", "gpu_ids", "warmup_steps", "run_dir", "run_root",
             "checkpoint", "output_dir", "log_dir", "data_root")}))
    model = build_model(cfg, fabric.device)
    model.cell_mean.copy_(torch.from_numpy(mean).to(fabric.device))
    model.cell_std.copy_(torch.from_numpy(std).to(fabric.device))
    if dng:
        dataset = datasets["train"]
        species = (dataset.dataset.arrays["species"][dataset.indices] if isinstance(dataset, Subset)
                   else dataset.arrays["species"])
        model.set_count_prior(species)
    cfg.initial_step = saved["step"] if cfg.resume else 0
    if cfg.initialize:
        model.load_state_dict(saved["ema"])
        LOGGER.info("initialize=%s source_step=%d; optimizer and scheduler start at step=0",
                    project_relative(cfg.initialize), saved["step"])
    del saved
    ema = deepcopy(model).requires_grad_(False).eval()
    encoder_ema = deepcopy(encoder).requires_grad_(False).eval() if joint_encoder else None
    if joint_encoder:
        # Fixed spectrum batches avoid Inductor's symbolic reduction-tiling assertion.
        encoder.compile(fullgraph=True, dynamic=False, options={"triton.cudagraphs": True})
        encoder_ema.compile(fullgraph=True, dynamic=True)
    with torch.random.fork_rng(devices=[fabric.device.index]):
        evaluation_model = build_model(cfg, fabric.device, evaluation=True)
    model_optimizers = build_optimizers(model, cfg)
    composition_optimizers = build_optimizers(composition, cfg) if composition is not None else ()
    encoder_overrides = {"lr": cfg.encoder_lr,
                         "weight_decay": getattr(cfg, "encoder_weight_decay", cfg.weight_decay)}
    encoder_cfg = argparse.Namespace(**(vars(cfg) | encoder_overrides)) if joint_encoder else None
    encoder_optimizers = build_optimizers(encoder, encoder_cfg) if joint_encoder else ()
    optimizers = (*model_optimizers, *composition_optimizers, *encoder_optimizers)
    remaining = cfg.steps - cfg.initial_step
    schedulers = [build_scheduler(optimizer, cfg.steps, cfg.warmup_steps, cfg.min_lr_rate,
                                  getattr(cfg, "cosine_extension", None))
                  for optimizer in optimizers]
    model, *model_optimizers = fabric.setup(model, *model_optimizers)
    if composition is not None:
        composition, *composition_optimizers = fabric.setup(composition, *composition_optimizers)
    if joint_encoder:
        encoder, *encoder_optimizers = fabric.setup(encoder, *encoder_optimizers)
    optimizers = [*model_optimizers, *composition_optimizers, *encoder_optimizers]
    training_state = {"model": model, "ema": ema, "muon_optimizer": optimizers[0], "adamw_optimizer": optimizers[1],
                      "muon_scheduler": schedulers[0], "adamw_scheduler": schedulers[1]}
    if composition is not None:
        training_state.update(composition=composition,
            composition_muon_optimizer=optimizers[2], composition_adamw_optimizer=optimizers[3],
            composition_muon_scheduler=schedulers[2], composition_adamw_scheduler=schedulers[3])
    if joint_encoder:
        training_state.update(encoder=encoder, encoder_ema=encoder_ema,
            encoder_muon_optimizer=encoder_optimizers[0], encoder_adamw_optimizer=encoder_optimizers[1],
            encoder_muon_scheduler=schedulers[-2], encoder_adamw_scheduler=schedulers[-1])
    model_parameters = tuple(model.module.parameters())
    encoder_parameters = tuple(encoder.module.parameters()) if joint_encoder else ()
    parameters = model_parameters + (tuple(composition.parameters()) if composition is not None else ()) + encoder_parameters
    ema_updates = [(tuple(ema.parameters()), model_parameters)]
    if joint_encoder:
        ema_updates.append((tuple(encoder_ema.parameters()), encoder_parameters))
    config = recorded_config(vars(cfg))
    checkpoint = Path(cfg.checkpoint)
    if fabric.global_rank == 0:
        checkpoint.mkdir(parents=True, exist_ok=True)
        (run / "run_config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
        for logger in fabric.loggers:
            logger.log_hyperparams(config)
    fabric.barrier()
    step, best, start_epoch, consumed = cfg.initial_step, -math.inf, 0, 0
    paired_names = ("structure_loss", "composition_nll") if composition is not None else ()
    loss_names = names + paired_names
    metric_count = len(loss_names)
    totals_dtype = torch.float32 if dng and cfg.dtype == "float32" else torch.float64
    loss_totals = torch.zeros(1 if dng else 2, metric_count + 1, dtype=totals_dtype, device=fabric.device)
    rank_seed = int(cfg.seed) + 100003 * int(fabric.global_rank)
    torch.manual_seed(rank_seed)
    torch.cuda.manual_seed(rank_seed)
    if cfg.resume:
        saved = resume_training(fabric, cfg, training_state, selection=selection)
        for scheduler in schedulers:
            resume_cosine_schedule(scheduler, saved["config"]["steps"], cfg)
        step, best = saved["step"], saved[f"best_{selection}"]
        start_epoch, consumed = resume_batch_position(saved, cfg.batch_size * fabric.world_size, len(train_loader))
        restore_totals(fabric, loss_totals, saved, loss_names)
        del saved
    LOGGER.info("seed=%d split=%s width=%d depth=%d heads=%d local_batch=%d global_batch=%d steps=%d",
                cfg.seed, {name: len(dataset) for name, dataset in datasets.items()}, cfg.width, cfg.depth,
                cfg.heads, cfg.batch_size, cfg.batch_size * fabric.world_size, cfg.steps)
    LOGGER.info("frozen_encoder_parameters=%d trainable_parameters=%d selection=%s",
                0 if encoder is None or joint_encoder else sum(p.numel() for p in encoder.parameters()),
                sum(p.numel() for p in parameters), selection if dng else f"iid_val/{selection}")
    if joint_encoder:
        LOGGER.info("encoder_trainable_parameters=%d structure_lr=%g encoder_lr=%g paired_ema=True",
                    sum(p.numel() for p in encoder.parameters()), cfg.lr, cfg.encoder_lr)
    if composition is not None:
        LOGGER.info("task=%s chemical_input=%s composition_checkpoint=%s composition_parameters=%d composition_loss_weight=%g",
                    cfg.task, "elementset+N", config["composition_checkpoint"],
                    sum(p.numel() for p in composition.parameters()), cfg.composition_loss_weight)
    LOGGER.info("initial_step=%d remaining_updates=%d warmup_steps=%d ema_decay=%g "
                "sampling_method=%s nfe=%d",
                cfg.initial_step, remaining, cfg.warmup_steps, cfg.ema_decay, *sampling_settings(cfg))
    validation_cfg = argparse.Namespace(**vars(cfg))
    if dng:
        validation_cfg.generation_samples = cfg.validation_generation_samples
    else:
        validation_cfg.candidates = cfg.validation_candidates
    loader_rng = loader_args["generator"].get_state()
    evaluation_model.load_state_dict(ema.state_dict())
    with torch.random.fork_rng(devices=[fabric.device.index]):
        validation_inputs = prepare_evaluation(
            fabric, evaluation_model, encoder_ema if joint_encoder else encoder,
            validation_loader, validation_cfg, composition=composition)
    loader_args["generator"].set_state(loader_rng)
    fabric.barrier()
    seen_batch_shapes = set()
    epochs = start_epoch + math.ceil((cfg.steps - step + consumed) / len(train_loader))
    train_loader._num_iter_calls = start_epoch
    for epoch in range(start_epoch, epochs):
        sampler.set_epoch(epoch)
        model.train()
        if joint_encoder:
            encoder.train()
        if composition is not None:
            composition.train()
        first_batch = consumed if epoch == start_epoch else 0
        train_loader.batch_sampler.start_batch = first_batch
        for index, batch in enumerate(train_loader, start=first_batch):
            if step >= cfg.steps:
                break
            shape = tuple(batch["species"].shape)
            new_shape = shape not in seen_batch_shapes
            if new_shape:
                LOGGER.info("step=%d first batch shape=%s; compiling and capturing CUDA graphs", step + 1, shape)
            for optimizer in optimizers:
                optimizer.zero_grad(set_to_none=True)
            torch.compiler.cudagraph_mark_step_begin()
            with fabric.autocast():
                if encoder is not None:
                    batch["hidden"] = encoder(batch["pxrd"])
                losses = compute_loss(model.module, model, batch, cfg, training=True)
                if composition is not None:
                    composition_losses = composition(composition_input(batch))
                    losses = add_composition_loss(losses, composition_losses["loss"], cfg.composition_loss_weight)
                    del composition_losses
            fabric.backward(losses["loss"])
            values = torch.stack([losses[name].detach() for name in loss_names])
            count = len(batch["cell"])
            del losses, batch
            # BF16/FP32 has no gradient scaler; avoid per-step GPU->CPU sync stall before Muon launches.
            grad_norm = clip_grad_norm_fast(parameters, cfg.clip_norm)
            for optimizer, scheduler in zip(optimizers, schedulers):
                optimizer.step()
                scheduler.step()
            step += 1
            ema_decay = (min(cfg.ema_decay, (1.0 + step) / (10.0 + step))
                         if getattr(cfg, "ema_warmup", False) else cfg.ema_decay)
            with torch.no_grad():
                for averages, current in ema_updates:
                    torch._foreach_lerp_(averages, current, 1.0 - ema_decay)
            if new_shape:
                seen_batch_shapes.add(shape)
                LOGGER.info("step=%d batch shape=%s compilation and capture finished", step, shape)
            loss_totals[:, :metric_count] += values.to(loss_totals.dtype) * count
            loss_totals[:, metric_count] += count
            if step == 1 and not torch.isfinite(grad_norm):
                raise RuntimeError(f"Non-finite gradient norm encountered at step={step}")
            if step % cfg.log_every == 0 or step == cfg.steps:
                if not torch.isfinite(grad_norm):
                    raise RuntimeError(f"Non-finite gradient norm encountered at step={step}")
                metrics = reduce_loss_metrics(fabric, loss_totals[0], loss_names)
                rates = {"lr": schedulers[0].get_last_lr()[0]}
                if joint_encoder:
                    rates["encoder_lr"] = schedulers[-2].get_last_lr()[0]
                log_metrics(fabric, "train", metrics | rates, step)
                LOGGER.info("step=%d/%d metrics=%s", step, cfg.steps, metrics)
                loss_totals[0].zero_()
            if not dng and (index + 1 == len(train_loader) or step == cfg.steps):
                metrics = reduce_loss_metrics(fabric, loss_totals[1], loss_names)
                log_metrics(fabric, "epoch", metrics | {"index": epoch + 1}, step)
                LOGGER.info("epoch=%d step=%d/%d batches=%d/%d metrics=%s", epoch + 1, step,
                            cfg.steps, index + 1, len(train_loader), metrics)
                loss_totals[1].zero_()
            validate_now = step % cfg.validation_every == 0 or step == cfg.steps
            ckpt_every = int(getattr(cfg, "checkpoint_every", cfg.generation_every))
            archive_now = (ckpt_every > 0 and step % ckpt_every == 0) or step == cfg.steps
            if validate_now or (dng and archive_now):
                validation, improved = {}, False
                if validate_now:
                    validation, best, improved = validate(
                        fabric, evaluation_model, ema, validation_inputs, validation_cfg, step, best,
                        composition=composition.module if composition is not None else None,
                        encoder=encoder_ema)
                state = {**training_state, "epoch": epoch, "batches_in_epoch": index + 1, "step": step,
                         f"best_{selection}": best, "validation": validation, "config": config,
                         "loss_names": loss_names,
                         "loss_totals": fabric.all_gather(loss_totals).reshape(fabric.world_size, *loss_totals.shape).cpu(),
                         "random_state": capture_random_state(fabric)}
                if encoder is not None and not joint_encoder:
                    state["encoder_ema"] = source_encoder_weights
                if composition is not None:
                    state["composition_config"] = composition_config
                save_checkpoint(fabric, checkpoint / "last.pt", state)
                if archive_now:
                    link_checkpoint(fabric, checkpoint / "last.pt", checkpoint / f"step-{step:06d}.pt")
                if improved:
                    link_checkpoint(fabric, checkpoint / "last.pt", checkpoint / "best.pt")
                if composition is not None:
                    composition.train()
            if getattr(cfg, "test_every", 0) and step % cfg.test_every == 0 and math.isfinite(best):
                selected = checkpoint / f"best-at-{step:06d}.pt"
                link_checkpoint(fabric, checkpoint / "best.pt", selected)
                evaluate_tests(fabric, evaluation_model, encoder_ema if joint_encoder else encoder,
                               cfg, step, loader_args, selected=selected,
                               composition=deepcopy(composition.module) if composition is not None else None)
    del validation_inputs
    torch.cuda.empty_cache()
    if not getattr(cfg, "test_every", 0) or step % cfg.test_every:
        evaluate_tests(fabric, evaluation_model, encoder_ema if joint_encoder else encoder, cfg, step,
                      loader_args, composition=composition.module if composition is not None else None)
    if dng and fabric.global_rank == 0 and evaluation_model.sun_evaluator is not None:
        evaluation_model.sun_evaluator.close()


def main():
    launch(train, parse_args())


if __name__ == "__main__":
    main()
