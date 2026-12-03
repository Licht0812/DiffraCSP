"""Train the PXRD-conditioned composition predictor."""
from __future__ import annotations

import argparse
import logging
import math
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader, DistributedSampler, Subset

from ..src.composition import COMPOSITION_LOSSES, CompositionModel
from ..src.data import CompositionTargets, SpectrumBatchSampler, collate_composition
from ..utils.training import (build_scheduler, launch, link_checkpoint, log_metrics, reduce_loss_metrics, build_optimizers,
                              capture_random_state, read_arguments, recorded_config, restore_best_checkpoint, restore_totals, resume_batch_position, resume_cosine_schedule, save_checkpoint, setup_run)

LOGGER = logging.LoggerAdapter(logging.getLogger("crystalla"), {"section": "composition"})


@torch.no_grad()
def evaluate_composition(fabric, model, loader, seed):
    model.eval()
    loss_names = COMPOSITION_LOSSES
    names = loss_names + ("exact_accuracy",)
    totals = torch.zeros(len(names) + 1, dtype=torch.float64, device=fabric.device)
    with torch.random.fork_rng(devices=[fabric.device]):
        torch.manual_seed(seed)
        for batch in loader:
            with fabric.autocast():
                losses = model(batch)
                predicted = model.sample(len(batch["counts"]), batch["atom_count"], batch["present"],
                                         batch["pxrd"], greedy=True)
                totals[-2] += predicted[:, 1:].eq(batch["counts"]).all(1).sum()
            totals[:len(loss_names)] += torch.stack(
                [losses[name] for name in loss_names]).double() * len(batch["atom_count"])
            totals[-1] += len(batch["atom_count"])
    return reduce_loss_metrics(fabric, totals, names)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume")
    parser.add_argument("--data-root")
    parser.add_argument("--run-root")
    for name in ("steps", "batch-size", "workers", "width", "depth", "heads"):
        parser.add_argument(f"--{name}", type=int)
    parser.add_argument("--gpu-ids", type=int, nargs="+")
    parser.add_argument("--fraction", type=float)
    parser.add_argument("--swanlab-mode", choices=("online", "offline", "disabled"))
    return read_arguments(parser, argv)


def train(fabric, cfg):
    run = setup_run(fabric, cfg)
    datasets = {name: CompositionTargets(Path(cfg.data_root) / name)
                for name in ("train", "iid_val")}
    if cfg.fraction < 1:
        datasets = {name: Subset(dataset, torch.randperm(len(dataset), generator=torch.Generator().manual_seed(cfg.seed))
                    [:int(len(dataset) * cfg.fraction)].tolist()) for name, dataset in datasets.items()}
    sampler = DistributedSampler(datasets["train"], num_replicas=fabric.world_size,
                                 rank=fabric.global_rank, shuffle=True, seed=cfg.seed, drop_last=True)
    loader_args = {"num_workers": cfg.workers, "pin_memory": True, "persistent_workers": cfg.workers > 0,
                   "collate_fn": collate_composition, "generator": torch.Generator().manual_seed(cfg.seed)}
    train_loader = DataLoader(datasets["train"], batch_sampler=SpectrumBatchSampler(sampler, cfg.batch_size),
                              **loader_args)
    local = Subset(datasets["iid_val"], range(fabric.global_rank, len(datasets["iid_val"]), fabric.world_size))
    validation_loader = DataLoader(local, batch_size=cfg.batch_size, **loader_args)
    train_loader, validation_loader = fabric.setup_dataloaders(
        train_loader, validation_loader, use_distributed_sampler=False)
    model = CompositionModel(cfg).to(fabric.device)
    optimizers = build_optimizers(model, cfg)
    schedulers = [build_scheduler(optimizer, cfg.steps, cfg.warmup_steps, cfg.min_lr_rate)
                  for optimizer in optimizers]
    model, *optimizers = fabric.setup(model, *optimizers)
    training_state = {"model": model, "muon_optimizer": optimizers[0], "adamw_optimizer": optimizers[1],
                      "muon_scheduler": schedulers[0], "adamw_scheduler": schedulers[1]}
    config = recorded_config(vars(cfg))
    checkpoint = Path(cfg.checkpoint)
    if fabric.global_rank == 0:
        checkpoint.mkdir(parents=True, exist_ok=True)
        (run / "run_config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
        for logger in fabric.loggers:
            logger.log_hyperparams(config)
    fabric.barrier()
    step, best, start_epoch, consumed, stale = 0, -math.inf, 0, 0, 0
    loss_names = COMPOSITION_LOSSES
    totals = torch.zeros(2, len(loss_names) + 1, dtype=torch.float64, device=fabric.device)
    if cfg.resume:
        saved = fabric.load(cfg.resume, training_state, weights_only=False)
        for scheduler in schedulers:
            resume_cosine_schedule(scheduler, saved["config"]["steps"], cfg)
        step, best = saved["step"], saved["best_score"]
        stale = saved["stale_validations"]
        previous_world_size = saved["loss_totals"].shape[0]
        source_rank = fabric.global_rank % previous_world_size
        start_epoch, consumed = resume_batch_position(saved, cfg.batch_size * fabric.world_size, len(train_loader))
        restore_totals(fabric, totals, saved, loss_names)
        torch.set_rng_state(saved["random_state"]["cpu"][source_rank].clone())
        torch.cuda.set_rng_state(saved["random_state"]["cuda"][source_rank].clone(), fabric.device)
        restore_best_checkpoint(fabric, cfg, saved, "exact_accuracy", best)
        del saved
    LOGGER.info("task=%s seed=%d split=%s width=%d depth=%d heads=%d local_batch=%d global_batch=%d "
                "steps=%d trainable_parameters=%d selection=%s",
                cfg.task, cfg.seed, {name: len(dataset) for name, dataset in datasets.items()}, cfg.width,
                cfg.depth, cfg.heads, cfg.batch_size, cfg.batch_size * fabric.world_size, cfg.steps,
                sum(parameter.numel() for parameter in model.parameters()),
                "iid_val/exact_accuracy")
    epochs = start_epoch + math.ceil((cfg.steps - step + consumed) / len(train_loader))
    train_loader._num_iter_calls = start_epoch
    for epoch in range(start_epoch, epochs):
        sampler.set_epoch(epoch)
        model.train()
        first_batch = consumed if epoch == start_epoch else 0
        train_loader.batch_sampler.start_batch = first_batch
        for index, batch in enumerate(train_loader, start=first_batch):
            if step >= cfg.steps or stale >= cfg.early_stopping_patience:
                break
            for optimizer in optimizers:
                optimizer.zero_grad(set_to_none=True)
            with fabric.autocast():
                losses = model(batch)
            fabric.backward(losses["loss"])
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip_norm, error_if_nonfinite=True)
            for optimizer, scheduler in zip(optimizers, schedulers):
                optimizer.step()
                scheduler.step()
            step += 1
            totals[:, :-1] += torch.stack([losses[name].detach() for name in loss_names]).double() * len(batch["atom_count"])
            totals[:, -1] += len(batch["atom_count"])
            if step % cfg.log_every == 0 or step == cfg.steps:
                metrics = reduce_loss_metrics(fabric, totals[0], loss_names)
                log_metrics(fabric, "train", metrics | {"lr": schedulers[0].get_last_lr()[0]}, step)
                LOGGER.info("step=%d/%d metrics=%s", step, cfg.steps, metrics)
                totals[0].zero_()
            if index + 1 == len(train_loader) or step == cfg.steps:
                metrics = reduce_loss_metrics(fabric, totals[1], loss_names)
                log_metrics(fabric, "epoch", metrics | {"index": epoch + 1}, step)
                LOGGER.info("epoch=%d step=%d/%d metrics=%s", epoch + 1, step, cfg.steps, metrics)
                totals[1].zero_()
            if step % cfg.validation_every == 0 or step == cfg.steps:
                metrics = evaluate_composition(fabric, model.module, validation_loader, cfg.seed)
                score = metrics["exact_accuracy"]
                improved, best = score > best, max(best, score)
                stale = 0 if improved else stale + 1
                log_metrics(fabric, "iid_val", metrics, step)
                LOGGER.info("step=%d validation=%s best_score=%g stale_validations=%d/%d",
                            step, metrics, best, stale, cfg.early_stopping_patience)
                state = {**training_state, "step": step, "epoch": epoch, "batches_in_epoch": index + 1,
                         "best_score": best, "stale_validations": stale, "validation": metrics, "config": config,
                         "loss_names": loss_names,
                         "loss_totals": fabric.all_gather(totals).reshape(fabric.world_size, *totals.shape).cpu(),
                         "random_state": capture_random_state(fabric)}
                save_checkpoint(fabric, checkpoint / "last.pt", state)
                if improved:
                    link_checkpoint(fabric, checkpoint / "last.pt", checkpoint / "best.pt")
                model.train()
        if step >= cfg.steps or stale >= cfg.early_stopping_patience:
            break
    LOGGER.info("training finished step=%d/%d early_stopped=%s best_score=%g", step, cfg.steps,
                stale >= cfg.early_stopping_patience, best)
    if fabric.global_rank == 0:
        for logger in fabric.loggers:
            logger.experiment.finish()


def main():
    launch(train, parse_args())


if __name__ == "__main__":
    main()
