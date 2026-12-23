"""Training utilities shared by the PXRD encoder and crystal generators."""
from __future__ import annotations

import logging
import math
import os
import shutil
import sys
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import torch
import torch.distributed as dist
import yaml
from lightning.fabric import Fabric
from lightning.fabric.plugins.precision import MixedPrecision
from lightning.fabric.strategies import DDPStrategy
from swanlab.integration.pytorch_lightning import SwanLabLogger
from torch.nn.parallel import DistributedDataParallel
from torch.optim._muon import _adjust_lr
from transformers.optimization import get_cosine_with_min_lr_schedule_with_warmup

from . import bind_cpus, load_checkpoint, physical_cpus, project_relative


def build_scheduler(optimizer, total_steps, warmup_steps, min_lr_rate, cosine_extension=None):
    horizon = cosine_extension["initial_steps"] if cosine_extension else total_steps
    scheduler = get_cosine_with_min_lr_schedule_with_warmup(optimizer,
        num_warmup_steps=warmup_steps, num_training_steps=horizon,
        min_lr_rate=min_lr_rate)
    if cosine_extension:
        start = cosine_extension["extend_at"]
        end = cosine_extension["extended_steps"]
        original = scheduler.lr_lambdas[0]

        def multiplier(step):
            # Preserve the cosine phase when the original training horizon was extended.
            if step > start:
                step = start + (step - start) * (horizon - start) / (end - start)
            return original(step)

        scheduler.lr_lambdas = [multiplier] * len(scheduler.base_lrs)
    return scheduler


def resume_cosine_schedule(scheduler, previous_steps, cfg):
    # LambdaLR serializes this anchor with the optimizer's schedule across later restarts.
    anchor = getattr(scheduler, "cosine_anchor", (cfg.warmup_steps, 0.0))
    step = scheduler.last_epoch
    if cfg.steps != previous_steps and step > cfg.warmup_steps:
        start, phase = anchor
        phase += (1.0 - phase) * (step - start) / (previous_steps - start)
        scheduler.cosine_anchor = (step, phase)
    if hasattr(scheduler, "cosine_anchor") and cfg.steps > step:
        start, phase = scheduler.cosine_anchor

        def multiplier(update):
            progress = phase + (1.0 - phase) * (update - start) / (cfg.steps - start)
            return cfg.min_lr_rate + (1.0 - cfg.min_lr_rate) * (1.0 + math.cos(math.pi * progress)) / 2

        scheduler.lr_lambdas = [multiplier] * len(scheduler.base_lrs)


def setup_logging(log_dir, rank, append=False):
    logger = logging.getLogger("diffracsp")
    logger.setLevel(logging.INFO if rank == 0 else logging.ERROR)
    logger.propagate = False
    if rank != 0:
        return
    console_handler = logging.StreamHandler(sys.stderr)
    console_handler.setLevel(logging.WARNING)
    path = Path(log_dir) / "train.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    for handler in logger.handlers:
        handler.close()
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s | %(section)-8s | %(levelname)s | %(message)s")
    file_handler = logging.FileHandler(path, mode="a" if append else "w", encoding="utf-8")
    for handler in (file_handler, console_handler):
        handler.setFormatter(formatter)
        logger.addHandler(handler)


def save_checkpoint(fabric, path, state):
    temporary = path.with_name(f".{path.name}.tmp")
    fabric.save(temporary, state)
    if fabric.global_rank == 0:
        os.replace(temporary, path)
    fabric.barrier()


def link_checkpoint(fabric, source, target):
    if fabric.global_rank == 0:
        src_p, tgt_p = Path(source), Path(target)
        if not (tgt_p.exists() and src_p.exists() and os.path.samestat(src_p.stat(), tgt_p.stat())):
            temporary = tgt_p.with_name(f".{tgt_p.name}.tmp")
            temporary.unlink(missing_ok=True)
            try:
                os.link(src_p, temporary)
            except OSError:
                shutil.copy2(src_p, temporary)
            os.replace(temporary, tgt_p)
    fabric.barrier()


def restore_best_checkpoint(fabric, cfg, saved, metric, best):
    if not math.isfinite(best):
        return
    source = Path(cfg.resume)
    best_path = source.with_name("best.pt")
    if best_path.is_file() and best_path != source:
        candidate = load_checkpoint(best_path)
        if candidate["step"] <= saved["step"] and candidate["validation"].get(metric) == best:
            source = best_path
    if source == Path(cfg.resume) and saved["validation"].get(metric) != best:
        raise ValueError(f"Missing {metric}={best} checkpoint at resume step {saved['step']}")
    link_checkpoint(fabric, source, Path(cfg.checkpoint) / "best.pt")


def log_metrics(fabric, prefix, metrics, step):
    if fabric.global_rank == 0:
        prefix = f"{prefix}/" if prefix else ""
        fabric.log_dict({f"{prefix}{name}": value for name, value in metrics.items() if value is not None}, step=step)


def read_config(path):
    path = Path(path).resolve()
    nested = yaml.safe_load(path.read_text())
    base = nested.pop("base_config", None)
    defaults = read_config(path.parent / base) if base is not None else {}
    for key, value in nested.items():
        defaults.update(value) if isinstance(value, dict) else defaults.update({key: value})
    return defaults


def recorded_config(values, base=Path()):
    paths = {"config", "resume", "initialize", "spectrum_config", "spectrum_checkpoint",
             "composition_checkpoint", "nequip_model", "run_root", "run_dir", "checkpoint",
             "output_dir", "log_dir"}
    return {key: project_relative(base / value) if key in paths and value is not None else value
            for key, value in values.items()}


def read_arguments(parser, argv):
    parser.set_defaults(matrix_optimizer="muon", fraction=1.0)
    parser.set_defaults(**read_config(parser.parse_known_args(argv)[0].config))
    return parser.parse_args(argv)


def configure_runtime(cfg, local_rank=0, devices=None):
    if cfg.task == "dng" and cfg.dtype == "float32":
        cfg.float32_matmul_precision = "highest"
        torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision(cfg.float32_matmul_precision)
    if getattr(cfg, "cpus_per_gpu", None):
        threads = cfg.cpus_per_gpu
        cores = physical_cpus(threads * (len(cfg.gpu_ids) if devices is None else devices))
        os.environ["DIFFRACSP_CPU_IDS"] = ",".join(map(str, cores))
        bind_cpus(cores[local_rank * threads:(local_rank + 1) * threads])
        torch.set_num_threads(min(threads, 4))
        torch._inductor.config.compile_threads = threads
        os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = str(threads)


class CrystalPrecision(MixedPrecision):
    def convert_input(self, data):
        # AMP applies to matrix operations; periodic states and times remain FP32.
        return data


class CrystalDDP(DDPStrategy):
    def setup_module(self, module):
        # DDP gradient accumulators must inherit the stream used by training forwards.
        return DistributedDataParallel(module, device_ids=self._determine_ddp_device_ids(), **self._ddp_kwargs)


def muon_direction(update, epsilon, coefficients, steps):
    update = update / update.norm(dim=(-2, -1), keepdim=True).clamp(min=epsilon)
    a, b, c = coefficients
    for _ in range(steps):
        gram = update @ update.mT
        polynomial = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
        update = torch.baddbmm(update, polynomial, update, beta=a)
    return update


def _muon_bucket_both(d_buf, t_buf, epsilon, coefficients, steps, to_bf16: bool, d_scale: float, t_scale: float):
    d_in = d_buf.bfloat16() if to_bf16 else d_buf
    t_in = t_buf.mT.bfloat16() if to_bf16 else t_buf.mT
    state = torch.cat((d_in, t_in), dim=0)
    orth = muon_direction(state, epsilon, coefficients, steps)
    k = d_buf.shape[0]
    d_out = orth[:k].float() * d_scale
    t_out = (orth[k:].mT.float() * t_scale).contiguous()
    return d_out, t_out


def _muon_bucket_single(buf, epsilon, coefficients, steps, to_bf16: bool, trans: bool, scale: float):
    state = buf.mT if trans else buf
    state = (state.bfloat16() if to_bf16 else state).contiguous()
    orth = muon_direction(state, epsilon, coefficients, steps)
    out = orth.mT if trans else orth
    return (out.float() * scale).contiguous()


_CompiledMuonBucketBoth = torch.compile(_muon_bucket_both, fullgraph=True, dynamic=False)
_CompiledMuonBucketSingle = torch.compile(_muon_bucket_single, fullgraph=True, dynamic=False)


def clip_grad_norm_fast(parameters, max_norm: float):
    """Foreach L2 gradient clipping matching clip_grad_norm_(..., error_if_nonfinite=False)."""
    grads = [p.grad for p in parameters if p.grad is not None]
    if not grads:
        return torch.tensor(0.0)
    norms = torch._foreach_norm(grads, 2.0)
    total_norm = torch.linalg.vector_norm(torch.stack(norms), 2.0)
    clip_coef = (float(max_norm) / (total_norm + 1e-6)).clamp_max(1.0)
    torch._foreach_mul_(grads, clip_coef)
    return total_norm


def _muon_scale(lr, adjust_lr_fn, shape):
    if adjust_lr_fn == "mup":
        d_out, d_in = shape[-2], shape[-1]
        return lr * 0.2 * math.sqrt(384.0) * min(3.0, math.sqrt(d_out / max(1, d_in)))
    return _adjust_lr(lr, adjust_lr_fn, shape)


class BatchedMuon(torch.optim.Muon):
    def __init__(self, params, *, direction_dtype=torch.bfloat16, shard_directions=False, **kwargs):
        self.direction_dtype = direction_dtype
        self.world_size = dist.get_world_size() if shard_directions and dist.is_initialized() else 1
        self.rank = dist.get_rank() if self.world_size > 1 else 0
        self.mup_mode = kwargs.get("adjust_lr_fn") == "mup"
        if self.mup_mode:
            kwargs = {**kwargs, "adjust_lr_fn": "match_rms_adamw"}
        super().__init__(params, **kwargs)
        self.direction_graphs = {}
        self.direction_shards = {}

    def _shard_directions(self, parameters):
        # Five NS iterations cost the same multiple of m²(2n+m) for each m-by-n matrix, m <= n.
        work = [m * m * (2 * n + m) for m, n in (sorted(p.shape) for p in parameters)]
        shards = [[] for _ in range(self.world_size)]
        loads = [0] * self.world_size
        for i in sorted(range(len(parameters)), key=work.__getitem__, reverse=True):
            rank = min(range(self.world_size), key=loads.__getitem__)
            shards[rank].append(i)
            loads[rank] += work[i]
        capacity = max(sum(parameters[i].numel() for i in indices) for indices in shards)
        send = parameters[0].new_zeros(capacity, dtype=torch.float32)
        received = send.new_empty(self.world_size * capacity)
        local_views, directions = [], [None] * len(parameters)
        for rank, indices in enumerate(shards):
            offset = 0
            for i in indices:
                p = parameters[i]
                directions[i] = received.narrow(0, rank * capacity + offset, p.numel()).view_as(p)
                if rank == self.rank:
                    local_views.append(send.narrow(0, offset, p.numel()).view_as(p))
                offset += p.numel()
        return shards[self.rank], local_views, send, received, directions

    def _local_directions(self, group_id, group, gradients, buffers, mode):
        key = (group_id, mode, tuple(b.shape for b in buffers))
        if key not in self.direction_graphs:
            device = buffers[0].device
            if not self.direction_graphs:
                self.direction_streams = [torch.cuda.Stream(device=device) for _ in range(4)]
                self.direction_pool = torch.cuda.MemPool()
            # Keep buffers, warmup workspaces, and multi-stream graph capture in one dedicated MemPool
            # so side-stream allocations stay pinned alongside Inductor CUDAGraphTrees.
            with torch.cuda.use_mem_pool(self.direction_pool):
                raw_buckets = {}
                for i, b in enumerate(buffers):
                    raw_buckets.setdefault(b.shape, []).append(i)
                in_buffers = {shape: buffers[0].new_empty((len(idx), *shape)) for shape, idx in raw_buckets.items()}
                in_views = [None] * len(buffers)
                for shape, idx in raw_buckets.items():
                    ibuf = in_buffers[shape]
                    for slot, i in enumerate(idx):
                        in_views[i] = ibuf[slot]

                oriented_groups = {}
                for shape, idx in raw_buckets.items():
                    trans = shape[0] > shape[1]
                    oshape = (shape[1], shape[0]) if trans else shape
                    scale = float(_muon_scale(1.0, mode, shape))
                    oriented_groups.setdefault(oshape, [None, None])[1 if trans else 0] = (
                        in_buffers[shape], idx, scale
                    )

                # Schedule largest-FLOP buckets first across parallel streams to overlap small buckets on idle SMs.
                ordered_buckets = sorted(
                    oriented_groups.items(),
                    key=lambda kv: -(
                        ((len(kv[1][0][1]) if kv[1][0] is not None else 0)
                         + (len(kv[1][1][1]) if kv[1][1] is not None else 0))
                        * kv[0][0] * kv[0][0] * (2 * kv[0][1] + kv[0][0])
                    ),
                )
                to_bf16 = self.direction_dtype == torch.bfloat16
                eps, coeffs, steps = group["eps"], group["ns_coefficients"], group["ns_steps"]
                n_streams = min(4, max(1, len(ordered_buckets)))
                streams = self.direction_streams[:n_streams]
                main_stream = streams[0]

                def compute():
                    out_list = [None] * len(buffers)
                    if n_streams > 1:
                        ev_start = torch.cuda.Event()
                        ev_start.record(main_stream)
                        for s in streams[1:]:
                            s.wait_event(ev_start)
                    for bi, (_, (direct, trans)) in enumerate(ordered_buckets):
                        stream = streams[bi % n_streams]
                        with torch.cuda.stream(stream):
                            if direct is not None and trans is not None:
                                d_buf, d_idx, d_scale = direct
                                t_buf, t_idx, t_scale = trans
                                d_out, t_out = _CompiledMuonBucketBoth(
                                    d_buf, t_buf, eps, coeffs, steps, to_bf16, d_scale, t_scale
                                )
                                for mat, i in zip(d_out.unbind(0), d_idx):
                                    out_list[i] = mat
                                for mat, i in zip(t_out.unbind(0), t_idx):
                                    out_list[i] = mat
                            elif direct is not None:
                                d_buf, d_idx, d_scale = direct
                                d_out = _CompiledMuonBucketSingle(
                                    d_buf, eps, coeffs, steps, to_bf16, False, d_scale
                                )
                                for mat, i in zip(d_out.unbind(0), d_idx):
                                    out_list[i] = mat
                            else:
                                t_buf, t_idx, t_scale = trans
                                t_out = _CompiledMuonBucketSingle(
                                    t_buf, eps, coeffs, steps, to_bf16, True, t_scale
                                )
                                for mat, i in zip(t_out.unbind(0), t_idx):
                                    out_list[i] = mat
                    if n_streams > 1:
                        for s in streams[1:]:
                            ev_done = torch.cuda.Event()
                            ev_done.record(s)
                            main_stream.wait_event(ev_done)
                    return out_list

                if group["nesterov"]:
                    torch._foreach_copy_(in_views, gradients)
                    torch._foreach_lerp_(in_views, buffers, group["momentum"])
                else:
                    torch._foreach_copy_(in_views, buffers)
                current = torch.cuda.current_stream(device)
                main_stream.wait_stream(current)
                with torch.cuda.stream(main_stream):
                    for _ in range(2):
                        compute()
                current.wait_stream(main_stream)
                torch.cuda.synchronize(device)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=main_stream, capture_error_mode="thread_local"):
                    out_views = compute()
            self.direction_graphs[key] = graph, in_views, out_views
            outputs = out_views
        else:
            graph, in_views, outputs = self.direction_graphs[key]
            if group["nesterov"]:
                torch._foreach_copy_(in_views, gradients)
                torch._foreach_lerp_(in_views, buffers, group["momentum"])
            else:
                torch._foreach_copy_(in_views, buffers)
        graph.replay()
        return outputs

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for idx, group in enumerate(self.param_groups):
            parameters, gradients, buffers = [], [], []
            self._init_group(group, parameters, gradients, buffers)
            if not parameters:
                continue
            torch._foreach_lerp_(buffers, gradients, 1 - group["momentum"])
            mode = "mup" if self.mup_mode else group["adjust_lr_fn"]
            if self.world_size > 1:
                key = (idx, tuple(p.shape for p in parameters))
                if key not in self.direction_shards:
                    self.direction_shards[key] = self._shard_directions(parameters)
                local, local_views, send, received, directions = self.direction_shards[key]
                gradients = [gradients[i] for i in local]
                buffers = [buffers[i] for i in local]
            if buffers:
                local_directions = self._local_directions(idx, group, gradients, buffers, mode)
            if self.world_size == 1:
                directions = local_directions
            else:
                if local:
                    torch._foreach_copy_(local_views, local_directions)
                dist.all_gather_into_tensor(received, send)

            if group["weight_decay"]:
                torch._foreach_mul_(parameters, 1 - group["lr"] * group["weight_decay"])
            torch._foreach_add_(parameters, directions, alpha=-group["lr"])
        return loss


def build_optimizers(model, cfg):
    adjust_lr_fn = getattr(cfg, "muon_adjust_lr", "match_rms_adamw")
    min_dim = 16 if adjust_lr_fn == "mup" else 1
    is_crystal_flow = cfg.task in ("csp", "dng")
    muon_prefixes = ("blocks.", "final_modulation.", "atom_final_modulation.")
    matrices, decay_groups, no_decay = [], {}, []
    for name, parameter in model.named_parameters():
        if name == "coarse_tokens":
            no_decay.append(parameter)
        elif name.startswith(muon_prefixes) and parameter.ndim == 2 and min(parameter.shape) >= min_dim:
            matrices.append(parameter)
        elif parameter.ndim >= 2:
            scale = min(1.0, 384.0 / parameter.shape[1]) if adjust_lr_fn == "mup" else 1.0
            key = round(scale, 4)
            decay_groups.setdefault(key, []).append(parameter)
        else:
            no_decay.append(parameter)
    adamw_groups = [
        {"params": params, "weight_decay": cfg.weight_decay, "lr": cfg.lr * scale}
        for scale, params in decay_groups.items()
    ]
    if no_decay:
        adamw_groups.append({"params": no_decay, "weight_decay": 0.0, "lr": cfg.lr})
    return (
        (torch.optim.AdamW(matrices, lr=cfg.lr, betas=tuple(cfg.betas),
                           weight_decay=cfg.weight_decay, fused=cfg.fused)
         if cfg.matrix_optimizer == "adamw" else
         BatchedMuon(matrices, lr=cfg.lr, momentum=cfg.momentum,
                     shard_directions=is_crystal_flow,
                     direction_dtype=torch.float32 if is_crystal_flow and cfg.dtype == "float32" else torch.bfloat16,
                     weight_decay=cfg.weight_decay, ns_steps=5, adjust_lr_fn=adjust_lr_fn)),
        torch.optim.AdamW(adamw_groups, lr=cfg.lr, betas=tuple(cfg.betas), fused=cfg.fused),
    )


def setup_run(fabric, cfg):
    configure_runtime(cfg, fabric.local_rank)
    fabric.seed_everything(cfg.seed, workers=True, verbose=False)
    timestamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M%S-%f")
    cfg.run_dir = fabric.broadcast(os.environ.get("DIFFRACSP_RUN_DIR", str(Path(cfg.run_root) / timestamp)))
    run = Path(cfg.run_dir)
    cfg.checkpoint, cfg.output_dir, cfg.log_dir = (str(run / name) for name in ("checkpoints", "evaluation", "logs"))
    if fabric.global_rank == 0:
        run.mkdir(parents=True, exist_ok=True)
        if cfg.swanlab_mode != "disabled":
            fabric.loggers.append(SwanLabLogger(project=cfg.swanlab_project,
                experiment_name=f"{cfg.swanlab_name}-{run.name}", log_dir=str(run / "swanlog"), mode=cfg.swanlab_mode))
    setup_logging(cfg.log_dir, fabric.global_rank, append=bool(cfg.resume))
    return run


def reduce_loss_metrics(fabric, totals, names):
    totals = fabric.all_reduce(totals.clone(), reduce_op="sum")
    return dict(zip(names, (totals[:-1] / totals[-1]).tolist()))


def resume_batch_position(saved, global_batch_size, batches_per_epoch):
    previous_global_batch = saved["loss_totals"].shape[0] * saved["config"]["batch_size"]
    consumed = saved["batches_in_epoch"] * previous_global_batch // global_batch_size
    extra_epochs, batch = divmod(consumed, batches_per_epoch)
    return saved["epoch"] + extra_epochs, batch


def restore_totals(fabric, totals, saved, names):
    # Existing checkpoints predate named columns and include the removed DNG metrics.
    saved_names = saved.get("loss_names", names)
    global_totals = saved["loss_totals"][:, :len(totals)].sum(0).to(totals) / fabric.world_size
    totals.zero_()
    for col, name in enumerate(names):
        if name in saved_names:
            totals[:, col].copy_(global_totals[:, saved_names.index(name)])
    totals[:, -1].copy_(global_totals[:, -1])


def launch(train, cfg):
    # Other ranks wait for the rank-zero, two-arm full relaxation at the end of DNG training.
    options = {"timeout": timedelta(hours=4)} if vars(cfg).get("task") == "dng" else {}
    strategy = CrystalDDP(find_unused_parameters=False,
                          broadcast_buffers=False, gradient_as_bucket_view=True,
                          **options)
    fabric = Fabric(accelerator="cuda", devices=cfg.gpu_ids,
                    plugins=CrystalPrecision("bf16-mixed", "cuda") if cfg.dtype == "bfloat16" else None,
                    strategy=strategy if len(cfg.gpu_ids) > 1 else "auto")
    fabric.launch(train, cfg)


def capture_random_state(fabric):
    return {"cpu": fabric.all_gather(torch.get_rng_state().to(fabric.device)).reshape(fabric.world_size, -1).cpu(),
            "cuda": fabric.all_gather(torch.cuda.get_rng_state(fabric.device)).reshape(fabric.world_size, -1).cpu()}
