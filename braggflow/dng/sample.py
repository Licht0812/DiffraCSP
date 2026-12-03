"""Generate an MP-20 sample from the BraggFlow EMA checkpoint."""
import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from ..dng.flow import generate, initial_states
from ..utils import project_relative
from ..utils.runtime import build_model
from ..utils.training import configure_runtime


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=10000)
    args = parser.parse_args()
    state = torch.load(args.checkpoint, mmap=True, map_location="cpu", weights_only=False)
    cfg = SimpleNamespace(**state["config"])
    device = torch.device("cuda", 0)
    configure_runtime(cfg, devices=1)
    model = build_model(cfg, device, evaluation=True)
    model.load_state_dict(state["ema"])
    counts, prior = initial_states(model, args.samples, torch.Generator().manual_seed(cfg.seed))

    # Capture the full and final batch shapes before timing the sampler.
    warmup = cfg.sampling_batch_size + len(counts) % cfg.sampling_batch_size
    generate(model, cfg, counts[:warmup], tuple(x[:warmup] for x in prior), device)
    torch.cuda.synchronize()
    start = time.perf_counter()
    frac, lattice, species = generate(model, cfg, counts, prior, device)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start

    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output / "generated.npz", species=species.byte().cpu().numpy(),
                        frac=frac.cpu().numpy(), lattice=lattice.cpu().numpy())
    metrics = dict(training_run=Path(cfg.run_dir).name, checkpoint=project_relative(args.checkpoint),
                   checkpoint_step=state["step"], weights="EMA", samples=len(counts), seed=cfg.seed,
                   sampling_steps=cfg.sampling_steps, nfe=cfg.sampling_steps * 2,
                   sampler=cfg.sampling_method, precision=cfg.dtype, sampling_batch_size=cfg.sampling_batch_size,
                   device=torch.cuda.get_device_name(), devices=1, sampling_seconds=seconds,
                   seconds_per_1000=seconds * 1000 / len(counts))
    (args.output / "sampling.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
