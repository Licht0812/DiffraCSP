"""Generate an MP-20 sample from the DiffraCSP EMA checkpoint."""
import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from .flow import generate, initial_states
from ..utils import load_checkpoint, project_relative
from ..utils.cif import write_dng_cifs
from ..utils.runtime import build_model
from ..utils.training import configure_runtime


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, help="Sampling seed (defaults to the checkpoint seed)")
    parser.add_argument("--sampling-steps", type=int)
    parser.add_argument("--aa-rho", type=float, help="AA scaling for lattice and coordinates")
    parser.add_argument("--s-churn", type=float)
    parser.add_argument("--independent-churn", action="store_true", help="Raise each channel's noise level independently")
    args = parser.parse_args()
    state = load_checkpoint(args.checkpoint)
    cfg = SimpleNamespace(**state["config"])
    if args.seed is not None:
        cfg.seed = args.seed
    if args.sampling_steps is not None:
        cfg.sampling_steps = args.sampling_steps
    if args.aa_rho is not None:
        cfg.aa_rho_lattice = cfg.aa_rho_coords = args.aa_rho
    if args.s_churn is not None:
        cfg.s_churn = args.s_churn
    cfg.independent_churn = args.independent_churn or getattr(cfg, "independent_churn", False)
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
    generated = dict(species=species.byte().cpu().numpy(), frac=frac.cpu().numpy(), lattice=lattice.cpu().numpy())
    np.savez_compressed(args.output / "generated.npz", **generated)
    write_dng_cifs(args.output, generated)
    metrics = dict(training_run=Path(cfg.run_dir).name, checkpoint=project_relative(args.checkpoint),
                   checkpoint_step=state["step"], weights="EMA", samples=len(counts), seed=cfg.seed,
                   sampling_steps=cfg.sampling_steps, nfe=cfg.sampling_steps * 2,
                   sampler=cfg.sampling_method, precision=cfg.dtype, sampling_batch_size=cfg.sampling_batch_size,
                   aa_rho_lattice=cfg.aa_rho_lattice, aa_rho_coords=cfg.aa_rho_coords, aa_rho_types=cfg.aa_rho_types,
                   s_churn=cfg.s_churn, independent_churn=cfg.independent_churn,
                   device=torch.cuda.get_device_name(), devices=1, sampling_seconds=seconds,
                   seconds_per_1000=seconds * 1000 / len(counts))
    (args.output / "sampling.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    main()
