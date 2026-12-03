"""Generate crystal structures from PXRD and exact counts or elementset+N."""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import numpy as np
import torch
from pymatgen.core import Element, Structure

from ..src.data import resample_xrd
from ..src.composition import composition_candidates, load_composition, species_from_counts
from ..src.diffraction import GRID
from .model import sample
from ..src.flow import sampling_settings
from ..utils import load_checkpoint, project_relative
from ..utils.runtime import build_model, load_encoder


def save_generation(frac, lattice, species, cfg, output, name, result):
    frac, lattice, species = [value.cpu().numpy() for value in (frac, lattice, species)]
    timestamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d-%H%M%S-%f")
    output = Path(output) / f"{name}-{timestamp}"
    output.mkdir(parents=True)
    counts = []
    for index in range(len(species)):
        numbers = species[index, species[index] != 0]
        structure = Structure(lattice[index], numbers, frac[index, :len(numbers)])
        path = output / f"candidate_{index + 1:02d}.cif"
        structure.to(filename=str(path))
        if index == 0:
            (output / "structure.cif").hardlink_to(path)
        elements, sizes = np.unique(numbers, return_counts=True)
        counts.append({Element.from_Z(int(z)).symbol: int(n) for z, n in zip(elements, sizes)})
    result["candidate_counts"] = counts
    result["candidates"] = len(species)
    sampling_method, nfe = sampling_settings(cfg)
    result.update(seed=cfg.seed, sampling_steps=cfg.sampling_steps,
                  sampling_method=sampling_method,
                  nfe=nfe)
    (output / "generation.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"CIF={project_relative(output / 'structure.cif')}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--task", choices=("exact", "elementset"), default="exact")
    parser.add_argument("--input", required=True, help="Observed PXRD angle,intensity profile")
    parser.add_argument("--counts", help='Primitive-cell counts as JSON, e.g. {"Li":2,"O":1}')
    parser.add_argument("--composition-checkpoint")
    parser.add_argument("--elements", nargs="+", help="Element symbols for the elementset task")
    parser.add_argument("--num-atoms", type=int, help="Required for elementset")
    parser.add_argument("--output", default="output/csp/generation")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--candidates", type=int)
    parser.add_argument("--sampling-steps", type=int)
    args = parser.parse_args()
    if args.task == "exact" and args.counts is None:
        parser.error("--counts is required for the exact task")
    if args.task == "elementset" and (args.elements is None or args.num_atoms is None):
        parser.error("--elements and --num-atoms are required for elementset")
    counts = json.loads(args.counts) if args.task == "exact" else None
    device = torch.device(args.device)
    saved = load_checkpoint(args.checkpoint)
    cfg = SimpleNamespace(**({"task": "csp"} | saved["config"]))
    if args.task == "exact" and (not isinstance(counts, dict) or not counts or
                                 any(type(n) is not int or n < 1 for n in counts.values())):
        parser.error("--counts must map element symbols to positive integers")
    symbols = list(counts) if counts is not None else args.elements
    atomic_numbers = [Element(symbol).Z for symbol in symbols]
    unsupported = [symbol for symbol, z in zip(symbols, atomic_numbers) if z not in cfg.element_types]
    if unsupported:
        parser.error(f"Elements outside the checkpoint vocabulary: {', '.join(unsupported)}")
    torch.set_float32_matmul_precision(cfg.float32_matmul_precision)
    for key in ("candidates", "sampling_steps"):
        value = getattr(args, key)
        if value is not None:
            setattr(cfg, key, value)
    model = build_model(cfg, device, evaluation=True)
    model.load_state_dict(saved["ema"])
    if args.task != "exact":
        if args.composition_checkpoint is not None:
            composition, _ = load_composition(load_checkpoint(args.composition_checkpoint), device)
        elif "composition" in saved:
            args.composition_checkpoint = args.checkpoint
            composition, _ = load_composition(saved, device)
        else:
            parser.error("--composition-checkpoint is required for an unpaired generator")
        if not len(set(atomic_numbers)) <= args.num_atoms <= composition.max_atoms:
            parser.error(f"--num-atoms must be between the number of elements and {composition.max_atoms}")
    encoder, _ = load_encoder(cfg, device, saved)
    raw = np.loadtxt(args.input, delimiter="," if Path(args.input).suffix == ".csv" else None, skiprows=1, ndmin=2)
    profile = resample_xrd(raw[:, 0], raw[:, 1], num_points=len(GRID),
                          min_angle=float(GRID[0]), max_angle=float(GRID[-1]))
    profile_tensor = torch.from_numpy(profile).to(device)[None]
    torch.manual_seed(cfg.seed)
    with torch.inference_mode(), torch.autocast(device_type=device.type,
                                               enabled=device.type == "cuda" and cfg.dtype == "bfloat16",
                                               dtype=torch.bfloat16):
        hidden = encoder(profile_tensor)
        if args.task == "exact":
            numbers = np.repeat(atomic_numbers, list(counts.values()))
            species = torch.from_numpy(numbers).to(device)[None].expand(cfg.candidates, -1)
            condition = model.build_condition(hidden, species[:1])
            condition = {name: value.expand(cfg.candidates, *value.shape[1:]) for name, value in condition.items()}
        else:
            present = torch.zeros(1, 118, dtype=torch.bool, device=device)
            present[:, [z - 1 for z in atomic_numbers]] = True
            atom_count = torch.tensor([args.num_atoms], device=device)
            predicted = composition_candidates(composition, atom_count, present, profile_tensor, cfg.candidates)
            species = species_from_counts(predicted.flatten(0, 1))
            condition = model.build_condition(hidden.expand(cfg.candidates, -1, -1), species)
        cell, frac = sample(model, condition, cfg.sampling_steps, initial=None)
        lattice = model.decode_lattice(cell, species.ne(0).sum(-1))
    result = {"checkpoint": project_relative(args.checkpoint), "task": args.task, "input": args.input,
              "composition_checkpoint": project_relative(args.composition_checkpoint) if args.composition_checkpoint else None,
              "elements": args.elements,
              "num_atoms": args.num_atoms, "counts": counts}
    save_generation(frac, lattice, species, cfg, args.output, Path(args.input).stem, result)


if __name__ == "__main__":
    main()
