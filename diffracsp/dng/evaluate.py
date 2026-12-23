"""Score generated MP-20 structures with the Crystalite Table 2 evaluator."""
import argparse
import json
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from pymatgen.core import Lattice
from ..utils import visible_gpu_ids
from .._vendor.crystalite.data.mp20_tokens import MP20Tokens, generated_structure, lattice_to_Y, tokens_to_structure
from .._vendor.crystalite.eval.dng_eval import quality_metrics
from .._vendor.crystalite.eval.uniqueness_novelty import compute_uniqueness_novelty
from .._vendor.crystalite.eval.stability import StabilityEvaluator, ThermoConfig, thermo_metrics


def read_samples(path, rows=slice(None)):
    with np.load(path) as batch:
        items = []
        for species, frac, matrix in zip(batch["species"][rows], batch["frac"][rows], batch["lattice"][rows]):
            if not species.any() or not np.isfinite(matrix).all() or np.linalg.matrix_rank(matrix.astype(np.float64)) < 3:
                items.append(None)
                continue
            lattice = Lattice(matrix)
            items.append(dict(A0=species, F1=frac, Y1=lattice_to_Y(lattice.abc, lattice.angles),
                              pad_mask=species == 0))
    return items


def quality(args, items):
    def reference(split):
        return [tokens_to_structure(item) for item in MP20Tokens(str(args.data_root), split=split)]

    structures = [generated_structure(item) for item in items]
    novelty = compute_uniqueness_novelty(structures, reference("train"), minimum_nary=1)
    flags = np.zeros(len(items), dtype=bool)
    flags[novelty["sample_indices"]] = novelty["is_un"]
    np.save(args.output / "unique_novel.npy", flags)
    if args.stage == "sun":
        return 100 * novelty["un_rate"]
    metrics = quality_metrics(structures, reference("val"))
    metrics.update(unique_pct=100 * novelty["unique_rate"], novel_pct=100 * novelty["novel_rate"],
                   un_pct=100 * novelty["un_rate"], novelty_counts=novelty["counts"])
    (args.output / "quality.json").write_text(json.dumps(metrics, indent=2) + "\n")


def relax(args, device, rank):
    os.environ["CUDA_VISIBLE_DEVICES"] = device
    import torch

    torch.cuda.set_device(0)
    cfg = ThermoConfig(batch_size=args.batch_size, relax_steps=200, ppd_path=str(args.phase_diagram),
                        device="cuda", nequip_compile_path=str(args.nequip))
    evaluator = StabilityEvaluator(cfg)
    items = read_samples(args.samples, slice(rank, None, len(args.devices)))
    flags = np.load(args.output / "unique_novel.npy")[rank::len(args.devices)]
    results = {}
    for tag, mask in (("un", flags), ("other", ~flags)):
        if tag == "other" and args.stage == "sun":
            continue
        structures = [generated_structure(items[i]) for i in np.flatnonzero(mask)]
        results[tag] = thermo_metrics(evaluator, structures, tag)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("quality", "relax", "sun"))
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--phase-diagram", type=Path)
    parser.add_argument("--nequip", type=Path)
    parser.add_argument("--devices", nargs="+", type=int, default=[0])
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.stage in ("quality", "sun"):
        un_pct = quality(args, read_samples(args.samples))
        if args.stage == "quality":
            return

    with ProcessPoolExecutor(len(args.devices), mp_context=mp.get_context("spawn")) as pool:
        jobs = [pool.submit(relax, args, device, rank) for rank, device in enumerate(visible_gpu_ids(args.devices))]
        shards = [job.result() for job in jobs]
    near, checked, failures = {}, {}, {}
    for tag in shards[0]:
        checked[tag] = sum(int(s[tag][f"{tag}/thermo_checked_total"]) for s in shards)
        failures[tag] = sum(int(s[tag][f"{tag}/thermo_failed_total"]) for s in shards)
        near[tag] = sum(round(s[tag][f"{tag}/thermo_metastable_rate"] * s[tag][f"{tag}/thermo_checked_total"])
                        for s in shards if s[tag][f"{tag}/thermo_checked_total"])
    if args.stage == "sun":
        result = {"sun_pct": un_pct * near["un"] / checked["un"] if checked["un"] else 0.0}
        temporary = args.output / "sun.json.part"
        temporary.write_text(json.dumps(result, indent=2) + "\n")
        temporary.replace(args.output / "sun.json")
        print(json.dumps(result))
        return
    (args.output / "thermodynamics.json").write_text(json.dumps(shards, indent=2) + "\n")
    metrics = json.loads((args.output / "quality.json").read_text())
    sampling = json.loads((args.output / "sampling.json").read_text())
    metrics.update(samples=sampling["samples"], stable_pct=100 * sum(near.values()) / sampling["samples"],
                   sun_pct=metrics["un_pct"] * near["un"] / checked["un"] if checked["un"] else 0.0, thermo_checked=checked,
                   thermo_failed=failures, stable_counts=near, seconds_per_1000=sampling["seconds_per_1000"],
                   sampling_device=sampling["device"], stability_threshold_ev_atom=0.1, relaxation_steps=200,
                   novelty_reference="MP-20 train", distribution_reference="MP-20 val")
    (args.output / "table2.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
