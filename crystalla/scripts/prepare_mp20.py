"""Prepare the original MP-20 train/validation/test splits and train-only lattice statistics."""
from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from pymatgen.core import Structure

from ..src.diffraction import PXRD
from .prepare_pxrd_bench import build_target, init_worker


def convert_structure(row):
    structure = Structure.from_str(row["cif"], fmt="cif")
    payload = json.dumps({"lattice": structure.lattice.matrix.tolist(),
        "species": [site.specie.symbol for site in structure], "frac": structure.frac_coords.tolist()})
    return build_target((row["material_id"], "materials_project", payload))


def prepare(csv_dir, destination, workers):
    pxrd = PXRD
    splits, training_cells = {}, []
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
                             initializer=init_worker, initargs=(pxrd,)) as pool:
        for source, split in (("train", "train"), ("val", "iid_val"), ("test", "mp20_test")):
            with (csv_dir / f"{source}.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            output = destination / split
            for directory in (output / "structures", output / "pxrd"):
                directory.mkdir(parents=True)
            shards = []
            for start in range(0, len(rows), 1024):
                selected = rows[start:start + 1024]
                values = list(pool.map(convert_structure, selected, chunksize=8))
                species, frac, cell, counts, profiles = zip(*values)
                cell = np.stack(cell)
                if split == "train":
                    training_cells.append(cell)
                name = f"shard-{len(shards):06d}"
                np.save(output / "pxrd" / (name + ".npy"), np.stack(profiles))
                np.savez(output / "structures" / (name + ".npz"), species=np.stack(species),
                         frac=np.stack(frac), cell=cell, num_atoms=np.asarray(counts, dtype=np.uint8))
                shards.append({"file": "pxrd/" + name + ".npy", "start": start, "samples": len(selected)})
                print(f"{split} records={start + len(selected)}/{len(rows)}", flush=True)
            with (output / "structures.jsonl").open("w") as stream:
                for index, row in enumerate(rows):
                    stream.write(json.dumps({"entry_id": index + 1, "material_id": row["material_id"],
                                             "source": "materials_project"}) + "\n")
            (output / "manifest.json").write_text(json.dumps({"dataset": "mp20", "split": split,
                "samples": len(rows), "num_points": pxrd["bins"], "shards": shards}, indent=2) + "\n")
            splits[split] = len(rows)
    cells = np.concatenate(training_cells).astype(np.float64)
    summary = {"dataset": "mp20", "source": str(csv_dir.resolve()), "splits": splits,
               "pxrd": pxrd, "cell_mean": cells.mean(0).tolist(), "cell_std": cells.std(0).tolist(),
               "normalization_source": "train"}
    (destination / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New or empty processed dataset directory")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    output = args.output
    if output.is_symlink() or (output.exists() and any(output.iterdir())):
        parser.error(f"{output} already contains a dataset or other files; use a new output directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".mp20-", dir=output.parent) as staging:
        dataset = Path(staging) / "dataset"
        prepare(args.csv_dir, dataset, args.workers)
        (dataset / "raw").symlink_to(os.path.relpath(args.csv_dir.resolve(), output.resolve()), target_is_directory=True)
        dataset.rename(output)


if __name__ == "__main__":
    main()
