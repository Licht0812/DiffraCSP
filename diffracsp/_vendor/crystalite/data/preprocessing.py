"""
Copyright (c) Meta Platforms, Inc. and affiliates.

Adapted from:
- CDVAE: https://github.com/txie-93/cdvae
- DiffCSP: https://github.com/jiaor17/DiffCSP
"""

import csv
import multiprocessing as mp
import os
import re
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from pymatgen.core import Lattice, Structure
from pymatgen.io.cif import CifWriter

_FLOAT_RE = re.compile(r"[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?")
_INT_RE = re.compile(r"[-+]?\d+")


def _row_cif(row):
    cif = row.get("cif")
    if isinstance(cif, str) and cif.strip():
        return cif
    numbers = np.asarray(_INT_RE.findall(str(row["atomic_numbers"])), dtype=np.int64)
    positions = np.asarray(_FLOAT_RE.findall(str(row["positions"])), dtype=np.float64).reshape(len(numbers), 3)
    cell = np.asarray(_FLOAT_RE.findall(str(row["cell"])), dtype=np.float64).reshape(3, 3)
    crystal = Structure(cell, numbers, positions, coords_are_cartesian=True, to_unit_cell=True)
    return str(CifWriter(crystal))


def preprocess_row(row):
    cif = _row_cif(row)
    reduced = Structure.from_str(cif, fmt="cif").get_reduced_structure()
    crystal = Structure(Lattice.from_parameters(*reduced.lattice.parameters), reduced.species, reduced.frac_coords)
    lengths, angles = np.split(np.asarray(crystal.lattice.parameters), 2)
    arrays = {
        "atom_types": np.asarray(crystal.atomic_numbers),
        "frac_coords": crystal.frac_coords,
        "lengths": lengths,
        "angles": angles,
        "num_atoms": len(crystal),
    }
    return {"mp_id": row["material_id"], "graph_arrays": arrays}


def preprocess(input_file):
    workers = min(32, len(os.sched_getaffinity(0)))
    with input_file.open(newline="") as stream, ProcessPoolExecutor(
        max_workers=workers, mp_context=mp.get_context("spawn")
    ) as pool:
        yield from pool.map(preprocess_row, csv.DictReader(stream), chunksize=32)
