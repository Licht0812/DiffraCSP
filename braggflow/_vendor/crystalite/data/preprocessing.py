"""
Copyright (c) Meta Platforms, Inc. and affiliates.

Adapted from:
- CDVAE: https://github.com/txie-93/cdvae
- DiffCSP: https://github.com/jiaor17/DiffCSP
"""

import multiprocessing as mp
import re
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import pandas as pd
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


def preprocess_row(row, prop_list):
    cif = _row_cif(row)
    reduced = Structure.from_str(cif, fmt="cif").get_reduced_structure()
    crystal = Structure(Lattice.from_parameters(*reduced.lattice.parameters), reduced.species, reduced.frac_coords)
    lengths, angles = np.split(np.asarray(crystal.lattice.parameters), 2)
    arrays = {
        "atom_types": np.asarray(crystal.atomic_numbers),
        "cell": crystal.lattice.matrix,
        "lattices": crystal.lattice.parameters,
        "edge_indices": np.array([]),
        "to_jimages": np.array([]),
        "frac_coords": crystal.frac_coords,
        "lengths": lengths,
        "angles": angles,
        "num_atoms": len(crystal),
    }
    properties = {key: row[key] for key in prop_list if key in row}
    return {"mp_id": str(row["material_id"]), "spacegroup": 1, "cif": cif, "graph_arrays": arrays, **properties}


def preprocess(input_file, num_workers, prop_list):
    frame = pd.read_csv(input_file)
    rows = (row for _, row in frame.iterrows())
    with ProcessPoolExecutor(max_workers=num_workers, mp_context=mp.get_context("spawn")) as pool:
        results = pool.map(partial(preprocess_row, prop_list=prop_list), rows, chunksize=32)
        by_id = {item["mp_id"]: item for item in results}
    return [by_id[key] for key in frame["material_id"]]
