"""Symmetry-aware CIF export for DiffraCSP predictions."""
import warnings

import numpy as np
from pymatgen.core import Structure
from pymatgen.io.cif import CifWriter
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer, SymmetryUndeterminedError

MAX_SYMPREC = 0.1
CIF_SYMPREC = 1e-5


def symmetry_cif(crystal):
    # Limit symmetry matching to half the nearest same-element distance across periodic images.
    i, j = np.triu_indices(len(crystal), k=1)
    numbers = np.asarray(crystal.atomic_numbers)
    nearest = np.min(crystal.distance_matrix[i, j], where=numbers[i] == numbers[j], initial=np.inf)
    symprec = np.clip(nearest / 2, CIF_SYMPREC, MAX_SYMPREC)
    try:
        analyzer = SpacegroupAnalyzer(crystal, symprec=symprec)
    except SymmetryUndeterminedError:
        warnings.warn(f"Undetermined space group for {crystal.formula} at {symprec:g} Å. Writing all sites.", stacklevel=2)
        writer = CifWriter(crystal, significant_figures=12)
        block, = writer.cif_file.data.values()
        block.data["_symmetry_space_group_name_H-M"] = block.data["_symmetry_Int_Tables_number"] = "?"
        return str(writer)
    number = analyzer.get_space_group_number()
    if number == 1:
        return str(CifWriter(crystal, significant_figures=12))

    cell = analyzer.get_refined_structure()
    # A special position can retain a small offset in the conventional cell.
    if cell.get_space_group_info(symprec=CIF_SYMPREC)[1] != number:
        cell = SpacegroupAnalyzer(cell, symprec=symprec).get_refined_structure()
    return str(CifWriter(cell, symprec=CIF_SYMPREC, refine_struct=False, significant_figures=12))


def write_dng_cifs(output, generated):
    directory = output / "cif"
    directory.mkdir(exist_ok=True)
    rows = zip(generated["lattice"], generated["species"], generated["frac"])
    for index, (matrix, numbers, frac) in enumerate(rows):
        occupied = numbers != 0
        crystal = Structure(matrix, numbers[occupied], frac[occupied])
        (directory / f"{index:06d}.cif").write_text(symmetry_cif(crystal))
