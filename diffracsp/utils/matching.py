"""Crystal matching through pymatgen's StructureMatcher."""
from __future__ import annotations

from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Structure
from threadpoolctl import threadpool_limits


def init_matcher(ltol, stol, angle_tol, scale):
    global MATCHER
    threadpool_limits(limits=1)
    MATCHER = StructureMatcher(ltol=ltol, stol=stol, angle_tol=angle_tol, scale=scale)


def prefix_hits(numbers, reference_lattice, reference_frac, lattices, fracs, constructible, candidate_numbers=None):
    target = Structure(reference_lattice, numbers, reference_frac)
    for index, (lattice, frac, active) in enumerate(zip(lattices, fracs, constructible)):
        if active:
            species = numbers if candidate_numbers is None else candidate_numbers[index]
            candidate = Structure(lattice, species, frac)
            if MATCHER.get_rms_dist(candidate, target) is not None:
                return index == 0, True
    return False, False
