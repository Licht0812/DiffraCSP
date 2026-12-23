"""Crystalite uniqueness and novelty from composition and structure matches."""

from collections import defaultdict
from itertools import combinations

import numpy as np
from pymatgen.analysis.structure_matcher import StructureMatcher


def eligible_structure(structure, minimum_nary):
    return (structure is not None and len(structure.composition.elements) >= minimum_nary
            and np.isfinite(structure.lattice.matrix).all()
            and np.isfinite(structure.frac_coords).all() and structure.volume > 1e-6)


def _matches(matcher, first, second):
    try:
        return matcher.get_rms_dist(first, second) is not None
    except (ValueError, ArithmeticError, np.linalg.LinAlgError):
        return False


def compute_uniqueness_novelty(structures, train_structures, *, minimum_nary=2):
    """Keep the first representative in sample order, including for the novel subset."""
    matcher = StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3)
    rows = [i for i, struct in enumerate(structures) if eligible_structure(struct, minimum_nary)]
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[structures[row].composition.fractional_composition].append(i)
    references = defaultdict(list)
    for struct in train_structures:
        if eligible_structure(struct, minimum_nary):
            key = struct.composition.fractional_composition
            if key in groups:
                references[key].append(struct)

    total = len(rows)
    unique = [True] * total
    novel = [True] * total
    unique_novel = [False] * total
    for key, group in groups.items():
        duplicates = defaultdict(list)
        for i, j in combinations(group, 2):
            if _matches(matcher, structures[rows[i]], structures[rows[j]]):
                duplicates[i].append(j)
        for i in group:
            novel[i] = not any(_matches(matcher, structures[rows[i]], ref) for ref in references[key])
            unique_novel[i] = novel[i]
        for i in group:
            for j in duplicates[i]:
                if unique[i]:
                    unique[j] = False
                if unique_novel[i]:
                    unique_novel[j] = False

    counts = dict(unique=sum(unique), novel=sum(novel), unique_and_novel=sum(unique_novel),
                  total=total, novel_total=total)
    return dict(sample_indices=rows, is_unique=unique, is_novel=novel, is_un=unique_novel,
                unique_rate=counts["unique"] / total if total else 0.0,
                novel_rate=counts["novel"] / total if total else 0.0,
                un_rate=counts["unique_and_novel"] / total if total else 0.0, counts=counts)
