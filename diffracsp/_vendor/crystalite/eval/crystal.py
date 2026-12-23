"""Crystalite structure and composition validity. Copyright (c) Meta Platforms, Inc. and affiliates."""

from itertools import product
from math import prod

import numpy as np
import smact
from ase.data import chemical_symbols
from smact.screening import pauling_test

from ..data.mp20_tokens import MAX_ATOMIC_NUMBER


def smact_validity(numbers, counts):
    symbols = [chemical_symbols[z] for z in numbers]
    elements = smact.element_dictionary(symbols)
    states = [elements[s].oxidation_states for s in symbols]
    if not all(states):
        return False
    if len(symbols) == 1 or all(symbol in smact.metals for symbol in symbols):
        return True
    if prod(map(len, states)) > 10_000_000:
        return False
    electronegativities = [elements[s].pauling_eneg for s in symbols]
    return any(sum(q * n for q, n in zip(charges, counts)) == 0
               and pauling_test(charges, electronegativities) for charges in product(*states))


def validity(structure):
    if structure is None or not len(structure):
        return False, False
    numbers, counts = np.unique(structure.atomic_numbers, return_counts=True)
    angles = np.asarray(structure.lattice.angles, dtype=np.float32)
    if (numbers[-1] > MAX_ATOMIC_NUMBER or not ((angles > 50) & (angles < 130)).all()
            or not np.isfinite(structure.frac_coords).all() or structure.volume < 0.1):
        return False, False
    distances = structure.distance_matrix
    np.fill_diagonal(distances, np.inf)
    return distances.min() >= 0.5, smact_validity(numbers, counts)
