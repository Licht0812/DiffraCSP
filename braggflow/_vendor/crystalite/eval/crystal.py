"""Copyright (c) Meta Platforms, Inc. and affiliates."""

import itertools
from collections import Counter

import numpy as np
import smact
from ase.data import chemical_symbols
from pymatgen.core.lattice import Lattice
from pymatgen.core.structure import Structure
from smact.screening import pauling_test

class Crystal:
    """Structure and composition validity for the Crystalite benchmark.

    Adapted from: https://github.com/txie-93/cdvae
    """

    def __init__(
        self,
        crys_array_dict,
        allow_missing_ox_states: bool = False,
    ):
        self.frac_coords = crys_array_dict["frac_coords"]
        self.atom_types = crys_array_dict["atom_types"]
        self.sample_idx = crys_array_dict["sample_idx"]
        self.allow_missing_ox_states = allow_missing_ox_states
        self.lengths = crys_array_dict["lengths"].squeeze()
        self.angles = crys_array_dict["angles"].squeeze()
        self.dict = crys_array_dict

        self.get_structure()
        if self.constructed:
            self.get_composition()
            self.get_validity()
        else:
            self.valid = False
            self.comp_valid = False
            self.struct_valid = False

    def get_structure(self):
        if min(self.lengths) < 0:
            self.constructed = False
            self.invalid_reason = "non_positive_lattice"
        elif (
            np.isnan(self.lengths).any()
            or np.isnan(self.angles).any()
            or np.isnan(self.frac_coords).any()
        ):
            self.constructed = False
            self.invalid_reason = "nan_value"
        elif (1 > self.atom_types).any() or (self.atom_types > 104).any():
            self.constructed = False
            self.invalid_reason = f"{self.atom_types=} are not with range"
        else:
            try:
                self.structure = Structure(
                    lattice=Lattice.from_parameters(
                        *(self.lengths.tolist() + self.angles.tolist())
                    ),
                    species=self.atom_types,
                    coords=self.frac_coords,
                    coords_are_cartesian=False,
                )
                self.constructed = True
                if self.structure.volume < 0.1:
                    self.constructed = False
                    self.invalid_reason = "unrealistically_small_lattice"
            except TypeError:
                self.constructed = False
                self.invalid_reason = f"{self.atom_types=} are not possible"
            except (ValueError, ArithmeticError, np.linalg.LinAlgError):
                self.constructed = False
                self.invalid_reason = "construction_raises_exception"

    def get_composition(self):
        elem_counter = Counter(self.atom_types)
        composition = [(elem, elem_counter[elem]) for elem in sorted(elem_counter.keys())]
        elems, counts = list(zip(*composition))
        counts = np.array(counts)
        counts = counts / np.gcd.reduce(counts)
        self.elems = elems
        self.comps = tuple(counts.astype("int").tolist())

    def get_validity(self):
        self.comp_valid = smact_validity(
            self.elems, self.comps, allow_missing_ox_states=self.allow_missing_ox_states
        )
        self.struct_valid = structure_validity(self.structure)
        self.valid = self.comp_valid and self.struct_valid

    def __repr__(self):
        return f"Crystal(valid={self.valid}, atoms={self.atom_types}, lengths={self.lengths}, angles={self.angles}, idx={self.sample_idx})"


def smact_validity(
    comp, count, use_pauling_test=True, include_alloys=True, allow_missing_ox_states=False
):
    elem_symbols = tuple([chemical_symbols[elem] for elem in comp])
    space = smact.element_dictionary(elem_symbols)
    smact_elems = [e[1] for e in space.items()]
    electronegs = [e.pauling_eneg for e in smact_elems]
    ox_combos = []
    for elem in smact_elems:
        ox_states = elem.oxidation_states
        if not ox_states:
            return allow_missing_ox_states
        ox_combos.append(ox_states)
    if len(set(elem_symbols)) == 1:
        return True
    if include_alloys:
        is_metal_list = [elem_s in smact.metals for elem_s in elem_symbols]
        if all(is_metal_list):
            return True

    threshold = np.max(count)
    oxn = 1
    for oxc in ox_combos:
        oxn *= len(oxc)
    if oxn > 1e7:
        return False
    for ox_states in itertools.product(*ox_combos):
        stoichs = [(c,) for c in count]
        # Test for charge balance
        cn_e, cn_r = smact.neutral_ratios(ox_states, stoichs=stoichs, threshold=threshold)
        # Electronegativity test
        if cn_e:
            if use_pauling_test:
                try:
                    electroneg_OK = pauling_test(ox_states, electronegs)
                except TypeError:
                    # if no electronegativity data, assume it is okay
                    electroneg_OK = True
            else:
                electroneg_OK = True
            if electroneg_OK:
                return True
    return False


def structure_validity(crystal, cutoff=0.5):
    dist_mat = crystal.distance_matrix
    # Pad diagonal with a large number
    dist_mat = dist_mat + np.diag(np.ones(dist_mat.shape[0]) * (cutoff + 10.0))
    if dist_mat.min() < cutoff or crystal.volume < 0.1:
        return False
    else:
        return True


MAX_ATOMIC_NUM = 94


def array_dict_to_crystal(sample: dict) -> Crystal:
    numbers, angles = sample["atom_types"], sample["angles"]
    if not (np.all((numbers > 0) & (numbers <= MAX_ATOMIC_NUM)) and
            np.all((angles > 50) & (angles < 130))):
        sample = {
            "frac_coords": np.zeros_like(sample["frac_coords"]),
            "atom_types": np.zeros_like(numbers),
            "lengths": np.full_like(sample["lengths"], 100),
            "angles": np.full_like(angles, 90),
            "sample_idx": sample["sample_idx"],
        }
    return Crystal(sample)
