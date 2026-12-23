"""Wasserstein distances reported in Crystalite Table 2."""

import numpy as np
from scipy.stats import wasserstein_distance
from pymatgen.core import Element
from pymatgen.core.units import Length, Mass


# Dividing these per-element weights by the cell volume in Å³ gives g/cm³.
MASS_DENSITY = (np.array([float(Element.from_Z(z).atomic_mass) for z in range(1, 119)])
                * float(Mass(1, "amu").to("g") / Length(1, "ang").to("cm")**3))


def array_distributions(counts, volumes):
    return {"sample_dist/wdist_density_mass": (counts @ MASS_DENSITY) / volumes,
            "sample_dist/wdist_nary": np.count_nonzero(counts, axis=1)}


def structure_distributions(structures):
    density = np.array([float(s.density) for s in structures])
    nary = np.array([len({site.specie.Z for site in s}) for s in structures])
    return {"sample_dist/wdist_density_mass": density[np.isfinite(density)],
            "sample_dist/wdist_nary": nary}


def distribution_distances(samples, reference):
    return {key: float(wasserstein_distance(values, reference[key]))
            for key, values in samples.items()
            if len(values) and len(reference[key])}
