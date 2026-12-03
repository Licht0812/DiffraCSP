"""Wasserstein distances reported in Crystalite Table 2."""

import numpy as np
from scipy.stats import wasserstein_distance


def structure_distributions(structures):
    density = np.array([float(s.density) for s in structures])
    nary = np.array([len({site.specie.Z for site in s}) for s in structures])
    return {"sample_dist/wdist_density_mass": density[np.isfinite(density)],
            "sample_dist/wdist_nary": nary}


def distribution_distances(structures, reference, *, max_samples=None, seed=42):
    if max_samples is not None and len(structures) > max_samples:
        indices = np.random.default_rng(seed).choice(len(structures), size=max_samples, replace=False)
        structures = [structures[i] for i in indices]
    return {key: float(wasserstein_distance(values, reference[key]))
            for key, values in structure_distributions(structures).items()
            if len(values) and len(reference[key])}
