"""Evaluate crystal validity and the density and element-count distributions."""

from .crystal import validity
from .wasserstein import distribution_distances, structure_distributions


def quality_metrics(structures, reference):
    flags = [validity(s) for s in structures]
    valid = [s for s, (structural, chemical) in zip(structures, flags) if structural and chemical]
    distances = distribution_distances(structure_distributions(valid), structure_distributions(reference))
    return dict(struct_valid_pct=100.0 * sum(structural for structural, _ in flags) / len(flags),
                comp_valid_pct=100.0 * sum(chemical for _, chemical in flags) / len(flags),
                wdist_density=distances.get("sample_dist/wdist_density_mass"),
                wdist_nary=distances.get("sample_dist/wdist_nary"))
