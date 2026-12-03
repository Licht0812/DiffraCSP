"""Evaluate crystal validity and the density and element-count distributions."""

from .crystal import array_dict_to_crystal
from .wasserstein import distribution_distances, structure_distributions
from ..data.mp20_tokens import tokens_to_eval_dict


def quality_metrics(items, reference):
    crystals = [array_dict_to_crystal(tokens_to_eval_dict(item, sample_idx=i)) for i, item in enumerate(items)]
    valid = [c.structure for c in crystals if c.valid]
    distances = distribution_distances(valid, structure_distributions(reference))
    return dict(struct_valid_pct=100.0 * (sum(c.struct_valid for c in crystals) / len(items)),
                comp_valid_pct=100.0 * (sum(c.comp_valid for c in crystals) / len(items)),
                wdist_density=distances.get("sample_dist/wdist_density_mass"),
                wdist_nary=distances.get("sample_dist/wdist_nary"))
