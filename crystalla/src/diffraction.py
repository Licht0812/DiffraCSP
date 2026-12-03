"""PXRD-Bench profile broadening."""
from __future__ import annotations

import math

import numpy as np


PXRD = {"wavelength": "CuKa", "two_theta_min": 5.0, "two_theta_max": 90.0,
        "bin_width": 0.1, "bins": 850, "U": 0.1, "V": 0.01, "W": 0.1, "eta": 0.1}
GRID = PXRD["two_theta_min"] + np.arange(PXRD["bins"]) * PXRD["bin_width"]


def broaden(positions, intensities, spec=PXRD):
    grid = GRID if spec == PXRD else spec["two_theta_min"] + np.arange(spec["bins"]) * spec["bin_width"]
    profile = np.zeros(spec["bins"], dtype=np.float64)
    for position, intensity in zip(positions, intensities):
        tangent = math.tan(math.radians(float(position) / 2))
        width = math.sqrt(spec["U"] * tangent**2 + spec["V"] * tangent + spec["W"])
        scaled = ((grid - position) / width)**2
        profile += intensity * (spec["eta"] / (1 + 4 * scaled) +
                                (1 - spec["eta"]) * np.exp(-4 * math.log(2) * scaled))
    maximum = profile.max()
    return (profile / maximum if maximum else profile).astype(np.float32)
