"""Evaluate MONAI's multiplicative bias field on a region of its full-image grid."""

from __future__ import annotations

from math import comb

import numpy as np
from numpy.typing import NDArray

from medimageflow.utils.optional import require


def bias_multiplier(
    origin: tuple[int, ...],
    shape: tuple[int, ...],
    full_shape: tuple[int, ...],
    strength: float,
    seed: int,
) -> NDArray[np.float64]:
    """Return the requested gain, holding the full grid's edge values outside it."""
    transforms = require("monai.transforms", extra="augmentation")
    interpolate = require("scipy.interpolate", extra="augmentation")
    ndim = len(shape)
    # Each MONAI Legendre basis product has magnitude <= 1 on its domain.
    # Bound the *sum* of the coefficients, so strength bounds absolute log gain.
    coefficient_limit = 1.0 / comb(ndim + 2, 2)
    transform = transforms.RandBiasField(
        degree=2, coeff_range=(-coefficient_limit, coefficient_limit), prob=1, dtype=np.float64
    ).set_random_state(seed=seed)

    # Three nodes per axis determine MONAI's degree-two log field exactly.
    # Use unit strength here, so even large requested strengths can be applied
    # locally without overflow at distant nodes affecting the result.
    anchors: NDArray[np.float64] = np.ones((1,) + (3,) * ndim, dtype=np.float64)
    log_gain = np.log(np.asarray(transform(anchors))[0])
    nodes = [-1.0, 0.0, 1.0]
    basis = interpolate.make_interp_spline(nodes, np.eye(3), k=2)
    for start, extent, total in zip(origin, shape, full_shape):
        indices = np.arange(start, start + extent, dtype=np.float64)
        np.clip(indices, 0, total - 1, out=indices)
        # MONAI uses linspace(-1, 1, total, dtype=float32), including -1 for
        # a singleton axis. Build only the coordinates required by this region.
        coordinates = (indices * (2.0 / max(total - 1, 1)) - 1.0).astype(np.float32)
        weights = basis(coordinates)
        # Contract one node axis and append one requested spatial axis. Use
        # the same three-term reduction regardless of a patch's size.
        log_gain = np.einsum("i...,xi->...x", log_gain, weights, optimize=False)

    log_gain *= strength
    return np.asarray(np.exp(log_gain, out=log_gain), dtype=np.float64)
