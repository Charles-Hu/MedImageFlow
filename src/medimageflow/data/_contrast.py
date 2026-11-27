"""Pointwise medical-imaging operators on channel-first output regions."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from medimageflow.utils.optional import require


def apply_contrast(planes: NDArray[Any], factor: float, pivot: float) -> NDArray[Any]:
    """Scale about a fixed pivot with MONAI, independently of the region's extrema."""
    transforms = require("monai.transforms", extra="augmentation")
    # Mapping [0, 1] to [0, factor] without clipping scales every centered value.
    scale = transforms.ScaleIntensityRange(0.0, 1.0, 0.0, factor, clip=False, dtype=planes.dtype)
    return np.asarray(scale(planes - pivot)) + pivot


def apply_gamma(
    planes: NDArray[Any], gamma: float, intensity_range: tuple[float, float] | None
) -> NDArray[Any]:
    """Apply TorchIO Gamma's power kernel with an optional fixed intensity window."""
    backend = require(
        "torchio.transforms.augmentation.intensity.random_gamma", extra="augmentation"
    )
    torch = require("torch", extra="augmentation")
    if not planes.size:
        return planes.copy()
    values = planes
    missing = None
    if intensity_range is not None:
        low, high = intensity_range
        values = np.clip((planes - low) / (high - low), 0.0, 1.0)
    elif np.isnan(planes.min()):
        # TorchIO selects signed power using the minimum. NaNs must not change
        # which branch applies to the other voxels when switching crop sizes.
        missing = np.isnan(planes)
        values = np.where(missing, 0.0, planes)

    # Gamma.apply_transform casts all inputs to float32. Calling its numeric
    # kernel preserves float64 and bypasses TorchIO's global RNG probability draw.
    tensor = torch.from_numpy(np.ascontiguousarray(values))
    result = np.asarray(backend.power(tensor, gamma))
    if missing is not None:
        result[missing] = np.nan
    if intensity_range is not None:
        low, high = intensity_range
        result *= high - low
        result += low
    return result
