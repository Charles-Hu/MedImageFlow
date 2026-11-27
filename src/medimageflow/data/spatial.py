"""Voxel-space affine augmentation and output-sized pull resampling."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from medimageflow.data.patch import spatial_axes
from medimageflow.utils.optional import require


class SpatialTransform(Protocol):
    """Supply one local output-to-input affine in spatial array-axis order."""

    def sample_matrix(self, spatial_dims: int, rng: np.random.Generator) -> NDArray[np.float64]:
        """Return a homogeneous matrix relative to the augmentation pivot."""
        ...


def _maxima(value: float | Sequence[float], count: int, name: str) -> NDArray[np.float64]:
    values = np.asarray(value, dtype=np.float64)
    if values.ndim == 0:
        values = np.full(count, values.item(), dtype=np.float64)
    if values.shape != (count,) or not np.all(np.isfinite(values)) or np.any(values < 0):
        raise ValueError(f"{name} must have {count} finite, nonnegative magnitude(s)")
    return values


@dataclass(frozen=True)
class AffinePatchTransform:
    """Random axis flips, rotation, isotropic zoom and translation in voxel coordinates.

    Each angle/translation is uniform in the symmetric interval given by its
    maximum magnitude. The 2D angle is in the (row, column) plane. In 3D the
    forward rotations are applied about array axes 0, 1 and 2, in that order.
    A scale larger than one enlarges structures. The forward translation is in
    voxels along each array axis and is applied after rotation and scaling.
    Each spatial axis flips independently with its configured probability,
    about the same pivot and before rotation. Channels keep their order.
    """

    rotation_degrees: float | Sequence[float] = 0.0
    translation: float | Sequence[float] = 0.0
    scale_range: tuple[float, float] = (1.0, 1.0)
    flip_probability: float | Sequence[float] = 0.0

    def sample_matrix(self, spatial_dims: int, rng: np.random.Generator) -> NDArray[np.float64]:
        """Draw a local pull matrix using SciPy; PatchDataset supplies the pivot."""
        if spatial_dims not in (2, 3):
            raise ValueError("spatial_dims must be 2 or 3")
        angle_count = 1 if spatial_dims == 2 else 3
        limits = _maxima(self.rotation_degrees, angle_count, "rotation_degrees")
        shifts = _maxima(self.translation, spatial_dims, "translation")
        flips = _maxima(self.flip_probability, spatial_dims, "flip_probability")
        if np.any(flips > 1):
            raise ValueError("flip_probability values must be between 0 and 1")
        scales = np.asarray(self.scale_range, dtype=np.float64)
        if scales.shape != (2,) or not np.isfinite(scales).all() or not 0 < scales[0] <= scales[1]:
            raise ValueError("scale_range must contain two positive finite values in order")

        rotations = require("scipy.spatial.transform", extra="imaging").Rotation
        angles = rng.uniform(-limits, limits, size=angle_count)
        # SciPy's x, y, z here are array axes 0, 1, 2. Lowercase denotes
        # rotations about fixed axes; a 2D rotation lies in the first two axes.
        if spatial_dims == 2:
            rotation = rotations.from_euler("z", angles[0], degrees=True).as_matrix()[:2, :2]
        else:
            rotation = rotations.from_euler("xyz", angles, degrees=True).as_matrix()

        forward = np.eye(spatial_dims + 1)
        forward[:-1, :-1] = rng.uniform(*scales) * rotation
        forward[:-1, -1] = rng.uniform(-shifts, shifts)
        if np.any(flips):
            # Right multiplication by the diagonal reflection flips input axes.
            forward[:-1, :-1] *= np.where(rng.random(spatial_dims) < flips, -1, 1)
        return np.linalg.inv(forward)


# The public names follow numpy.pad, including its distinction between
# reflecting around an edge voxel's center and reflecting around its boundary.
_BOUNDARY_MODES = {
    "constant": "grid-constant",
    "edge": "nearest",
    "reflect": "mirror",
    "symmetric": "reflect",
    "wrap": "grid-wrap",
}


def validate_affine_padding(padding_mode: str) -> None:
    """Check boundary support before choosing a direct slice or SciPy interpolation."""
    if padding_mode not in _BOUNDARY_MODES:
        raise ValueError(f"affine sampling supports padding modes {', '.join(_BOUNDARY_MODES)}")


def resample_spatial(
    array: NDArray[Any],
    output_shape: tuple[int, ...],
    matrix: NDArray[np.float64],
    *,
    channel_axis: int | None,
    interpolation: str,
    padding_mode: str,
    padding_value: float,
) -> NDArray[Any]:
    """Sample the full source at the implicit output grid, preserving channel layout."""
    if interpolation not in ("linear", "nearest"):
        raise ValueError("interpolation must be 'linear' or 'nearest'")
    validate_affine_padding(padding_mode)
    ndim = len(output_shape)
    axes = spatial_axes(array, ndim, channel_axis)
    if array.dtype.kind not in "buifc" or array.size == 0:
        raise ValueError("spatial resampling requires a nonempty numeric array")
    ndimage = require("scipy.ndimage", extra="imaging")
    order = int(interpolation == "linear")
    dtype = np.result_type(array.dtype, np.float32) if order else array.dtype
    mode = _BOUNDARY_MODES[padding_mode]

    def sample_plane(plane: NDArray[Any]) -> NDArray[Any]:
        # ndimage uses double internally even for nearest interpolation. Sample
        # 64-bit integer labels as two exact 32-bit words to preserve every ID.
        if not order and plane.dtype.kind in "iu" and plane.dtype.itemsize == 8:
            words: np.dtype[Any] = np.dtype([("first", "u4"), ("second", "u4")])
            source_words = plane.view(words)
            fill_words = np.asarray(
                padding_value if padding_mode == "constant" else 0, dtype=plane.dtype
            ).view(words)
            result = np.empty(output_shape, dtype=plane.dtype)
            for word in ("first", "second"):
                ndimage.affine_transform(
                    source_words[word],
                    matrix,
                    output_shape=output_shape,
                    output=result.view(words)[word],
                    order=0,
                    mode=mode,
                    cval=fill_words[word].item(),
                    prefilter=False,
                )
            return result
        # SciPy does not accept half precision, even for nearest interpolation.
        source = plane.astype(np.float32) if plane.dtype == np.float16 else plane
        result = ndimage.affine_transform(
            source,
            matrix,
            output_shape=output_shape,
            output=np.float32 if dtype == np.float16 else dtype,
            order=order,
            mode=mode,
            cval=padding_value,
            prefilter=False,
        )
        return np.asarray(result, dtype=dtype)

    if array.ndim == ndim:
        return sample_plane(array)
    channel = next(axis for axis in range(array.ndim) if axis not in axes)
    channels = np.moveaxis(array, channel, 0)
    return np.stack([sample_plane(plane) for plane in channels], axis=channel)
