"""Case-level intensity draws shared by volume and patch evaluation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from importlib.util import find_spec
from itertools import combinations, product
from operator import index
from typing import Any, Union

import numpy as np
from numpy.typing import NDArray

from medimageflow.data._bias import bias_multiplier
from medimageflow.data._contrast import apply_contrast, apply_gamma
from medimageflow.data.patch import spatial_axes
from medimageflow.utils.optional import require

_Range = Union[float, tuple[float, float]]


def _bounds(value: _Range) -> tuple[float, float]:
    values = np.asarray(value, dtype=np.float64)
    if values.ndim == 0:
        return values.item(), values.item()
    if values.shape != (2,):
        raise ValueError("an effect parameter must be a scalar or a (low, high) pair")
    return float(values[0]), float(values[1])


@dataclass(frozen=True)
class IntensityAugmentation:
    """Configure a field's bias, blur, contrast, gamma and Gaussian noise.

    A scalar fixes an effect's parameter. A pair gives a uniform range. Each
    probability gates its effect independently. Blur sigma is measured in
    voxels. Contrast pivot and noise standard deviation use the field's intensity units.
    Bias is a positive multiplicative field with bounded log magnitude.
    Gamma uses a signed power unless a fixed intensity_range is supplied.
    Both sampling modes prefer MONAI for bias and contrast and TorchIO for Gamma
    when the corresponding optional backends are installed.
    """

    blur_sigma: _Range = 0.0
    contrast_range: _Range = 1.0
    contrast_pivot: float = 0.0
    gamma_range: _Range = 1.0
    intensity_range: tuple[float, float] | None = None
    noise_std: _Range = 0.0
    bias_strength: _Range = 0.0
    blur_probability: float = 1.0
    contrast_probability: float = 1.0
    gamma_probability: float = 1.0
    noise_probability: float = 1.0
    bias_probability: float = 1.0

    def __post_init__(self) -> None:
        for name in ("blur_sigma", "contrast_range", "gamma_range", "noise_std", "bias_strength"):
            low, high = _bounds(getattr(self, name))
            if not np.isfinite((low, high)).all() or not 0 <= low <= high:
                raise ValueError(f"{name} must contain finite ordered nonnegative bounds")
            if name == "gamma_range" and low == 0:
                raise ValueError("gamma_range must be positive")
        for name in ("blur", "contrast", "gamma", "noise", "bias"):
            if not 0 <= getattr(self, f"{name}_probability") <= 1:
                raise ValueError(f"{name}_probability must be in [0, 1]")
        if not np.isfinite(self.contrast_pivot):
            raise ValueError("contrast_pivot must be finite")
        if self.intensity_range is not None:
            low, high = self.intensity_range
            if not np.isfinite((low, high)).all() or low >= high:
                raise ValueError("intensity_range must have finite increasing bounds")

    def sample(self, spatial_dims: int, rng: np.random.Generator) -> IntensityPlan:
        """Sample parameters once per field, independently of other enabled effects."""
        if spatial_dims not in (2, 3):
            raise ValueError("spatial_dims must be 2 or 3")

        def draw(value: _Range, probability: float, identity: float) -> float:
            # Always draw both variates to keep each effect's stream stable.
            enabled = rng.random() < probability
            parameter = rng.uniform(*_bounds(value))
            return float(parameter) if enabled else identity

        bias = draw(self.bias_strength, self.bias_probability, 0.0)
        blur = draw(self.blur_sigma, self.blur_probability, 0.0)
        contrast = draw(self.contrast_range, self.contrast_probability, 1.0)
        gamma = draw(self.gamma_range, self.gamma_probability, 1.0)
        noise = draw(self.noise_std, self.noise_probability, 0.0)
        n_terms = 2 * spatial_dims + spatial_dims * (spatial_dims - 1) // 2
        coefficients = rng.uniform(-1, 1, size=n_terms)
        coefficients /= max(1.0, float(np.sum(np.abs(coefficients))))
        return IntensityPlan(
            spatial_dims=spatial_dims,
            bias_strength=bias,
            bias_coefficients=tuple(coefficients.tolist()),
            blur_sigma=blur,
            contrast=contrast,
            contrast_pivot=self.contrast_pivot,
            gamma=gamma,
            intensity_range=self.intensity_range,
            noise_std=noise,
            noise_seed=int(rng.integers(0, 2**63, dtype=np.uint64)),
            # Draw last to preserve existing noise streams and other effect parameters.
            bias_seed=int(rng.integers(0, 2**32, dtype=np.uint32)),
        )


@dataclass(frozen=True)
class IntensityPlan:
    """Sampled intensity parameters for one field on the post-spatial output canvas."""

    spatial_dims: int
    bias_strength: float
    bias_coefficients: tuple[float, ...]
    blur_sigma: float
    contrast: float
    contrast_pivot: float
    gamma: float
    intensity_range: tuple[float, float] | None
    noise_std: float
    noise_seed: int
    # Plans saved before the MONAI backend carry the original coefficients only.
    bias_seed: int | None = None

    @property
    def halo(self) -> tuple[int, ...]:
        """Return the support radius of SciPy's Gaussian kernel on each spatial axis."""
        return (int(4 * self.blur_sigma + 0.5),) * self.spatial_dims

    @property
    def is_identity(self) -> bool:
        return (
            self.bias_strength == 0
            and self.blur_sigma == 0
            and self.contrast == 1
            and self.gamma == 1
            and self.noise_std == 0
        )

    def output_dtype(self, dtype: np.dtype[Any]) -> np.dtype[Any]:
        """Preserve exact input dtype on an identity draw and promote active effects."""
        return np.dtype(dtype) if self.is_identity else np.result_type(dtype, np.float32)

    def _bias_multiplier(
        self, origin: tuple[int, ...], shape: tuple[int, ...], full_shape: tuple[int, ...]
    ) -> NDArray[np.float64]:
        """Evaluate the preferred MONAI field, or the original NumPy field."""
        if (
            self.bias_seed is not None
            and find_spec("monai") is not None
            and find_spec("scipy") is not None
        ):
            return bias_multiplier(origin, shape, full_shape, self.bias_strength, self.bias_seed)
        coordinates = []
        for start, extent, total in zip(origin, shape, full_shape):
            values = np.arange(start, start + extent, dtype=np.float64)
            np.clip(values, 0, total - 1, out=values)
            if total > 1:
                values = 2 * values / (total - 1) - 1
            coordinates.append(values)

        # Each axis contributes one linear and one quadratic term. Each
        # pair of distinct axes contributes one mixed term.
        axes = np.eye(self.spatial_dims, dtype=int)
        powers = [degree * axis for axis in axes for degree in (1, 2)]
        powers.extend(first + second for first, second in combinations(axes, 2))
        coefficients = np.zeros((3,) * self.spatial_dims)
        coefficients[tuple(np.asarray(powers).T)] = self.bias_coefficients
        polynomial = np.polynomial.polynomial
        if self.spatial_dims == 2:
            x, y = coordinates
            log_bias = polynomial.polygrid2d(x, y, coefficients)
        else:
            x, y, z = coordinates
            log_bias = polynomial.polygrid3d(x, y, z, coefficients)
        log_bias *= self.bias_strength
        return np.asarray(np.exp(log_bias, out=log_bias), dtype=np.float64)

    def _add_noise(self, planes: NDArray[Any], origin: tuple[int, ...]) -> None:
        """Draw reproducible Gaussian noise only for tiles that intersect this region."""
        # Stable tile keys give overlapping patch and full-volume calls identical noise.
        side = 32
        shape = planes.shape[1:]
        end = tuple(start + extent for start, extent in zip(origin, shape))
        tile_indices = [range(a // side, (b - 1) // side + 1) for a, b in zip(origin, end)]
        for tile in product(*tile_indices):
            tile_start = tuple(i * side for i in tile)
            dest, source = [], []
            for start, stop, corner in zip(origin, end, tile_start):
                lo, hi = max(start, corner), min(stop, corner + side)
                dest.append(slice(lo - start, hi - start))
                source.append(slice(lo - corner, hi - corner))
            tile_key = [2 * i if i >= 0 else -2 * i - 1 for i in tile]
            for channel, plane in enumerate(planes):
                rng = np.random.default_rng([self.noise_seed, channel, *tile_key])
                noise = rng.normal(0.0, self.noise_std, (side,) * self.spatial_dims)
                plane[tuple(dest)] += noise[tuple(source)]

    def apply(
        self,
        array: NDArray[Any],
        *,
        channel_axis: int | None,
        origin: Sequence[int],
        full_shape: Sequence[int],
    ) -> NDArray[Any]:
        """Evaluate a region indexed in the full post-spatial canvas.

        For blur, include the plan's halo around desired output voxels, clipped
        at any actual image boundary where Gaussian filtering should reflect.
        A direct affine patch grid may extend beyond the nominal canvas. Its
        bias uses the closest canvas coordinate and its noise uses the extended
        integer grid.
        Channels share the bias and scalar intensity parameters and receive
        independent Gaussian noise.
        """
        spatial_dims = self.spatial_dims
        image = np.asarray(array)
        axes = spatial_axes(image, spatial_dims, channel_axis)
        shape = tuple(image.shape[axis] for axis in axes)
        start = tuple(index(i) for i in origin)
        canvas = tuple(index(i) for i in full_shape)
        if len(start) != spatial_dims or len(canvas) != spatial_dims:
            raise ValueError("origin and full_shape must match spatial_dims")
        if min(*shape, *canvas) <= 0:
            raise ValueError("region and canvas extents must be positive")
        if image.dtype.kind not in "uif":
            raise ValueError("intensity augmentation expects real numeric image data")
        dtype = self.output_dtype(image.dtype)
        if self.is_identity:
            return image
        output = image.astype(dtype, copy=True)
        if image.ndim == spatial_dims:
            planes = output[None, ...]
        else:
            channel = next(axis for axis in range(image.ndim) if axis not in axes)
            planes = np.moveaxis(output, channel, 0)
        if self.bias_strength:
            planes *= self._bias_multiplier(start, shape, canvas)
        if self.blur_sigma:
            ndimage = require("scipy.ndimage", extra="imaging")
            sigma = (0.0,) + (self.blur_sigma,) * spatial_dims
            ndimage.gaussian_filter(
                planes, sigma=sigma, output=planes, mode="reflect", truncate=4.0
            )
        if self.contrast != 1:
            if dtype.itemsize <= 8 and find_spec("monai") is not None:
                planes[:] = apply_contrast(planes, self.contrast, self.contrast_pivot)
            else:
                planes -= self.contrast_pivot
                planes *= self.contrast
                planes += self.contrast_pivot
        if self.gamma != 1:
            if dtype.itemsize <= 8 and find_spec("torchio") is not None:
                planes[:] = apply_gamma(planes, self.gamma, self.intensity_range)
            elif self.intensity_range is None:
                planes[:] = np.copysign(np.power(np.abs(planes), self.gamma), planes)
            else:
                low, high = self.intensity_range
                planes -= low
                planes /= high - low
                np.clip(planes, 0.0, 1.0, out=planes)
                np.power(planes, self.gamma, out=planes)
                planes *= high - low
                planes += low
        if self.noise_std:
            self._add_noise(planes, start)
        return output
