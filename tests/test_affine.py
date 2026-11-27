import sys
from itertools import product

import numpy as np
import pytest

from medimageflow.data import AffinePatchTransform
from medimageflow.data.spatial import resample_spatial


@pytest.mark.parametrize("ndim", [2, 3])
def test_random_affine_reverses_forward_transform(ndim):
    pytest.importorskip("scipy.spatial.transform")
    angles = [25] if ndim == 2 else [18, 27, 35]
    translation = np.arange(1, ndim + 1)
    transform = AffinePatchTransform(angles, translation, (0.8, 1.4))
    matrix = transform.sample_matrix(ndim, np.random.default_rng(123))
    rng = np.random.default_rng(123)
    angles = np.deg2rad(rng.uniform(-np.array(angles), angles))
    scale = rng.uniform(0.8, 1.4)
    shift = rng.uniform(-translation, translation)
    point = np.arange(ndim, dtype=float) + 2
    rotated = point.copy()
    planes = [(0, 1)] if ndim == 2 else [(1, 2), (2, 0), (0, 1)]
    for angle, (i, j) in zip(angles, planes):
        a, b = rotated[i], rotated[j]
        rotated[i] = a * np.cos(angle) - b * np.sin(angle)
        rotated[j] = a * np.sin(angle) + b * np.cos(angle)
    out = rotated * scale + shift
    np.testing.assert_allclose(matrix @ np.r_[out, 1], np.r_[point, 1])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"scale_range": (0, 1)},
        {"scale_range": (1, np.inf)},
        {"rotation_degrees": [10, 20]},
        {"translation": np.nan},
        {"flip_probability": -0.1},
        {"flip_probability": (0.5, 1.01)},
        {"flip_probability": (0.5, np.nan)},
        {"flip_probability": (0.5, 0.5, 0.5)},
    ],
)
def test_invalid_affine_limits(kwargs):
    with pytest.raises(ValueError):
        AffinePatchTransform(**kwargs).sample_matrix(2, np.random.default_rng(0))


def test_flip_probability_draws_independently_per_spatial_axis():
    pytest.importorskip("scipy")
    rng = np.random.default_rng(17)
    transform = AffinePatchTransform(flip_probability=(0.25, 0.75, 0))
    signs = np.array([transform.sample_matrix(3, rng).diagonal()[:3] < 0 for _ in range(512)])
    np.testing.assert_allclose(signs.mean(axis=0), [0.25, 0.75, 0], atol=0.06)
    assert abs(np.mean(signs[:, 0] & signs[:, 1]) - 0.25 * 0.75) < 0.04


def test_builtin_matrix_reports_missing_scipy(monkeypatch):
    monkeypatch.setitem(sys.modules, "scipy.spatial.transform", None)
    with pytest.raises(ImportError, match="medimageflow\\[imaging\\]"):
        AffinePatchTransform(rotation_degrees=10).sample_matrix(3, np.random.default_rng(0))


@pytest.mark.parametrize("dtype", [np.int64, np.uint64])
def test_nearest_preserves_full_precision_labels_and_padding(dtype):
    pytest.importorskip("scipy.ndimage")
    src = (np.arange(5 * 6, dtype=dtype) + 2**60).reshape(5, 6).T
    matrix = np.eye(3)
    matrix[:2, -1] = [-0.8, 0.2]
    fill = 2**60 + 37
    sampled = resample_spatial(
        src,
        (4, 3),
        matrix,
        channel_axis=None,
        interpolation="nearest",
        padding_mode="constant",
        padding_value=fill,
    )
    assert sampled.dtype == src.dtype
    np.testing.assert_array_equal(sampled[0], np.full(3, fill, dtype=dtype))
    np.testing.assert_array_equal(sampled[1:], src[:3, :3])


def test_integer_coordinates_match_numpy_padding_for_all_supported_modes():
    pytest.importorskip("scipy.ndimage")
    src = np.arange(20, dtype=np.float16).reshape(4, 5)
    matrix = np.eye(3)
    matrix[:2, -1] = [-2, -1]
    for mode, interpolation in product(
        ("edge", "wrap", "constant", "reflect", "symmetric"), ("linear", "nearest")
    ):
        sampled = resample_spatial(
            src,
            (8, 7),
            matrix,
            channel_axis=None,
            interpolation=interpolation,
            padding_mode=mode,
            padding_value=0,
        )
        np.testing.assert_array_equal(sampled, np.pad(src, ((2, 2), (1, 1)), mode=mode))
        assert sampled.dtype == (np.float16 if interpolation == "nearest" else np.float32)
