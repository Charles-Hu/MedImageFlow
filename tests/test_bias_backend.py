"""Compare region evaluation with a native full-image MONAI RandBiasField draw."""

from math import comb

import numpy as np
import pytest

from medimageflow.data._bias import bias_multiplier


@pytest.mark.parametrize(
    ("canvas", "origin", "size"),
    [
        ((23, 32), (0, 0), (23, 32)),
        ((21, 34), (7, 11), (8, 9)),
        ((32, 1), (-2, -3), (13, 5)),
        ((14, 21, 12), (0, 0, 0), (14, 21, 12)),
        ((14, 21, 12), (-3, 16, 6), (7, 8, 9)),
        ((1, 18, 11), (0, 2, 4), (1, 10, 1)),
    ],
)
def test_bias_region_matches_native_monai_transform(canvas, origin, size):
    transforms = pytest.importorskip("monai.transforms")
    pytest.importorskip("scipy.interpolate")
    seed, strength = 1239887, 0.86
    limit = strength / comb(len(canvas) + 2, 2)
    native = transforms.RandBiasField(
        degree=2, coeff_range=(-limit, limit), prob=1.0, dtype=np.float64
    )
    native.set_random_state(seed=seed)
    field = np.asarray(native(np.ones((1, *canvas), dtype=np.float64)))[0]
    coords = [
        np.clip(np.arange(start, start + length), 0, total - 1)
        for start, length, total in zip(origin, size, canvas)
    ]
    expected = field[np.ix_(*coords)]
    actual = bias_multiplier(origin, size, canvas, strength, seed)
    np.testing.assert_allclose(actual, expected, rtol=5e-13, atol=1e-14)
    assert np.max(np.abs(np.log(actual))) <= strength


def test_local_bias_only_requests_polynomial_nodes_from_monai(monkeypatch):
    transforms = pytest.importorskip("monai.transforms")
    pytest.importorskip("scipy.interpolate")
    original = transforms.RandBiasField.__call__
    seen = []

    def record(transform, input_image):
        seen.append(input_image.shape)
        return original(transform, input_image)

    monkeypatch.setattr(transforms.RandBiasField, "__call__", record)
    size = (6, 7, 8)
    # A dense field of this shape could not be allocated for the small request.
    result = bias_multiplier((103, 99, 203), size, (1000000,) * 3, 0.5, 28)
    assert result.shape == size
    assert seen == [(1, 3, 3, 3)]
