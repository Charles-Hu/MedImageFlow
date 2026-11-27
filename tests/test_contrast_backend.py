"""Numerical and region-size regressions for the upstream pointwise operators."""

import numpy as np
import pytest

from medimageflow.data._contrast import apply_contrast, apply_gamma


@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("window", [None, (-3.0, 8.0)])
def test_gamma_matches_torchio_on_multichannel_regions(ndim, window):
    tio = pytest.importorskip("torchio")
    shape = (2, 7, 11) if ndim == 2 else (2, 7, 11, 5)
    planes = np.linspace(-6.0, 12.0, np.prod(shape), dtype=np.float32).reshape(shape)
    gamma = 1.4
    native = planes[..., None] if ndim == 2 else planes
    if window is not None:
        low, high = window
        native = np.clip((native - low) / (high - low), 0, 1)
    expected = tio.Gamma(gamma)(native)
    if window is not None:
        expected = expected * (high - low) + low
    if ndim == 2:
        expected = expected[..., 0]
    crop = (slice(None), slice(1, 5), slice(4, 8))
    actual = apply_gamma(planes[crop], gamma, window)
    np.testing.assert_allclose(actual, expected[crop], rtol=2e-6)
    assert actual.dtype == np.float32


def test_gamma_preserves_double_precision_nan_locality_and_torch_rng():
    pytest.importorskip("torchio")
    torch = pytest.importorskip("torch")
    values = np.array([np.nan, -1.000000001, 3.000000001, 0.0], dtype=np.float64)
    planes = values.reshape(1, 2, 2)
    state = torch.get_rng_state()
    result = apply_gamma(planes, 0.7, None)
    np.testing.assert_allclose(result, np.sign(planes) * np.abs(planes) ** 0.7, rtol=1e-14)
    np.testing.assert_allclose(result[:, :, 1:], apply_gamma(planes[:, :, 1:], 0.7, None))
    assert result[0, 0, 1] == apply_gamma(planes[:, :1, 1:], 0.7, None).item()
    assert result.dtype == np.float64
    assert torch.equal(state, torch.get_rng_state())


@pytest.mark.parametrize(("pivot", "factor"), [(-2.5, 1.75), (4.0, 0.0), (0.0, 1e-18)])
def test_contrast_matches_monai_with_fixed_pivot(pivot, factor):
    transforms = pytest.importorskip("monai.transforms")
    planes = np.linspace(-9, 20, 240, dtype=np.float64).reshape(2, 10, 12)
    transform = transforms.ScaleIntensityRange(0, 1, 0, factor, clip=False, dtype=planes.dtype)
    full = np.asarray(transform(planes - pivot)) + pivot
    region = np.s_[:, :3, 2:7]
    result = apply_contrast(planes[region], factor, pivot)
    np.testing.assert_array_equal(result, full[region])
    expected = pivot + (planes[region] - pivot) * factor
    np.testing.assert_allclose(result, expected, rtol=1e-14, atol=0)
    assert result.dtype == np.float64
