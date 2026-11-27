"""Independent numerical references for whole-volume and patch-local intensity augmentation."""

from dataclasses import replace

import numpy as np
import pytest

from medimageflow.data import PatchDataset, Sample
from medimageflow.data.intensity import IntensityAugmentation


class _Sampler:
    def __init__(self, size, center):
        self.patch_size = size
        self.center = center

    def centers(self, shape, count, **kwargs):
        yield self.center


def _save(tmp_path, **arrays):
    paths = {key: tmp_path / f"{key}.npy" for key in arrays}
    for key, array in arrays.items():
        np.save(paths[key], array)
    return Sample(paths)


def _dataset(sample, mode, config, size, center, *, keys=("image",), seed=395, **options):
    return PatchDataset(
        [sample],
        _Sampler(size, center),
        spatial_dims=len(size),
        spatial_mode=mode,
        intensity_augmentation=IntensityAugmentation(**config),
        intensity_keys=keys,
        intensity_seed=seed,
        **options,
    )


def _blur(source, sigma):
    """Discrete Gaussian with SciPy's half-sample-symmetric boundary, via signal convolution."""
    signal = pytest.importorskip("scipy.signal")
    radius = int(4 * sigma + 0.5)
    kernel = signal.windows.gaussian(2 * radius + 1, std=sigma)
    kernel /= kernel.sum()
    result = np.asarray(source, dtype=np.float64)
    for axis in range(source.ndim):
        pads = [(0, 0)] * source.ndim
        pads[axis] = (radius, radius)
        extended = np.pad(result, pads, mode="symmetric")
        kernel_shape = [1] * source.ndim
        kernel_shape[axis] = -1
        result = signal.convolve(
            extended, kernel.reshape(kernel_shape), mode="valid", method="direct"
        )
    return result


@pytest.mark.parametrize("mode", ["volume_first", "patch_grid"])
@pytest.mark.parametrize("effect", ["contrast", "gamma", "range_gamma"])
def test_pointwise_known_values_and_field_isolation(tmp_path, mode, effect):
    source = np.arange(-8, 12, dtype=np.int16).reshape(4, 5)
    label = (source % 3).astype(np.uint8)
    sample = _save(tmp_path, image=source, label=label, other=source + 10)
    if effect == "contrast":
        config = dict(contrast_range=1.75, contrast_pivot=-2)
        expected = -2 + 1.75 * (source + 2)
    elif effect == "gamma":
        config = dict(gamma_range=2)
        expected = np.sign(source) * source**2
    else:
        config = dict(gamma_range=2, intensity_range=(-2, 8))
        expected = -2 + 10 * np.clip((source + 2) / 10, 0, 1) ** 2
    item = _dataset(sample, mode, config, source.shape, (2, 2))[0]
    np.testing.assert_allclose(item["image"], expected, atol=2e-5, rtol=1e-6)
    np.testing.assert_array_equal(item["label"], label)
    np.testing.assert_array_equal(item["other"], source + 10)
    assert item["label"].dtype == label.dtype


@pytest.mark.parametrize("mode", ["volume_first", "patch_grid"])
@pytest.mark.parametrize("padding", ["constant", "edge", "reflect", "wrap"])
def test_blur_halo_true_volume_edges_and_channel_layout(tmp_path, mode, padding):
    pytest.importorskip("scipy.signal")
    # The 7x9 patch spans rows -2..4 and columns -3..5. Each impulse is either
    # outside the patch or at the far image edge; both affect the golden result.
    source = np.zeros((17, 2, 19), dtype=np.float32)
    source[2, 0, 6] = 100
    source[-1, 1, -1] = 250
    source[0, 1, 0] = -20
    sample = _save(tmp_path, image=source)
    sigma = 1.15
    item = _dataset(
        sample,
        mode,
        {"blur_sigma": sigma},
        (7, 9),
        (1, 1),
        channel_axes={"image": 1},
        padding_mode=padding,
        padding_value=17,
    )[0]
    planes = [_blur(source[:, channel, :], sigma) for channel in range(2)]
    expected = np.stack(planes, axis=1)
    kwargs = {"constant_values": 17} if padding == "constant" else {}
    expected = np.pad(expected, ((2, 0), (0, 0), (3, 0)), mode=padding, **kwargs)[:7, :, :9]
    np.testing.assert_allclose(item["image"], expected, atol=2e-5)
    assert item["image"][4, 0, 8] > 0


@pytest.mark.parametrize("mode", ["volume_first", "patch_grid"])
@pytest.mark.parametrize("effect", ["bias_strength", "noise_std"])
def test_bias_and_noise_reproducibility_global_coordinates_and_channels(tmp_path, mode, effect):
    shape = (2, 72, 80)
    source = np.ones(shape, dtype=np.float32)
    strength = 0.45 if effect == "bias_strength" else 0.8
    sample = _save(tmp_path, image=source)

    def get(size, center, seed=395):
        return _dataset(
            sample, mode, {effect: strength}, size, center, seed=seed, channel_axes={"image": 0}
        )[0]["image"]

    full = get(shape[1:], (36, 40))
    first = get((24, 28), (34, 37))
    second = get((24, 28), (29, 46))
    np.testing.assert_allclose(first, full[:, 22:46, 23:51], rtol=1e-6)
    np.testing.assert_allclose(second, full[:, 17:41, 32:60], rtol=1e-6)
    np.testing.assert_array_equal(first[:, :19, 9:], second[:, 5:, :19])
    np.testing.assert_array_equal(get((24, 28), (34, 37)), first)
    assert not np.allclose(get((24, 28), (34, 37), seed=127), first)

    if effect == "bias_strength":
        np.testing.assert_array_equal(full[0], full[1])
        assert np.all(full > 0)
        assert float(np.ptp(full[0])) > 1e-3
        # The logarithmic bias field is quadratic and has zero third differences.
        log_bias = np.log(full[0].astype(np.float64))
        for axis in (0, 1):
            np.testing.assert_allclose(np.diff(log_bias, n=3, axis=axis), 0, atol=2e-6)
    else:
        noise = full - source
        assert abs(noise.mean()) < 0.04
        assert abs(noise.std() - strength) < 0.04
        assert abs(np.corrcoef(noise[0].ravel(), noise[1].ravel())[0, 1]) < 0.06


@pytest.mark.parametrize("mode", ["volume_first", "patch_grid"])
def test_all_effects_follow_declared_order(tmp_path, mode):
    pytest.importorskip("scipy.signal")
    # Retrieve each seeded stochastic field separately. The nonlinearities
    # and convolution below are independent of the production intensity code.
    shape = (18, 20, 16)
    image = 3 + np.random.default_rng(8).uniform(-3, 5, size=shape)
    config = dict(
        bias_strength=0.45,
        blur_sigma=1.15,
        contrast_range=1.6,
        contrast_pivot=1.5,
        gamma_range=1.8,
        intensity_range=(-1, 7),
        noise_std=0.35,
    )
    middle = (9, 10, 8)
    ones = _save(tmp_path, image=np.ones(shape))
    bias = _dataset(ones, mode, {"bias_strength": 0.45}, shape, middle)[0]["image"]
    zeros = _save(tmp_path, image=np.zeros(shape))
    noise = _dataset(zeros, mode, {"noise_std": 0.35}, shape, middle)[0]["image"]
    label = np.ceil(image).astype(np.uint8)
    sample = _save(tmp_path, image=image, label=label)
    patch = _dataset(sample, mode, config, (7, 9, 6), (6, 11, 9))[0]
    expected = _blur(image * bias, 1.15)
    expected = 1.5 + 1.6 * (expected - 1.5)
    expected = -1 + 8 * np.clip((expected + 1) / 8, 0, 1) ** 1.8
    expected += noise
    cut = np.s_[3:10, 7:16, 6:12]
    np.testing.assert_allclose(patch["image"], expected[cut], rtol=2e-5, atol=2e-5)
    np.testing.assert_array_equal(patch["label"], label[cut])


@pytest.mark.parametrize("mode", ["volume_first", "patch_grid"])
def test_blur_in_spatially_augmented_voxel_units(tmp_path, mode):
    pytest.importorskip("scipy.ndimage")

    class ScaleAndShift:
        def sample_matrix(self, spatial_dims, rng):
            return np.array([[2.0, 0, 0], [0, 1, 0.5], [0, 0, 1]])

    size, center = (7, 9), (9, 13)
    source = np.random.default_rng(762).normal(size=(25, 29))
    sample = _save(tmp_path, image=source)
    result = _dataset(
        sample, mode, {"blur_sigma": 1.2}, size, center, spatial_transform=ScaleAndShift()
    )[0]
    # Build the entire transformed lattice using only strides and the mean
    # of neighboring columns. A Gaussian applied before scaling gives a
    # different response along the doubled row axis.
    pivot_row = 12 if mode == "volume_first" else center[0]
    rows = 2 * np.arange(25) - pivot_row
    valid = (rows >= 0) & (rows < source.shape[0])
    warped = np.zeros_like(source)
    columns = np.pad(source, ((0, 0), (0, 1)))
    warped[valid] = 0.5 * (columns[rows[valid], :-1] + columns[rows[valid], 1:])
    expected = _blur(warped, 1.2)[6:13, 9:18]
    np.testing.assert_allclose(result["image"], expected, rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize("blur_sigma", [0, 1])
def test_patch_grid_samples_valid_source_beyond_nominal_canvas(tmp_path, blur_sigma):
    pytest.importorskip("scipy.ndimage")

    class Translate:
        def sample_matrix(self, spatial_dims, rng):
            return np.array([[1, 0, 3], [0, 1, 0], [0, 0, 1]])

    # Output row -1 maps to source row 2. Both the image and label should
    # retain that row. The blurred image also needs rows outside the nominal canvas.
    labels = np.arange(81, dtype=np.uint16).reshape(9, 9) + 2
    labels[1, 4] = 200
    sample = _save(tmp_path, image=labels.astype(np.float32), label=labels)
    item = _dataset(
        sample,
        "patch_grid",
        dict(contrast_range=2, blur_sigma=blur_sigma),
        (5, 5),
        (1, 4),
        spatial_transform=Translate(),
        padding_mode="constant",
    )[0]
    np.testing.assert_array_equal(item["label"], labels[2:7, 2:7])
    if blur_sigma:
        extended = np.pad(labels, 4)
        expected = 2 * _blur(extended, blur_sigma)[6:11, 6:11]
    else:
        expected = 2 * item["label"]
    np.testing.assert_allclose(item["image"], expected, rtol=2e-6, atol=2e-5)


@pytest.mark.parametrize("mode", ["volume_first", "patch_grid"])
def test_channel_first_default_and_explicit_axis_on_scalar(tmp_path, mode):
    pytest.importorskip("scipy.signal")
    scalar = np.zeros((11, 13), dtype=np.float32)
    scalar[5, 6] = 10
    stacked = np.stack([scalar, np.zeros_like(scalar)])
    sample = _save(tmp_path, image=scalar, channels=stacked)
    item = _dataset(
        sample,
        mode,
        {"blur_sigma": 1},
        scalar.shape,
        (5, 6),
        keys=("image", "channels"),
        channel_axes={"image": 0},
    )[0]
    expected = _blur(scalar, 1)
    np.testing.assert_allclose(item["image"], expected, atol=2e-6)
    np.testing.assert_allclose(item["channels"][0], expected, atol=2e-6)
    np.testing.assert_array_equal(item["channels"][1], np.zeros_like(scalar))


@pytest.mark.parametrize("key", ["label", "roi", "lesion_mask"])
def test_protected_fields_cannot_be_augmented(tmp_path, key):
    image = np.zeros((5, 5), dtype=np.uint8)
    sample = _save(tmp_path, image=image, **{key: image})
    with pytest.raises(ValueError, match="label|mask"):
        _dataset(
            sample,
            "patch_grid",
            {"noise_std": 3},
            (3, 3),
            (2, 2),
            keys=(key,),
            center_mask_key="lesion_mask",
        )


def test_disabled_probabilities_preserve_input_values_and_dtype(tmp_path):
    source = np.arange(36, dtype=np.uint16).reshape(6, 6)
    sample = _save(tmp_path, image=source)
    config = dict(
        blur_sigma=2,
        gamma_range=0.5,
        contrast_range=2,
        bias_strength=0.5,
        noise_std=4,
        gamma_probability=0,
        blur_probability=0,
        contrast_probability=0,
        bias_probability=0,
        noise_probability=0,
    )
    for mode in ("volume_first", "patch_grid"):
        image = _dataset(sample, mode, config, source.shape, (3, 3))[0]["image"]
        np.testing.assert_array_equal(image, source)
        assert image.dtype == source.dtype


@pytest.mark.parametrize("mode", ["volume_first", "patch_grid"])
def test_only_selected_fields_request_blur_context(tmp_path, monkeypatch, mode):
    pytest.importorskip("scipy.ndimage")
    import medimageflow.data.dataset as dataset_module

    class SubpixelShift:
        def sample_matrix(self, spatial_dims, rng):
            matrix = np.eye(spatial_dims + 1)
            matrix[0, -1] = 0.25
            return matrix

    original = dataset_module.resample_spatial
    sampled_shapes = {}

    def record(array, output_shape, matrix, **kwargs):
        sampled_shapes.setdefault(array.dtype, []).append(tuple(output_shape))
        return original(array, output_shape, matrix, **kwargs)

    monkeypatch.setattr(dataset_module, "resample_spatial", record)
    shape, size = (32, 36, 40), (5, 6, 7)
    sample = _save(tmp_path, image=np.ones(shape, np.float32), label=np.zeros(shape, np.uint8))
    _dataset(
        sample, mode, {"blur_sigma": 1.25}, size, (15, 18, 22), spatial_transform=SubpixelShift()
    )[0]
    assert sampled_shapes[np.dtype("float32")] == [
        shape if mode == "volume_first" else (15, 16, 17)
    ]
    assert sampled_shapes[np.dtype("uint8")] == [shape if mode == "volume_first" else size]


@pytest.mark.parametrize("mode", ["volume_first", "patch_grid"])
def test_named_modalities_have_independent_order_invariant_noise(tmp_path, mode):
    array = np.zeros((8, 9))
    sample = _save(tmp_path, ct=array, mri=array)
    args = (sample, mode, {"noise_std": 2}, array.shape, (4, 4))
    a = _dataset(*args, keys=("ct", "mri"))[0]
    b = _dataset(*args, keys=("mri", "ct"))[0]
    assert not np.array_equal(a["ct"], a["mri"])
    np.testing.assert_array_equal(a["ct"], b["ct"])
    np.testing.assert_array_equal(a["mri"], b["mri"])


@pytest.mark.parametrize("mode", ["volume_first", "patch_grid"])
@pytest.mark.parametrize("offset", [0, 1])
def test_statistical_padding_with_affine_has_consistent_validation(tmp_path, mode, offset):
    pytest.importorskip("scipy.ndimage")

    class Shift:
        def sample_matrix(self, spatial_dims, rng):
            return np.array([[1, 0, offset], [0, 1, 0], [0, 0, 1]])

    sample = _save(tmp_path, image=np.ones((3, 4), dtype=np.int16))
    with pytest.raises(ValueError, match="padding"):
        _dataset(
            sample,
            mode,
            {"contrast_range": 2},
            (4, 4),
            (0, 0),
            spatial_transform=Shift(),
            padding_mode="mean",
        )[0]


@pytest.mark.parametrize("mode", ["volume_first", "patch_grid"])
def test_unsupported_intensity_dtype_rejected_for_wholly_padded_patch(tmp_path, mode):
    sample = _save(tmp_path, image=np.ones((4, 4), dtype=np.complex64))
    with pytest.raises(ValueError, match="real|dtype|complex"):
        _dataset(sample, mode, {"contrast_range": 2}, (3, 3), (10, 10))[0]


@pytest.mark.parametrize("mode", ["volume_first", "patch_grid"])
def test_dataset_prefers_upstream_operators_on_the_requested_region(tmp_path, monkeypatch, mode):
    monai = pytest.importorskip("monai.transforms")
    gamma = pytest.importorskip("torchio.transforms.augmentation.intensity.random_gamma")
    pytest.importorskip("scipy.ndimage")
    seen = {}

    def record(owner, method, name, image_arg):
        operator = getattr(owner, method)

        def wrapped(*args, **kwargs):
            seen.setdefault(name, []).append(tuple(args[image_arg].shape))
            return operator(*args, **kwargs)

        monkeypatch.setattr(owner, method, wrapped)

    record(monai.ScaleIntensityRange, "__call__", "contrast", 1)
    record(monai.RandBiasField, "__call__", "bias", 1)
    record(gamma, "power", "gamma", 0)
    size, shape = (7, 8, 9), (31, 32, 33)
    image = np.ones(shape, dtype=np.float32)
    sample = _save(tmp_path, image=image, label=image.astype(np.uint8))
    item = _dataset(
        sample, mode, dict(bias_strength=0.3, blur_sigma=1, contrast_range=1.5, gamma_range=0.8),
        size, (15, 16, 17),
    )[0]
    # Gaussian radius four adds eight voxels to each patch side length.
    processed = shape if mode == "volume_first" else tuple(n + 8 for n in size)
    assert seen == {
        "bias": [(1, 3, 3, 3)],
        "contrast": [(1, *processed)],
        "gamma": [(1, *processed)],
    }
    assert np.ptp(item["image"]) > 0
    np.testing.assert_array_equal(item["label"], np.ones(size, dtype=np.uint8))


def test_bias_plan_saved_before_monai_replays_its_coefficients():
    plan = IntensityAugmentation(bias_strength=0.3).sample(2, np.random.default_rng(4))
    # Older plans store the explicit NumPy coefficients. The first one multiplies x.
    legacy = replace(plan, bias_seed=None, bias_coefficients=(1, 0, 0, 0, 0))
    image = np.ones((9, 7))
    result = legacy.apply(image, channel_axis=None, origin=(0, 0), full_shape=image.shape)
    expected = np.broadcast_to(np.exp(0.3 * np.linspace(-1, 1, 9))[:, None], image.shape)
    np.testing.assert_allclose(result, expected, atol=1e-14)
