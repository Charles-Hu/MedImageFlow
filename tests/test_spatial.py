import sys

import numpy as np
import pytest

from medimageflow.data import PatchDataset, RandomPatchSampler, Sample


class FixedSampler:
    def __init__(self, size, center):
        self.patch_size = size
        self.center = center

    def centers(self, shape, count, *, center_mask=None, seed_offset=0):
        yield self.center


class FixedTransform:
    def __init__(self, matrix):
        self.matrix = np.asarray(matrix, dtype=np.float64)
        self.calls = 0

    def sample_matrix(self, spatial_dims, rng):
        assert self.matrix.shape == (spatial_dims + 1, spatial_dims + 1)
        self.calls += 1
        return self.matrix.copy()


def save_fields(tmp_path, **arrays):
    paths = {}
    for key, array in arrays.items():
        paths[key] = tmp_path / f"{key}.npy"
        np.save(paths[key], array)
    return Sample(paths)


@pytest.mark.parametrize("mode", ["volume_first", "patch_grid"])
def test_rotation_pivot_axis_order_and_voxel_map(tmp_path, mode):
    pytest.importorskip("scipy")
    rows, cols = np.indices((9, 11))
    source = 100 * rows + cols
    sample = save_fields(tmp_path, image=source)
    transform = FixedTransform([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    result = PatchDataset(
        [sample],
        FixedSampler((4, 3), (2, 4)),
        spatial_dims=2,
        spatial_mode=mode,
        spatial_transform=transform,
    )[0]
    # Image and patch centers differ. An even patch anchors its center at index size // 2.
    r, c = np.indices((4, 3))
    if mode == "volume_first":
        source_rows, source_cols = 6 - c, 1 + r
    else:
        source_rows, source_cols = 3 - c, 2 + r
    np.testing.assert_array_equal(result["image"], source[source_rows, source_cols])
    local = np.stack([r, c, np.ones_like(r)]).reshape(3, -1)
    coordinates = result["patch_to_source_affine"] @ local
    np.testing.assert_allclose(coordinates[0].reshape(r.shape), source_rows)
    np.testing.assert_allclose(coordinates[1].reshape(c.shape), source_cols)
    assert transform.calls == 1


@pytest.mark.parametrize("mode", ["volume_first", "patch_grid"])
def test_roi_selection_precedes_or_follows_deformation(tmp_path, mode):
    pytest.importorskip("scipy")
    roi = np.zeros((9, 9), dtype=np.uint8)
    roi[4, 3] = 1
    sample = save_fields(tmp_path, image=7 * roi, roi=roi)
    transform = FixedTransform([[1, 0, 1], [0, 1, 0], [0, 0, 1]])
    item = PatchDataset(
        [sample],
        RandomPatchSampler((3, 3), seed=8),
        spatial_dims=2,
        spatial_transform=transform,
        spatial_mode=mode,
    )[0]
    center, marker = ((3, 3), (1, 1)) if mode == "volume_first" else ((4, 3), (0, 1))
    np.testing.assert_array_equal(item["patch_center"], center)
    np.testing.assert_array_equal(np.argwhere(item["roi"]), [marker])
    np.testing.assert_array_equal(item["image"], 7 * item["roi"])
    assert transform.calls == 1


@pytest.mark.parametrize("mode", ["volume_first", "patch_grid"])
def test_3d_multimodal_interpolation_and_channel_axes(tmp_path, mode):
    pytest.importorskip("scipy")
    i, j, k = np.indices((8, 9, 10))
    intensity = (100 * i + 10 * j + k).astype(np.int16)
    labels = (2**24 + 1 + 2 * k).astype(np.int32)
    sample = save_fields(
        tmp_path,
        stack=np.stack([intensity, intensity + 500], axis=1),
        second=np.stack([intensity + 100], axis=-1),
        classes=labels,
    )
    transform = FixedTransform(np.eye(4))
    transform.matrix[:3, 3] = [0.25, -0.25, 0.75]
    item = PatchDataset(
        [sample],
        FixedSampler((2, 3, 4), (3, 4, 5)),
        spatial_dims=3,
        spatial_transform=transform,
        spatial_mode=mode,
        channel_axes={"stack": 1, "second": -1},
        interpolation={"classes": "nearest"},
    )[0]
    r, c, d = np.indices((2, 3, 4))
    expected = 100 * (r + 2.25) + 10 * (c + 2.75) + d + 3.75
    np.testing.assert_allclose(item["stack"][:, 0], expected)
    np.testing.assert_allclose(item["stack"][:, 1], expected + 500)
    np.testing.assert_allclose(item["second"][..., 0], expected + 100)
    assert item["classes"].dtype == labels.dtype
    np.testing.assert_array_equal(item["classes"], 2**24 + 1 + 2 * (d + 4))
    assert transform.calls == 1


@pytest.mark.parametrize("mode", ["volume_first", "patch_grid"])
def test_spatial_work_scales_with_requested_output_lattice(tmp_path, monkeypatch, mode):
    pytest.importorskip("scipy")
    import medimageflow.data.dataset as dataset_module

    original = dataset_module.resample_spatial
    shapes = []

    def record(array, output_shape, matrix, **kwargs):
        shapes.append(tuple(output_shape))
        return original(array, output_shape, matrix, **kwargs)

    monkeypatch.setattr(dataset_module, "resample_spatial", record)
    volume = np.ones((12, 13, 14), dtype=np.float32)
    sample = save_fields(
        tmp_path, ct=volume, lesion=volume.astype(np.uint8), roi=volume.astype(bool)
    )
    transform = FixedTransform(np.eye(4))
    transform.matrix[0, 3] = 0.5
    PatchDataset(
        [sample],
        FixedSampler((4, 5, 6), (6, 7, 8)),
        spatial_dims=3,
        spatial_transform=transform,
        spatial_mode=mode,
        interpolation={"lesion": "nearest"},
        patch_keys=("ct", "lesion"),
    )[0]
    # Only volume_first needs a warped ROI to choose a center; ROI was not requested as a patch.
    expected_shapes = [volume.shape] * 3 if mode == "volume_first" else [(4, 5, 6)] * 2
    assert shapes == expected_shapes


@pytest.mark.parametrize("mode", ["volume_first", "patch_grid"])
def test_reproducible_spatial_matrix_independent_of_access_order(tmp_path, mode):
    pytest.importorskip("scipy")

    class Translation:
        def sample_matrix(self, spatial_dims, rng):
            matrix = np.eye(spatial_dims + 1)
            matrix[:-1, -1] = rng.uniform(-1, 1, size=spatial_dims)
            return matrix

    sample = save_fields(tmp_path, image=np.arange(100).reshape(10, 10))
    dataset = PatchDataset(
        [sample, sample],
        FixedSampler((4, 4), (5, 5)),
        spatial_dims=2,
        spatial_mode=mode,
        spatial_seed=123,
        spatial_transform=Translation(),
    )
    first = dataset[0]
    second = dataset[-1]
    np.testing.assert_array_equal(dataset[0]["image"], first["image"])
    np.testing.assert_array_equal(
        dataset[1]["patch_to_source_affine"], second["patch_to_source_affine"]
    )
    assert not np.allclose(first["patch_to_source_affine"], second["patch_to_source_affine"])


def test_plain_crop_needs_no_scipy(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "scipy", None)
    monkeypatch.setitem(sys.modules, "scipy.ndimage", None)
    source = np.arange(49).reshape(7, 7)
    sample = save_fields(tmp_path, image=source)
    for mode in ("volume_first", "patch_grid"):
        dataset = PatchDataset(
            [sample], FixedSampler((3, 4), (3, 3)), spatial_dims=2, spatial_mode=mode
        )
        item = dataset[0]
        np.testing.assert_array_equal(item["image"], source[2:5, 1:5])
        if mode == "patch_grid":
            np.testing.assert_array_equal(
                item["patch_to_source_affine"], [[1, 0, 2], [0, 1, 1], [0, 0, 1]]
            )
        else:
            assert "patch_to_source_affine" not in item


@pytest.mark.parametrize("padding", ["constant", "edge", "reflect", "symmetric", "wrap"])
def test_resampler_interpolates_numpy_boundary_extension(padding):
    pytest.importorskip("scipy")
    from medimageflow.data.spatial import resample_spatial

    source = np.array([[10, 20, 30], [40, 50, 60]], dtype=np.int16)
    matrix = np.array([[1, 0, -0.25], [0, 1, -1.25], [0, 0, 1]])
    result = resample_spatial(
        source,
        (3, 5),
        matrix,
        channel_axis=None,
        interpolation="linear",
        padding_mode=padding,
        padding_value=-4,
    )
    kwargs = {"constant_values": -4} if padding == "constant" else {}
    padded = np.pad(source, 4, mode=padding, **kwargs)
    r, c = np.indices((3, 5))
    # The first query (-0.25, -1.25) falls between rows (-1, 0), columns (-2, -1).
    expected = (
        0.25 * 0.25 * padded[r + 3, c + 2]
        + 0.25 * 0.75 * padded[r + 3, c + 3]
        + 0.75 * 0.25 * padded[r + 4, c + 2]
        + 0.75 * 0.75 * padded[r + 4, c + 3]
    )
    np.testing.assert_allclose(result, expected)


def test_spatial_sampling_reports_missing_optional_dependency(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "scipy", None)
    monkeypatch.setitem(sys.modules, "scipy.ndimage", None)
    sample = save_fields(tmp_path, image=np.zeros((4, 5)))
    dataset = PatchDataset(
        [sample],
        FixedSampler((3, 3), (2, 2)),
        spatial_dims=2,
        spatial_mode="patch_grid",
        spatial_transform=FixedTransform([[1, 0, 0.5], [0, 1, 0], [0, 0, 1]]),
    )
    with pytest.raises(ImportError, match="imaging"):
        dataset[0]


@pytest.mark.parametrize("mode", ["volume_first", "patch_grid"])
@pytest.mark.parametrize(
    "matrix",
    [
        [[1, 0, np.nan], [0, 1, 0], [0, 0, 1]],
        [[1, 0, 0], [0, 1, 0], [1, 0, 1]],
        [[1, 0, 0], [0, 0, 0], [0, 0, 1]],
    ],
)
def test_invalid_transform_rejected_before_interpolation(tmp_path, mode, matrix):
    sample = save_fields(tmp_path, image=np.zeros((4, 5)))
    dataset = PatchDataset(
        [sample],
        FixedSampler((3, 3), (2, 2)),
        spatial_dims=2,
        spatial_mode=mode,
        spatial_transform=FixedTransform(matrix),
    )
    with pytest.raises(ValueError, match="affine"):
        dataset[0]
