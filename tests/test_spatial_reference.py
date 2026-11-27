"""Check voxel-space augmentations against SimpleITK's physical-space resampler."""

import numpy as np
import pytest

from medimageflow.data import AffinePatchTransform, PatchDataset, Sample


class _Sampler:
    def __init__(self, patch_size, center):
        self.patch_size = patch_size
        self.center = center

    def centers(self, shape, count, **kwargs):
        yield self.center


class _RecordedAffine:
    """Run the production sampler and keep its parameter draws for the reference engine."""

    def __init__(self, transform):
        self.transform = transform
        self.draws = []

    def sample_matrix(self, spatial_dims, rng):
        draws = self.draws

        class Record:
            def uniform(self, low, high, size=None):
                value = rng.uniform(low, high, size=size)
                draws.append(value)
                return value

            def random(self, size):
                return rng.random(size)

        return self.transform.sample_matrix(spatial_dims, Record())


def _sitk_pull(sitk, pivot, angles, zoom, shift, flipped_axes):
    """Construct the forward transform from parameters, then ask ITK to invert it."""
    ndim = len(pivot)
    if ndim == 2:
        rotation = sitk.Euler2DTransform()
        rotation.SetAngle(np.deg2rad(angles[0]))
    else:
        rotation = sitk.Euler3DTransform()
        rotation.SetComputeZYX(True)
        rotation.SetRotation(*np.deg2rad(angles))
    rotation.SetCenter(pivot)
    scale = sitk.ScaleTransform(ndim, [zoom] * ndim)
    scale.SetCenter(pivot)
    translation = sitk.TranslationTransform(ndim, shift)
    reflection = sitk.ScaleTransform(ndim, [-1.0 if flip else 1.0 for flip in flipped_axes])
    reflection.SetCenter(pivot)
    forward = sitk.CompositeTransform([translation, scale, rotation, reflection])
    return forward.GetInverse()


@pytest.mark.parametrize("mode", ["volume_first", "patch_grid"])
@pytest.mark.parametrize("operation", ["rotation", "translation", "scale", "flip", "combined"])
@pytest.mark.parametrize(
    ("shape", "size", "center"),
    [((28, 35), (6, 7), (10, 19)), ((28, 31, 36), (6, 7, 8), (10, 17, 21))],
)
def test_affine_matches_simpleitk_pixels_labels_and_landmarks(
    tmp_path, mode, operation, shape, size, center
):
    sitk = pytest.importorskip("SimpleITK")
    pytest.importorskip("scipy.ndimage")
    ndim = len(shape)
    # Random texture and nonconsecutive classes distinguish coordinate and interpolation errors.
    rng = np.random.default_rng(953)
    texture = rng.normal(size=shape)
    classes = rng.choice(np.array([0, 7, 35, 250], dtype=np.uint16), size=shape)
    image_path, label_path = tmp_path / "texture.npy", tmp_path / "classes.npy"
    np.save(image_path, texture)
    np.save(label_path, classes)
    angles = 28 if ndim == 2 else (26, 19, 31)
    flips = (1, 0, 1)[:ndim] if operation in ("flip", "combined") else (0,) * ndim
    transform = _RecordedAffine(
        AffinePatchTransform(
            rotation_degrees=angles if operation in ("rotation", "combined") else 0,
            translation=(2.25, 1.75, 2.5)[:ndim] if operation in ("translation", "combined") else 0,
            scale_range=(1.2, 1.4) if operation in ("scale", "combined") else (1, 1),
            flip_probability=flips,
        )
    )
    sample = Sample({"image": image_path, "label": label_path})
    item = PatchDataset(
        [sample],
        _Sampler(size, center),
        spatial_dims=ndim,
        spatial_mode=mode,
        spatial_transform=transform,
        spatial_seed=762,
    )[0]

    # NumPy indices and ITK physical points refer to the same coordinates on this
    # synthetic unit grid. ITK's array bridge reverses index order; direction restores it.
    direction = np.eye(ndim)[::-1].ravel().tolist()
    pivot = (np.asarray(shape) - 1) / 2 if mode == "volume_first" else np.asarray(center)
    angles, zoom, shift = transform.draws
    assert bool(np.any(angles)) == (operation in ("rotation", "combined"))
    assert bool(np.any(shift)) == (operation in ("translation", "combined"))
    assert bool(zoom != 1) == (operation in ("scale", "combined"))
    pull = _sitk_pull(sitk, pivot.astype(float).tolist(), *transform.draws, flips)
    start = np.asarray(center) - np.asarray(size) // 2
    for key, source, interpolation in [
        ("image", texture, sitk.sitkLinear),
        ("label", classes, sitk.sitkNearestNeighbor),
    ]:
        source_image = sitk.GetImageFromArray(source)
        source_image.SetDirection(direction)
        if mode == "volume_first":
            warped = sitk.Resample(source_image, source_image, pull, interpolation)
            crop = tuple(slice(int(i), int(i + length)) for i, length in zip(start, size))
            expected = sitk.GetArrayFromImage(warped)[crop]
        else:
            patch_grid = sitk.Image(size[::-1], source_image.GetPixelID())
            patch_grid.SetDirection(direction)
            patch_grid.SetOrigin(start.astype(float).tolist())
            warped = sitk.Resample(source_image, patch_grid, pull, interpolation)
            expected = sitk.GetArrayFromImage(warped)
        if key == "label":
            np.testing.assert_array_equal(item[key], expected)
        else:
            np.testing.assert_allclose(item[key], expected, atol=1e-11, rtol=1e-11)

    for local in (np.zeros(ndim), np.asarray(size) // 2, np.asarray(size) - 1):
        physical_point = (start + local).astype(float).tolist()
        expected_point = pull.TransformPoint(physical_point)
        source_point = item["patch_to_source_affine"] @ np.r_[local, 1]
        np.testing.assert_allclose(source_point[:-1], expected_point, rtol=0, atol=1e-11)


@pytest.mark.parametrize("mode", ["volume_first", "patch_grid"])
def test_center_only_roi_requires_nearest(tmp_path, mode):
    path = tmp_path / "scan.npy"
    np.save(path, np.ones((6, 7), dtype=np.uint8))
    with pytest.raises(ValueError, match="nearest"):
        dataset = PatchDataset(
            [Sample({"image": path, "region": path})],
            _Sampler((3, 3), (3, 4)),
            spatial_dims=2,
            spatial_mode=mode,
            spatial_transform=AffinePatchTransform(),
            patch_keys=["image"],
            center_mask_key="region",
            interpolation={"region": "linear"},
        )
        dataset[0]
