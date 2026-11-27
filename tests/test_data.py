import numpy as np
import pytest

from medimageflow.data import (
    GridPatchSampler,
    MedicalImageDataset,
    PatchDataset,
    RandomPatchSampler,
    Sample,
    create_dataloader,
)
from medimageflow.data.patch import extract_centered_patch
from medimageflow.transforms import MinMaxNormalize, ZScoreNormalize


def test_image_transform_runs_before_patch_transform(tmp_path) -> None:
    """Verify whole-image processing precedes patch-level processing.

    Two transforms append their stage names while a two-channel image and
    target are loaded. Dataset access should record ``image`` then ``patch``;
    the key crop step should also return aligned 4x4 image and target arrays.
    """
    events = []

    def image_transform(sample):
        events.append("image")
        return sample

    def patch_transform(sample):
        events.append("patch")
        return sample

    image_path = tmp_path / "image.npy"
    target_path = tmp_path / "target.npy"
    np.save(image_path, np.zeros((2, 8, 8)))
    np.save(target_path, np.zeros((8, 8)))
    dataset = PatchDataset(
        [Sample(paths={"image": image_path, "target": target_path})],
        GridPatchSampler((4, 4)),
        spatial_dims=2,
        channel_axis=0,
        image_transform=image_transform,
        patch_transform=patch_transform,
    )
    item = dataset[0]

    assert events == ["image", "patch"]
    assert item["image"].shape == (2, 4, 4)
    assert item["target"].shape == (4, 4)


def test_random_patch_center_is_inside_roi(tmp_path) -> None:
    """Ensure ROI-guided random sampling chooses a valid foreground center.

    A binary ROI contains exactly one positive coordinate. Sampling therefore
    has one valid intermediate center, ``(8, 10)``, and the returned 5x5 patch
    should place that ROI voxel at its central coordinate.
    """
    roi = np.zeros((16, 16), dtype=np.uint8)
    roi[8, 10] = 1
    image_path = tmp_path / "image.npy"
    roi_path = tmp_path / "roi.npy"
    np.save(image_path, np.zeros((16, 16)))
    np.save(roi_path, roi)
    dataset = PatchDataset(
        [Sample(paths={"image": image_path, "roi": roi_path})],
        RandomPatchSampler((5, 5), seed=7),
        spatial_dims=2,
    )

    item = dataset[0]

    np.testing.assert_array_equal(item["patch_center"], [8, 10])
    assert item["roi"][2, 2] == 1


def test_outside_center_keeps_patch_shape_with_constant_padding(tmp_path) -> None:
    """Check constant padding when a requested center lies outside the image.

    The sampler's center range deliberately selects an out-of-bounds location.
    Patch extraction should pad missing pixels rather than truncate the array,
    producing the configured 5x5 output shape.
    """
    image_path = tmp_path / "image.npy"
    np.save(image_path, np.ones((5, 5), dtype=np.float32))
    dataset = PatchDataset(
        [Sample(paths={"image": image_path})],
        RandomPatchSampler((5, 5), seed=1, center_range=((1.0, 0.0), (0.0, 0.0))),
        spatial_dims=2,
        padding_mode="constant",
        padding_value=0,
    )

    item = dataset[0]

    assert item["image"].shape == (5, 5)


def test_multimodal_fields_share_patch_but_use_independent_processing(tmp_path) -> None:
    """Verify aligned modalities share geometry but retain field transforms.

    CT and MRI inputs have identical spatial shapes and different intensities.
    Whole-image transforms should run independently, while the shared sampler
    should crop both at one location and return matching 4x4 shapes.
    """
    ct = np.arange(64, dtype=np.float32).reshape(8, 8)
    mri = ct + 100
    ct_path = tmp_path / "ct.npy"
    mri_path = tmp_path / "mri.npy"
    np.save(ct_path, ct)
    np.save(mri_path, mri)
    dataset = PatchDataset(
        [Sample(paths={"ct": ct_path, "mri": mri_path})],
        GridPatchSampler((4, 4)),
        spatial_dims=2,
        patch_keys=("ct", "mri"),
        reference_key="ct",
        image_field_transforms={
            "ct": MinMaxNormalize(),
            "mri": ZScoreNormalize(nonzero=False),
        },
    )

    item = dataset[0]

    assert item["ct"].shape == item["mri"].shape == (4, 4)


def test_scalar_feature_has_batchable_axis_and_custom_transform(tmp_path) -> None:
    """Check scalar feature transformation and batch-friendly normalization.

    The input Sample has numeric age and string sex features. Age should pass
    through its custom transform, then gain a one-element feature axis; sex
    should bypass conversion and remain the original string.
    """
    image_path = tmp_path / "image.npy"
    np.save(image_path, np.zeros((8, 8), dtype=np.float32))
    dataset = PatchDataset(
        [Sample(paths={"image": image_path}, features={"age": 50, "sex": "F"})],
        GridPatchSampler((4, 4)),
        spatial_dims=2,
        feature_transforms={"age": lambda value: (value - 40) / 10},
    )

    item = dataset[0]

    np.testing.assert_array_equal(item["features"]["age"], [1.0])
    assert item["features"]["sex"] == "F"


def test_none_patch_axis_preserves_the_complete_image_direction(tmp_path) -> None:
    """Ensure a ``None`` patch dimension retains the complete source axis.

    The sampler crops the first and third axes but marks the second as full.
    The resolved intermediate patch size should therefore use length 10 on
    that axis, and the returned center should be its midpoint.
    """
    image_path = tmp_path / "volume.npy"
    np.save(image_path, np.zeros((12, 10, 8), dtype=np.float32))
    dataset = PatchDataset(
        [Sample(paths={"image": image_path})],
        RandomPatchSampler((5, None, 3), seed=3),
        spatial_dims=3,
    )

    item = dataset[0]

    assert item["image"].shape == (5, 10, 3)
    assert item["patch_center"][1] == 5


@pytest.mark.parametrize("mode", ["constant", "reflect", "symmetric", "edge", "wrap", "mean"])
@pytest.mark.parametrize("center", [(-4, 3), (3, 11), (0, 7), (0, 0), (3, 4)])
def test_padding_matches_extension_of_original_image(mode, center):
    array = np.arange(64).reshape(8, 8)
    start = np.asarray(center) - 2
    extension = np.pad(array, 10, mode=mode)
    i, j = start + 10
    expected = extension[i:i + 4, j:j + 4]
    result = extract_centered_patch(array, center, (4, 4), spatial_dims=2,
                                    channel_axis=None, padding_mode=mode)
    np.testing.assert_array_equal(result, expected)


def test_explicit_mask_required_and_negative_index_reproducible(tmp_path):
    path = tmp_path / "image.npy"
    np.save(path, np.ones((8, 8)))
    samples = [Sample({"image": path})]
    sampler = RandomPatchSampler(4, seed=3, center_range=(1, 1))
    ds = PatchDataset(samples, sampler, spatial_dims=2)
    assert ds[-1]["image_index"] == 0
    assert ds[-1]["id"] == "0"
    assert ds[0]["image"].shape == (4, 4)
    np.testing.assert_array_equal(ds[0]["patch_center"], ds[-1]["patch_center"])
    for key in ("roi", "tumor"):
        with pytest.raises(KeyError, match="Required center mask"):
            PatchDataset(samples, sampler, spatial_dims=2, center_mask_key=key)[0]


@pytest.mark.parametrize("key", ["patch_center", "patch_location", "image_index"])
def test_patch_output_names_rejected_before_io(key):
    ds = PatchDataset([Sample({key: "unused.npy"})], GridPatchSampler(2), spatial_dims=2)
    with pytest.raises(ValueError, match="Reserved"):
        ds[0]


def test_loader_timing_is_isolated(tmp_path):
    pytest.importorskip("torch")
    path = tmp_path / "image.npy"
    np.save(path, np.ones((4, 4)))
    dataset = MedicalImageDataset([Sample({"image": path})])
    timed = create_dataloader(dataset, timing=True, timing_reporter=lambda _: None)
    plain = create_dataloader(dataset)
    assert next(iter(timed))["__timing__"]["data_read"].item() > 0
    assert "__timing__" not in next(iter(plain))
    assert not dataset.timing


def test_geometry_checks_real_nifti_units_and_roi_outside_patch_keys(tmp_path):
    nib = pytest.importorskip("nibabel")
    shape = (4, 4, 4)
    ct = tmp_path / "ct.nii.gz"
    roi = tmp_path / "roi.nii.gz"
    affine = np.diag([2., 3., 4., 1.])
    affine[:3, 3] = [4, 5, 6]
    image = nib.Nifti1Image(np.ones(shape, np.float32), affine)
    image.header.set_xyzt_units("mm")
    nib.save(image, ct)
    ds = PatchDataset([Sample({"ct": ct, "roi": roi})], RandomPatchSampler(2),
                      spatial_dims=3, patch_keys=("ct",), validate_geometry=True)
    affine[:3] /= 1000
    mask = nib.Nifti1Image(np.ones(shape, np.uint8), affine)
    mask.header.set_xyzt_units("meter")
    nib.save(mask, roi)
    assert ds[0]["ct"].shape == (2, 2, 2)
    affine[0, 3] += 0.001
    mask.set_sform(affine)
    nib.save(mask, roi)
    with pytest.raises(ValueError, match="Physical grid mismatch"):
        ds[0]
    mask.header.set_xyzt_units("unknown")
    nib.save(mask, roi)
    with pytest.raises(ValueError, match="unknown NIfTI spatial unit"):
        ds[0]


def test_geometry_converts_dicom_array_order_and_lps_to_ras(tmp_path, monkeypatch):
    sitk = pytest.importorskip("SimpleITK")
    nib = pytest.importorskip("nibabel")
    array = np.arange(64, dtype=np.int16).reshape(4, 4, 4)
    image = sitk.GetImageFromArray(array)
    image.SetDirection((0., -1., 0., 1., 0., 0., 0., 0., 1.))
    image.SetOrigin((10., 20., 30.))
    image.SetSpacing((2., 3., 4.))
    monkeypatch.setattr("medimageflow.data.readers.read_dicom_series", lambda _: image)
    nifti_path = tmp_path / "aligned.nii.gz"
    # Columns describe one step in Z, Y, X of the returned DICOM array.
    affine = np.array([[0, 3, 0, -10], [0, 0, -2, -20], [4, 0, 0, 30], [0, 0, 0, 1.]])
    nifti = nib.Nifti1Image(array, affine)
    nifti.header.set_xyzt_units("mm")
    nib.save(nifti, nifti_path)
    ds = PatchDataset([Sample({"ct": tmp_path, "aligned": nifti_path})],
                      GridPatchSampler(2), spatial_dims=3, validate_geometry=True)
    item = ds[0]
    np.testing.assert_array_equal(item["ct"], item["aligned"])
    nifti.set_sform(affine[:, [2, 1, 0, 3]])
    nib.save(nifti, nifti_path)
    with pytest.raises(ValueError, match="Physical grid mismatch"):
        ds[0]


def test_geometry_check_rejects_array_without_spatial_metadata(tmp_path):
    path = tmp_path / "image.npy"
    np.save(path, np.ones((4, 4)))
    ds = PatchDataset([Sample({"image": path})], GridPatchSampler(2),
                      spatial_dims=2, validate_geometry=True)
    with pytest.raises(ValueError, match="does not supply physical geometry"):
        ds[0]
