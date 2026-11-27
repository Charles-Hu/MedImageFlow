from pathlib import Path

import numpy as np
import pytest

from medimageflow.io import convert_dicom_to_nifti, read_nifti, write_nifti

nib = pytest.importorskip("nibabel")


@pytest.fixture
def dicom_slice():
    pytest.importorskip("pydicom")
    from pydicom.dataset import FileDataset, FileMetaDataset
    from pydicom.uid import ImplicitVRLittleEndian, MRImageStorage, generate_uid

    series_uid = generate_uid()
    frame_uid = generate_uid()

    def make_slice(path: Path, level: int = 0):
        meta = FileMetaDataset()
        meta.TransferSyntaxUID = ImplicitVRLittleEndian
        meta.MediaStorageSOPClassUID = MRImageStorage
        meta.MediaStorageSOPInstanceUID = generate_uid()
        ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
        ds.SOPClassUID = MRImageStorage
        ds.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
        ds.SeriesInstanceUID = series_uid
        ds.FrameOfReferenceUID = frame_uid
        ds.Modality = "MR"
        ds.Rows, ds.Columns = 3, 5
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.SamplesPerPixel = 1
        ds.BitsStored = ds.BitsAllocated = 16
        ds.HighBit = 15
        ds.PixelRepresentation = 0
        ds.PixelSpacing = [3, 2]
        ds.ImageOrientationPatient = [0.6, 0.8, 0, 0, 0, 1]
        ds.ImagePositionPatient = [5 + 4 * level, 8 - 3 * level, 13]
        ds.SliceThickness = 1
        ds.PixelData = (np.arange(15, dtype="<u2") + 100 * level).tobytes()
        return ds

    return make_slice


def test_oblique_dicom_geometry_and_per_slice_scaling(tmp_path, dicom_slice):
    for level in (2, 0, 1):
        path = tmp_path / f"{2 - level}.dcm"
        ds = dicom_slice(path, level)
        ds.RescaleSlope, ds.RescaleIntercept = level + 1, -2
        ds.save_as(path)

    img, slices = convert_dicom_to_nifti(tmp_path)
    assert img.shape == (5, 3, 3)
    np.testing.assert_allclose(img.affine @ [4, 2, 2, 1], [-17.8, -8.4, 19, 1])
    assert img.get_fdata()[4, 2, 2] == 214 * 3 - 2
    assert [int(ds.RescaleSlope) for ds in slices] == [1, 2, 3]
    assert img.header.get_xyzt_units()[0] == "mm"
    with pytest.raises(ValueError, match="SliceThickness"):
        convert_dicom_to_nifti(tmp_path, z_spacing="slice_thickness")


def test_single_dicom_spacing_and_validation(tmp_path, dicom_slice):
    path = tmp_path / "single.dcm"
    ds = dicom_slice(path)
    ds.SpacingBetweenSlices = 5
    ds.save_as(path)
    img, _ = convert_dicom_to_nifti(tmp_path)
    assert img.header.get_zooms()[2] == pytest.approx(5)
    img, _ = convert_dicom_to_nifti(tmp_path, z_spacing="slice_thickness")
    assert img.header.get_zooms()[2] == pytest.approx(1)
    del ds.SpacingBetweenSlices
    ds.SliceThickness = None
    ds.save_as(path)
    with pytest.raises(ValueError, match="SliceThickness"):
        convert_dicom_to_nifti(tmp_path)


@pytest.mark.parametrize(
    ("attribute", "value", "message"),
    [
        ("ImageType", ["ORIGINAL", "PRIMARY", "MOSAIC"], "mosaic"),
        ("PhotometricInterpretation", "PALETTE COLOR", "Colour"),
        ("Modality", "RTDOSE", "RT Dose"),
        ("ImageOrientationPatient", [2, 0, 0, 0, 1, 0], "unit length"),
        ("RescaleSlope", 2, "rescale parameters"),
        ("NumberOfFrames", 2, "multi-frame"),
    ],
)
def test_native_rejects_unsupported_instances(tmp_path, dicom_slice, attribute, value, message):
    path = tmp_path / "scan.dcm"
    ds = dicom_slice(path)
    setattr(ds, attribute, value)
    ds.save_as(path)
    with pytest.raises(ValueError, match=message):
        convert_dicom_to_nifti(tmp_path)


@pytest.mark.parametrize("missing_at", [0, 1])
def test_frame_consistency_independent_of_file_order(tmp_path, dicom_slice, missing_at):
    for level in (0, 1):
        path = tmp_path / f"{level}.dcm"
        ds = dicom_slice(path, level)
        if level == missing_at:
            del ds.FrameOfReferenceUID
        ds.save_as(path)
    with pytest.raises(ValueError, match="FrameOfReferenceUID"):
        convert_dicom_to_nifti(tmp_path)


def test_native_modality_lut(tmp_path, dicom_slice):
    from pydicom.dataset import Dataset

    path = tmp_path / "scan.dcm"
    ds = dicom_slice(path)
    lut = Dataset()
    lut.LUTDescriptor = [4, 0, 16]
    lut.ModalityLUTType = "US"
    lut.add_new(0x00283006, "OW", np.array([5, 12, 60, 150], dtype="<u2").tobytes())
    ds.ModalityLUTSequence = [lut]
    ds.save_as(path)
    img, _ = convert_dicom_to_nifti(tmp_path)
    np.testing.assert_array_equal(img.get_fdata()[:, 0, 0], [5, 12, 60, 150, 150])


@pytest.mark.parametrize("image_type", [nib.Nifti1Image, nib.Nifti2Image])
def test_nifti_round_trip_keeps_values_units_and_transforms(tmp_path, image_type):
    source = tmp_path / "source.nii"
    affine = np.diag([0.001, 0.002, 0.003, 1.0])
    raw = np.arange(24, dtype=np.int16).reshape(2, 3, 4)
    source_image = image_type(raw, affine)
    source_image.set_sform(affine, code=4)
    qform = affine.copy()
    qform[0, 3] = 1
    source_image.set_qform(qform, code=1)
    source_image.header.set_xyzt_units("meter", "sec")
    source_image.header.set_slope_inter(0.125, 0.25)
    nib.save(source_image, source)

    values, matrix, header = read_nifti(source, dtype=None, return_header=True)
    output = nib.load(write_nifti(values, matrix, tmp_path / "copy.nii.gz", header=header))
    assert isinstance(output, image_type)
    assert output.header.get_xyzt_units() == ("meter", "sec")
    assert output.header["sform_code"] == 4
    assert output.header["qform_code"] == 1
    np.testing.assert_allclose(output.get_qform(), qform)
    np.testing.assert_allclose(output.get_sform(), affine)
    np.testing.assert_array_equal(output.get_fdata(), raw * 0.125 + 0.25)


def test_nifti_complex_and_large_label_values(tmp_path):
    path = tmp_path / "scan.nii"
    write_nifti(np.array([1 + 2j], dtype=np.complex64), np.eye(4), path)
    assert read_nifti(path)[0][0] == 1 + 2j
    with pytest.raises(ValueError, match="imaginary"):
        read_nifti(path, dtype=np.float32)
    labels = np.array([2**24 + 1], dtype=np.int32)
    write_nifti(labels, np.eye(4), path)
    assert read_nifti(path, dtype=None)[0].item() == 2**24 + 1
