# DICOM and NIfTI I/O

Install the `imaging` extra before using these APIs.

```bash
python -m pip install "medimageflow[imaging]"
```

## NIfTI

`read_nifti` returns `(volume, affine)` by default, using `float32` for real
images and `complex64` for complex images. Use `dtype=None` to retain the
dtype of NiBabel's scaled voxel values, including unscaled integer label IDs.
`return_header=True` also returns the header with spatial and temporal units,
qform, sform and intent. Affine coordinates use the header's spatial unit.

```python
from medimageflow.io import read_nifti, write_nifti

volume, affine, header = read_nifti("data/scan.nii.gz", dtype=None, return_header=True)
write_nifti(volume, affine, "outputs/scan-copy.nii.gz", header=header)
```

## DICOM series

`read_dicom_series` returns a SimpleITK image. If multiple series exist in the
directory, pass `series_id`.

```python
from medimageflow.io import read_dicom_series

image = read_dicom_series("data/dicom_series", series_id="1.2.840...")
```

`DicomSeriesReader` is the dataset reader for DICOM directories. It materializes
the SimpleITK image with `sitk.GetArrayFromImage(...)`, which uses SimpleITK
array order, typically `(Z, Y, X)`.

## Convert DICOM to NIfTI

Use `dicom_series_to_nifti` for SimpleITK-backed conversion directly to disk.

```python
from medimageflow.io import dicom_series_to_nifti

dicom_series_to_nifti("data/dicom_series", "outputs/scan.nii.gz")
```

Use `convert_dicom_to_nifti` for strict pydicom/nibabel conversion that returns
an in-memory NIfTI image and ordered pydicom datasets.

```python
from medimageflow.io import convert_dicom_to_nifti

nifti_image, ordered_datasets = convert_dicom_to_nifti(
    "data/dicom_series",
    series_uid="1.2.840...",
    z_spacing="position",
)
```

For monochrome images, the native backend applies the DICOM modality LUT or
rescale slope and intercept. It checks the series for a consistent reference
frame and derives slice spacing from the measured center positions. For a
single slice, it uses positive `SpacingBetweenSlices` when available, falling
back to `SliceThickness`. Explicit `z_spacing="slice_thickness"` requires the
nominal thickness to agree with the measured spacing in a multi-slice series.
This matters for acquisitions with gaps or overlapping slices.

The strict converter rejects identifiable Siemens mosaics, enhanced or
multi-frame objects, RT Dose, palette and other colour images, and irregular,
duplicated or shifted slice positions. RT Dose requires a dose-aware reader
that interprets the dose grid scaling and units.

Set `backend="dcm2niix"` to delegate conversion to an installed `dcm2niix`
executable:

```python
nifti_image, ordered_datasets = convert_dicom_to_nifti(
    "data/dicom_series",
    backend="dcm2niix",
)
```

With this backend, `ordered_datasets` is empty because dcm2niix does not expose
pydicom objects.

## Axis order

Be explicit when mixing formats:

- `read_nifti` returns nibabel data in NIfTI array order.
- `read_dicom_series` returns a SimpleITK image.
- `DicomSeriesReader` returns `sitk.GetArrayFromImage(...)` arrays in SimpleITK
  order.
