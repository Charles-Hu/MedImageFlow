# Core concepts

## Sample

`Sample` is the case-level record. It contains a mapping of image names to paths,
optional trainable `features`, an optional `id`, and optional `metadata`.
MedImageFlow reads image paths only when a dataset item is requested.

Reserved image names are `id`, `metadata`, `features`, and `__timing__`.
`PatchDataset` also reserves `patch_center`, `patch_location` and `image_index`.
It reserves `patch_to_source_affine` in `patch_grid` mode and whenever a
spatial transform is provided.

## SampleSource

A `SampleSource` is any indexable object with `__len__` and `__getitem__` that
returns `Sample` objects. Built-in implementations include:

- `MappingSampleSource` for record sequences.
- `CSVSampleSource` for CSV files.
- `DirectorySampleSource` for matching explicit `{id}` path patterns.

`MedicalImageDataset.from_csv(...)` and
`MedicalImageDataset.from_directory(...)` are convenience constructors around
these sources.

## Feature

`features` are non-image values that should participate in training or
inference. Numeric scalars are converted to one-element NumPy arrays, so default
PyTorch collation produces shapes such as `(batch_size, 1)`.

Use `metadata` for values that only identify or describe a case and should not
be treated as training features.

## Dataset

`MedicalImageDataset` reads every path in a sample and returns a dictionary
containing `id`, `metadata`, `features`, and loaded image arrays.

`PatchDataset` extends the whole-image dataset by selecting one patch center and
sampling all selected `patch_keys` with the same geometry.

## Reader

A reader implements `supports(path)` and `read(path)`. Custom readers are
checked before built-in readers. Built-ins support:

- `.npy` files through `NumpyReader`.
- `.nii` and `.nii.gz` through `NiftiReader`.
- DICOM series directories through `DicomSeriesReader`.

Use `medimageflow.io` to access arrays and spatial metadata directly.
`PatchDataset(validate_geometry=True)` uses readers with geometry support to
verify that selected images share a voxel grid before applying transforms.

## Sampler

A patch sampler returns integer voxel centers. `RandomPatchSampler` can sample
globally or from a binary ROI. `GridPatchSampler` returns deterministic
in-bounds grid centers and ignores ROI masks.

`PatchDataset` currently consumes one center per dataset item.

## Transform

Sample transforms receive and return the complete item dictionary. Field
transforms receive one image array and must return `numpy.ndarray`.

Processing order in `PatchDataset` is:

1. Read paths.
2. Apply feature transforms.
3. Apply shared whole-image transform.
4. Apply image field transforms.
5. With `spatial_mode="volume_first"`, apply the configured spatial transform
   to the selected volumes and center mask, apply intensity effects to the
   named image fields, then select a center and crop.
   With `spatial_mode="patch_grid"`, select the center in the input first and
   sample the transformed output patch directly from the selected volumes.
   Include any blur context for the intensity fields, apply the same effects,
   and trim the context before returning the patch.
6. Apply shared patch transform.
7. Apply patch field transforms.

A spatial transform supplies one affine draw per item for all selected fields.
Its inverse maps output coordinates into the source arrays for interpolation.
`patch_to_source_affine`, when returned, maps a local patch voxel index to a
voxel index after the whole-image transforms and before spatial augmentation.
See [Spatial augmentation](guides/data-and-patches.md#spatial-augmentation).
