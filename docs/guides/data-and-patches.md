# Datasets and patch sampling

Use this guide when you need to organize cases, read image arrays, or extract
aligned patches.

## Build samples from records

`Sample.from_mapping` converts one CSV, JSON, or database record into a sample.
The mapping keys are output names and the mapping values are record fields.

```python
from medimageflow.data import Sample

sample = Sample.from_mapping(
    record,
    paths={"ct": "ct_path", "label": "label_path"},
    features={"age": "patient_age"},
    id="patient_id",
    metadata=("site",),
    base_dir="data",
)
```

## Use CSV or directory sources

CSV paths are lazy: rows are converted to `Sample` objects when indexed.
Relative image paths are resolved from the CSV file's directory unless
`base_dir` is supplied. Empty or whitespace-only path fields raise an error.
When you select an ID column, every row must have a nonblank, unique ID.

```python
from medimageflow.data import CSVSampleSource, DirectorySampleSource

csv_source = CSVSampleSource(
    "data/samples.csv",
    paths={"ct": "ct_path", "label": "label_path"},
    features=("age",),
    id="patient_id",
)

directory_source = DirectorySampleSource(
    "data/cases",
    paths={"ct": "{id}/ct.nii.gz", "label": "{id}/label.nii.gz"},
)
```

Directory patterns must be relative and contain exactly one `{id}` placeholder.
Missing modalities and duplicate matches are rejected during discovery.

## Apply image transforms

Use field transforms when each array can be processed independently.

```python
from medimageflow.data import MedicalImageDataset
from medimageflow.transforms import MinMaxNormalize, ZScoreNormalize

dataset = MedicalImageDataset(
    [sample],
    image_field_transforms={
        "ct": MinMaxNormalize(minimum=-1000, maximum=1000),
        "mri": ZScoreNormalize(nonzero=True),
    },
)
```

Use `image_transform` or `patch_transform` for custom operations on the whole
sample dictionary. For built-in synchronized affine transforms, see
[Spatial augmentation](#spatial-augmentation).

## Extract multimodal patches

All `patch_keys` must have the same spatial shape after any whole-image
transforms.

```python
from medimageflow.data import PatchDataset, RandomPatchSampler

dataset = PatchDataset(
    [sample],
    sampler=RandomPatchSampler((64, 64, 32), seed=42),
    spatial_dims=3,
    patch_keys=("ct", "mri", "label"),
    reference_key="ct",
    center_mask_key=None,
)
```

The returned item includes `patch_center`, `patch_location`, and `image_index`.
These names are reserved in patch datasets. The additional output name
`patch_to_source_affine` is reserved when provided by the spatial mode.
Patch locations may be negative when padding is needed.

### Verify physical alignment

Set `validate_geometry=True` on `PatchDataset` to compare source grids before
image transforms. The check covers each selected image and the center mask,
including a mask used only to choose centers. The reader must supply matching
spatial shapes and voxel-to-RAS transforms in millimetres. Corresponding grid
corners must agree within 0.001 mm. A singleton axis is checked using one
voxel step so its spacing and orientation can still be compared.

```python
dataset = PatchDataset(
    [sample],
    sampler=RandomPatchSampler(32),
    spatial_dims=3,
    patch_keys=("ct", "label"),
    validate_geometry=True,
)
```

NIfTI inputs require a defined sform or qform, declared spatial units, and
leading spatial axes. DICOM series are checked in SimpleITK's returned
`(Z, Y, X)` array order. The check compares the grid reported by each reader.
It raises an error for grids that require an axis permutation or resampling.
For custom formats, implement the optional `GeometryReader.read_with_geometry`
method to return the array and its 4-by-4 voxel-to-RAS-mm affine. The built-in
`.npy` reader has no physical coordinates and raises an error in this mode.

The default checks transformed array sizes during patch extraction. In either
mode, a transform that crops, reorients, or creates image fields is responsible
for maintaining their alignment.

## Spatial augmentation

Install `medimageflow[imaging]` for the SciPy interpolation backend. The
following example uses a CT image, a categorical segmentation and a binary
ROI that already share a grid. The sampler chooses the patch center. The
affine transform supplies one spatial mapping shared by the fields. Both
modes draw the same axis flips, rotation, translation and isotropic scale for a given
sample and spatial seed. SciPy's `Rotation.from_euler` constructs the
rotation. NumPy inverts the combined forward transform, and both modes use
`scipy.ndimage.affine_transform` for interpolation.

```python
from medimageflow.data import AffinePatchTransform, PatchDataset, RandomPatchSampler

dataset = PatchDataset(
    [sample],
    sampler=RandomPatchSampler((64, 64, 32), seed=42),
    spatial_dims=3,
    patch_keys=("ct", "label", "roi"),
    reference_key="ct",
    center_mask_key="roi",
    spatial_mode="volume_first",  # use "patch_grid" to resample only the patch
    spatial_transform=AffinePatchTransform(
        rotation_degrees=(0, 0, 10),
        translation=(2, 2, 0),
        scale_range=(0.95, 1.05),
        flip_probability=(0.5, 0, 0),
    ),
    spatial_seed=123,
    interpolation={"ct": "linear", "label": "nearest", "roi": "nearest"},
    padding_mode="constant",
    padding_value={"ct": -1000, "label": 0, "roi": 0},
)
patch = dataset[0]
```

| `spatial_mode` | Order of operations | ROI and coordinates |
| --- | --- | --- |
| `"volume_first"` (default) | Resample selected fields about the volume center, then choose a patch center and crop. | A random ROI-based sampler uses the transformed mask. Center and location refer to the augmented grid. |
| `"patch_grid"` | Choose a center, transform the output patch grid about the selected center, then interpolate the source images at the mapped coordinates. | A random ROI-based sampler uses the input mask. Center and location describe the nominal crop on the input grid. Translation can move the sampled content away from that center. |

The two modes can select different tissue even with identical seeds. For
example, a rotation of the full volume can move an edge ROI outside the output
field of view. If the transformed ROI is empty, `RandomPatchSampler` raises
an error. In `patch_grid` mode that ROI is still available for center selection.

Whole-image transforms run before either operation. Patch transforms run after
it. In `patch_grid` mode, output samples can draw from anywhere in the full
input. This preserves context around the nominal patch boundaries. The
interpolation cost scales with the output patch size plus any Gaussian blur
context. Both modes load complete
source arrays for each access, and `volume_first` also resamples the full
selected volumes when augmentation is enabled.

### Parameters and interpolation

- `flip_probability` is a probability per spatial array axis. A scalar gives
  every axis the same probability. Axes are drawn independently. A flip acts
  before rotation around the mode's pivot, with the same mapping for images,
  masks and labels. Array axes depend on the reader and image orientation.
  For tasks with left/right class IDs, select an appropriate axis and remap
  those IDs explicitly if a reflection changes their meaning.
- `rotation_degrees` sets the maximum absolute rotation. Use a scalar in 2D.
  In 3D a scalar provides the bound for all three axes, and a tuple sets the
  bound for rotation around each array axis. Forward rotations are applied
  around axes 0, 1, then 2.
- `translation` sets the maximum absolute shift in voxels along each spatial
  axis. `scale_range` is a pair of positive factors from which one isotropic
  scale is sampled. A scale above one enlarges structures. Translation is
  applied after rotation and scaling. Angles and shifts are sampled uniformly
  on symmetric intervals.
- Set both `spatial_seed` and the random sampler's `seed` for repeatable
  affine parameters and centers at a given sample index. Leaving either seed
  unset allows its draw to vary between accesses. The two seeds govern
  independent draws.
- Use `"linear"` for continuous intensities and `"nearest"` for categorical
  labels. Nearest-neighbor sampling preserves label values and dtype. Linear
  interpolation of integers produces floating-point intensities. Explicitly
  map custom segmentation field names to `"nearest"`. The default uses nearest
  neighbors for `label`, `roi` and the configured center mask, and linear
  interpolation for other fields. Interpolation preserves IDs as supplied by
  the reader. For NIfTI labels too large for exact float32 representation,
  use a reader that calls `read_nifti(path, dtype=None)`.
- Spatial resampling supports `constant`, `edge`, `reflect`, `symmetric`
  and `wrap` boundaries. Choose padding values appropriate for each field,
  particularly the CT background and label background.

All distances are in voxel indices after any whole-image transforms. An affine
rotation across 1 mm and 5 mm axes is generally not a rigid rotation in mm.
A physically rigid augmentation requires composing the transform with image
geometry, or first preparing the aligned modalities on a common isotropic grid.
`validate_geometry=True` checks source alignment independently of augmentation.

### Locate patch voxels in the input

`patch_center` and `patch_location` describe the selected center and nominal
crop start in the mode's grid. To recover the source position of a
transformed patch voxel, apply `patch_to_source_affine` to its local spatial
indices, in array-axis order. Integer indices refer to voxel centers. For
example, the following maps the first output voxel center into the input array
coordinate system before applying a boundary rule.

```python
import numpy as np

source_index = (patch["patch_to_source_affine"] @ np.array([0, 0, 0, 1]))[:3]
```

The result is a continuous index in the array passed to spatial augmentation.
For a position in millimetres, apply that array's voxel-to-world affine.
The mapping describes the patch before user-supplied `patch_transform` and
`patch_field_transforms`. A subsequent geometry change must update the mapping
if it will be used downstream. The default crop-only path keeps its original
output keys. In `patch_grid` mode without a spatial transform, the mapping is
the translation from local patch indices to source indices.

## Intensity augmentation

Use `IntensityAugmentation` with either spatial mode. Set `intensity_keys`
to the image fields that should receive it, for example `("mri",)`. These
fields must be among the requested patches. The dataset protects `label`,
`roi` and the configured center mask. Leave custom segmentation fields out
of `intensity_keys`. A spatial flip still moves all selected fields together.

Install the preferred intensity backends with `pip install "medimageflow[augmentation]"`
or `pip install -e ".[augmentation]"` from a checkout. Both sampling modes
select the same operator for each effect.

| Processing order | Parameter and units | Effect |
| --- | --- | --- |
| 1. MRI bias field | `bias_strength`, maximum absolute log gain | Multiply by a smooth gain drawn with MONAI `RandBiasField(degree=2)`. Its log gain has degree at most two per axis on the normalized full output grid. |
| 2. Gaussian blur | `blur_sigma`, standard deviation in voxels | Apply SciPy's Gaussian filter independently to each channel with a kernel truncated at four standard deviations. |
| 3. Linear contrast | `contrast_range` (factor) and `contrast_pivot` (intensity units) | MONAI `ScaleIntensityRange` scales around the specified pivot with clipping disabled, giving `pivot + factor * (x - pivot)` on every crop. |
| 4. Gamma | `gamma_range`, positive exponent | TorchIO Gamma's `power` kernel applies a sign-preserving power. With a fixed `intensity_range=(lo, hi)`, the adapter clips and normalizes to [0, 1] before invoking the kernel, then restores the intensity scale. |
| 5. Gaussian noise | `noise_std`, standard deviation in input intensity units | Add independent zero-mean normal samples for each channel and voxel. |

All effects default to identity. Give an effect a scalar for a fixed value
or a pair for a uniform draw. Each effect has its own activation probability,
for example `blur_probability=0.25` or `noise_probability=0.5`. Active effects
produce floating-point intensities. NumPy generates the Gaussian noise.

For bias, MONAI generates gain samples at three nodes per axis, nine in 2D
or 27 in 3D. Those nodes determine the full log field. SciPy quadratic
interpolation evaluates that field at the global coordinates needed for the
current region. The patch cost scales with the patch and its blur margin.
Tests compare this reconstruction with the native MONAI transform run on
the full image. [MONAI intensity transforms](https://github.com/Project-MONAI/MONAI/blob/1.5.1/monai/transforms/intensity/array.py)

Backends are loaded on demand. Gamma falls back to the existing NumPy
implementation when TorchIO is absent. Contrast does so when MONAI is absent,
and bias does so when MONAI or SciPy is absent. NumPy also handles Gamma and
contrast on floating-point types wider than 64 bits. The original NumPy and
MONAI bias models draw different coefficients for a given seed. For exact
experiment replay, record the backend packages and their versions along with
the seeds.

`intensity_seed` fixes a draw for each dataset index and field name. Channels
of a field share scalar parameters and a bias field. Each channel has its own
noise realization. For the same draw, overlapping output coordinates receive
identical gain and noise. Noise is generated in spatial tiles as needed, so
even a very small patch incurs the cost of generating the tiles it intersects.
Different patch centers can still map a shared output coordinate to different
anatomy when using a patch-centered spatial transform.

In `volume_first` the effects run on the spatially augmented full image before
cropping. In `patch_grid` the blur reads an extra kernel radius on all sides
of the patch and discards this margin after filtering. With a nonidentity
affine it maps the entire expanded grid into the source, including valid
tissue mapped from beyond the nominal output boundary. Source interpolation
uses the field's configured padding. Bias holds its edge gain past the nominal
canvas, while noise uses the extended output coordinates. For a plain crop, blur reflects at the
true image edge and padding is applied to the filtered result. Crossing an
edge with a statistical padding mode such as `median` requires processing the
full intensity field for that crop.

## ROI center sampling

Add a binary mask to the sample and set `center_mask_key`.

```python
dataset = PatchDataset(
    [sample],
    sampler=RandomPatchSampler((64, 64, 32), seed=42),
    spatial_dims=3,
    patch_keys=("ct", "mri", "label"),
    reference_key="ct",
    center_mask_key="roi",
)
```

The ROI must be binary and match the spatial shape exactly. When you name a
mask explicitly, every item must contain that field. Omitting the option uses
a field named `roi` when available. Set `center_mask_key=None` to disable it.

## Channels and preserved axes

`spatial_dims` must be 2 or 3. Arrays may be channel-free or may have one
channel axis. Configure channel layout globally or per field:

```python
dataset = PatchDataset(
    [sample],
    sampler=RandomPatchSampler((64, 64), seed=42),
    spatial_dims=2,
    channel_axis=0,
    channel_axes={"label": None},
)
```

Set a patch-size axis to `None` to preserve the full source extent on that axis:

```python
sampler = RandomPatchSampler((96, 96, None), seed=42)
```

If preserved axes have different lengths across samples, default PyTorch
collation cannot stack them into a batch.

## Padding

Out-of-bounds patches use the original image boundaries for `numpy.pad` modes
such as `reflect` and `wrap`, even when the patch lies entirely outside the
image. Modes and constant values can be configured globally or by field.

```python
dataset = PatchDataset(
    [sample],
    sampler=RandomPatchSampler((96, 96, 64), seed=42),
    spatial_dims=3,
    padding_mode={"ct": "constant", "mri": "reflect", "label": "constant"},
    padding_value={"ct": -1000, "label": 0},
)
```
