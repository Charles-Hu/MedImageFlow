# Current limitations

MedImageFlow is an early-stage research toolkit. These limits are intentional
or currently unresolved.

- Multimodal inputs must already share a registered voxel grid. Spatial
  augmentation applies a shared transform to those inputs. Set
  `validate_geometry=True` to verify source grids when all selected readers
  supply geometry. Spatial transforms remain responsible for preserving alignment.
- `PatchDataset` reads complete images in both spatial modes. In `patch_grid`
  mode, Gaussian blur adds a margin of about four standard deviations to each
  side of the patch. A large kernel or patch can approach full-volume cost.
  With crop-only statistical padding (for example `median`), an out-of-bounds
  intensity patch can require the whole field. Storage-level lazy patch I/O
  and caching are not implemented.
- `PatchDataset` returns one patch per sample access. It does not yet expand one
  source image into multiple patches inside the dataset length.
- `RandomPatchSampler(seed=None)` draws new random centers on each access. A
  fixed seed makes the same sample index deterministic across epochs; there is
  no `set_epoch()` API yet for reproducible epoch-varying centers.
- ROI sampling is implemented by `RandomPatchSampler`. `GridPatchSampler`
  accepts the sampler protocol arguments but ignores ROI masks.
- Each image array may have at most one channel axis.
- Dataset items contain arrays. Use lower-level I/O functions when
  affine, spacing, origin, or direction metadata is required.
- DICOM conversion is deliberately conservative. The strict converter rejects
  enhanced multi-frame DICOM, colour images, irregular geometry, duplicate or
  ambiguous slice locations, and in-plane slice displacement.
- Built-in affine augmentation works in array-axis voxel coordinates. On
  anisotropic volumes, a voxel-space rotation across unequal spacings can
  distort physical lengths and angles. For a prescribed rotation in patient
  space, use a transform that incorporates the voxel-to-world affine or
  first resample the inputs to a suitable isotropic grid.
