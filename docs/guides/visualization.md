# Visualization

Install the `visualization` extra before using Matplotlib-backed helpers.

```bash
python -m pip install "medimageflow[visualization]"
```

## Central slices and MIP

`visualization` displays a 2D grayscale/RGB image or the three central slices of
a 3D volume. `mip_visualization` displays maximum-intensity projections along
the three spatial axes.

```python
from medimageflow import mip_visualization, visualization

figure, axes = visualization(volume, spacing=(2.5, 0.8, 0.8), show=False)
figure, axes = mip_visualization(volume, spacing=(2.5, 0.8, 0.8), show=False)
```

Supported layouts include `(H, W)`, `(H, W, 3/4)`, `(D, H, W)`, and
`(D, H, W, 3/4)`. RGB/RGBA data must be channels-last. For a three-dimensional array ending
in 3 or 4, specify `spatial_dims=2` for color or `spatial_dims=3` for a
scalar volume. Spacing of the corresponding length also resolves the layout.

With array and spacing alone, titles identify array axes. Pass the voxel-to-RAS
affine from `read_nifti` as `affine=affine` for anatomical plane titles and
spacing. These are native acquisition planes. Rotated planes are marked
`Oblique`; sheared grids require resampling before physical display. Plot
coordinates are distances along the displayed axes, with the first voxel center
at zero. The figure does not reorient volumes into a standard viewing convention.

## Registration fields

`registration_field_visualization` draws deformed grids for 2D or 3D
displacement fields.

```python
from medimageflow import registration_field_visualization

figure, axes = registration_field_visualization(
    field,
    spacing=(2.5, 0.8, 0.8),
    slice_indices=(20, 64, 64),
    show=False,
)
```

By default the function expects component-first fields such as `(2, H, W)` or
`(3, D, H, W)`. Use `component_axis=-1` for component-last arrays.


For displacement fields used by the evaluation metrics, remove the batch
dimension and pass `component_order="xyz"`. A positive x displacement then
moves along increasing columns on an `(H, W)` array. The default
`component_order="array"` preserves the existing row/column order. Both
options use voxel units. For 3D grids, `affine` has the same meaning as for
central slices.
