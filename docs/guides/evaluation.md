# Evaluation metrics

Install the `imaging` extra before using metrics backed by SimpleITK,
scikit-image, MedPy, or SciPy.

```bash
python -m pip install "medimageflow[imaging]"
```

## Metric groups

| Category | Metrics |
| --- | --- |
| Segmentation and boundary | `dice`, `jaccard`/`iou`, `hd95`, `assd`, `sensitivity`, `specificity`, `precision`, `ravd` |
| Image similarity and error | `ssim`, `psnr`, `mae`, `mse`, `nrmse`, `nmi`, `gcc`, `ncc`, `gradient_mae` |
| Deformation quality | `negative_jacobian_percentage_from_grid`, `negative_jacobian_percentage_from_displacement`, `deformation_smoothness`, `deformation_magnitude` |

All pair metrics accept NumPy-compatible prediction and target arrays. Pair
metrics also accept an optional boolean `mask`. For a multiclass segmentation,
select the same foreground class for overlap and surface distances. Supply
`voxelspacing` in array-axis order, in millimetres for distances in mm.
Masked SSIM averages local scores whose window centers fall inside the ROI
and the image's valid interior. Each window can use neighbors outside the ROI.

```python
from medimageflow.metrics import dice, hd95, ssim

dice_score = dice(prediction_label, target_label, label=1, mask=roi)
surface_distance = hd95(
    prediction_label == 1,
    target_label == 1,
    voxelspacing=(1.0, 1.0, 2.5),
    mask=roi,
)
structural_similarity = ssim(
    prediction_image,
    target_image,
    data_range=1.0,
    mask=roi,
)
```

## Aggregate metrics

`aggregate_metrics` evaluates one or more metrics over one pair, one-to-many,
many-to-one, or two equal-length lists. It returns per-pair values plus overall
population mean and standard deviation.

```python
from medimageflow.metrics import aggregate_metrics

summary = aggregate_metrics(
    [prediction == 1 for prediction in predictions],
    [target == 1 for target in targets],
    ["dice", "hd95"],
    case_metric_kwargs=[{"hd95": {"voxelspacing": spacing}} for spacing in case_spacings],
)

print(summary["pairs"])
print(summary["mean"])
print(summary["std"])
```

Rectangular predictions use `[patient][model]` layout and produce additional
patient-level and model-level summaries. Supply one `case_metric_kwargs` entry
per patient row to share that patient's spacing and ROI across models. For a
flat list, supply one entry per evaluated pair. Individual arguments in these
entries override the corresponding shared `metric_kwargs`.

With `paired_t_test=True`, comparisons of models use patients as the sampling
units. Inference assumes independent units and approximately normal paired
differences. Comparisons of patients across models require a study design where
the models themselves are independent sampling units. Fixed benchmark models
or correlated checkpoints generally do not satisfy this assumption. All reported
p-values are unadjusted for multiple comparisons.

## Deformation metrics

Deformation metrics take batched arrays. The spatial axes are `(H,W)` or
`(D,H,W)` and the components are `(x,y)` or `(x,y,z)` in increasing
column, row and depth order. Set `component_axis=1` for `(N,C,...)` or
`component_axis=-1` for `(N,...,C)`. If omitted, the axis is inferred when
only one of those axes has the component count.

- `negative_jacobian_percentage_from_grid` expects a normalized coordinate grid
  in `[-1, 1]`.
- `negative_jacobian_percentage_from_displacement` expects a displacement field
  in voxel units and evaluates `phi(x) = x + u(x)`.
  Both Jacobian metrics count strictly negative forward-difference determinants
  on the interior cells. A zero percentage alone cannot establish invertibility
  across every point of an interpolated cell.
- `deformation_smoothness` and `deformation_magnitude` report field regularity
  statistics.

Use `aggregate_single_input_metrics` for metrics that accept only one input.
