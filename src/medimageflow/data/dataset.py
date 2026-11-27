"""Path-first whole-image and patch-based datasets."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from itertools import product
from numbers import Number
from pathlib import Path
from time import perf_counter
from typing import Any, Protocol, Union

import numpy as np
from numpy.typing import ArrayLike, NDArray

from medimageflow.data.intensity import IntensityAugmentation, IntensityPlan
from medimageflow.data.patch import (
    PatchSampler,
    extract_centered_patch,
    full_patch_axes,
    get_spatial_shape,
    patch_start,
    resolve_patch_size,
    spatial_axes,
)
from medimageflow.data.readers import ImageReader, ReaderRegistry
from medimageflow.data.spatial import SpatialTransform, resample_spatial, validate_affine_padding

SampleDict = dict[str, Any]
Transform = Callable[[SampleDict], SampleDict]
ArrayTransform = Callable[[NDArray[Any]], NDArray[Any]]
FeatureTransform = Callable[[Any], Any]
FieldSelection = Union[Sequence[str], Mapping[str, str]]
TIMING_KEY = "__timing__"


def _translation(offset: ArrayLike) -> NDArray[np.float64]:
    """Homogeneous translation in spatial array-axis order, in voxels."""
    vector = np.asarray(offset, dtype=np.float64)
    matrix = np.eye(vector.size + 1)
    matrix[:-1, -1] = vector
    return matrix


@dataclass(frozen=True)
class _AxisRegion:
    """A contiguous input interval with halo and the patch entries it supplies."""

    start: int
    stop: int
    patch_indices: NDArray[np.intp]
    input_indices: NDArray[np.intp]


def _intensity_regions(
    start: int, size: int, bound: int, halo: int, padding: str
) -> list[_AxisRegion]:
    """Localize a padded patch axis to the finite, pre-padding output grid."""
    if bound <= 0:
        raise ValueError("Intensity augmentation requires nonempty spatial axes")
    positions = np.arange(size, dtype=np.intp)
    coordinates = start + positions
    if start < 0 or start + size > bound:
        if padding == "constant":
            inside = (coordinates >= 0) & (coordinates < bound)
            coordinates, positions = coordinates[inside], positions[inside]
        elif padding == "edge" or (padding == "reflect" and bound == 1):
            coordinates = np.clip(coordinates, 0, bound - 1)
        elif padding == "wrap":
            coordinates %= bound
        elif padding in ("reflect", "symmetric"):
            period = 2 * (bound - 1) if padding == "reflect" else 2 * bound
            phase = coordinates % period
            coordinates = np.minimum(phase, period - int(padding == "symmetric") - phase)
    if not len(coordinates):
        return []
    # Wrapping can join disjoint ends of a very long axis. Avoid interpolating
    # the gap when neither end's Gaussian support needs its interior.
    unique = np.unique(coordinates)
    gaps = np.flatnonzero(np.diff(unique) > 2 * halo + 1) + 1
    regions = []
    for run in np.split(unique, gaps):
        first = int(run[0])
        last = int(run[-1])
        lo = max(first - halo, 0)
        hi = min(last + halo + 1, bound)
        selected = (coordinates >= first) & (coordinates <= last)
        regions.append(_AxisRegion(lo, hi, positions[selected], coordinates[selected] - lo))
    return regions


class _DefaultMask(Enum):
    OPTIONAL_ROI = "roi"


def _field_mapping(selection: FieldSelection | None) -> dict[str, str]:
    """Normalize a field-name sequence or output-to-input mapping."""
    if selection is None:
        return {}
    if isinstance(selection, Mapping):
        return dict(selection)
    if isinstance(selection, str):
        raise TypeError("field selection must be a sequence or mapping, not a string")
    return {name: name for name in selection}


@dataclass(frozen=True)
class Sample:
    """Paths for any number of named, spatially aligned medical images.

    Names such as ``ct``, ``mri``, ``label``, and ``roi`` have no intrinsic
    special meaning except when selected by dataset configuration.
    """

    paths: Mapping[str, str | Path]
    features: Mapping[str, Any] = field(default_factory=dict)
    id: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def from_mapping(
        cls,
        record: Mapping[str, Any],
        *,
        paths: Mapping[str, str],
        features: FieldSelection | None = None,
        id: str | None = None,
        metadata: FieldSelection | None = None,
        base_dir: str | Path | None = None,
    ) -> Sample:
        """Build a sample by selecting fields from one record.

        Mapping arguments use ``{output_name: record_field}``. A sequence used
        for ``features`` or ``metadata`` preserves the record field names.

        Args:
            record: Source record, such as a CSV row or database result.
            paths: Sample path names mapped to fields in ``record``.
            features: Feature fields to select and optionally rename.
            id: Record field used as the sample identifier.
            metadata: Metadata fields to select and optionally rename.
            base_dir: Directory prepended to relative paths.

        Returns:
            A sample containing the selected record values.

        Raises:
            KeyError: If a selected field is absent from ``record``.
            TypeError: If a selected path is not a string or ``Path``.
        """

        def select(selection: FieldSelection | None) -> dict[str, Any]:
            output: dict[str, Any] = {}
            for output_name, record_field in _field_mapping(selection).items():
                if record_field not in record:
                    raise KeyError(f"Record field {record_field!r} is missing")
                output[output_name] = record[record_field]
            return output

        if not paths:
            raise ValueError("paths must contain at least one field mapping")
        selected_paths: dict[str, Path] = {}
        root = Path(base_dir) if base_dir is not None else None
        for output_name, record_field in paths.items():
            if record_field not in record:
                raise KeyError(f"Record path field {record_field!r} is missing")
            value = record[record_field]
            if not isinstance(value, (str, Path)):
                raise TypeError(f"Record path field {record_field!r} must be str or Path")
            if isinstance(value, str) and not value.strip():
                raise ValueError(f"Record path field {record_field!r} is blank")
            path = Path(value)
            selected_paths[output_name] = root / path if root and not path.is_absolute() else path

        identifier = None
        if id is not None:
            if id not in record:
                raise KeyError(f"Record ID field {id!r} is missing")
            if record[id] is None or not str(record[id]).strip():
                raise ValueError(f"Record ID field {id!r} is blank")
            identifier = str(record[id])
        return cls(
            paths=selected_paths,
            features=select(features),
            id=identifier,
            metadata=select(metadata),
        )


class SampleSource(Protocol):
    """Indexable source that returns samples on demand."""

    def __len__(self) -> int:
        """Return the number of available samples."""
        ...

    def __getitem__(self, index: int) -> Sample:
        """Return the sample at ``index``."""
        ...


class MedicalImageDataset:
    """Whole-image dataset with shared and per-field processing hooks."""

    _reserved_keys = frozenset({"id", "metadata", "features", TIMING_KEY})

    def __init__(
        self,
        samples: Sequence[Sample] | SampleSource,
        *,
        readers: Sequence[ImageReader] = (),
        image_transform: Transform | None = None,
        image_field_transforms: Mapping[str, ArrayTransform] | None = None,
        feature_transforms: Mapping[str, FeatureTransform] | None = None,
        timing: bool = False,
    ) -> None:
        """Initialize a path-based whole-image dataset.

        Args:
            samples: Samples containing image paths and non-image features.
            readers: Custom readers checked before the built-in readers.
            image_transform: Transform applied to the complete sample dictionary.
            image_field_transforms: Per-image transforms keyed by image name.
            feature_transforms: Per-feature transforms keyed by feature name.
            timing: Whether to collect per-sample stage timings.
        """
        self.samples = samples
        self.readers = ReaderRegistry(readers)
        self.image_transform = image_transform
        self.image_field_transforms = dict(image_field_transforms or {})
        self.feature_transforms = dict(feature_transforms or {})
        self.timing = timing

    @classmethod
    def from_csv(
        cls,
        csv_path: str | Path,
        *,
        paths: Mapping[str, str],
        features: FieldSelection | None = None,
        id: str | None = None,
        metadata: FieldSelection | None = None,
        base_dir: str | Path | None = None,
        encoding: str = "utf-8-sig",
        **dataset_options: Any,
    ) -> MedicalImageDataset:
        """Create a dataset backed by lazily converted CSV records."""
        from medimageflow.data.sources import CSVSampleSource

        source = CSVSampleSource(
            csv_path,
            paths=paths,
            features=features,
            id=id,
            metadata=metadata,
            base_dir=base_dir,
            encoding=encoding,
        )
        return cls(source, **dataset_options)

    @classmethod
    def from_directory(
        cls,
        root: str | Path,
        *,
        paths: Mapping[str, str],
        **dataset_options: Any,
    ) -> MedicalImageDataset:
        """Create a dataset by matching ``{id}`` path patterns below a root."""
        from medimageflow.data.sources import DirectorySampleSource

        return cls(DirectorySampleSource(root, paths=paths), **dataset_options)

    def enable_timing(self, enabled: bool = True) -> None:
        """Enable or disable per-sample stage timing metadata.

        Args:
            enabled: Whether timing collection should be enabled.
        """
        self.timing = enabled

    def __len__(self) -> int:
        """Return the number of samples.

        Returns:
            The dataset length.
        """
        return len(self.samples)

    def _load(self, index: int) -> SampleDict:
        """Read every image belonging to one sample.

        Args:
            index: Sample index.

        Returns:
            A dictionary containing loaded arrays, raw features, and metadata.

        Raises:
            ValueError: If no paths are supplied or an image name is reserved.
            FileNotFoundError: If an image path does not exist.
        """
        source = self.samples[index]
        values = dict(source.paths)
        if not values:
            raise ValueError("Sample must contain at least one image path")
        conflicts = self._reserved_keys.intersection(values)
        if conflicts:
            raise ValueError(f"Reserved image names are not allowed: {sorted(conflicts)}")
        if source.id is not None and not source.id.strip():
            raise ValueError("Sample ID is blank")
        item: SampleDict = {
            "id": str(index) if source.id is None else source.id,
            "metadata": dict(source.metadata),
            "features": dict(source.features),
        }
        item.update(self._read_images(values))
        return item

    def _read_images(self, paths: Mapping[str, str | Path]) -> SampleDict:
        return {key: self.readers.read(path) for key, path in paths.items()}

    @staticmethod
    def _apply_field_transforms(
        item: SampleDict, transforms: Mapping[str, ArrayTransform]
    ) -> SampleDict:
        """Apply independent transforms to named image arrays.

        Args:
            item: Sample dictionary containing image arrays.
            transforms: Array transforms keyed by image name.

        Returns:
            A shallow copy containing transformed arrays, or the original item
            when no transforms are configured.

        Raises:
            KeyError: If a transform references a missing image.
            TypeError: If a transform does not return a NumPy array.
        """
        if not transforms:
            return item
        output = dict(item)
        for key, transform in transforms.items():
            if key not in output:
                raise KeyError(f"No array named {key!r} is available for its field transform")
            result = transform(np.asarray(output[key]))
            if not isinstance(result, np.ndarray):
                raise TypeError(f"Field transform for {key!r} must return numpy.ndarray")
            output[key] = result
        return output

    @staticmethod
    def _make_batchable_feature(value: Any) -> Any:
        """Give numeric scalars a feature axis while preserving general values.

        Args:
            value: Feature value produced by an optional feature transform.

        Returns:
            A batch-friendly value. Numeric scalars become one-element arrays.
        """
        if isinstance(value, np.ndarray):
            return value.reshape(1) if value.ndim == 0 else value
        if isinstance(value, Number):
            return np.asarray([value])
        if isinstance(value, (list, tuple)):
            array = np.asarray(value)
            if array.dtype.kind in "biufc":
                return array
        return value

    def _prepare_features(self, features: Mapping[str, Any]) -> dict[str, Any]:
        """Transform and normalize all non-image features for collation.

        Args:
            features: Raw feature mapping from a sample.

        Returns:
            Prepared features keyed by their original names.

        Raises:
            KeyError: If a configured transform references a missing feature.
        """
        missing = tuple(key for key in self.feature_transforms if key not in features)
        if missing:
            raise KeyError(f"Feature transforms reference missing features: {missing}")
        output: dict[str, Any] = {}
        for key, value in features.items():
            transform = self.feature_transforms.get(key)
            result = transform(value) if transform else value
            output[key] = self._make_batchable_feature(result)
        return output

    def __getitem__(self, index: int) -> SampleDict:
        """Load and process one complete sample.

        Args:
            index: Sample index.

        Returns:
            The processed sample dictionary, optionally including timing data.
        """
        if index < 0:
            index += len(self)
            if index < 0:
                raise IndexError("Dataset index out of range")
        return self._get_item(index)

    def _get_item(self, index: int) -> SampleDict:
        started = perf_counter() if self.timing else 0.0
        item = self._load(index)
        read_time = perf_counter() - started if self.timing else 0.0
        feature_started = perf_counter() if self.timing else 0.0
        item["features"] = self._prepare_features(item["features"])
        feature_time = perf_counter() - feature_started if self.timing else 0.0
        started = perf_counter() if self.timing else 0.0
        if self.image_transform:
            item = self.image_transform(item)
        item = self._apply_field_transforms(item, self.image_field_transforms)
        if self.timing:
            item[TIMING_KEY] = {
                "data_read": read_time,
                "image_processing": perf_counter() - started,
                "feature_processing": feature_time,
                "patch_extraction": 0.0,
                "patch_processing": 0.0,
            }
        return item


class PatchDataset(MedicalImageDataset):
    """Synchronously crop any number of aligned 2D or 3D arrays.

    Processing order is full image read -> feature transforms -> shared image
    transform -> per-field image transforms -> spatial and intensity augmentation
    with patch extraction -> shared patch transform -> per-field patch transforms.
    """

    _patch_output_keys = frozenset({"patch_center", "patch_location", "image_index"})
    _reserved_keys = MedicalImageDataset._reserved_keys | _patch_output_keys

    def __init__(
        self,
        samples: Sequence[Sample] | SampleSource,
        sampler: PatchSampler,
        *,
        spatial_dims: int,
        channel_axis: int | None = None,
        readers: Sequence[ImageReader] = (),
        image_transform: Transform | None = None,
        image_field_transforms: Mapping[str, ArrayTransform] | None = None,
        feature_transforms: Mapping[str, FeatureTransform] | None = None,
        patch_transform: Transform | None = None,
        patch_field_transforms: Mapping[str, ArrayTransform] | None = None,
        patch_keys: Sequence[str] | None = None,
        reference_key: str | None = None,
        center_mask_key: str | None | _DefaultMask = _DefaultMask.OPTIONAL_ROI,
        channel_axes: Mapping[str, int | None] | None = None,
        padding_mode: str | Mapping[str, str] = "constant",
        padding_value: float | Mapping[str, float] = 0,
        validate_geometry: bool = False,
        spatial_mode: str = "volume_first",
        spatial_transform: SpatialTransform | None = None,
        interpolation: str | Mapping[str, str] = "linear",
        spatial_seed: int | None = None,
        intensity_augmentation: IntensityAugmentation | None = None,
        intensity_keys: Sequence[str] | None = None,
        intensity_seed: int | None = None,
        timing: bool = False,
    ) -> None:
        """Initialize a synchronized multimodal patch dataset.

        Args:
            samples: Samples containing aligned image paths and features.
            sampler: Strategy used to select one shared patch center.
            spatial_dims: Number of spatial dimensions; must be 2 or 3.
            channel_axis: Default channel axis for arrays with channels.
            readers: Custom image readers checked before built-in readers.
            image_transform: Shared whole-image sample transform.
            image_field_transforms: Independent whole-image array transforms.
            feature_transforms: Independent non-image feature transforms.
            patch_transform: Shared transform applied after patch extraction.
            patch_field_transforms: Independent transforms applied to patches.
            patch_keys: Image names to crop. All arrays are used when omitted.
            reference_key: Image name used to determine the spatial shape.
            center_mask_key: Required binary center mask when named. By default
                use "roi" when present. Set to None to disable mask sampling.
            channel_axes: Per-image channel-axis overrides.
            padding_mode: Global or per-image NumPy padding mode.
            padding_value: Global or per-image constant padding value.
            validate_geometry: Check the input voxel-to-world grids before transforms.
            spatial_mode: "volume_first" augments about the volume midpoint before
                selecting the center. "patch_grid" selects a source center first
                and resamples only the requested patch about that center.
            spatial_transform: Samples one local output-to-input voxel affine,
                shared by all selected fields. It runs after whole-image hooks.
            interpolation: Image interpolation ("nearest" or "linear"), or a
                per-field mapping. Labels and ROI masks default to nearest.
            spatial_seed: Fixed seed combined with the sample index, independent
                of worker order. None draws fresh randomness on each access.
            intensity_augmentation: Apply sampled intensity operations after
                spatial resampling and before patch-level hooks.
            intensity_keys: Named intensity images to augment. Required when
                intensity augmentation is enabled. Must be included in patch_keys.
            intensity_seed: Fixed seed for per-case, per-field intensity draws.
            timing: Whether to collect per-sample stage timings.

        Raises:
            ValueError: If ``spatial_dims`` is not 2 or 3.
        """
        if spatial_dims not in (2, 3):
            raise ValueError("spatial_dims must be 2 or 3")
        if spatial_mode not in ("volume_first", "patch_grid"):
            raise ValueError("spatial_mode must be 'volume_first' or 'patch_grid'")
        if spatial_seed is not None and (
            not isinstance(spatial_seed, (int, np.integer))
            or isinstance(spatial_seed, bool)
            or spatial_seed < 0
        ):
            raise ValueError("spatial_seed must be a nonnegative integer or None")
        methods = interpolation.values() if isinstance(interpolation, Mapping) else (interpolation,)
        if any(method not in ("linear", "nearest") for method in methods):
            raise ValueError("interpolation methods must be 'linear' or 'nearest'")
        super().__init__(
            samples,
            readers=readers,
            image_transform=image_transform,
            image_field_transforms=image_field_transforms,
            feature_transforms=feature_transforms,
            timing=timing,
        )
        self.sampler = sampler
        self.spatial_dims = spatial_dims
        self.channel_axis = channel_axis
        self.channel_axes = dict(channel_axes or {})
        self.patch_transform = patch_transform
        self.patch_field_transforms = dict(patch_field_transforms or {})
        if patch_keys is not None and (isinstance(patch_keys, str) or not patch_keys):
            raise ValueError("patch_keys must be a nonempty sequence of field names")
        self.patch_keys = tuple(patch_keys) if patch_keys is not None else None
        self.reference_key = reference_key
        self._require_mask = isinstance(center_mask_key, str)
        self.center_mask_key = (
            center_mask_key.value if isinstance(center_mask_key, _DefaultMask) else center_mask_key
        )
        self.validate_geometry = validate_geometry
        self.padding_mode = padding_mode
        self.padding_value = padding_value
        self.spatial_mode = spatial_mode
        self.spatial_transform = spatial_transform
        self.interpolation = (
            dict(interpolation) if isinstance(interpolation, Mapping) else interpolation
        )
        self.spatial_seed = spatial_seed
        if intensity_augmentation is not None:
            if not intensity_keys or isinstance(intensity_keys, str):
                raise ValueError("intensity_keys must explicitly name the intensity image fields")
            if any(not isinstance(key, str) or not key for key in intensity_keys):
                raise ValueError("intensity_keys must contain nonempty field names")
            if len(set(intensity_keys)) != len(intensity_keys):
                raise ValueError("intensity_keys contains duplicate field names")
            if any(key in ("label", "roi", self.center_mask_key) for key in intensity_keys):
                raise ValueError("intensity_keys must not include a label or center mask")
        elif intensity_keys is not None or intensity_seed is not None:
            raise ValueError("intensity_keys and intensity_seed require intensity_augmentation")
        if intensity_seed is not None and (
            not isinstance(intensity_seed, (int, np.integer))
            or isinstance(intensity_seed, bool)
            or intensity_seed < 0
        ):
            raise ValueError("intensity_seed must be a nonnegative integer or None")
        self.intensity_augmentation = intensity_augmentation
        self.intensity_keys = tuple(intensity_keys or ())
        self.intensity_seed = intensity_seed
        if spatial_mode == "patch_grid" or spatial_transform is not None:
            self._patch_output_keys = self._patch_output_keys | {"patch_to_source_affine"}
            self._reserved_keys = self._reserved_keys | {"patch_to_source_affine"}

    def _read_images(self, paths: Mapping[str, str | Path]) -> SampleDict:
        if not self.validate_geometry:
            return super()._read_images(paths)
        keys = set(paths if self.patch_keys is None else self.patch_keys)
        if self.center_mask_key is not None and (
            self._require_mask or self.center_mask_key in paths
        ):
            keys.add(self.center_mask_key)
        missing = keys.difference(paths)
        if missing:
            raise ValueError(f"Cannot verify source geometry for absent fields: {sorted(missing)}")
        images: SampleDict = {}
        reference_key = None
        reference_shape = None
        reference_corners = None
        for key, path in paths.items():
            if key not in keys:
                images[key] = self.readers.read(path)
                continue
            axis = self._axis_for(key)
            array, affine = self.readers.read_with_geometry(
                path, spatial_dims=self.spatial_dims, channel_axis=axis
            )
            shape = get_spatial_shape(array, self.spatial_dims, axis)
            if any(size == 0 for size in shape):
                raise ValueError(f"Field {key!r} has an empty spatial axis")
            # Check physical extent as well as origin; a singleton axis still
            # contributes its unit step to the spacing and orientation check.
            corners = np.asarray(list(product(*[(0, max(1, size - 1)) for size in shape])))
            world = corners @ affine[:3, :self.spatial_dims].T + affine[:3, 3]
            if reference_corners is None:
                reference_key, reference_shape, reference_corners = key, shape, world
            elif shape != reference_shape or np.any(
                np.linalg.norm(world - reference_corners, axis=1) > 1e-3
            ):
                raise ValueError(f"Physical grid mismatch between {reference_key!r} and {key!r}")
            images[key] = array
        return images

    def __len__(self) -> int:
        """Return the number of samples and therefore returned patches.

        Returns:
            The dataset length.
        """
        return len(self.samples)

    def _axis_for(self, key: str) -> int | None:
        """Resolve the channel axis for one image.

        Args:
            key: Image name.

        Returns:
            The image-specific channel axis or the dataset default.
        """
        return self.channel_axes.get(key, self.channel_axis)

    @staticmethod
    def _setting_for(key: str, setting: Any, default: Any) -> Any:
        """Resolve a global or per-image configuration value.

        Args:
            key: Image name.
            setting: Scalar setting or mapping keyed by image name.
            default: Fallback used when a mapping omits ``key``.

        Returns:
            The resolved setting.
        """
        return setting.get(key, default) if isinstance(setting, Mapping) else setting

    def _patch_fields(self, item: SampleDict) -> tuple[tuple[str, ...], tuple[int, ...]]:
        """Resolve crop fields and their shared spatial grid after image hooks."""
        available_keys = tuple(key for key, value in item.items() if isinstance(value, np.ndarray))
        patch_keys = self.patch_keys or available_keys
        if not patch_keys:
            raise ValueError("No arrays are available for patch extraction")
        missing = tuple(key for key in patch_keys if key not in item)
        if missing:
            raise KeyError(f"Patch arrays are missing: {missing}")

        reference_key = self.reference_key
        if reference_key is None:
            candidates = tuple(key for key in patch_keys if key != self.center_mask_key)
            if not candidates:
                raise ValueError("A non-mask reference array is required")
            reference_key = "image" if "image" in candidates else candidates[0]
        if reference_key not in patch_keys:
            raise ValueError(f"reference_key {reference_key!r} must be included in patch_keys")

        reference = np.asarray(item[reference_key])
        shape = get_spatial_shape(reference, self.spatial_dims, self._axis_for(reference_key))
        for key in patch_keys:
            field_shape = get_spatial_shape(
                np.asarray(item[key]), self.spatial_dims, self._axis_for(key)
            )
            if field_shape != shape:
                raise ValueError(
                    f"Array {key!r} has spatial shape {field_shape}, expected aligned shape {shape}"
                )
        return patch_keys, shape

    def _select_center(
        self, shape: tuple[int, ...], mask: NDArray[Any] | None, index: int
    ) -> tuple[int, ...]:
        centers = self.sampler.centers(
            shape,
            1,
            center_mask=mask,
            seed_offset=index,
        )
        try:
            center = next(iter(centers))
        except StopIteration as error:
            raise IndexError("Sampler did not return a patch center") from error

        if len(center) != self.spatial_dims or not all(
            isinstance(value, (int, np.integer)) for value in center
        ):
            raise ValueError(f"Sampler must return {self.spatial_dims} integer center coordinates")
        full_axes = full_patch_axes(self.sampler.patch_size, self.spatial_dims)
        return tuple(
            shape[axis] // 2 if axis in full_axes else coordinate
            for axis, coordinate in enumerate(center)
        )

    def _sample_affine(self, transform: SpatialTransform, index: int) -> NDArray[np.float64]:
        seed = None
        if self.spatial_seed is not None:
            # A distinct stream keeps affine draws independent of center draws even
            # when both the sampler and the transform use the same user seed.
            seed = np.random.SeedSequence([self.spatial_seed, index], spawn_key=(1,))
        rng = np.random.default_rng(seed)
        matrix = np.asarray(transform.sample_matrix(self.spatial_dims, rng))
        size = self.spatial_dims + 1
        if (
            matrix.shape != (size, size)
            or matrix.dtype.kind not in "iuf"
            or not np.isfinite(matrix).all()
            or not np.array_equal(matrix[-1], np.eye(size)[-1])
        ):
            raise ValueError("spatial_transform must return a finite homogeneous affine")
        affine = matrix.astype(np.float64, copy=False)
        if np.linalg.slogdet(affine[:-1, :-1])[0] == 0:
            raise ValueError("spatial_transform returned a singular affine")
        return affine

    def _resample_fields(
        self,
        item: SampleDict,
        keys: Sequence[str],
        shape: tuple[int, ...],
        matrix: NDArray[np.float64],
    ) -> SampleDict:
        arrays: SampleDict = {}
        for key in keys:
            arrays[key] = resample_spatial(
                np.asarray(item[key]),
                shape,
                matrix,
                channel_axis=self._axis_for(key),
                interpolation=self._interpolation_for(key),
                padding_mode=self._setting_for(key, self.padding_mode, "constant"),
                padding_value=self._setting_for(key, self.padding_value, 0),
            )
        return arrays

    def _interpolation_for(self, key: str) -> str:
        discrete = key in ("label", "roi", self.center_mask_key)
        if isinstance(self.interpolation, Mapping):
            return self.interpolation.get(key, "nearest" if discrete else "linear")
        return "nearest" if discrete else self.interpolation

    def _intensity_plans(
        self, index: int, patch_keys: tuple[str, ...]
    ) -> dict[str, IntensityPlan]:
        if self.intensity_augmentation is None:
            return {}
        missing = set(self.intensity_keys).difference(patch_keys)
        if missing:
            raise ValueError(f"intensity_keys must be included in patch_keys: {sorted(missing)}")
        plans = {}
        for key in self.intensity_keys:
            seed = None
            if self.intensity_seed is not None:
                # The UTF-8 field name gives each modality its own stream,
                # independent of field order, worker and the spatial RNG.
                seed = np.random.SeedSequence(
                    [self.intensity_seed, index], spawn_key=(2, *key.encode("utf-8"))
                )
            plan = self.intensity_augmentation.sample(
                self.spatial_dims, np.random.default_rng(seed)
            )
            if not plan.is_identity:
                plans[key] = plan
        return plans

    def _intensity_patch(
        self,
        key: str,
        array: NDArray[Any],
        plan: IntensityPlan,
        shape: tuple[int, ...],
        location: tuple[int, ...],
        size: tuple[int, ...],
        patch_affine: NDArray[np.float64] | None,
    ) -> NDArray[Any]:
        """Filter only the image regions needed to reconstruct the padded core."""
        axes = spatial_axes(array, self.spatial_dims, self._axis_for(key))
        spatial_range = tuple(range(self.spatial_dims))
        source = np.moveaxis(array, axes, spatial_range)
        padding = self._setting_for(key, self.padding_mode, "constant")
        fill = self._setting_for(key, self.padding_value, 0)
        channel_axis = -1 if source.ndim != self.spatial_dims else None
        interpolation = self._interpolation_for(key)
        if patch_affine is not None:
            validate_affine_padding(padding)
        if patch_affine is not None and not np.array_equal(patch_affine, _translation(location)):
            # A rotated/shifted patch grid can see real tissue beyond the nominal
            # output canvas. Pull its entire halo using the same source boundary
            # rule as the labels, then trim to the requested patch.
            halo = np.asarray(plan.halo)
            origin = tuple(start - radius for start, radius in zip(location, plan.halo))
            expanded = tuple(length + 2 * radius for length, radius in zip(size, plan.halo))
            block = resample_spatial(
                source, expanded, patch_affine @ _translation(-halo),
                channel_axis=channel_axis, interpolation=interpolation,
                padding_mode=padding, padding_value=fill,
            )
            augmented = plan.apply(
                block, channel_axis=channel_axis,
                origin=origin, full_shape=shape,
            )
            core = tuple(slice(radius, radius + length) for radius, length in zip(plan.halo, size))
            return np.moveaxis(augmented[core].copy(), spatial_range, axes)

        # Without a spatial warp the reference is the finite original volume:
        # filter up to its real edges, then extend the filtered result for the crop.
        crosses_edge = any(
            start < 0 or start + length > bound
            for start, length, bound in zip(location, size, shape)
        )
        if crosses_edge and padding not in {"constant", "edge", "reflect", "symmetric", "wrap"}:
            # Statistical padding such as "median" needs the complete filtered
            # axis. Preserve the configured NumPy semantics for this field.
            augmented = plan.apply(
                array, channel_axis=self._axis_for(key),
                origin=(0,) * self.spatial_dims, full_shape=shape,
            )
            center = tuple(start + length // 2 for start, length in zip(location, size))
            return extract_centered_patch(
                augmented, center, size, spatial_dims=self.spatial_dims,
                channel_axis=self._axis_for(key), padding_mode=padding, padding_value=fill,
            )
        regions = [
            _intensity_regions(start, length, bound, radius, padding)
            for start, length, bound, radius in zip(location, size, shape, plan.halo)
        ]
        dtype = source.dtype
        if patch_affine is not None and interpolation == "linear":
            dtype = np.result_type(dtype, np.float32)
        output_shape = (*size, *source.shape[self.spatial_dims:])
        output = np.empty(output_shape, dtype=plan.output_dtype(dtype))
        if padding == "constant" and crosses_edge:
            output.fill(fill)
        for tile in product(*regions):
            origin = tuple(region.start for region in tile)
            if patch_affine is None:
                region_slices = tuple(slice(region.start, region.stop) for region in tile)
                block = source[region_slices]
            else:
                # patch_affine accepts patch-local indices. The halo can start
                # before that origin or on the opposite edge for wrapped padding.
                offset = np.asarray(origin) - location
                block = resample_spatial(
                    source,
                    tuple(region.stop - region.start for region in tile),
                    patch_affine @ _translation(offset),
                    channel_axis=channel_axis,
                    interpolation=interpolation,
                    padding_mode=padding,
                    padding_value=fill,
                )
            augmented = plan.apply(
                block, channel_axis=channel_axis,
                origin=origin, full_shape=shape,
            )
            patch_indices = np.ix_(*(region.patch_indices for region in tile))
            source_indices = np.ix_(*(region.input_indices for region in tile))
            output[patch_indices] = augmented[source_indices]
        return np.moveaxis(output, spatial_range, axes)

    def _get_item(self, index: int) -> SampleDict:
        """Sample one aligned patch; all affine coordinates use voxel indices."""
        item = super()._get_item(index)
        conflicts = self._patch_output_keys.intersection(item)
        if conflicts:
            raise ValueError(f"Reserved patch output names are not allowed: {sorted(conflicts)}")
        timing = item.pop(TIMING_KEY, None)
        extraction_started = perf_counter() if timing is not None else 0.0
        patch_keys, shape = self._patch_fields(item)
        plans = self._intensity_plans(index, patch_keys)
        for key in plans:
            if np.asarray(item[key]).dtype.kind not in "uif":
                raise ValueError(f"Intensity field {key!r} must contain real numeric image data")
        mask_key = self.center_mask_key
        if self._require_mask and mask_key not in item:
            raise KeyError(f"Required center mask {mask_key!r} is missing")
        center_mask = None
        if mask_key is not None and mask_key in item:
            center_mask = np.asarray(item[mask_key])
            if self.spatial_transform is not None:
                if center_mask.shape != shape:
                    raise ValueError("center_mask shape does not match image shape")
                if (
                    isinstance(self.interpolation, Mapping)
                    and self.interpolation.get(mask_key, "nearest") != "nearest"
                ):
                    raise ValueError(f"Center mask {mask_key!r} requires nearest interpolation")
        volume_affine = None
        volume_time = 0.0
        if self.spatial_mode == "volume_first" and self.spatial_transform is not None:
            volume_started = perf_counter() if timing is not None else 0.0
            midpoint = (np.asarray(shape) - 1) / 2
            local = self._sample_affine(self.spatial_transform, index)
            volume_affine = _translation(midpoint) @ local @ _translation(-midpoint)
            keys = patch_keys
            if center_mask is not None and mask_key is not None and mask_key not in keys:
                keys = (*keys, mask_key)
            item.update(self._resample_fields(item, keys, shape, volume_affine))
            if center_mask is not None and mask_key is not None:
                center_mask = item[mask_key]
            volume_time = perf_counter() - volume_started if timing is not None else 0.0
        if self.spatial_mode == "volume_first" and plans:
            intensity_started = perf_counter() if timing is not None else 0.0
            for key, plan in plans.items():
                item[key] = plan.apply(
                    np.asarray(item[key]),
                    channel_axis=self._axis_for(key), origin=(0,) * self.spatial_dims,
                    full_shape=shape,
                )
            if timing is not None:
                volume_time += perf_counter() - intensity_started
        center = self._select_center(shape, center_mask, index)
        patch_size = resolve_patch_size(self.sampler.patch_size, shape)
        location = patch_start(center, patch_size)
        output = dict(item)
        patch_affine = None
        crop_keys = patch_keys
        if self.spatial_mode == "patch_grid" and plans:
            crop_keys = tuple(key for key in patch_keys if key not in plans)
        if self.spatial_mode == "patch_grid" and self.spatial_transform is not None:
            anchor = np.asarray(patch_size) // 2
            local = self._sample_affine(self.spatial_transform, index)
            patch_affine = _translation(center) @ local @ _translation(-anchor)
            output.update(self._resample_fields(item, crop_keys, patch_size, patch_affine))
            output["patch_to_source_affine"] = patch_affine
        else:
            for key in crop_keys:
                output[key] = extract_centered_patch(
                    np.asarray(item[key]),
                    center,
                    patch_size,
                    spatial_dims=self.spatial_dims,
                    channel_axis=self._axis_for(key),
                    padding_mode=self._setting_for(key, self.padding_mode, "constant"),
                    padding_value=self._setting_for(key, self.padding_value, 0),
                )
            if volume_affine is not None:
                output["patch_to_source_affine"] = volume_affine @ _translation(location)
            elif self.spatial_mode == "patch_grid":
                output["patch_to_source_affine"] = _translation(location)
        if self.spatial_mode == "patch_grid":
            for key, plan in plans.items():
                output[key] = self._intensity_patch(
                    key, np.asarray(item[key]), plan, shape, location, patch_size, patch_affine
                )
        output["patch_center"] = np.asarray(center, dtype=np.int64)
        output["patch_location"] = np.asarray(location, dtype=np.int64)
        output["image_index"] = index
        extraction_time = perf_counter() - extraction_started if timing is not None else 0.0
        processing_started = perf_counter() if timing is not None else 0.0
        if self.patch_transform:
            output = self.patch_transform(output)
        output = self._apply_field_transforms(output, self.patch_field_transforms)
        if timing is not None:
            timing["image_processing"] += volume_time
            timing["patch_extraction"] = extraction_time - volume_time
            timing["patch_processing"] = perf_counter() - processing_started
            output[TIMING_KEY] = timing
        return output
