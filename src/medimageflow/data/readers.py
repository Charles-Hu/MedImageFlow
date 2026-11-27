"""Path-based image readers that materialize complete NumPy arrays."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from medimageflow.data.patch import spatial_axes
from medimageflow.io import read_dicom_series, read_nifti
from medimageflow.utils.optional import require


@runtime_checkable
class ImageReader(Protocol):
    """Read one supported image path into a complete NumPy array."""

    def supports(self, path: Path) -> bool:
        """Return whether this reader accepts a path.

        Args:
            path: Candidate image path.

        Returns:
            Whether the reader supports the path.
        """

    def read(self, path: Path) -> NDArray[object]:
        """Read a complete image.

        Args:
            path: Supported image path.

        Returns:
            Materialized image array.
        """


@runtime_checkable
class GeometryReader(ImageReader, Protocol):
    """Optional reader for pre-transform physical grid checks in PatchDataset."""

    def read_with_geometry(
        self, path: Path, *, spatial_dims: int, channel_axis: int | None
    ) -> tuple[NDArray[Any], NDArray[Any]]:
        """Return the array and its 4x4 voxel-to-RAS-mm affine in spatial axis order."""
        ...


class NiftiReader:
    """Read ``.nii`` and ``.nii.gz`` files with nibabel."""

    def supports(self, path: Path) -> bool:
        """Check whether a path has a NIfTI extension.

        Args:
            path: Candidate image path.

        Returns:
            Whether the path ends in ``.nii`` or ``.nii.gz``.
        """
        return path.name.endswith((".nii", ".nii.gz"))

    def read(self, path: Path) -> NDArray[object]:
        """Read a complete NIfTI volume.

        Args:
            path: NIfTI file path.

        Returns:
            Image data as a NumPy array.
        """
        array, _ = read_nifti(path)
        return array

    def read_with_geometry(
        self, path: Path, *, spatial_dims: int, channel_axis: int | None
    ) -> tuple[NDArray[Any], NDArray[Any]]:
        array, affine, header = read_nifti(path, return_header=True)
        if spatial_axes(array, spatial_dims, channel_axis) != tuple(range(spatial_dims)):
            raise ValueError(f"{path}: NIfTI geometry requires leading spatial axes")
        if not (header["sform_code"] or header["qform_code"]):
            raise ValueError(f"{path}: NIfTI lacks a defined sform or qform")
        unit = header.get_xyzt_units()[0]
        factor = {"meter": 1000.0, "mm": 1.0, "micron": 0.001}.get(unit)
        if factor is None:
            raise ValueError(f"{path}: unknown NIfTI spatial unit {unit!r}")
        affine_mm = affine.astype(np.float64, copy=True)
        affine_mm[:3] *= factor
        return array, affine_mm


class NumpyReader:
    """Read one complete array from a ``.npy`` file."""

    def supports(self, path: Path) -> bool:
        """Check whether a path is a NumPy array file.

        Args:
            path: Candidate image path.

        Returns:
            Whether the path ends in ``.npy``.
        """
        return path.suffix == ".npy"

    def read(self, path: Path) -> NDArray[object]:
        """Read a complete ``.npy`` array.

        Args:
            path: NumPy array file path.

        Returns:
            Loaded NumPy array.
        """
        return np.asarray(np.load(path, allow_pickle=False))


class DicomSeriesReader:
    """Read a DICOM series directory with SimpleITK."""

    def supports(self, path: Path) -> bool:
        """Check whether a path is a candidate DICOM series directory.

        Args:
            path: Candidate image path.

        Returns:
            Whether the path is a directory.
        """
        return path.is_dir()

    def read(self, path: Path) -> NDArray[object]:
        """Read a complete DICOM series directory.

        Args:
            path: Directory containing one DICOM series.

        Returns:
            Image data in SimpleITK array order.

        Raises:
            ImportError: If SimpleITK is not installed.
        """
        sitk = require("SimpleITK", extra="imaging")
        return np.asarray(sitk.GetArrayFromImage(read_dicom_series(path)))

    def read_with_geometry(
        self, path: Path, *, spatial_dims: int, channel_axis: int | None
    ) -> tuple[NDArray[Any], NDArray[Any]]:
        sitk = require("SimpleITK", extra="imaging")
        image = read_dicom_series(path)
        array = np.asarray(sitk.GetArrayFromImage(image))
        if image.GetDimension() != 3 or spatial_dims != 3:
            raise ValueError(f"{path}: DICOM geometry validation requires a 3D series")
        if spatial_axes(array, spatial_dims, channel_axis) != (0, 1, 2):
            raise ValueError(f"{path}: DICOM geometry requires (Z, Y, X) spatial axes")
        direction = np.asarray(image.GetDirection()).reshape(3, 3)
        # SimpleITK uses XYZ indices and LPS coordinates. Its arrays use ZYX.
        lps_to_ras = np.diag([-1.0, -1.0, 1.0])
        affine = np.eye(4)
        affine[:3, :3] = (lps_to_ras @ direction @ np.diag(image.GetSpacing()))[:, ::-1]
        affine[:3, 3] = lps_to_ras @ image.GetOrigin()
        return array, affine


class ReaderRegistry:
    """Select custom readers first, followed by built-in path readers."""

    def __init__(self, readers: Iterable[ImageReader] = ()) -> None:
        """Initialize an ordered image-reader registry.

        Args:
            readers: Custom readers placed before built-in readers.
        """
        self._readers = [*readers, NiftiReader(), NumpyReader(), DicomSeriesReader()]

    def _resolve(self, value: str | Path) -> tuple[Path, ImageReader]:
        if isinstance(value, str) and not value.strip():
            raise ValueError("Image path is blank")
        path = Path(value).expanduser()
        if not path.exists():
            raise FileNotFoundError(path)
        for reader in self._readers:
            if reader.supports(path):
                return path, reader
        raise ValueError(f"No ImageReader supports path: {path}")

    def read(self, value: str | Path) -> NDArray[object]:
        """Select the first supporting reader and materialize its array."""
        path, reader = self._resolve(value)
        array = reader.read(path)
        if not isinstance(array, np.ndarray):
            raise TypeError(f"ImageReader {type(reader).__name__} must return numpy.ndarray")
        return array

    def read_with_geometry(
        self, value: str | Path, *, spatial_dims: int, channel_axis: int | None
    ) -> tuple[NDArray[Any], NDArray[Any]]:
        """Use the selected reader's optional voxel-to-world capability."""
        path, reader = self._resolve(value)
        if not isinstance(reader, GeometryReader):
            raise ValueError(f"{path}: {type(reader).__name__} does not supply physical geometry")
        array, affine = reader.read_with_geometry(
            path, spatial_dims=spatial_dims, channel_axis=channel_axis
        )
        if not isinstance(array, np.ndarray):
            raise TypeError(f"ImageReader {type(reader).__name__} must return numpy.ndarray")
        affine = np.asarray(affine, dtype=np.float64)
        if (
            affine.shape != (4, 4) or not np.all(np.isfinite(affine))
            or not np.allclose(affine[3], [0, 0, 0, 1], rtol=0, atol=1e-8)
            or np.linalg.matrix_rank(affine[:3, :spatial_dims]) != spatial_dims
        ):
            raise ValueError(f"{path}: reader returned an invalid voxel-to-RAS-mm affine")
        return array, affine
