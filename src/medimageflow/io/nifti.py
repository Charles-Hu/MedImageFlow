"""NIfTI utilities backed by optional nibabel."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, overload

import numpy as np
from numpy.typing import ArrayLike, NDArray

from medimageflow.utils.optional import require


@overload
def read_nifti(
    path: str | Path, *, dtype: Any = "auto", return_header: Literal[False] = False
) -> tuple[NDArray[Any], NDArray[Any]]: ...


@overload
def read_nifti(
    path: str | Path, *, dtype: Any = "auto", return_header: Literal[True]
) -> tuple[NDArray[Any], NDArray[Any], Any]: ...


def read_nifti(
    path: str | Path, *, dtype: Any = "auto", return_header: bool = False
) -> tuple[NDArray[Any], NDArray[Any]] | tuple[NDArray[Any], NDArray[Any], Any]:
    """Read NIfTI voxel values and their voxel-to-world transform.

    Args:
        path: Input ``.nii`` or ``.nii.gz`` path.
        dtype: "auto" reads real data as float32 and complex data as complex64.
            None preserves the dtype of the scaled data returned by nibabel.
            An explicit floating or complex dtype chooses the output precision.
        return_header: Include a copy of the NIfTI header as a third result.

    Returns:
        The array and 4-by-4 affine in the header's spatial units, followed by
        the header when requested.

    Raises:
        ImportError: If nibabel is not installed.
    """
    nib = require("nibabel", extra="imaging")
    image = nib.load(str(path))
    is_complex = np.issubdtype(image.get_data_dtype(), np.complexfloating)
    if dtype is None:
        data = np.asarray(image.dataobj)
    else:
        if dtype == "auto":
            dtype = np.complex64 if is_complex else np.float32
        if is_complex and not np.issubdtype(dtype, np.complexfloating):
            raise ValueError("Use a complex dtype to preserve the imaginary component")
        data = np.asarray(image.get_fdata(dtype=dtype))
    affine = np.asarray(image.affine)
    if return_header:
        return data, affine, image.header.copy()
    return data, affine


def write_nifti(
    data: ArrayLike, affine: ArrayLike, path: str | Path, *, header: Any = None
) -> Path:
    """Write array data and an affine matrix to a NIfTI file.

    Args:
        data: Array-like image data.
        affine: A 4-by-4 voxel-to-world affine matrix.
        path: Output path ending in ``.nii`` or ``.nii.gz``.
        header: Optional source header. Pass the header and affine from
            read_nifti to retain units, qform/sform, intent and extensions.
            The data array determines the output voxel dtype.

    Returns:
        The output path.

    Raises:
        ImportError: If nibabel is not installed.
        ValueError: If the extension or affine shape is invalid.
    """
    nib = require("nibabel", extra="imaging")
    path = Path(path)
    if not (path.name.endswith(".nii") or path.name.endswith(".nii.gz")):
        raise ValueError("path must end with .nii or .nii.gz")
    affine_array = np.asarray(affine, dtype=np.float64)
    if affine_array.shape != (4, 4):
        raise ValueError(f"affine must have shape (4, 4), got {affine_array.shape}")
    if not np.isfinite(affine_array).all() or not np.array_equal(affine_array[3], (0, 0, 0, 1)):
        raise ValueError("affine must be a finite homogeneous voxel-to-world transform")
    if np.linalg.matrix_rank(affine_array[:3, :3]) < 3:
        raise ValueError("affine spatial axes must be linearly independent")
    array = np.asarray(data)
    image_type = nib.Nifti2Image if isinstance(header, nib.Nifti2Header) else nib.Nifti1Image
    image = image_type(array, affine_array, header=header, dtype=array.dtype)
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(image, str(path))
    return path
