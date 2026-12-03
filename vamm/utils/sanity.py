# Copyright (C) 2025 Machine Learning Lab of the University of Oldenburg
# and Artificial Intelligence Lab of the University of Innsbruck.
# Licensed under the Academic Free License version 3.0
from __future__ import annotations
import numpy as np
import numpy.typing as npt


def check_array(
    array: npt.NDArray,
    shape: tuple[int | None, ...] | None = None,
    check_C: int = None,
    dtype: npt.DTypeLike | None = None,
    name: str = "array",
) -> npt.NDArray:
    """
    Validates and prepares an N-dimensional NumPy array for further processing.

    Ensures that the input is a valid NumPy array containing finite real
    numeric values and optionally checks its shape and the size of its
    first dimension. The returned array is guaranteed to have a
    contiguous memory layout.

    Parameters
    ----------
    array : npt.NDArray
        Input array of arbitrary dimensionality.
    shape : tuple[int | None, ...] or None, optional
        Expected shape of the array. Dimensions specified as ``None``
        are not checked.
    check_C : int or None, optional
        If ``True``, checks whether the size of the first dimension
        is at least ``C``. Default is ``False``.
    dtype : npt.DTypeLike or None, optional
        Desired data type of the output array. If ``None``, the original
        data type is preserved.
    name : str
        Name of the input array, used in error messages.

    Returns
    -------
    npt.NDArray
        Validated and possibly converted array with the requested
        data type and contiguous memory layout.
    """
    if not isinstance(array, np.ndarray):
        raise TypeError(f"{name} must be a NumPy array")

    if array.ndim == 0:
        raise ValueError(f"{name} must have at least one dimension")

    if array.dtype.kind not in "iuf":
        raise TypeError(f"{name} must contain real numeric values")

    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")

    if shape is not None:
        if array.ndim != len(shape):
            raise ValueError(f"Invalid number of dimensions for {name}")

        for i, (x, s) in enumerate(zip(array.shape, shape)):
            if s is not None and x != s:
                raise ValueError(
                    f"Invalid shape for {name} at axis {i}: " f"expected {s}, got {x}"
                )

    if check_C:
        if array.shape[0] < check_C:
            raise ValueError(
                "Number of data points must be at least equal to the number of components."
                f" Got {array.shape[0]} data points and {check_C} components."
            )

    dtype = dtype or array.dtype
    array = np.ascontiguousarray(array, dtype=dtype)

    return array
