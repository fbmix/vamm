import numpy as np
import pytest

from vamm.utils.sanity import check_array


@pytest.mark.parametrize("value", [[1, 2], "array", None])
def test_check_array_rejects_non_numpy_values(value):
    with pytest.raises(TypeError, match="NumPy array"):
        check_array(value)


@pytest.mark.parametrize(
    ("value", "error"),
    [
        (np.array(1.0), ValueError),
        (np.array([True, False]), TypeError),
        (np.array([1.0 + 1.0j]), TypeError),
        (np.array([np.nan]), ValueError),
        (np.array([np.inf]), ValueError),
    ],
)
def test_check_array_rejects_invalid_values(value, error):
    with pytest.raises(error):
        check_array(value)


def test_check_array_checks_rank_and_partial_shape():
    values = np.ones((3, 2))
    np.testing.assert_array_equal(
        check_array(values, shape=(None, 2)),
        values,
    )

    with pytest.raises(ValueError, match="number of dimensions"):
        check_array(values, shape=(3,))

    with pytest.raises(ValueError, match="axis 1"):
        check_array(values, shape=(None, 3))


def test_check_array_checks_minimum_first_dimension():
    values = np.ones((3, 2))
    np.testing.assert_array_equal(check_array(values, check_C=3), values)

    with pytest.raises(ValueError, match="at least"):
        check_array(values, check_C=4)


def test_check_array_converts_dtype_and_makes_array_contiguous():
    values = np.arange(12, dtype=np.int32).reshape(3, 4)[:, ::2]

    result = check_array(values, dtype=np.float64)

    assert result.dtype == np.float64
    assert result.flags.c_contiguous
    np.testing.assert_array_equal(result, values)
