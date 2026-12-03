import numpy as np
import pytest

from vamm.utils.init_params import (
    afkmc2,
    data_variance,
    flat,
    random_data,
    random_variance,
    uniform,
)
from vamm.utils import stats


def test_flat_returns_normalized_values_in_requested_dtype():
    result = flat(4, dtype=np.float32)

    assert result.shape == (4,)
    assert result.dtype == np.float32
    np.testing.assert_allclose(result, np.full(4, 0.25, dtype=np.float32))


def test_random_data_is_seeded_and_selects_rows_without_replacement():
    X = np.arange(30, dtype=np.float64).reshape(10, 3)

    centers, indices = random_data(X, 4, rng=12)
    centers_again, indices_again = random_data(X, 4, rng=12)

    assert indices.shape == (4,)
    assert np.unique(indices).size == 4
    np.testing.assert_array_equal(centers, X[indices])
    np.testing.assert_array_equal(centers_again, centers)
    np.testing.assert_array_equal(indices_again, indices)


def test_afkmc2_returns_reproducible_data_rows_and_valid_indices():
    X = np.array(
        [[0.0, 0.0], [1.0, 0.0], [0.0, 2.0], [3.0, 1.0], [4.0, 4.0]]
    )

    centers, indices = afkmc2(X, 3, chain=5, rng=42)
    centers_again, indices_again = afkmc2(X, 3, chain=5, rng=42)

    assert indices.shape == (3,)
    assert np.all(indices < X.shape[0])
    np.testing.assert_array_equal(centers, X[indices])
    np.testing.assert_array_equal(centers_again, centers)
    np.testing.assert_array_equal(indices_again, indices)


def test_uniform_returns_seeded_values_within_requested_bounds():
    result = uniform(2, 3, 4, low=-2.0, high=0.5, rng=5)

    assert result.shape == (2, 3, 4)
    assert np.all(result >= -2.0)
    assert np.all(result <= 0.5)
    np.testing.assert_array_equal(result, uniform(2, 3, 4, -2.0, 0.5, rng=5))


@pytest.mark.parametrize(("axis", "ddof"), [(0, 0), (0, 1), (1, 0), (1, 1)])
def test_stats_variance_matches_numpy_for_both_axes_and_ddof(axis, ddof):
    X = np.array([[0.0, 2.0, 4.0], [1.0, 3.0, 7.0], [5.0, 6.0, 9.0]])

    np.testing.assert_allclose(
        stats.var(X, axis=axis, ddof=ddof),
        np.var(X, axis=axis, ddof=ddof),
    )


def test_stats_variance_rejects_unsupported_axis():
    with pytest.raises(ValueError, match="axis"):
        stats.var(np.ones((3, 2)), axis=2)


@pytest.mark.parametrize(
    ("covariance_type", "shared"),
    [
        ("isotropic", True),
        ("isotropic", False),
        ("diagonal", True),
        ("diagonal", False),
        ("mfa", True),
        ("mfa", False),
        ("full", True),
        ("full", False),
    ],
)
def test_data_variance_shape_and_values(covariance_type, shared):
    X = np.array([[0.0, 2.0], [2.0, 0.0], [4.0, 4.0]])
    C = 3

    result = data_variance(X, C, covariance_type, shared)

    if covariance_type == "isotropic":
        base = np.array([np.var(X)])
        expected = base if shared else np.repeat(base, C)
    elif covariance_type in ("diagonal", "mfa"):
        base = np.var(X, axis=0)
        expected = base if shared else np.tile(base, (C, 1))
    else:
        base = np.cov(X.T)
        expected = base if shared else np.tile(base, (C, 1, 1))

    np.testing.assert_allclose(result, expected)


@pytest.mark.parametrize(
    ("covariance_type", "shared", "shape"),
    [
        ("isotropic", True, (1,)),
        ("isotropic", False, (3,)),
        ("diagonal", True, (2,)),
        ("diagonal", False, (3, 2)),
        ("mfa", True, (2,)),
        ("mfa", False, (3, 2)),
        ("full", True, (2, 2)),
        ("full", False, (3, 2, 2)),
    ],
)
def test_random_variance_shape_seed_and_regularization(
    covariance_type, shared, shape
):
    X = np.ones((8, 2))

    result = random_variance(
        X, 3, covariance_type, shared, reg_covar=0.1, rng=17
    )
    result_again = random_variance(
        X, 3, covariance_type, shared, reg_covar=0.1, rng=17
    )

    assert result.shape == shape
    np.testing.assert_array_equal(result, result_again)
    if covariance_type == "full":
        matrices = result[np.newaxis, ...] if shared else result
        for matrix in matrices:
            np.testing.assert_allclose(matrix, matrix.T)
            assert np.linalg.eigvalsh(matrix).min() >= -1e-10
    else:
        assert np.all(result >= 0.1)
