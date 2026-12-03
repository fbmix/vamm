import numpy as np
import pytest

from vamm import Gaussian

CASES = [
    ("isotropic", True, np.array([0.5])),
    ("isotropic", False, np.array([0.5, 1.0])),
    ("diagonal", True, np.array([0.5, 1.0])),
    ("diagonal", False, np.array([[0.5, 1.0], [1.5, 2.0]])),
    ("mfa", True, np.array([0.5, 1.0])),
    ("mfa", False, np.array([[0.5, 1.0], [1.5, 2.0]])),
    ("full", True, np.array([[1.0, 0.2], [0.2, 2.0]])),
    (
        "full",
        False,
        np.array([[[1.0, 0.2], [0.2, 2.0]], [[2.0, 0.1], [0.1, 3.0]]]),
    ),
]


def make_model(covariance_type, shared, init_variance):
    kwargs = {}
    if covariance_type == "mfa":
        kwargs["H"] = 1
    return Gaussian(
        C=2,
        D=2,
        covariance_type=covariance_type,
        shared=shared,
        init_prior=np.array([0.4, 0.6]),
        init_means=np.array([[0.0, 1.0], [2.0, 3.0]]),
        init_A=np.ones((2, 2, 1)),
        init_variance=init_variance.copy(),
        reg_covar=0.1,
        **kwargs,
    )


@pytest.mark.parametrize(("covariance_type", "shared", "variance"), CASES)
def test_gaussian_initial_variance_shapes(covariance_type, shared, variance):
    model = make_model(covariance_type, shared, variance)

    if covariance_type == "full":
        assert model.variance.shape == (2, 2, 2)
        expected = np.tile(variance, (2, 1, 1)) if shared else variance
    else:
        assert model.variance.shape == (2, 2)
        if covariance_type == "isotropic":
            expected = (
                np.full((2, 2), variance[0])
                if shared
                else np.repeat(variance, 2).reshape(2, 2)
            )
        else:
            expected = np.tile(variance, (2, 1)) if shared else variance

    np.testing.assert_allclose(model.variance, expected)


@pytest.mark.parametrize(
    ("covariance_type", "shared", "bad_variance"),
    [
        ("isotropic", True, np.ones(2)),
        ("isotropic", False, np.ones((2, 2))),
        ("diagonal", True, np.ones((2, 2))),
        ("diagonal", False, np.ones(2)),
        ("mfa", True, np.ones((2, 2))),
        ("mfa", False, np.ones(2)),
        ("full", True, np.ones((2, 2, 2))),
        ("full", False, np.ones((2, 2))),
    ],
)
def test_gaussian_rejects_wrong_initial_variance_shape(
    covariance_type, shared, bad_variance
):
    kwargs = {"H": 1} if covariance_type == "mfa" else {}
    with pytest.raises(ValueError):
        Gaussian(
            C=2,
            D=2,
            covariance_type=covariance_type,
            shared=shared,
            init_variance=bad_variance,
            **kwargs,
        )


def test_gaussian_regularizes_diagonal_variances_and_full_covariance_diagonal():
    diagonal = make_model("diagonal", False, np.array([[0.0, 0.05], [0.2, 0.3]]))
    full = make_model(
        "full",
        False,
        np.array(
            [
                [[0.05, 0.0], [0.0, 0.5]],
                [[0.5, 0.0], [0.0, 0.05]],
            ]
        ),
    )

    assert np.all(diagonal.variance >= 0.1)
    assert np.all(full.variance.diagonal(axis1=1, axis2=2) >= 0.1)


def test_gaussian_rejects_unknown_covariance_and_invalid_mfa_configuration():
    with pytest.raises(AssertionError, match="covariance_type"):
        Gaussian(C=2, D=2, covariance_type="unknown")
    with pytest.raises(AssertionError, match="'H'"):
        Gaussian(C=2, D=2, covariance_type="mfa")
    with pytest.raises(
        ValueError, match="Invalid shape for init_A at axis 2: expected 1, got 2"
    ):
        Gaussian(
            C=2,
            D=2,
            H=1,
            covariance_type="mfa",
            init_A=np.ones((2, 2, 2)),
        )


def test_gaussian_model_initializes_data_variance_and_afkmc2_means():
    X = np.array([[0.0, 0.0], [1.0, 2.0], [4.0, 1.0], [5.0, 6.0]])
    model = Gaussian(C=2, D=2, covariance_type="diagonal")

    indices = model._initialize(X, rng=5)

    assert indices.shape == (2,)
    np.testing.assert_array_equal(model.means, X[indices])
    np.testing.assert_allclose(model.variance, np.tile(np.var(X, axis=0), (2, 1)))


def test_covariances_returns_diagonal_mfa_and_full_matrices():
    diagonal = make_model("diagonal", False, np.array([[1.0, 2.0], [3.0, 4.0]]))
    np.testing.assert_allclose(
        diagonal.covariances(),
        np.array([np.diag([1.0, 2.0]), np.diag([3.0, 4.0])]),
    )

    mfa = make_model("mfa", False, np.array([[1.0, 2.0], [3.0, 4.0]]))
    expected_mfa = np.stack(
        [np.diag(mfa.variance[c]) + mfa.A[c] @ mfa.A[c].T for c in range(mfa.C)]
    )
    np.testing.assert_allclose(mfa.covariances(), expected_mfa)

    full = make_model("full", False, np.array([np.eye(2), 2.0 * np.eye(2)]))
    np.testing.assert_array_equal(full.covariances(), full.variance)


def test_gaussian_initialization_is_reproducible_and_returns_seed_indices():
    X = np.array([[0.0, 0.0], [1.0, 2.0], [4.0, 1.0], [5.0, 6.0]])
    model = Gaussian(
        C=2,
        D=2,
        covariance_type="mfa",
        H=1,
        init_means="random",
        init_variance="random",
        init_A="uniform",
    )

    indices = model._initialize(X, rng=21)
    means = model.means.copy()
    variance = model.variance.copy()
    factors = model.A.copy()
    model.means[:] = np.nan
    model.variance[:] = np.nan
    model.A[:] = np.nan
    indices_again = model._initialize(X, rng=21)

    np.testing.assert_array_equal(indices_again, indices)
    np.testing.assert_array_equal(model.means, means)
    np.testing.assert_array_equal(model.variance, variance)
    np.testing.assert_array_equal(model.A, factors)


def test_generate_data_for_selected_component_without_noise():
    model = Gaussian(
        C=2,
        D=2,
        covariance_type="diagonal",
        init_prior=np.array([0.5, 0.5]),
        init_means=np.array([[1.0, 2.0], [5.0, 6.0]]),
        init_variance=np.ones((2, 2)),
    )

    samples = model.generate_data(N=4, c=1, add_noise=False, seed=10)

    np.testing.assert_array_equal(samples, np.tile([[5.0, 6.0]], (4, 1)))
