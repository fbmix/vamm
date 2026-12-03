import numpy as np
import pytest
from scipy.sparse import csr_matrix

from vamm import Gaussian
from vamm.em.Variational import Variational


@pytest.fixture
def model():
    return Gaussian(
        C=2,
        D=1,
        covariance_type="diagonal",
        init_prior=np.array([0.25, 0.75]),
        init_means=np.array([[0.0], [3.0]]),
        init_variance=np.ones((2, 1)),
    )


def test_model_log_joint_and_map_match_component_scores(model):
    x = np.array([2.5])
    expected = np.array([model.log_joint(x, c) for c in range(model.C)])

    assert model.map(x) == int(np.argmax(expected))
    assert model.log_joint(x, 1) == pytest.approx(expected[1])


def test_model_map_k_returns_the_top_requested_components(model):
    x = np.array([2.5])

    result = model.map_k(x, 1)

    assert list(result) == [1]
    assert result[1] == pytest.approx(model.log_joint(x, 1))
    with pytest.raises(ValueError, match="Invalid argument"):
        model.map_k(x, 0)
    with pytest.raises(ValueError, match="Invalid argument"):
        model.map_k(x, 3)


def test_model_likelihood_and_negative_likelihood_are_consistent(model):
    X = np.array([[0.0], [1.0], [2.0]])

    assert model.nll(X) == pytest.approx(-model.ll(X) / len(X))


def test_model_log_prob_and_probability_use_selected_components(model):
    X = np.array([[0.0], [2.5]])
    indices = np.array([[0, 1], [1, 0]], dtype=np.uint64)

    expected_log_prob = np.array(
        [
            np.logaddexp(
                model.log_joint(X[n], indices[n, 0]),
                model.log_joint(X[n], indices[n, 1]),
            )
            for n in range(len(X))
        ]
    )
    actual_log_prob = model.log_prob(X, indices)

    np.testing.assert_allclose(actual_log_prob, expected_log_prob)
    np.testing.assert_allclose(model.probability(X, indices), np.exp(expected_log_prob))


def test_model_log_prob_initializes_a_fresh_model(model):
    X = np.array([[0.0], [2.5]])
    indices = np.array([[0, 1], [1, 0]], dtype=np.uint64)
    component_scores = (
        -0.5
        * (
            np.log(2.0 * np.pi)
            + (X[:, None, 0] - model.means[None, :, 0]) ** 2
            / model.variance[None, :, 0]
        )
        + np.log(model.prior)[None, :]
    )
    expected = np.logaddexp(component_scores[:, 0], component_scores[:, 1])

    actual = model.log_prob(X, indices)

    np.testing.assert_allclose(actual, expected)


def test_model_log_prob_requires_trainer_when_indices_are_omitted(model):
    with pytest.raises(AssertionError, match="trainer"):
        model.log_prob(np.array([[0.0]]))


def test_model_log_prob_uses_trainer_posterior_indices(model):
    X = np.array([[0.0], [3.0]])
    em = Variational(X=X, C=2, C_prime=1, G=2, E=0, rng=9)
    em.q = csr_matrix([[1.0, 0.0], [0.0, 1.0]])
    model.em = em

    actual = model.log_prob(X)

    np.testing.assert_allclose(
        actual,
        [model.log_joint(X[0], 0), model.log_joint(X[1], 1)],
    )


def test_model_discard_updates_mask_and_normalizes_active_prior(model):
    model.discard(0)

    np.testing.assert_array_equal(model.mask, [False, True])
    np.testing.assert_allclose(model.prior, [0.0, 1.0])
    assert model.active == 1


@pytest.mark.parametrize(
    ("parameter", "value", "name"),
    [
        ("init_prior", np.ones(3), "init_prior"),
        ("init_means", np.ones((2, 2)), "init_means"),
    ],
)
def test_model_constructor_validates_parameter_shapes(parameter, value, name):
    kwargs = {parameter: value}

    with pytest.raises(ValueError, match=name):
        Gaussian(C=2, D=1, covariance_type="diagonal", **kwargs)


def test_model_fit_rejects_nonmatching_feature_dimension(model):
    with pytest.raises(ValueError, match="shape"):
        model.fit(np.ones((3, 2)))
