"""Integration tests for the Python Variational wrapper around cppvamm."""

from __future__ import annotations

import numpy as np
import pytest

objectives = {}


class TestVariationalPythonWrapper:
    def test_wrapper_exposes_cpp_attributes(
        self, vamm_variational_class, small_gaussian_data
    ):
        Variational = vamm_variational_class
        var = Variational(X=small_gaussian_data, C=5, C_prime=3, G=4, E=1, rng=42)
        assert var.N == 30
        assert var.C == 5
        assert var.C_prime == 3
        assert var.G == 4
        assert var.E == 1

    def test_wrapper_fit_runs(
        self, vamm_variational_class, cppvamm, small_gaussian_data
    ):
        pytest.importorskip("vamm")
        from vamm import Gaussian

        gaussian_model = Gaussian(C=6, D=3, covariance_type="diagonal", shared=False)
        gaussian_model._initialize(X=small_gaussian_data)
        Variational = vamm_variational_class
        var = Variational(X=small_gaussian_data, C=6, C_prime=3, G=4, E=1, rng=0)
        obj, log = var.fit(model=gaussian_model, limit=2, verbose=False)
        # assert np.isclose(obj, 3.4515013857602153)
        assert np.isfinite(obj)
        assert len(log) >= 1

    def test_fit_iter_yields_each_requested_iteration(
        self, vamm_variational_class, small_gaussian_data
    ):
        from vamm import Gaussian

        model = Gaussian(
            C=3,
            D=3,
            covariance_type="diagonal",
            init_means=np.zeros((3, 3)),
            init_variance=np.ones((3, 3)),
        )
        var = vamm_variational_class(
            X=small_gaussian_data, C=3, C_prime=3, G=3, E=0, rng=18
        )
        yielded = list(var.fit_iter(model=model, limit=[1, 2], eps=[0.0, 0.0]))

        assert len(yielded) == 3
        assert all(item is var for item in yielded)
        assert len(var.log) == 3
        assert var.log["M_step"].tolist() == [False, True, True]
        assert np.isfinite(var.objective)

    def test_check_convergence_criteria_expands_scalar_inputs(
        self, vamm_variational_class, small_gaussian_data
    ):
        var = vamm_variational_class(
            X=small_gaussian_data, C=2, C_prime=2, G=2, E=0, rng=3
        )

        assert var._check_conv_criteria(eps=0.01, limit=7) == (
            [0.01, 0.01],
            [7, 7],
        )
        assert var._check_conv_criteria(eps=[0.01, 0.02], limit=[3, 7]) == (
            [0.01, 0.02],
            [3, 7],
        )

    def test_stop_uses_relative_objective_change(
        self, vamm_variational_class, small_gaussian_data
    ):
        var = vamm_variational_class(
            X=small_gaussian_data, C=2, C_prime=2, G=2, E=0, rng=4
        )
        var._objective_last = 10.0
        var.objective = 10.005
        assert var.stop(0.001)
        var.objective = 11.0
        assert not var.stop(0.001)

    def test_wrapper_delegates_q_map(self, vamm_variational_class, small_gaussian_data):
        Variational = vamm_variational_class
        var = Variational(X=small_gaussian_data, C=4, C_prime=2, G=3, E=1, rng=1)
        q = var.q_map(0)
        assert isinstance(q, dict)
        assert len(q) == 2

    def test_wrapper_and_cpp_same_dimensions(
        self, vamm_variational_class, cppvamm, small_gaussian_data
    ):
        Variational = vamm_variational_class
        py_var = Variational(X=small_gaussian_data, C=4, C_prime=2, G=3, E=1, rng=99)
        cpp_var = cppvamm.Variational(30, 4, 2, 3, 1, seed=py_var.initial_seed)
        assert py_var.N == cpp_var.N
        assert py_var.C == cpp_var.C
        assert py_var.C_prime == cpp_var.C_prime
