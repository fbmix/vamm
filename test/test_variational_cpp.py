"""Integration tests for Variational via the cppvamm pybind11 module."""

from __future__ import annotations

import numpy as np
import pytest


class TestVariationalCpp:
    def test_constructor_dimensions(self, cppvamm):
        var = cppvamm.Variational(10, 5, 3, 4, 1, seed=42)
        assert var.N == 10
        assert var.C == 5
        assert var.C_prime == 3
        assert var.G == 4
        assert var.E == 1
        assert var.initial_seed == 42

    def test_invalid_constructor_raises(self, cppvamm):
        with pytest.raises(ValueError):
            cppvamm.Variational(0, 5, 3, 4, 1, seed=42)

    def test_q_map_roundtrip(self, cppvamm, variational_params):
        var = cppvamm.Variational(**variational_params)
        original = var.q_map(0)
        var.q_in(0, original)
        roundtrip = var.q_map(0)
        assert roundtrip == original

    def test_q_sparse_property_roundtrip(self, cppvamm, variational_params):
        var = cppvamm.Variational(**variational_params)
        sp = var.q
        var.q = sp
        assert var.q.shape == sp.shape
        np.testing.assert_array_equal(var.q.toarray(), sp.toarray())

    def test_gc_set_property_roundtrip(self, cppvamm, variational_params):
        var = cppvamm.Variational(**variational_params)
        g = var.g
        var.g = g
        assert var.g.shape == g.shape
        np.testing.assert_array_equal(var.g.toarray(), g.toarray())

    def test_insert_indices_by_observation(self, cppvamm):
        var = cppvamm.Variational(7, 5, 2, 3, 1, seed=19)
        indices = np.array([4, 3, 2, 1, 0, 4, 3], dtype=np.uint64)

        var.insert_indices(indices)

        for n, component in enumerate(indices):
            q = var.q_map(n)
            assert len(q) == var.C_prime
            assert int(component) in q

    def test_insert_indices_by_component(self, cppvamm):
        var = cppvamm.Variational(7, 5, 2, 3, 1, seed=23)
        indices = np.array([0, 1, 2, 3, 4], dtype=np.uint64)

        var.insert_indices(indices)

        for component, n in enumerate(indices):
            q = var.q_map(int(n))
            assert len(q) == var.C_prime
            assert component in q

    def test_insert_indices_rejects_wrong_length(self, cppvamm):
        var = cppvamm.Variational(7, 5, 2, 3, 1, seed=11)

        with pytest.raises(ValueError, match="indices must be of size"):
            var.insert_indices(np.array([0, 1, 2], dtype=np.uint64))

    def test_insert_indices_is_noop_for_full_posterior(self, cppvamm):
        var = cppvamm.Variational(4, 4, 4, 4, 0, seed=31)
        original = [var.q_map(n) for n in range(var.N)]

        var.insert_indices(np.array([99], dtype=np.uint64))

        assert [var.q_map(n) for n in range(var.N)] == original

    def test_em_step_finite_objective(
        self, cppvamm, variational_params, diagonal_model, small_gaussian_data
    ):
        var = cppvamm.Variational(**variational_params, relocate_discarded=False)
        obj = var._EM_step(
            small_gaussian_data,
            diagonal_model,
            fit=True,
            update_var_params=True,
            beta=1.0,
        )
        assert np.isfinite(obj)
        assert var.number_ljs > 0

    def test_e_step_normalizes_posteriors(
        self, cppvamm, variational_params, diagonal_model, small_gaussian_data
    ):
        var = cppvamm.Variational(**variational_params, relocate_discarded=False)
        var._E_step(
            small_gaussian_data,
            diagonal_model,
            update_var_params=False,
            beta=1.0,
        )
        for n in range(var.N):
            q = var.q_map(n)
            assert np.isclose(sum(q.values()), 1.0, atol=1e-10)

    def test_indices_matches_argmax(self, cppvamm, variational_params):
        var = cppvamm.Variational(**variational_params)
        var.q_in(0, {0: 0.1, 2: 0.8, 4: 0.1})
        idx, val = var.approx_map(0)
        assert idx == 2
        assert val == pytest.approx(0.8)
        assert var.indices()[0] == 2

    def test_q_shrinked_preserves_active_component_mapping(
        self, cppvamm, variational_params
    ):
        var = cppvamm.Variational(**variational_params)
        mask = np.array([True, False, True, False, True, False])

        shrunk, reverse_indices = var.q_shrinked(mask)

        np.testing.assert_array_equal(reverse_indices, [0, 2, 4])
        assert shrunk.shape == (var.N, mask.sum())
        np.testing.assert_array_equal(
            shrunk.toarray(), var.q.toarray()[:, mask]
        )

    def test_gc_set_has_requested_size_and_contains_self(
        self, cppvamm, variational_params
    ):
        var = cppvamm.Variational(**variational_params)

        for component in range(var.C):
            neighbors = var.gc_set(component)
            assert len(neighbors) == var.G
            assert len(np.unique(neighbors)) == var.G
            assert component in neighbors

    def test_set_e(self, cppvamm, variational_params):
        var = cppvamm.Variational(**variational_params)
        var.E = 5
        assert var.E == 5

    def test_multiple_em_steps_improve_or_stabilize(
        self, cppvamm, variational_params, diagonal_model, small_gaussian_data
    ):
        var = cppvamm.Variational(
            N=variational_params["N"],
            C=variational_params["C"],
            C_prime=variational_params["C"],
            G=variational_params["C"],
            E=0,
            seed=variational_params["seed"],
            relocate_discarded=False,
        )
        objectives = []
        for _ in range(3):
            obj = var._EM_step(
                small_gaussian_data,
                diagonal_model,
                fit=True,
                update_var_params=False,
                beta=1.0,
            )
            objectives.append(obj)
        assert np.all(np.isfinite(objectives))
        assert objectives[1] <= objectives[0] + 1e-8
        assert objectives[2] <= objectives[1] + 1e-8
