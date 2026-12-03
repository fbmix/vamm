"""Integration tests for the Python Variational wrapper around cppvamm."""

from __future__ import annotations

import numpy as np
import h5py
import pytest

from vamm import Gaussian
from vamm.utils.save_and_load import save_params, load_params


class TestSaveAndLoad:
    def test_save_load_params(self, mfa_model, tmp_path, small_gaussian_data):

        mfa_model._initialize(X=small_gaussian_data)
        path = tmp_path / "model"

        save_params(mfa_model, path)

        assert (tmp_path / "model.h5").exists()

        loaded = load_params(path.with_suffix(".h5"))

        np.testing.assert_allclose(loaded.prior, mfa_model.prior)
        np.testing.assert_allclose(loaded.means, mfa_model.means)
        np.testing.assert_allclose(loaded.A, mfa_model.A)
        np.testing.assert_allclose(loaded.variance, mfa_model.variance)

        assert loaded.covariance_type == mfa_model.covariance_type
        assert loaded.shared == mfa_model.shared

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
    def test_roundtrip_supported_covariance_shapes(
        self, covariance_type, shared, tmp_path
    ):
        C, D = 2, 2
        kwargs = {"H": 1} if covariance_type == "mfa" else {}
        if covariance_type == "isotropic":
            variance = np.array([1.5]) if shared else np.array([1.5, 2.5])
        elif covariance_type in ("diagonal", "mfa"):
            variance = (
                np.array([1.5, 2.5])
                if shared
                else np.array([[1.5, 2.5], [3.5, 4.5]])
            )
        elif shared:
            variance = np.array([[2.0, 0.2], [0.2, 3.0]])
        else:
            variance = np.array(
                [
                    [[2.0, 0.2], [0.2, 3.0]],
                    [[4.0, 0.1], [0.1, 5.0]],
                ]
            )

        model = Gaussian(
            C=C,
            D=D,
            covariance_type=covariance_type,
            shared=shared,
            init_prior=np.array([0.3, 0.7]),
            init_means=np.array([[0.0, 1.0], [2.0, 3.0]]),
            init_variance=variance,
            init_A=np.ones((C, D, 1)),
            **kwargs,
        )
        path = tmp_path / "model"
        save_params(model, path)
        if covariance_type == "full" and shared:
            with h5py.File(path.with_suffix(".h5"), "r") as file:
                assert file["variance"].shape == (D, D)
        loaded = load_params(path.with_suffix(".h5"))

        np.testing.assert_allclose(loaded.prior, model.prior)
        np.testing.assert_allclose(loaded.means, model.means)
        np.testing.assert_allclose(loaded.variance, model.variance)
        if covariance_type == "mfa":
            np.testing.assert_allclose(loaded.A, model.A)
        assert loaded.covariance_type == covariance_type
        assert loaded.shared == shared

    def test_save_avoids_overwrite_and_uses_incrementing_suffixes(
        self, tmp_path
    ):
        model = Gaussian(
            C=1,
            D=1,
            covariance_type="diagonal",
            init_prior=np.ones(1),
            init_means=np.zeros((1, 1)),
            init_variance=np.ones((1, 1)),
        )
        path = tmp_path / "model"

        save_params(model, path)
        model.means = np.array([[2.0]])
        save_params(model, path)
        save_params(model, path)

        assert (tmp_path / "model.h5").exists()
        assert (tmp_path / "model_0.h5").exists()
        assert (tmp_path / "model_1.h5").exists()
        np.testing.assert_allclose(
            load_params(tmp_path / "model_0.h5").means, [[2.0]]
        )

    def test_overwrite_replaces_existing_file(self, tmp_path):
        model = Gaussian(
            C=1,
            D=1,
            covariance_type="diagonal",
            init_prior=np.ones(1),
            init_means=np.zeros((1, 1)),
            init_variance=np.ones((1, 1)),
        )
        path = tmp_path / "model"

        save_params(model, path)
        model.means = np.array([[4.0]])
        save_params(model, path, overwrite=True)

        np.testing.assert_allclose(load_params(path.with_suffix(".h5")).means, [[4.0]])
        assert not (tmp_path / "model_0.h5").exists()

    def test_save_and_load_only_active_components(self, tmp_path):
        model = Gaussian(
            C=2,
            D=1,
            covariance_type="diagonal",
            init_prior=np.array([0.25, 0.75]),
            init_means=np.array([[1.0], [2.0]]),
            init_variance=np.ones((2, 1)),
        )
        model.discard(0)

        path = tmp_path / "active"
        save_params(model, path)
        loaded = load_params(path.with_suffix(".h5"))

        assert loaded.C == 1
        np.testing.assert_allclose(loaded.prior, [1.0])
        np.testing.assert_allclose(loaded.means, [[2.0]])

    def test_load_rejects_zero_component_prior(self, tmp_path):
        path = tmp_path / "zero_prior.h5"
        with h5py.File(path, "w") as file:
            file.attrs["model"] = "Gaussian"
            file.attrs["covariance_type"] = "diagonal"
            file.attrs["shared"] = False
            file.create_dataset("prior", data=[0.0, 1.0])
            file.create_dataset("means", data=[[0.0], [1.0]])
            file.create_dataset("variance", data=[[1.0], [1.0]])

        with pytest.raises(RuntimeError, match="init_prior == 0.0"):
            load_params(path)
