"""Independent dense checks for the latent source model."""

import numpy as np
import pytest

from invert import Solver
from invert.solvers._ssm import ssm_coordinates
from invert.solvers.bayesian._map import (
    covariance_basis,
    fit_data,
    map_kernel,
    patch_basis,
)


@pytest.mark.parametrize("p", [None, 0.5, 1.0, 1.5, 2.0])
@pytest.mark.parametrize("patches", [False, True])
def test_one_update_matches_source_space_posterior(p, patches):
    rng = np.random.default_rng(814)
    gain = rng.normal(size=(5, 8))
    data = rng.normal(size=(5, 11))
    basis = rng.normal(size=(8, 6)) if patches else np.eye(8)
    design = gain @ basis
    alpha = 0.43
    prior_precision = np.eye(design.shape[1])
    posterior = np.linalg.inv(prior_precision + design.T @ design / alpha)
    mean = posterior @ design.T @ data / alpha
    power = np.mean(mean**2, axis=1)
    if p is None:
        weights = np.sqrt(power / (1 - np.diag(posterior)))
    else:
        weights = power ** ((2 - p) / 2)
    expected = basis @ np.linalg.solve(
        design.T @ design + alpha * np.diag(1 / weights), design.T
    )
    actual = map_kernel(design, data, alpha, 1, basis=basis if patches else None, p=p)
    np.testing.assert_allclose(actual, expected, atol=2e-13)


def test_weighted_smooth_covariance_is_psd_and_matches_dense_filter():
    rng = np.random.default_rng(707)
    gain = rng.normal(size=(4, 6))
    factor = rng.normal(size=(6, 3))
    prior = factor @ factor.T
    basis = covariance_basis(prior)
    np.testing.assert_allclose(basis @ basis.T, prior, atol=1e-13)
    expected = prior @ gain.T @ np.linalg.inv(gain @ prior @ gain.T + np.eye(4))
    actual = map_kernel(gain @ basis, np.ones((4, 3)), 1.0, 0, basis=basis)
    np.testing.assert_allclose(actual, expected, atol=1e-13)
    with pytest.raises(ValueError, match="semidefinite"):
        covariance_basis(np.diag([1.0, -0.1]))


@pytest.mark.parametrize("name", ["gamma-map-msp", "source-map-msp"])
def test_patch_filter_reconstructs_in_fitted_basis(name, monkeypatch):
    rng = np.random.default_rng(27)
    gain = rng.normal(size=(4, 7))
    gradient = rng.normal(size=(7, 7))
    atoms = patch_basis(gain, gradient)
    np.testing.assert_allclose(np.linalg.norm(gain @ atoms, axis=0), 1.0)
    solver = Solver(name)
    solver.leadfield = gain
    monkeypatch.setattr(
        solver, "get_smooth_prior_cov", lambda g, order: (g @ atoms, gradient)
    )
    actual = solver.make_source_map_inverse_operator(
        rng.normal(size=(4, 7)), 0.3, max_iter=0
    )
    cov = atoms @ atoms.T
    expected = cov @ gain.T @ np.linalg.inv(gain @ cov @ gain.T + 0.3 * np.eye(4))
    np.testing.assert_allclose(actual, expected, atol=1e-13)


def test_relative_fit_units_and_zero_data():
    rng = np.random.default_rng(87)
    gain = rng.normal(size=(4, 7))
    data = rng.normal(size=(4, 9))
    np.testing.assert_allclose(fit_data(data * 1e-12, gain), fit_data(data, gain))
    np.testing.assert_array_equal(fit_data(data * 0, gain), data * 0)


def test_ssm_uses_same_metric_for_measurements_and_dictionary():
    rng = np.random.default_rng(12)
    gain = rng.normal(size=(4, 5))
    source = rng.normal(size=(5, 8))
    types = ["mag", "mag", "eeg", "eeg"]
    gain[:2] *= 1e-10
    data = gain @ source
    transformed, fields = ssm_coordinates(data, [gain], types, whitened=False)
    np.testing.assert_allclose(transformed, fields[0] @ source)
    white, fields = ssm_coordinates(data, [gain], types, whitened=True)
    np.testing.assert_array_equal(white, data)
    np.testing.assert_array_equal(fields[0], gain)


def test_bcs_first_posterior_keeps_common_mode():
    model = Solver("bcs")
    model.leadfield_norm = np.eye(4)
    model._col_norms = np.ones(4)
    data = np.ones((4, 6))
    actual = model.calc_bcs_solution(data, max_iter=0, alpha_0=2.0)
    np.testing.assert_allclose(actual, 2 * data / 3)


def test_nonconvex_penalty_can_suppress_all_sources():
    # For D = Y = 1 the scalar iteration is (gamma / (gamma + alpha))**1.5.
    # At alpha=1 this contracts to zero. A fallback would invent activity.
    d = np.ones((1, 1))
    np.testing.assert_array_equal(map_kernel(d, d, 1.0, 100, p=0.5), [[0.0]])
    assert map_kernel(d, d, 0.01, 100, p=0.5).item() > 0


def test_patch_warns_when_all_sources_suppressed(forward_model, simulated_evoked):
    solver = Solver("source-map-msp")
    with pytest.warns(RuntimeWarning, match="suppressed every patch"):
        solver.make_inverse_operator(forward_model, simulated_evoked, alpha=0.1)
    estimate = solver.apply_inverse_operator(simulated_evoked)
    np.testing.assert_array_equal(estimate.data, 0)
