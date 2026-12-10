"""Dense reference checks independent of the Champagne iteration code."""

import numpy as np
import pytest

from invert.solvers.bayesian.champagne import SolverChampagne
from invert.solvers.bayesian.nl_champagne import SolverNLChampagne


@pytest.mark.parametrize(
    "data", [np.zeros((2, 4)), np.empty((2, 0)), np.full((2, 4), np.nan)]
)
def test_nl_rejects_undefined_normalization(data):
    solver = SolverNLChampagne()
    solver.leadfield = np.eye(2)
    with pytest.raises(ValueError, match="nonzero amplitude"):
        solver.nl_champagne(data)


def make_solver(gain, rule, mode, iterations=1):
    solver = SolverChampagne(
        update_rule=rule,
        noise_learning_mode=mode,
        noise_learning="fixed" if mode == "fixed" else "learn",
    )
    solver.leadfield = gain
    solver.max_iter = iterations
    solver.prune = False
    solver.convergence_criterion = 0
    return solver


@pytest.mark.parametrize("rule", ["MacKay", "Convexity", "MM"])
@pytest.mark.parametrize("mode", ["homoscedastic", "full", "diagonal", "precision"])
@pytest.mark.parametrize("amplitude", [0.01, 100.0])
def test_joint_noise_reference(rule, mode, amplitude):
    rng = np.random.default_rng(3)
    gain = rng.normal(size=(8, 24))
    gain /= np.linalg.norm(gain, axis=0)
    data = rng.normal(size=(8, 40)) * amplitude
    solver = make_solver(gain, rule, mode)
    kernel = solver.make_champagne(data, 1.0)
    noise = solver.learned_noise_cov
    assert np.linalg.eigvalsh(noise).min() > 0
    precision = np.linalg.inv(np.eye(8) + gain @ gain.T)
    mean = gain.T @ precision @ data
    residual = data - gain @ mean
    moment = residual @ residual.T / data.shape[1]
    if mode == "full":
        np.testing.assert_allclose(noise @ precision @ noise, moment, rtol=1e-10)
    elif mode == "homoscedastic":
        variance = np.sqrt(np.trace(moment) / np.trace(precision))
        np.testing.assert_allclose(noise, variance * np.eye(8))
    else:
        np.testing.assert_allclose(
            noise, np.diag(np.sqrt(np.diag(moment) / np.diag(precision)))
        )
    gamma = np.mean(mean**2, axis=1) / np.diag(gain.T @ precision @ gain)
    if rule != "MacKay":
        gamma = np.sqrt(gamma)
    expected = (gain * gamma).T @ np.linalg.inv(noise + (gain * gamma) @ gain.T)
    np.testing.assert_allclose(kernel, expected, rtol=1e-10, atol=1e-14)


def test_full_short_recording_is_positive():
    rng = np.random.default_rng(5)
    solver = make_solver(rng.normal(size=(8, 16)), "Convexity", "full", iterations=8)
    kernel = solver.make_champagne(rng.normal(size=(8, 3)), 1.0)
    assert np.isfinite(kernel).all()
    assert np.linalg.eigvalsh(solver.learned_noise_cov).min() > 0


def test_lowsnr_two_steps_follow_column_norm_bound():
    rng = np.random.default_rng(81)
    gain = rng.normal(size=(5, 13))
    gain /= np.linalg.norm(gain, axis=0)
    data = rng.normal(size=(5, 24))
    solver = make_solver(gain, "LowSNR", "fixed", iterations=2)
    actual = solver.make_champagne(data, 1.0)
    gamma = np.ones(13)
    for _ in range(2):
        posterior = (gain * gamma).T @ np.linalg.inv(
            np.eye(5) + (gain * gamma) @ gain.T
        )
        gamma = np.sqrt(np.mean((posterior @ data) ** 2, axis=1))
    expected = (gain * gamma).T @ np.linalg.inv(np.eye(5) + (gain * gamma) @ gain.T)
    np.testing.assert_allclose(actual, expected, rtol=1e-10)


def test_nl_matches_augmented_dictionary_and_repeated_observations(monkeypatch):
    rng = np.random.default_rng(12)
    gain = rng.normal(size=(5, 9))
    data = rng.normal(size=(5, 21))
    solver = SolverNLChampagne()
    solver.leadfield = gain
    monkeypatch.setattr(np.random, "rand", lambda n: np.ones(n))
    design = np.column_stack((gain, np.eye(5)))
    normalized = data / np.abs(data).mean()
    variances = np.ones(14)
    previous = None
    for _ in range(100):
        weighted = design * variances
        covariance = weighted @ design.T
        precision = np.linalg.inv(covariance)
        objective = (
            np.linalg.slogdet(covariance)[1]
            + np.trace(precision @ normalized @ normalized.T) / 21
        )
        mean = weighted.T @ precision @ normalized
        variances = np.sqrt(
            np.mean(mean**2, axis=1) / np.diag(design.T @ precision @ design)
        )
        if previous is not None and abs(1 - objective / previous) < 1e-3:
            break
        previous = objective
    weighted = design * variances
    expected = weighted[:, :9].T @ np.linalg.inv(weighted @ design.T)
    for repeats in (1, 4):
        actual = solver.nl_champagne(
            np.tile(data, (1, repeats)),
            max_iter=100,
            prune=False,
            convergence_criterion=1e-3,
        )
        np.testing.assert_allclose(actual, expected, rtol=1e-10)


def test_lowsnr_colored_noise_matches_explicit_whitening():
    rng = np.random.default_rng(108)
    gain = rng.normal(size=(6, 11))
    gain /= np.linalg.norm(gain, axis=0)
    data = rng.normal(size=(6, 16))
    a = rng.normal(size=(6, 6))
    noise = a @ a.T + 0.3 * np.eye(6)
    solver = make_solver(gain, "LowSNR", "fixed")
    solver.noise_cov = noise
    actual = solver.make_champagne(data, 1.0)
    whitening = np.linalg.inv(np.linalg.cholesky(noise))
    white = whitening @ gain
    posterior = white.T @ np.linalg.inv(np.eye(6) + white @ white.T)
    mean = posterior @ whitening @ data
    gamma = np.sqrt(np.mean(mean**2, axis=1) / np.sum(white**2, axis=0))
    expected = (gain * gamma).T @ np.linalg.inv(noise + (gain * gamma) @ gain.T)
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-14)


@pytest.mark.parametrize("mode", ["homoscedastic", "diagonal", "full", "fixed"])
def test_public_recording_scale_preserves_kernel_and_noise_units(
    mode, forward_model, simulated_evoked
):
    rule = "LowSNR" if mode == "fixed" else "Convexity"
    kernels = []
    noises = []
    for factor in (1.0, 1e-8):
        data = simulated_evoked.copy()
        data.data[:] *= factor
        solver = make_solver(None, rule, mode)
        solver.make_inverse_operator(
            forward_model, data, alpha=0.1, max_iter=2, prune=False
        )
        kernels.append(solver.inverse_operators[0].data[0])
        if mode != "fixed":
            noises.append(solver.learned_noise_cov / factor**2)
    np.testing.assert_allclose(kernels[1], kernels[0], rtol=1e-6, atol=1e-10)
    if noises:
        np.testing.assert_allclose(noises[1], noises[0], rtol=1e-6, atol=1e-10)


def test_fun_shortcut_defaults_to_joint_convexity_but_allows_explicit_mackay():
    assert SolverChampagne().update_rule == "MacKay"
    assert SolverChampagne(noise_learning="FUN").update_rule == "Convexity"
    assert (
        SolverChampagne(noise_learning="FUN", update_rule="MacKay").update_rule
        == "MacKay"
    )


@pytest.mark.parametrize("mode", ["full", "homoscedastic"])
def test_joint_mm_decreases_evidence_without_pruning(mode):
    rng = np.random.default_rng(108)
    gain = rng.normal(size=(6, 11))
    data = rng.normal(size=(6, 24))
    objective = []

    class RecordingSolver(SolverChampagne):
        def _update_noise_covariance_pruned(
            self, residuals, L_act, gammas, Sigma_y_inv, current_noise_cov, n_times
        ):
            objective.append(
                -np.linalg.slogdet(Sigma_y_inv)[1]
                + np.trace(Sigma_y_inv @ data @ data.T) / n_times
            )
            return super()._update_noise_covariance_pruned(
                residuals, L_act, gammas, Sigma_y_inv, current_noise_cov, n_times
            )

    solver = RecordingSolver(
        update_rule="Convexity", noise_learning="learn", noise_learning_mode=mode
    )
    solver.leadfield = gain
    solver.max_iter = 20
    solver.prune = False
    solver.convergence_criterion = 0
    solver.make_champagne(data, 1.0)
    assert len(objective) == 20
    assert np.max(np.diff(objective)) <= 1e-10
