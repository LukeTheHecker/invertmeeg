"""Independent Gaussian conditioning checks for the APSE patch update."""

import numpy as np

from invert.solvers.hybrids import apse


def test_posterior_moments_include_correlated_source_uncertainty():
    rng = np.random.default_rng(21)
    g = rng.normal(size=(4, 7))
    g[:, 1] = g[:, 0] + 0.01 * g[:, 1]
    y = rng.normal(size=(4, 19))
    gamma = np.geomspace(0.04, 3.0, 7)
    noise = 0.37
    cov = np.linalg.inv(np.diag(1 / gamma) + g.T @ g / noise)
    mu = cov @ g.T @ y / noise
    expected_source = np.mean(mu**2, axis=1) + np.diag(cov)
    expected_noise = np.mean((y - g @ mu) ** 2) + np.trace(g @ cov @ g.T) / len(g)
    source, total = apse.SolverAPSE._posterior_moments(y, g, gamma, noise)
    np.testing.assert_allclose(source, expected_source, rtol=1e-12)
    np.testing.assert_allclose(total, expected_noise, rtol=1e-12)


def test_one_update_damps_learned_noise_above_fixed_floor(monkeypatch):
    rng = np.random.default_rng(30)
    g = rng.normal(size=(3, 4))
    y = rng.normal(size=(3, 14))
    alpha = 0.08
    solver = apse.SolverAPSE(sparsity_param=0.3)
    solver.forward = None
    monkeypatch.setattr(apse, "pos_from_forward", lambda _: np.eye(4))
    noise = np.linalg.eigvalsh(y @ y.T / y.shape[1])[:-1].mean()
    total = noise + alpha
    cov = np.linalg.inv(np.eye(4) + g.T @ g / total)
    mu = cov @ g.T @ y / total
    gamma = 0.3 + 0.7 * (np.mean(mu**2, axis=1) + np.diag(cov))
    target = np.mean((y - g @ mu) ** 2) + np.trace(g @ cov @ g.T) / 3
    variance = alpha + 0.8 * noise + 0.2 * max(target - alpha, 1e-6)
    expected = (
        np.diag(gamma) @ g.T @ np.linalg.inv((g * gamma) @ g.T + variance * np.eye(3))
    )
    for patches in [[np.arange(4)], [np.array([0, 1, 2]), np.array([1, 2, 3])]]:
        got = solver._compute_patch_inverse(y, g, patches, alpha, 1, 0.0, 0)
        np.testing.assert_allclose(got, expected, rtol=1e-11, atol=1e-13)
