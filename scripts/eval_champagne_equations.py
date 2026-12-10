"""Probe Champagne updates and NL stopping against dense reference equations.

Run with PYTHONPATH pointing at the baseline or candidate checkout. Results
use unit gain columns and identity noise. This isolates the update equations
from sensor preprocessing and covariance initialization.
"""

import json

import numpy as np

from invert.solvers.bayesian.champagne import SolverChampagne
from invert.solvers.bayesian.nl_champagne import SolverNLChampagne


def nl_error(seed, gain, data):
    # Both source and noise use mean energies. Treat the independent
    # channel noise as additional unit gain columns in a single dictionary.
    m, n = gain.shape
    design = np.column_stack((gain, np.eye(m)))
    normalized = data / np.abs(data).mean()
    variances = np.random.RandomState(seed).rand(n + m)
    previous = None
    for _ in range(40):
        weighted = design * variances
        covariance = weighted @ design.T
        precision = np.linalg.inv(covariance)
        objective = (
            np.linalg.slogdet(covariance)[1]
            + np.trace(precision @ normalized @ normalized.T) / data.shape[1]
        )
        mean = weighted.T @ precision @ normalized
        sensitivity = np.diag(design.T @ precision @ design)
        variances = np.sqrt(np.mean(mean**2, axis=1) / (sensitivity + 1e-20))
        if previous is not None and abs(1 - objective / previous) < 1e-3:
            break
        previous = objective
    weighted = design * variances
    expected = weighted[:, :n].T @ np.linalg.inv(weighted @ design.T)
    solver = SolverNLChampagne()
    solver.leadfield = gain
    np.random.seed(seed)
    actual = solver.nl_champagne(
        data, max_iter=40, prune=False, convergence_criterion=1e-3
    )
    return float(np.linalg.norm(actual - expected) / np.linalg.norm(expected))


def probe(seed):
    rng = np.random.default_rng(seed)
    gain = rng.normal(size=(8, 24))
    gain /= np.linalg.norm(gain, axis=0)
    data = rng.normal(size=(8, 40)) * 10 ** rng.uniform(-1, 2)
    data -= data.mean(axis=0)
    precision = np.linalg.inv(np.eye(8) + gain @ gain.T)
    residual = precision @ data
    moment = residual @ residual.T / data.shape[1]

    def fit(rule, mode):
        s = SolverChampagne(
            update_rule=rule,
            noise_learning_mode=mode,
            noise_learning="fixed" if mode == "fixed" else "learn",
        )
        s.leadfield = gain
        s.max_iter = 1
        s.prune = False
        s.convergence_criterion = 0
        kernel = s.make_champagne(data, 1.0)
        return kernel, getattr(s, "learned_noise_cov", None)

    _, scalar = fit("Convexity", "homoscedastic")
    _, full = fit("Convexity", "full")
    low, _ = fit("LowSNR", "fixed")
    gamma = np.sqrt(np.mean((gain.T @ residual) ** 2, axis=1))
    reference = (gain * gamma).T @ np.linalg.inv(np.eye(8) + (gain * gamma) @ gain.T)
    expected = np.sqrt(np.trace(moment) / np.trace(precision))
    return {
        "seed": seed,
        "nl_kernel_relative_error": nl_error(seed, gain, data),
        "scalar": float(scalar[0, 0]),
        "scalar_mm_relative_error": float(abs(scalar[0, 0] / expected - 1)),
        "full_riccati_relative_error": float(
            np.linalg.norm(full @ precision @ full - moment) / np.linalg.norm(moment)
        ),
        "low_snr_kernel_relative_error": float(
            np.linalg.norm(low - reference) / np.linalg.norm(reference)
        ),
    }


if __name__ == "__main__":
    print(json.dumps([probe(seed) for seed in range(100)], indent=2, allow_nan=False))
