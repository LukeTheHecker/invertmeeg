"""Common latent Gaussian model for Source-MAP and Gamma-MAP.

See Wipf & Nagarajan (2009), sections III–IV. Columns of the optional
basis map latent coefficients to physical source currents.
"""

import numpy as np


def covariance_basis(cov):
    if cov is None:
        return None
    cov = np.asarray(cov, dtype=float)
    if not np.allclose(cov, cov.T):
        raise ValueError("Source covariance must be symmetric")
    values, vectors = np.linalg.eigh(cov)
    if values.min() < -1e-10 * np.max(np.abs(values)):
        raise ValueError("Source covariance must be positive semidefinite")
    return (vectors * np.sqrt(np.maximum(values, 0))) @ vectors.T


def patch_basis(gain, gradient):
    basis = np.abs(np.asarray(gradient, dtype=float))
    norms = np.linalg.norm(gain @ basis, axis=0)
    return basis / np.where(norms > 0, norms, 1.0)


def fit_data(data, dictionary):
    """Match observed RMS energy to the initial unit-variance prior.

    Public alpha is relative to dictionary power. Estimate relative source
    weights in the corresponding units. The linear filter still acts on
    unscaled measurements, preserving the physical amplitude convention.
    """
    norm = np.linalg.norm(data)
    if norm == 0:
        return data
    return data * (np.sqrt(data.shape[1]) * np.linalg.norm(dictionary) / norm)


def map_kernel(dictionary, data, alpha, max_iter, *, basis=None, p=None):
    """Fit in dictionary coordinates and map the posterior back through basis.

    The dictionary already includes the basis. p=None selects evidence updates.
    """
    if p is not None and not 0 < p <= 2:
        raise ValueError("Source-MAP requires 0 < p <= 2")
    if alpha < 0 or not np.isfinite(alpha):
        raise ValueError("alpha must be finite and nonnegative")
    if max_iter < 0:
        raise ValueError("max_iter must be nonnegative")
    gamma = np.ones(dictionary.shape[1])
    noise = alpha * np.eye(dictionary.shape[0])
    for step in range(max_iter + 1):
        covariance = (dictionary * gamma) @ dictionary.T + noise
        if alpha == 0:
            precision_gain = np.linalg.pinv(covariance, hermitian=True) @ dictionary
        else:
            precision_gain = np.linalg.solve(covariance, dictionary)
        kernel = gamma[:, None] * precision_gain.T
        if step == max_iter or p == 2:
            return kernel if basis is None else basis @ kernel
        power = np.mean((kernel @ data) ** 2, axis=1)
        if p is None:
            sensitivity = np.sum(dictionary * precision_gain, axis=0)
            gamma = np.sqrt(
                np.divide(
                    power, sensitivity, out=np.zeros_like(power), where=sensitivity > 0
                )
            )
        else:
            gamma = power ** (1 - p / 2)
        if not np.isfinite(gamma).all():
            raise FloatingPointError("Nonfinite MAP source variance")
    raise AssertionError("unreachable")
