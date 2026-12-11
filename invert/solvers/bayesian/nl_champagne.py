import logging

import mne
import numpy as np

from ..base import BaseSolver, InverseOperator, SolverMeta

logger = logging.getLogger(__name__)


class SolverNLChampagne(BaseSolver):
    """Class for the Noise Learning Champagne (Champagne-NL) inverse solution.

    Source and channel variances are initialized randomly and updated
    from the same posterior using mean temporal energies. The stopping
    criterion uses the corresponding mean covariance objective. Repeated
    fits can differ unless the NumPy random state is reproduced.

    References
    ----------
    [1] Cai, C., Hashemi, A., Diwakar, M., Haufe, S., Sekihara, K., & Nagarajan,
    S. S. (2021). Robust estimation of noise for electromagnetic brain imaging
    with the champagne algorithm. NeuroImage, 225, 117411.
    """

    meta = SolverMeta(
        acronym="Champagne-NL",
        full_name="Noise-Learning Champagne",
        category="Bayesian",
        description=(
            "Champagne sparse Bayesian learning variant that jointly estimates "
            "per-channel noise parameters/covariance while updating source variances."
        ),
        references=[
            "Cai, C., Hashemi, A., Diwakar, M., Haufe, S., Sekihara, K., & Nagarajan, S. S. (2021). Robust estimation of noise for electromagnetic brain imaging with the champagne algorithm. NeuroImage, 225, 117411.",
        ],
    )

    def __init__(self, name="Champagne-NL", **kwargs):
        self.name = name
        return super().__init__(**kwargs)

    def make_inverse_operator(
        self,
        forward,
        mne_obj=None,
        *args,
        alpha="auto",
        max_iter=1000,
        noise_cov: mne.Covariance | None = None,
        prune=True,
        pruning_thresh=1e-3,
        convergence_criterion=1e-8,
        **kwargs,
    ):
        """Calculate inverse operator.

        Parameters
        ----------
        forward : mne.Forward
            The mne-python Forward model instance.
        mne_obj : [mne.Evoked, mne.Epochs, mne.io.Raw]
            The MNE data object.
        alpha : float
            Accepted for API compatibility. This method learns channel variances.
        max_iter : int
            Maximum number of iterations.
        noise_cov : [None, numpy.ndarray]
            The noise covariance matrix. Use "None" if not available.
        prune : bool
            If True, the algorithm sets small-activity dipoles to zero
            (pruning).
        pruning_thresh : float
            The threshold at which small gammas (dipole candidates) are set to
            zero.
        convergence_criterion : float
            Minimum change of loss function until convergence is assumed.

        Return
        ------
        self : object returns itself for convenience

        """
        super().make_inverse_operator(
            forward, mne_obj, *args, alpha=alpha, noise_cov=noise_cov, **kwargs
        )
        if noise_cov is not None:
            self.coerce_noise_cov(noise_cov)
        data = self.unpack_data_obj(mne_obj)

        # SSP projection via standard pipeline (no whitening — NL-Champagne
        # learns its own noise parameters internally).
        wf = self.prepare_whitened_forward(None)
        data_projected = wf.sensor_transform @ np.asarray(data, dtype=float)

        original_leadfield = self.leadfield
        self.leadfield = wf.G_white
        try:
            inverse_operator_projected = self.nl_champagne(
                data_projected,
                alpha=0.01,
                max_iter=max_iter,
                prune=prune,
                pruning_thresh=pruning_thresh,
                convergence_criterion=convergence_criterion,
            )
        finally:
            self.leadfield = original_leadfield

        inverse_operator = inverse_operator_projected @ wf.sensor_transform
        self.inverse_operators = [InverseOperator(inverse_operator, self.name)]
        return self

    def nl_champagne(
        self,
        Y,
        alpha=0.01,
        max_iter=1000,
        prune=True,
        pruning_thresh=1e-3,
        convergence_criterion=1e-8,
    ):
        """Noise Learning Champagne method.

        Parameters
        ----------
        Y : array, shape (n_sensors,)
            measurement vector, capturing sensor measurements
        alpha : float
            Accepted for API compatibility. This method learns channel variances.
        max_iter : int, optional
            The maximum number of inner loop iterations
        prune : bool
            If True, the algorithm sets small-activity dipoles to zero (pruning).
        pruning_thresh : float
            The threshold at which small gammas (dipole candidates) are set to
            zero.
        convergence_criterion : float
            Minimum change of loss function until convergence is assumed.
        Returns
        -------
        x : numpy.ndarray
            Parameter vector, e.g., source vector in the context of BSI (x in the cost
            function formula).

        """
        n_chans, n_dipoles = self.leadfield.shape
        _, n_times = Y.shape
        L = self.leadfield.copy()

        # Scaling of the data (necessary for convergence criterion and pruning
        # threshold)
        Y_scaled = np.array(Y, dtype=float, copy=True)
        scale = np.abs(Y_scaled).mean() if Y_scaled.size else 0.0
        if not np.isfinite(scale) or scale == 0:
            raise ValueError("NL-Champagne requires finite data with nonzero amplitude")
        Y_scaled /= scale

        alpha = np.random.rand(n_dipoles)
        noise_floor = np.finfo(float).eps * n_chans * np.mean(Y_scaled**2)
        llambda = np.maximum(np.random.rand(n_chans), noise_floor)

        previous = None

        for i in range(max_iter):
            # Sigma_y = L @ diag(alpha) @ L.T + diag(llambda)
            # Using broadcasting: (L * alpha) @ L.T avoids d×d matrix
            Sigma_y = (L * alpha) @ L.T + np.diag(llambda)
            Sigma_y_inv = np.linalg.inv(Sigma_y)

            # 1) Alpha update
            # s_bar = diag(alpha) @ L.T @ Sigma_y_inv @ Y_scaled
            SiL = Sigma_y_inv @ L  # (m, d), compute once
            SiY = Sigma_y_inv @ Y_scaled  # (m, t)
            s_bar = alpha[:, None] * (L.T @ SiY)  # (d, t)

            # z_hat = diag(L.T @ Sigma_y_inv @ L) via column-wise dot
            z_hat = np.sum(L * SiL, axis=0)  # (d,)
            C_s_bar = np.mean(s_bar**2, axis=1)  # (d,)

            alpha = np.sqrt(
                np.divide(C_s_bar, z_hat, out=np.zeros_like(z_hat), where=z_hat > 0)
            )

            # 2) LLambda update
            Y_hat = L @ s_bar

            # Convex Bound update
            llambda = np.maximum(
                np.sqrt(
                    np.mean((Y_scaled - Y_hat) ** 2, axis=1) / np.diag(Sigma_y_inv)
                ),
                noise_floor,
            )

            # Cai et al., Table 1. Both updates and the evidence use temporal
            # means, keeping the solution invariant to repeated observations.
            sign, log_det = np.linalg.slogdet(Sigma_y)
            loss = log_det + float(np.sum(SiY * Y_scaled)) / n_times
            if sign <= 0 or not np.isfinite(loss):
                raise ValueError(
                    "NL-Champagne requires a positive definite sensor model"
                )
            if self.verbose > 1:
                logger.debug(f"iter {i}: mean covariance objective {loss:.2f}")

            if prune:
                prune_candidates = alpha < (pruning_thresh * alpha.max())
                alpha[prune_candidates] = 0
            if previous is not None:
                change = abs(loss - previous) / max(abs(previous), np.finfo(float).tiny)
                if change < convergence_criterion:
                    break
            previous = loss

        # Final inverse: diag(alpha) @ L.T @ Sigma_y_inv
        Sigma_y = (L * alpha) @ L.T + np.diag(llambda)
        Sigma_y_inv = np.linalg.inv(Sigma_y)
        inverse_operator = alpha[:, None] * (L.T @ Sigma_y_inv)

        return inverse_operator
