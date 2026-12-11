import logging

import mne
import numpy as np
from scipy.linalg import pinv

from ..base import BaseSolver, InverseOperator, SolverMeta
from ..orientation import (
    gain_in_weight_basis,
    inverse_sqrt_blocks,
    kernel_in_forward_basis,
    validate_vector_weights,
)

logger = logging.getLogger(__name__)


class SolverELORETA(BaseSolver):
    """Class for the exact Low Resolution Tomography (eLORETA) inverse
        solution [1].

    References
    ----------
    [1] Pascual-Marqui, R. D. (2007). Discrete, 3D distributed, linear imaging
    methods of electric neuronal activity. Part 1: exact, zero error
    localization. arXiv preprint arXiv:0710.3341.

    """

    meta = SolverMeta(
        acronym="eLORETA",
        full_name="Exact Low Resolution Electromagnetic Tomography",
        category="Minimum Norm",
        description=(
            "LORETA-family inverse that iteratively estimates source weights to "
            "achieve exact (zero-error) localization under idealized conditions."
        ),
        references=[
            "Pascual-Marqui, R. D. (2007). Discrete, 3D distributed, linear imaging methods of electric neuronal activity. Part 1: exact, zero error localization. arXiv:0710.3341.",
        ],
    )
    SUPPORTS_VECTOR_ORIENTATION: bool = True

    def __init__(
        self,
        name="Exact Low Resolution Tomography",
        use_noise_whitener: bool = True,
        use_trace_normalization: bool = True,
        vector_weights: str = "cartesian",
        rank_tol: float = 1e-12,
        eps: float = 1e-15,
        **kwargs,
    ):
        self.name = name
        self.vector_weights = validate_vector_weights(vector_weights)
        self.use_noise_whitener = bool(use_noise_whitener)
        self.use_trace_normalization = bool(use_trace_normalization)
        self.rank_tol = float(rank_tol)
        self.eps = float(eps)
        super().__init__(**kwargs)
        # eLORETA can require strong regularization under low SNR; widen the
        # default grid so selection does not systematically saturate at the edge.
        self.r_values = np.logspace(-10, 4, int(max(self.n_reg_params, 1)))
        self.require_recompute = False
        self.require_data = False

    def make_inverse_operator(
        self,
        forward,
        *args,
        alpha="auto",
        noise_cov: mne.Covariance | None = None,
        verbose=0,
        stop_crit=1e-3,
        max_iter=100,
        **kwargs,
    ):
        """Calculate inverse operator.

        Parameters
        ----------
        forward : mne.Forward
            The mne-python Forward model instance.
        alpha : float
            The regularization parameter.
        stop_crit : float
            The convergence criterion to optimize the weight matrix.
        max_iter : int
            The stopping criterion to optimize the weight matrix.

        Return
        ------
        self : object returns itself for convenience
        """
        super().make_inverse_operator(
            forward, *args, alpha=alpha, noise_cov=noise_cov, **kwargs
        )
        if noise_cov is not None:
            self.coerce_noise_cov(noise_cov)

        if self.use_noise_whitener:
            if noise_cov is None:
                wf = self.prepare_whitened_forward(
                    None,
                    apply_projector_when_no_cov=True,
                    trace_normalize=self.use_trace_normalization,
                    rank_tol=self.rank_tol,
                    eps=self.eps,
                )
            else:
                wf = self.prepare_whitened_forward(
                    noise_cov,
                    trace_normalize=self.use_trace_normalization,
                    rank_tol=self.rank_tol,
                    eps=self.eps,
                )
        else:
            wf = self.prepare_whitened_forward(
                None,
                trace_normalize=self.use_trace_normalization,
                rank_tol=self.rank_tol,
                eps=self.eps,
            )
        if wf.whitener_mode not in ("projected", "none"):
            logger.warning("eLORETA whitener fallback used: %s", wf.whitener_mode)

        leadfield = wf.A if wf.A is not None else wf.G_white
        leadfield_scale = wf.trace_scale
        sensor_transform = wf.sensor_transform
        # Keep alpha scaling consistent with the transformed leadfield.
        self.get_alphas(reference=leadfield @ leadfield.T)

        # Some pre-calculations
        I = np.identity(leadfield.shape[0])

        # No regularization leads to weird results with eLORETA
        if 0 in self.alphas and len(self.alphas) > 1:
            idx = self.alphas.index(0)
            self.alphas.pop(idx)
            self.r_values = np.delete(self.r_values, idx)
        elif 0 in self.alphas and len(self.alphas) == 1:
            idx = self.alphas.index(0)
            self.alphas = [0.01]

        inverse_operators = []
        original_leadfield = self.leadfield
        self.leadfield, axes = gain_in_weight_basis(
            leadfield, self.forward, self.vector_weights
        )
        try:
            for alpha in self.alphas:
                if self._free_orientation and self.vector_weights == "block":
                    kernel = self._vector_kernel(leadfield, alpha, max_iter, stop_crit)
                    inverse_operators.append(
                        float(leadfield_scale) * kernel @ sensor_transform
                    )
                    continue
                W = self.calc_W(alpha, max_iter=max_iter, stop_crit=stop_crit)

                # More efficient computation avoiding explicit W_inv matrix construction
                # Since W is diagonal, W_inv is also diagonal with reciprocal elements
                W_inv_diag = 1.0 / W.diagonal()

                # Compute leadfield @ W_inv more efficiently using broadcasting
                LW_inv = self.leadfield * W_inv_diag[np.newaxis, :]

                # Compute the final inverse operator
                inner_term = LW_inv @ self.leadfield.T + alpha * I
                inverse_operator_eff = (
                    W_inv_diag[:, np.newaxis] * self.leadfield.T
                ) @ pinv(inner_term)
                inverse_operator = (
                    float(leadfield_scale) * inverse_operator_eff
                ) @ sensor_transform

                inverse_operators.append(
                    kernel_in_forward_basis(inverse_operator, axes)
                )
        finally:
            self.leadfield = original_leadfield

        self.inverse_operators = [
            InverseOperator(inverse_operator, self.name)
            for inverse_operator in inverse_operators
        ]
        return self

    def _vector_kernel(self, gain, alpha, max_iter, stop_crit):
        """Iterate the full symmetric eLORETA weight at each dipole."""
        if alpha <= 0 or max_iter <= 0 or stop_crit <= 0:
            raise ValueError("alpha, max_iter and stop_crit must be positive")
        n_channels = gain.shape[0]
        blocks = gain.reshape(n_channels, -1, 3).transpose(1, 0, 2)
        prior = np.broadcast_to(np.eye(3), (len(blocks), 3, 3)).copy()
        regularizer = float(alpha) * np.eye(n_channels)
        for _ in range(max_iter):
            weighted = (blocks @ prior).transpose(1, 0, 2).reshape(gain.shape)
            metric = pinv(weighted @ gain.T + regularizer)
            updated = inverse_sqrt_blocks(blocks.transpose(0, 2, 1) @ metric @ blocks)
            change = np.linalg.norm(updated - prior)
            norm = np.linalg.norm(prior)
            prior = updated
            if change <= stop_crit * norm:
                break
        weighted = (blocks @ prior).transpose(1, 0, 2).reshape(gain.shape)
        return weighted.T @ pinv(weighted @ gain.T + regularizer)

    def calc_W(self, alpha, max_iter=100, stop_crit=1e-3):
        K = self.leadfield
        n_chans, n_dipoles = K.shape

        # Input validation
        if alpha <= 0:
            raise ValueError("Alpha must be positive")
        if max_iter <= 0:
            raise ValueError("max_iter must be positive")
        if stop_crit <= 0:
            raise ValueError("stop_crit must be positive")

        # Use dense matrices for better performance in this iterative context
        I = np.identity(n_chans)
        W_diag = np.ones(n_dipoles)  # Store only diagonal elements

        # Pre-allocate arrays to avoid repeated memory allocation
        KT = K.T  # Cache transpose

        # Refine W iteratively
        for iter in range(max_iter):
            W_diag_old = W_diag.copy()

            # Ensure numerical stability by avoiding division by very small numbers
            W_inv_diag = 1.0 / np.maximum(W_diag, self.eps)

            # Compute K @ W_inv @ K.T more efficiently
            # Since W is diagonal, K @ W_inv = K * W_inv_diag (broadcasting)
            KW_inv = K * W_inv_diag[np.newaxis, :]
            inner_matrix = KW_inv @ KT + alpha * I

            # Use more stable pseudo-inverse
            M = pinv(inner_matrix)

            # Compute diagonal elements more efficiently
            # diag(K.T @ M @ K) = sum(K.T * (M @ K), axis=0)
            MK = M @ K
            # KT is (n_dipoles, n_chans), MK is (n_chans, n_dipoles)
            # We need to compute the diagonal of KT @ MK
            diag_elements = np.sum(KT * MK.T, axis=1)

            # Ensure non-negative values before taking square root for numerical stability
            W_diag = np.sqrt(np.maximum(diag_elements, self.eps))

            # More efficient convergence check using relative change
            rel_change = np.mean(np.abs(W_diag - W_diag_old) / (W_diag_old + self.eps))

            if self.verbose > 1:
                logger.debug(f"iter {iter}: relative change = {rel_change:.6f}")

            if rel_change < stop_crit:
                if self.verbose > 0:
                    logger.info(f"eLORETA converged after {iter + 1} iterations")
                break
        else:
            if self.verbose > 0:
                logger.warning(
                    f"eLORETA reached max iterations ({max_iter}) without convergence"
                )

        # Return as sparse diagonal matrix for compatibility
        from scipy.sparse import diags

        return diags(W_diag, format="csr")
