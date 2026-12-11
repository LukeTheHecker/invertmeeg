import logging

import mne
import numpy as np
from scipy.sparse import issparse
from scipy.sparse.csgraph import laplacian
from scipy.sparse.linalg import eigsh

from invert.util import build_source_adjacency

from ..base import BaseSolver, InverseOperator, SolverMeta

logger = logging.getLogger(__name__)


class SolverLORETA(BaseSolver):
    """Class for the Low Resolution Tomography (LORETA) inverse solution.

    Solves ``(L^T L + α * Lap^p) J = L^T Y`` where ``Lap`` is the graph
    Laplacian on the source mesh. The ``laplacian_power`` parameter ``p``
    controls the smoothness order via the fractional matrix power
    ``Lap^p = U diag(λ_i^p) U^T``:

    - ``0 < p < 1`` reduces the relative penalty on high graph frequencies.
    - ``p = 1`` (default) penalizes squared differences along graph edges.
    - ``p = 2`` penalizes the squared norm of the graph Laplacian of J.

    For the sensitivity-weighted squared Laplacian in Eq. 11 of [2], use
    ``laplacian_power=2, sensitivity_weighting=True``. This places the
    column norms of the effective gain on both sides of the penalty.
    The package uses the source mesh graph in place of a cubic volume
    stencil. The unweighted graph-gradient penalty remains the default.

    References
    ----------
    [1] Pascual-Marqui, R. D. (1999). Review of methods for solving the EEG
    inverse problem. International journal of bioelectromagnetism, 1(1), 75-86.
    [2] Pascual-Marqui, LORETA technical details and ethical comparisons.
    https://www.uzh.ch/keyinst/NewLORETA/TechnicalDetails/TechnicalDetails.pdf

    """

    meta = SolverMeta(
        acronym="LORETA",
        full_name="Low Resolution Electromagnetic Tomography",
        category="Minimum Norm",
        description=(
            "Smoothness-constrained minimum-norm inverse that penalizes spatial "
            "roughness via a Laplacian operator on the source space."
        ),
        references=[
            "Pascual-Marqui, R. D., Michel, C. M., & Lehmann, D. (1994). Low resolution electromagnetic tomography: a new method for localizing electrical activity in the brain. International Journal of Psychophysiology, 18(1), 49–65.",
        ],
    )

    def __init__(
        self,
        name="Low Resolution Tomography",
        use_noise_whitener: bool = True,
        use_trace_normalization: bool = True,
        rank_tol: float = 1e-12,
        eps: float = 1e-15,
        laplacian_power: float = 1.0,
        sensitivity_weighting: bool = False,
        **kwargs,
    ):
        self.name = name
        self.use_noise_whitener = bool(use_noise_whitener)
        self.use_trace_normalization = bool(use_trace_normalization)
        self.rank_tol = float(rank_tol)
        self.eps = float(eps)
        self.laplacian_power = float(laplacian_power)
        self.sensitivity_weighting = bool(sensitivity_weighting)
        super().__init__(**kwargs)
        # LORETA's smoothness penalty can push the optimal alpha above the
        # BaseSolver grid under low SNR; widen to avoid edge saturation.
        self.r_values = np.logspace(-10, 4, int(max(self.n_reg_params, 1)))

    def make_inverse_operator(
        self,
        forward,
        *args,
        alpha="auto",
        noise_cov: mne.Covariance | None = None,
        **kwargs,
    ):
        """Calculate inverse operator.

        Parameters
        ----------
        forward : mne.Forward
            The mne-python Forward model instance.
        alpha : float
            The regularization parameter.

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
                noise_cov = self.make_identity_noise_cov(list(self.forward.ch_names))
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
            logger.warning("LORETA whitener fallback used: %s", wf.whitener_mode)

        leadfield = wf.A if wf.A is not None else wf.G_white
        leadfield_scale = wf.trace_scale
        sensor_transform = wf.sensor_transform

        LTL = leadfield.T @ leadfield
        adjacency = build_source_adjacency(forward["src"], verbose=self.verbose)
        Lap = laplacian(adjacency)

        # Fractional Laplacian power: L^p = U diag(λ_i^p) U^T
        p = self.laplacian_power
        if p == 1.0:
            penalty = Lap.toarray() if issparse(Lap) else np.asarray(Lap, dtype=float)
            try:
                max_eig_penalty = float(
                    np.maximum(
                        eigsh(Lap, k=1, which="LM", return_eigenvectors=False)[0], 0.0
                    )
                )
            except Exception:
                max_eig_penalty = float(np.linalg.eigvalsh(penalty).max())
        else:
            Lap_dense = Lap.toarray() if issparse(Lap) else np.asarray(Lap, dtype=float)
            eigvals, eigvecs = np.linalg.eigh(Lap_dense)
            eigvals = np.maximum(eigvals, 0.0)  # clamp numerical noise
            penalty = eigvecs * (eigvals**p) @ eigvecs.T
            max_eig_penalty = float(eigvals.max() ** p)

        # Free orientation: expand penalty from (n_pos, n_pos) to (n_dipoles, n_dipoles)
        n_orient = getattr(self, "_n_orient", 1)
        if n_orient > 1 and penalty.shape[0] != LTL.shape[0]:
            penalty = np.kron(penalty, np.eye(n_orient))

        if self.sensitivity_weighting:
            blocks = leadfield.reshape(len(leadfield), -1, n_orient)
            sensitivity = np.linalg.norm(blocks, axis=(0, 2))
            weights = np.repeat(sensitivity, n_orient)
            penalty = weights[:, None] * penalty * weights[None, :]
            max_eig_penalty = float(np.linalg.eigvalsh(penalty)[-1])

        if alpha == "auto":
            r_grid = np.asarray(self.r_values, dtype=float)
        else:
            r_grid = np.asarray([float(alpha)], dtype=float)
        max_eig_LTL = float(np.linalg.svd(leadfield, compute_uv=False).max() ** 2)
        scale = max_eig_LTL / max(max_eig_penalty, 1e-15)
        self.alphas = list(r_grid * scale)

        inverse_operators = []
        for alpha in self.alphas:
            M = LTL + float(alpha) * penalty
            # Add small diagonal for numerical stability (Laplacian has zero eigenvalues)
            M += self.eps * np.trace(M) / M.shape[0] * np.eye(M.shape[0])
            kernel_eff = np.linalg.solve(M, leadfield.T)
            inverse_operators.append(
                (float(leadfield_scale) * kernel_eff) @ sensor_transform
            )

        self.inverse_operators = [
            InverseOperator(inverse_operator, self.name)
            for inverse_operator in inverse_operators
        ]
        return self
