import logging

import mne
import numpy as np

from ..base import BaseSolver, InverseOperator, SolverMeta

logger = logging.getLogger(__name__)


class SolverMNE(BaseSolver):
    """Class for the Minimum Norm Estimate (MNE) inverse solution [1].

    The formulas provided by [2] were used for implementation.

    References
    ----------
    [1] Pascual-Marqui, R. D. (1999). Review of methods for solving the EEG
        inverse problem. International journal of bioelectromagnetism, 1(1), 75-86.

    [2] Grech, R., Cassar, T., Muscat, J., Camilleri, K. P., Fabri, S. G.,
        Zervakis, M., ... & Vanrumste, B. (2008). Review on solving the inverse
        problem in EEG source analysis. Journal of neuroengineering and
        rehabilitation, 5(1), 1-33.
    """

    meta = SolverMeta(
        acronym="MNE",
        full_name="Minimum Norm Estimate",
        category="Minimum Norm",
        description=(
            "Classic L2 minimum-norm inverse solution. Estimates source currents "
            "by minimising the L2 norm of the source distribution subject to the "
            "data fit constraint."
        ),
        references=[
            "Hämäläinen, M. S., & Ilmoniemi, R. J. (1994). Interpreting magnetic fields of the brain: minimum norm estimates. Medical & Biological Engineering & Computing, 32(1), 35–42.",
        ],
    )
    SUPPORTS_VECTOR_ORIENTATION: bool = True

    SUPPORTS_LOOSE_ORIENTATION = True

    def __init__(
        self,
        name="Minimum Norm Estimate",
        use_noise_whitener: bool = True,
        depth: float | None = None,
        depth_limit: float = 10.0,
        loose: float | dict[str, float] | None = None,
        rank_tol: float = 1e-12,
        eps: float = 1e-15,
        **kwargs,
    ):
        self.name = name
        self.use_noise_whitener = bool(use_noise_whitener)
        if depth is not None and (not np.isfinite(depth) or not 0 <= depth <= 1):
            raise ValueError("depth must be None or a finite value in [0, 1]")
        if not np.isfinite(depth_limit) or depth_limit < 1:
            raise ValueError("depth_limit must be finite and at least 1")
        if loose is not None and kwargs.get("orientation", "loose") != "loose":
            raise ValueError("A loose prior requires orientation='loose'")
        if loose is not None:
            kwargs["orientation"] = "loose"
        self.loose = 0.2 if loose is None else loose
        self.depth = depth
        self.depth_limit = float(depth_limit)
        self.rank_tol = float(rank_tol)
        self.eps = float(eps)
        if depth is not None:
            kwargs["use_depth_weighting"] = False
        super().__init__(**kwargs)
        self.require_recompute = False
        self.require_data = False

    def make_inverse_operator(
        self,
        forward,
        *args,
        alpha="auto",
        noise_cov: mne.Covariance | None = None,
        verbose=0,
        **kwargs,
    ):
        """Calculate inverse operator.

        Parameters
        ----------
        forward : mne.Forward
            The mne-python Forward model instance.
        alpha : float
            The regularization parameter. When set to a float, it is scaled
            by the largest eigenvalue of L @ L.T.
        noise_cov : numpy.ndarray | None
            Optional sensor noise covariance used for whitening when
            ``use_noise_whitener=True``.

        Return
        ------
        self : object returns itself for convenience
        """
        super().make_inverse_operator(
            forward, *args, reference=None, alpha=alpha, noise_cov=noise_cov, **kwargs
        )
        if noise_cov is not None:
            self.coerce_noise_cov(noise_cov)

        if self.use_noise_whitener:
            if noise_cov is None:
                wf = self.prepare_whitened_forward(
                    None,
                    apply_projector_when_no_cov=True,
                    rank_tol=self.rank_tol,
                    eps=self.eps,
                )
            else:
                wf = self.prepare_whitened_forward(
                    noise_cov,
                    rank_tol=self.rank_tol,
                    eps=self.eps,
                )
        else:
            wf = self.prepare_whitened_forward(None)
        if wf.whitener_mode not in ("projected", "none"):
            logger.warning("MNE whitener fallback used: %s", wf.whitener_mode)

        leadfield_sensor = wf.G_white
        sensor_transform = wf.sensor_transform
        prior_sqrt = np.ones(leadfield_sensor.shape[1])
        if self.depth is not None and self.depth > 0:
            # Build the prior after channel selection, SSP and whitening.
            n_orient = self._n_orient
            blocks = leadfield_sensor.reshape(leadfield_sensor.shape[0], -1, n_orient)
            sensitivity = (
                np.linalg.norm(blocks.transpose(1, 0, 2), ord=2, axis=(1, 2)) ** 2
            )
            maximum = float(sensitivity.max())
            if maximum > 0:
                relative = np.maximum(sensitivity / maximum, 1 / self.depth_limit**2)
                prior_sqrt = np.repeat(relative ** (-self.depth / 2), n_orient)
        if self.effective_orientation_ == "loose":
            kinds = {"surf": "surface", "vol": "volume", "discrete": "discrete"}
            setting = self.loose
            if not isinstance(setting, dict) and any(
                space["type"] == "surf" for space in self.forward["src"]
            ):
                setting = {
                    kinds[space["type"]]: setting if space["type"] == "surf" else 1.0
                    for space in self.forward["src"]
                }
            prior_sqrt *= np.sqrt(
                mne.forward.compute_orient_prior(self.forward, setting, verbose=False)
            )
        effective_gain = leadfield_sensor * prior_sqrt

        # Keep alpha scaling consistent with the actual leadfield used to build K.
        self.get_alphas(reference=effective_gain @ effective_gain.T)

        inverse_operators = []
        if self.use_noise_whitener:
            U, singular_values, Vt = np.linalg.svd(effective_gain, full_matrices=False)
            svd = (U, singular_values, Vt)
            for alpha in self.alphas:
                kernel_eff = self.solve_tikhonov_svd(
                    effective_gain,
                    float(alpha),
                    left_scale=prior_sqrt,
                    svd=svd,
                    eps=self.eps,
                )
                inverse_operators.append(kernel_eff @ sensor_transform)
        else:
            LLT = effective_gain @ effective_gain.T
            I = np.identity(int(leadfield_sensor.shape[0]))
            for alpha in self.alphas:
                kernel_eff = (
                    prior_sqrt[:, None]
                    * np.linalg.solve(LLT + float(alpha) * I, effective_gain).T
                )
                inverse_operators.append(kernel_eff @ sensor_transform)

        self.inverse_operators = [
            InverseOperator(inverse_operator, self.name)
            for inverse_operator in inverse_operators
        ]
        return self
