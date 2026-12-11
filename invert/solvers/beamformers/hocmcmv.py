import warnings
from copy import deepcopy

import mne
import numpy as np

from ..base import InverseOperator, SolverMeta
from .base_beamformer import BaseBeamformer
from .utils import build_covariance_candidates


class SolverHOCMCMV(BaseBeamformer):
    """Class for the Higher-Order Covariance Multiple Constrained Minimum Variance (HOCMCMV)
        Beamformer variant.

    The implementation scales each inverse-covariance filter by a scalar
    involving a covariance power. With finite nonzero weights, the default
    unit-norm normalization cancels this factor, so changing ``order``
    cannot change the filter direction. This differs from applying a
    higher inverse power directly to the gain as in the reference. Despite
    the historical name, this implementation imposes no joint constraints
    across locations.

    References
    ----------
    [1] Jonmohamadi, Y., Poudel, G., Innes, C., Weiss, D., Krueger, R., & Jones,
    R. (2014). Comparison of beamformers for EEG source signal reconstruction.
    Biomedical Signal Processing and Control, 14, 175-188.

    """

    SUPPORTS_VECTOR_ORIENTATION = True

    meta = SolverMeta(
        slug="hocmcmv",
        full_name="Higher-Order Covariance Multiple Constrained Minimum Variance",
        category="Beamformers",
        description=(
            "Per-location inverse-covariance filters with order-dependent scaling "
            "that cancels under default unit-norm normalization. No joint constraints."
        ),
        references=[
            "Jonmohamadi, Y., Poudel, G., Innes, C., Weiss, D., Krueger, R., & Jones, R. "
            "(2014). Comparison of beamformers for EEG source signal reconstruction. "
            "Biomedical Signal Processing and Control, 14, 175-188.",
        ],
    )

    def __init__(
        self, name="HOCMCMV Beamformer", reduce_rank=True, rank="auto", **kwargs
    ):
        self.name = name
        return super().__init__(reduce_rank=reduce_rank, rank=rank, **kwargs)

    def make_inverse_operator(
        self,
        forward,
        mne_obj=None,
        *args,
        weight_norm=True,
        alpha="auto",
        noise_cov: mne.Covariance | None = None,
        cov_reg: str = "oas",
        cov_reg_beta: float = 0.05,
        cov_reg_cond_target: float = 1e4,
        order=3,
        verbose=0,
        **kwargs,
    ):
        """Calculate inverse operator.

        Parameters
        ----------
        forward : mne.Forward
            The mne-python Forward model instance.
        mne_obj : [mne.Evoked, mne.Epochs, mne.io.Raw]
            The MNE data object.
        weight_norm : bool
            Normalize the filter weight matrix W to unit length of the columns.
        alpha : float
            The regularization parameter.
        order : int
            The order of the covariance matrix. Should be a positive integer not
            evenly divisible by two {3, 5, 7, ...}

        Return
        ------
        self : object returns itself for convenience
        """
        warnings.warn(
            "HOCMCMV is a legacy per-location filter. It does not impose joint "
            "constraints. For scalar higher-order unit gain use HOCMV with "
            "formulation='reference'.",
            RuntimeWarning,
            stacklevel=2,
        )
        super().make_inverse_operator(
            forward, mne_obj, *args, alpha=alpha, noise_cov=noise_cov, **kwargs
        )
        wf = self.prepare_whitened_forward(noise_cov)
        data = self.unpack_data_obj(mne_obj)

        leadfield = wf.G_white
        norms = self.gain_norms(leadfield)
        leadfield = np.divide(
            leadfield, norms, out=np.zeros_like(leadfield), where=norms > 0
        )
        n_chans, n_dipoles = leadfield.shape

        self.weight_norm = weight_norm

        y = wf.sensor_transform @ data
        I = np.identity(n_chans)

        # Recompute regularization based on the max eigenvalue of the Covariance
        # Matrix (opposed to that of the leadfield)
        y -= y.mean(axis=1, keepdims=True)
        C = self.data_covariance(y, center=False, ddof=1)
        cov_mats, self.alphas, cov_meta = build_covariance_candidates(
            C=C,
            I=I,
            alpha=self.alpha,
            get_alphas_fn=self.get_alphas,
            n_samples=int(y.shape[1]),
            cov_reg=cov_reg,
            cov_reg_beta=float(cov_reg_beta),
            cov_reg_cond_target=float(cov_reg_cond_target),
        )
        if "oas_shrinkage" in cov_meta:
            self._cov_reg_oas_shrinkage = float(cov_meta["oas_shrinkage"])

        inverse_operators = []
        for cov_mat in cov_mats:
            C_inv = self.robust_inverse(cov_mat)
            if self._n_orient == 3:
                U = C_inv @ leadfield
                powered = (
                    np.linalg.matrix_power(
                        C_inv / max(np.linalg.norm(C_inv, 2), np.finfo(float).tiny),
                        order,
                    )
                    if weight_norm
                    else np.linalg.matrix_power(C_inv, order)
                )
                W = self.block_filter(
                    leadfield,
                    U,
                    powered @ leadfield,
                    sqrt=True,
                    noise_normalize=weight_norm,
                )
                inverse_operators.append(W.T @ wf.sensor_transform)
                continue
            C_inv_n = self.compute_matrix_power_robust(deepcopy(C_inv), order)

            upper = C_inv @ leadfield
            lower = np.sqrt(
                abs(np.einsum("ij,jk,ki->i", leadfield.T, C_inv_n, leadfield))
            )
            W = upper / lower

            if self.weight_norm:
                W /= np.linalg.norm(W, axis=0)

            inverse_operator = W.T @ wf.sensor_transform
            inverse_operators.append(inverse_operator)

        self.inverse_operators = [
            InverseOperator(inverse_operator, self.name)
            for inverse_operator in inverse_operators
        ]
        return self
