"""Plain ReciPSIICOS Beamformer."""

from __future__ import annotations

import mne
import numpy as np

try:
    from scipy.linalg import svd
except ImportError:
    from numpy.linalg import svd

from ..base import InverseOperator, SolverMeta
from .base_beamformer import BaseBeamformer
from .utils import (
    _cov,
    _lcmv_inverse_operator,
    _psd_spectral_flip,
    _Q_power,
    _svd_rank_from_energy,
    _unvec,
    _vec,
    _virtual_sensors,
)


class SolverReciPSIICOSPlain(BaseBeamformer):
    """
    Plain ReciPSIICOS Beamformer for M/EEG inverse solution.

    Note: Kronecker-product column operations in ``_Q_power`` assume a scalar
    leadfield, so free orientation must be PCA-reduced first.

    Projects the data covariance onto the power subspace defined by the
    leadfield topographies to suppress cross-talk from correlated sources.

    References
    ----------
    [1] Kuznetsova, A., Nurislamova, Y., & Ossadtchi, A. (2021). Modified
        covariance beamformer for solving MEG inverse problem in the environment
        with correlated sources. Neuroimage, 228, 117677.
    """

    SUPPORTS_VECTOR_ORIENTATION: bool = False

    meta = SolverMeta(
        slug="recipsiicos_plain",
        full_name="ReciPSIICOS (plain)",
        category="Beamformers",
        description=(
            "ReciPSIICOS-style beamformer that projects the covariance into a "
            "leadfield power subspace to reduce cross-talk from correlated sources."
        ),
        references=[
            "Kuznetsova, A., Nurislamova, Y., & Ossadtchi, A. (2021). Modified "
            "covariance beamformer for solving MEG inverse problem in the environment "
            "with correlated sources. NeuroImage, 228, 117677.",
        ],
    )

    def __init__(
        self, name="ReciPSIICOS-Plain", reduce_rank=True, rank="auto", **kwargs
    ):
        self.name = name
        return super().__init__(reduce_rank=reduce_rank, rank=rank, **kwargs)

    def make_inverse_operator(
        self,
        forward,
        mne_obj=None,
        *args,
        alpha="auto",
        noise_cov: mne.Covariance | None = None,
        virtual_sensor_energy=0.99,
        pwr_energy=0.8,
        pwr_rank=None,
        spectral_flip=True,
        verbose=0,
        **kwargs,
    ):
        """
        Calculate inverse operator using plain ReciPSIICOS method.

        Parameters
        ----------
        forward : mne.Forward
            The mne-python Forward model instance.
        mne_obj : [mne.Evoked, mne.Epochs, mne.io.Raw]
            The MNE data object.
        alpha : float or 'auto'
            The regularization parameter for LCMV backend.
        noise_cov : array, optional
            Noise covariance matrix for whitening.
        virtual_sensor_energy : float
            Fraction of leadfield energy to retain (default: 0.99)
        pwr_energy : float
            Fraction of power subspace energy to retain (default: 0.995)
        pwr_rank : int, optional
            Explicit power subspace rank (overrides pwr_energy)
        spectral_flip : bool
            Apply spectral flip to ensure PSD (default: True)

        Returns
        -------
        self : object
            Returns itself for convenience
        """
        super().make_inverse_operator(
            forward, mne_obj, *args, alpha=alpha, noise_cov=noise_cov, **kwargs
        )
        data = self.unpack_data_obj(mne_obj)

        # 1) Whiten leadfield and data via standard pipeline (SSP + noise whitening)
        wf = self.prepare_whitened_forward(noise_cov)
        col_norms = np.linalg.norm(wf.G_white, axis=0)
        col_norms = np.maximum(col_norms, 1e-30)
        L = wf.G_white / col_norms
        Yw = wf.sensor_transform @ data

        # 2) Virtual sensors via leadfield SVD
        UrT, Lr = _virtual_sensors(L, keep_energy=virtual_sensor_energy)
        Yr = UrT @ Yw

        # 3) Data covariance in reduced space
        Cr = _cov(Yr)

        # 4) Plain ReciPSIICOS projection
        Ct = self._project_covariance_plain(
            Cr, Lr, pwr_energy=pwr_energy, pwr_rank=pwr_rank
        )

        # 5) Spectral flip
        if spectral_flip:
            Ct = _psd_spectral_flip(Ct)

        # 6) Build inverse operators for different regularization values
        # ReciPSIICOS uses trace-shrinkage regularization: C + lam*trace(C)/m*I,
        # where lam is dimensionless. Do NOT eigenvalue-scale it.
        if alpha == "auto":
            reg_values = np.logspace(-6, 1, self.n_reg_params)
        else:
            reg_values = np.asarray([float(alpha)], dtype=float)
        self.alphas = list(np.asarray(reg_values, dtype=float))

        inverse_operators = []
        for reg in self.alphas:
            W_reduced = _lcmv_inverse_operator(Lr, Ct, reg=reg)
            # Map from reduced whitened space back to raw sensor space
            W_full = W_reduced @ UrT @ wf.sensor_transform
            inverse_operator = W_full
            inverse_operators.append(inverse_operator)

        self.inverse_operators = [
            InverseOperator(inv_op, self.name) for inv_op in inverse_operators
        ]
        return self

    def _project_covariance_plain(
        self,
        Cr: np.ndarray,
        Lr: np.ndarray,
        pwr_energy: float = 0.99,
        pwr_rank: int | None = None,
    ) -> np.ndarray:
        """Plain ReciPSIICOS: project vec(C) onto span{vec(g_i g_i^T)}."""
        Qp = _Q_power(Lr)
        U, s, _ = svd(Qp, full_matrices=False)

        if pwr_rank is None:
            k = _svd_rank_from_energy(s, pwr_energy)
        else:
            k = min(pwr_rank, U.shape[1])
        Uk = U[:, :k]

        v = _vec(Cr)
        v_tilde = Uk @ (Uk.T @ v)
        Ct = _unvec(v_tilde, Cr.shape[0])
        return Ct
