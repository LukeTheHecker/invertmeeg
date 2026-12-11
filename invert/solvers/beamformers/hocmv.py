import mne
import numpy as np

from ..base import InverseOperator, SolverMeta
from .base_beamformer import BaseBeamformer
from .utils import build_covariance_candidates


class SolverHOCMV(BaseBeamformer):
    """Class for the Higher-Order Covariance Minimum Variance (HOCMV)
        Beamformer variant.

    Set ``formulation="reference"`` for the unit-gain filter in Eq. 22
    of [1]. It applies the requested inverse covariance power directly
    to each normalized leadfield. Small covariance eigenvalues can dominate
    high-order filters, with large losses in noisy localization benchmarks.

    Eq. 11 normalizes each leadfield before imposing unit gain. Thus the
    response to an isolated physical source is scaled by the effective
    leadfield norm. For scalar sources with nonzero sensitivity and
    ``weight_norm=False``, convert the reference estimate to physical
    amplitudes with ``stc.data / solver.leadfield_norms_[:, None]``.
    Zero-sensitivity columns cannot be reconstructed.

    The default ``formulation="legacy"`` preserves the previous inverse-
    covariance direction. Its order-dependent scalar cancels under default
    unit-norm normalization.

    References
    ----------
    [1] Jonmohamadi, Y., Poudel, G., Innes, C., Weiss, D., Krueger, R., & Jones,
    R. (2014). Comparison of beamformers for EEG source signal reconstruction.
    Biomedical Signal Processing and Control, 14, 175-188.

    """

    SUPPORTS_VECTOR_ORIENTATION = True

    meta = SolverMeta(
        slug="hocmv",
        full_name="Higher-Order Covariance Minimum Variance",
        category="Beamformers",
        description=(
            "Choose formulation='reference' for the unit-gain higher-order filter. "
            "The legacy default preserves the first-order filter direction."
        ),
        references=[
            "Jonmohamadi, Y., Poudel, G., Innes, C., Weiss, D., Krueger, R., & Jones, R. "
            "(2014). Comparison of beamformers for EEG source signal reconstruction. "
            "Biomedical Signal Processing and Control, 14, 175-188.",
        ],
    )

    def __init__(
        self,
        name="HOCMV Beamformer",
        reduce_rank=True,
        rank="auto",
        formulation="legacy",
        **kwargs,
    ):
        if formulation not in {"legacy", "reference"}:
            raise ValueError("formulation must be 'legacy' or 'reference'")
        self.formulation = formulation
        self.name = name
        return super().__init__(reduce_rank=reduce_rank, rank=rank, **kwargs)

    def make_inverse_operator(
        self,
        forward,
        mne_obj=None,
        *args,
        weight_norm=None,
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
        weight_norm : bool or None
            Normalize each filter to unit norm. Defaults to False for the
            reference formula to preserve unit gain, and True for legacy.
        alpha : float
            The regularization parameter.
        order : int
            Positive integer covariance power.

        Return
        ------
        self : object returns itself for convenience
        """
        if not isinstance(order, (int, np.integer)) or order < 1:
            raise ValueError("order must be a positive integer")
        if weight_norm is None:
            weight_norm = self.formulation == "legacy"
        super().make_inverse_operator(
            forward, mne_obj, *args, alpha=alpha, noise_cov=noise_cov, **kwargs
        )
        wf = self.prepare_whitened_forward(noise_cov)
        data = self.unpack_data_obj(mne_obj)

        norms = self.gain_norms(wf.G_white)
        self.leadfield_norms_ = norms.copy()
        leadfield = np.divide(
            wf.G_white, norms, out=np.zeros_like(wf.G_white), where=norms > 0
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
                if self.formulation == "reference":
                    U = powered @ leadfield
                W = self.block_filter(
                    leadfield,
                    U,
                    powered @ leadfield,
                    sqrt=self.formulation != "reference",
                    noise_normalize=weight_norm,
                )
                inverse_operators.append(W.T @ wf.sensor_transform)
                continue
            if self.formulation == "reference":
                # A global scale cancels in the unit-gain quotient. Remove it
                # before exponentiation to avoid unit-dependent overflow.
                scale = np.linalg.norm(C_inv, ord=2)
                scaled = C_inv / scale if scale else C_inv
                upper = np.linalg.matrix_power(scaled, order) @ leadfield
                lower = np.sum(leadfield * upper, axis=0)
            else:
                upper = C_inv @ leadfield
                if self.weight_norm:
                    # The positive scalar cancels during normalization.
                    lower = np.ones(leadfield.shape[1])
                else:
                    power = np.linalg.matrix_power(C_inv, order)
                    lower = np.sqrt(
                        np.abs(np.sum(leadfield * (power @ leadfield), axis=0))
                    )
            W = np.divide(upper, lower, out=np.zeros_like(upper), where=lower > 0)
            if self.weight_norm:
                lengths = np.linalg.norm(W, axis=0)
                W = np.divide(W, lengths, out=np.zeros_like(W), where=lengths > 0)

            inverse_operator = W.T @ wf.sensor_transform
            inverse_operators.append(inverse_operator)

        self.inverse_operators = [
            InverseOperator(inverse_operator, self.name)
            for inverse_operator in inverse_operators
        ]
        return self
