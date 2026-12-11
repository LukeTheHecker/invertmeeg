import warnings

import mne
import numpy as np
from scipy.sparse.csgraph import laplacian

from invert.util import build_source_adjacency

from ..base import BaseSolver, InverseOperator, SolverMeta
from ._map import fit_data, map_kernel, patch_basis


class SolverSourceMAPMSP(BaseSolver):
    """Class for the Source Maximum A Posteriori (Source-MAP) inverse solution
    using multiple sparse priors [1]. The method is conceptually similar to [2],
    but formally not equal.

    The patch basis is a package-specific adaptation. The same normalized
    basis is used for fitting and reconstruction.

    References
    ----------
    [1] Wipf, D., & Nagarajan, S. (2009). A unified Bayesian framework for
    MEG/EEG source imaging. NeuroImage, 44(3), 947-966.

    [2] Friston, K., Harrison, L., Daunizeau, J., Kiebel, S., Phillips, C.,
    Trujillo-Barreto, N., ... & Mattout, J. (2008). Multiple sparse priors for
    the M/EEG inverse problem. NeuroImage, 39(3), 1104-1120.

    """

    meta = SolverMeta(
        acronym="Source-MAP-MSP",
        full_name="Source MAP with MSP Priors",
        category="Bayesian",
        description=(
            "Source-MAP sparse Bayesian inverse approach augmented with MSP-style "
            "spatial priors/patch smoothing (conceptually related to MSP)."
        ),
        references=[
            "Wipf, D., & Nagarajan, S. (2009). A unified Bayesian framework for MEG/EEG source imaging. NeuroImage, 44(3), 947–966.",
            "Friston, K., Harrison, L., Daunizeau, J., Kiebel, S., Phillips, C., Trujillo-Barreto, N., & Mattout, J. (2008). Multiple sparse priors for the M/EEG inverse problem. NeuroImage, 39(3), 1104–1120.",
        ],
    )

    def __init__(self, name="Source-MAP-MSP", **kwargs):
        self.name = name
        return super().__init__(**kwargs)

    def make_inverse_operator(
        self,
        forward,
        mne_obj=None,
        *args,
        alpha="auto",
        noise_cov: mne.Covariance | None = None,
        max_iter=100,
        p=0.5,
        smoothness_order=1,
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
        alpha : float
            The regularization parameter.
        p : 0 < p <= 2
            Hyperparameter which controls sparsity. Default: p = 0.5 (sparse patch weights)
        max_iter : int
            Maximum numbers of iterations to find the optimal hyperparameters.

        smoothness_order : int
            Controls the smoothness prior. The higher this integer, the higher
            the pursued smoothness of the inverse solution.

        Return
        ------
        self : object returns itself for convenience

        """
        super().make_inverse_operator(
            forward, mne_obj, *args, alpha=alpha, noise_cov=noise_cov, **kwargs
        )
        wf = self.prepare_whitened_forward(noise_cov)
        data = wf.sensor_transform @ self.unpack_data_obj(mne_obj)
        gain = wf.G_white
        _, gradient = self.get_smooth_prior_cov(gain, smoothness_order)
        basis = patch_basis(gain, gradient)
        dictionary = gain @ basis
        self.get_alphas(reference=dictionary @ dictionary.T)
        scaled = fit_data(data, dictionary)
        inverse_operators = [
            map_kernel(dictionary, scaled, alpha, max_iter, basis=basis, p=p)
            for alpha in self.alphas
        ]
        if np.any(data) and not any(np.any(k) for k in inverse_operators):
            warnings.warn(
                "Source-MAP-MSP suppressed every patch. Try a smaller alpha "
                "or the convex penalty p=1.",
                RuntimeWarning,
                stacklevel=2,
            )
        self.inverse_operators = [
            InverseOperator(inverse_operator @ wf.sensor_transform, self.name)
            for inverse_operator in inverse_operators
        ]
        return self

    def make_source_map_inverse_operator(
        self, B, alpha, max_iter=100, p=0.5, smoothness_order=1
    ):
        """Fit at a fixed absolute noise variance in the supplied data units."""
        _, gradient = self.get_smooth_prior_cov(self.leadfield, smoothness_order)
        basis = patch_basis(self.leadfield, gradient)
        dictionary = self.leadfield if basis is None else self.leadfield @ basis
        return map_kernel(dictionary, B, alpha, max_iter, basis=basis, p=p)

    @staticmethod
    def frob(x):
        if len(x.shape) == 1:
            x = x[:, np.newaxis]
        return np.sqrt(np.trace(x @ x.T))

    def get_smooth_prior_cov(self, L, smoothness_order):
        adjacency = build_source_adjacency(self.forward["src"], verbose=0)
        gradient = laplacian(adjacency).toarray().astype(float)

        for _i in range(smoothness_order):
            gradient = gradient @ gradient
        return L @ patch_basis(L, gradient), gradient
