import mne
import numpy as np
from scipy.sparse.csgraph import laplacian

from invert.util import build_source_adjacency

from ..base import BaseSolver, InverseOperator, SolverMeta
from ._map import fit_data, map_kernel, patch_basis


class SolverGammaMAPMSP(BaseSolver):
    """Class for the Gamma Maximum A Posteriori (Gamma-MAP) inverse solution
    using multiple sparse priors (MSP).

    The patch basis is a package-specific adaptation. The same normalized
    basis is used for fitting and reconstruction.

    References
    ----------
    Wipf, D., & Nagarajan, S. (2009). A unified Bayesian framework for MEG/EEG
    source imaging. NeuroImage, 44(3), 947-966.

    """

    meta = SolverMeta(
        acronym="Gamma-MAP-MSP",
        full_name="Gamma MAP with MSP Priors",
        category="Bayesian",
        description=(
            "Gamma-MAP sparse Bayesian inverse approach combined with MSP-style "
            "spatial smoothness/patch priors."
        ),
        references=[
            "Wipf, D., & Nagarajan, S. (2009). A unified Bayesian framework for MEG/EEG source imaging. NeuroImage, 44(3), 947–966.",
        ],
    )

    def __init__(self, name="Gamma-MAP-MSP", **kwargs):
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
        max_iter : int
            Maximum numbers of iterations to find the optimal hyperparameters.

        p : float
            Ignored for Gamma-MAP. Retained for compatibility.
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
            map_kernel(dictionary, scaled, alpha, max_iter, basis=basis)
            for alpha in self.alphas
        ]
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
        return map_kernel(dictionary, B, alpha, max_iter, basis=basis)

    @staticmethod
    def frob(x):
        if len(x.shape) == 1:
            x = x[:, np.newaxis]
        return np.sqrt(np.trace(x @ x.T))

    def get_smooth_prior_cov(self, L, smoothness_order):
        """Create a smooth prior on the covariance matrix.

        Parameters
        ----------
        L : numpy.ndarray
            Leadfield matrix (channels, dipoles)
        smoothness_order : int
            The higher the order, the smoother the prior.

        Return
        ------
        L : numpy.ndarray
            The smoothed Leadfield matrix (channels, dipoles)
        gradient : numpy.ndarray
            The smoothness gradient (laplacian matrix)

        """
        adjacency = build_source_adjacency(self.forward["src"], verbose=0)
        gradient = laplacian(adjacency).toarray().astype(float)

        for _ in range(smoothness_order):
            gradient = gradient @ gradient
        return L @ patch_basis(L, gradient), gradient
