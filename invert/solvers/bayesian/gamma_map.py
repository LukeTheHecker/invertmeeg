import mne
import numpy as np
from scipy.sparse.csgraph import laplacian

from invert.util import build_source_adjacency

from ..base import BaseSolver, InverseOperator, SolverMeta
from ._map import covariance_basis, fit_data, map_kernel


class SolverGammaMAP(BaseSolver):
    """Class for the Gamma Maximum A Posteriori (Gamma-MAP) inverse solution [1].

    Optional smoothing uses a symmetric square root of the source prior.

    References
    ----------
    Wipf, D., & Nagarajan, S. (2009). A unified Bayesian framework for MEG/EEG
    source imaging. NeuroImage, 44(3), 947-966.

    """

    meta = SolverMeta(
        acronym="Gamma-MAP",
        full_name="Gamma Maximum A Posteriori",
        category="Bayesian",
        description=(
            "Sparse Bayesian inverse solution using evidence maximization "
            "within the unified Bayesian source imaging framework."
        ),
        references=[
            "Wipf, D., & Nagarajan, S. (2009). A unified Bayesian framework for MEG/EEG source imaging. NeuroImage, 44(3), 947–966.",
        ],
    )

    def __init__(self, name="Gamma-MAP", **kwargs):
        self.name = name
        return super().__init__(**kwargs)

    def make_inverse_operator(
        self,
        forward,
        mne_obj=None,
        *args,
        alpha="auto",
        noise_cov: mne.Covariance | None = None,
        smoothness_prior=False,
        max_iter=100,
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
        alpha : str/ float
            The regularization parameter.
        max_iter : int
            Maximum numbers of iterations to find the optimal hyperparameters.

        smoothness_prior : bool



        Return
        ------
        self : object returns itself for convenience

        """
        super().make_inverse_operator(
            forward, mne_obj, *args, alpha=alpha, noise_cov=noise_cov, **kwargs
        )
        wf = self.prepare_whitened_forward(noise_cov)
        leadfield = self.leadfield
        n_chans, n_dipoles = leadfield.shape
        data = wf.sensor_transform @ self.unpack_data_obj(mne_obj)
        gain = wf.G_white
        self.gradient = None
        self.sigma_s = None
        if smoothness_prior:
            adjacency = build_source_adjacency(self.forward["src"], verbose=0)
            self.gradient = laplacian(adjacency).toarray().astype(float)
            self.sigma_s = np.abs(self.gradient)
        basis = covariance_basis(self.sigma_s)
        dictionary = gain if basis is None else gain @ basis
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

    def make_gamma_map_inverse_operator(self, B, alpha, max_iter=100):
        """Fit at a fixed absolute noise variance in the supplied data units."""
        basis = covariance_basis(self.sigma_s)
        dictionary = self.leadfield if basis is None else self.leadfield @ basis
        return map_kernel(dictionary, B, alpha, max_iter, basis=basis)

    @staticmethod
    def frob(x):
        if len(x.shape) == 1:
            x = x[:, np.newaxis]
        return np.sqrt(np.trace(x @ x.T))
