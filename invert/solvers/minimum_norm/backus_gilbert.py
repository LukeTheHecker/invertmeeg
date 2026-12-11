import logging

import mne
import numpy as np
from scipy.spatial.distance import cdist

from ..base import BaseSolver, InverseOperator, SolverMeta

logger = logging.getLogger(__name__)


class SolverBackusGilbert(BaseSolver):
    """Backus–Gilbert spatial resolution filters.

    For free orientations, the scalar unit-integral constraint extends to
    three Cartesian constraints. A uniform vector current is reproduced at
    every location on its identifiable subspace. The pseudoinverse projects
    onto that subspace when the integrated gain is rank deficient.

    The resolution penalty at distance d is proportional to
    ``1 + d / distance_scale_mm``. Distances always use the forward's source
    coordinates. The default 1 mm matches the historical millimetre convention.
    Set 1000 mm for the flatter spread weighting previously used when external
    anatomical surfaces were unavailable.
    """

    meta = SolverMeta(
        acronym="BG",
        full_name="Backus–Gilbert",
        category="Minimum Norm",
        description=(
            "Resolution-optimizing linear inverse method that trades off spatial "
            "resolution versus noise amplification using Backus–Gilbert theory."
        ),
        references=[
            "Backus, G., & Gilbert, F. (1968). The resolving power of gross earth data. Geophysical Journal of the Royal Astronomical Society, 16(2), 169–205.",
        ],
    )
    SUPPORTS_VECTOR_ORIENTATION: bool = True

    def __init__(self, name="Backus-Gilbert", distance_scale_mm=1.0, **kwargs):
        self.distance_scale_mm = float(distance_scale_mm)
        if not np.isfinite(self.distance_scale_mm) or self.distance_scale_mm <= 0:
            raise ValueError("distance_scale_mm must be positive and finite")
        self.name = name
        return super().__init__(**kwargs)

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
        wf = self.prepare_whitened_forward(noise_cov)
        leadfield = wf.G_white
        _, n_dipoles = leadfield.shape
        pos = np.asarray(self.forward["source_rr"], dtype=float)
        n_sources = len(pos)
        n_orient = n_dipoles // n_sources  # 1 for fixed, 3 for free
        dist = (1000.0 / self.distance_scale_mm) * cdist(pos, pos)

        # Express a uniform physical field in the internal gain coordinates.
        basis = (
            np.asarray(self.forward["source_nn"]).reshape(n_sources, 3, 3)
            if n_orient == 3
            else np.ones((n_sources, 1, 1))
        )
        output_basis = basis
        if self.depth_weights is not None:
            output_basis = basis * self.depth_weights.reshape(n_sources, n_orient, 1)
        L = leadfield @ output_basis.reshape(n_dipoles, n_orient)

        if n_orient == 3 and self.depth_weights is not None:
            # One sensitivity per location keeps the spread penalty invariant
            # to independent rotations of each local orientation basis.
            physical = leadfield * self.depth_weights
            blocks = physical.reshape(len(physical), n_sources, 3)
            sensitivity = np.linalg.norm(blocks, axis=(0, 2)) ** self.depth_weighting
            leadfield = physical / np.repeat(sensitivity, 3)
        F = leadfield @ leadfield.T
        T_sources = []
        for source_idx in range(n_sources):
            d = np.repeat(dist[source_idx, :], n_orient)
            E_gamma = (leadfield * d) @ leadfield.T + F
            E_gamma_pinv = np.linalg.pinv(E_gamma)
            numerator = E_gamma_pinv @ L
            T_gamma = numerator @ np.linalg.pinv(L.T @ numerator)
            T_sources.append(output_basis[source_idx] @ T_gamma.T)
        T = np.vstack(T_sources)

        inverse_operators = [
            T @ wf.sensor_transform,
        ]

        self.inverse_operators = [
            InverseOperator(inverse_operator, self.name)
            for inverse_operator in inverse_operators
        ]
        return self
