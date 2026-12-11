from __future__ import annotations

import logging
from typing import Any

import mne
import numpy as np

from ..base import BaseSolver, InverseOperator, SolverMeta

logger = logging.getLogger(__name__)


class SolverECD(BaseSolver):
    """Equivalent Current Dipole (ECD) fitting on a discretized source grid.

    This solver performs a grid-search over the candidate source locations
    provided by the forward model and selects the location with the highest
    goodness-of-fit (least-squares projection of the data).

    Notes
    -----
    - Free orientation fits the observable moment components jointly at each site.
    - The returned estimate is sparse (one non-zero vertex).
    """

    SUPPORTS_VECTOR_ORIENTATION = True

    meta = SolverMeta(
        acronym="ECD",
        full_name="Equivalent Current Dipole",
        category="Dipole Fitting",
        description=(
            "Grid-search ECD fitting on the forward-model source grid. Selects the "
            "single best-fitting dipole and estimates its moment time course."
        ),
        references=[
            "Mosher, J. C., Lewis, P. S., & Leahy, R. M. (1992). Multiple dipole modeling and localization from spatiotemporal MEG data. IEEE Transactions on Biomedical Engineering, 39(6), 541–557.",
        ],
    )

    def __init__(self, name: str = "Equivalent Current Dipole", **kwargs: Any) -> None:
        self.name = name
        self.dipole_index: int | None = None
        self.gof: float | None = None
        super().__init__(**kwargs)

    def make_inverse_operator(  # type: ignore[override]
        self,
        forward,
        mne_obj,
        *args: Any,
        alpha: str | float = "auto",
        noise_cov: mne.Covariance | None = None,
        tmin: float | None = None,
        tmax: float | None = None,
        **kwargs: Any,
    ):
        super().make_inverse_operator(
            forward, mne_obj, *args, alpha=alpha, noise_cov=noise_cov, **kwargs
        )
        wf = self.prepare_whitened_forward(noise_cov)

        data = self.unpack_data_obj(mne_obj)
        data = wf.sensor_transform @ data
        sfreq = float(self.obj_info["sfreq"])
        if tmin is not None or tmax is not None:
            start = 0 if tmin is None else int(round((tmin - self.tmin) * sfreq))
            stop = (
                data.shape[1]
                if tmax is None
                else int(round((tmax - self.tmin) * sfreq))
            )
            start = int(np.clip(start, 0, data.shape[1]))
            stop = int(np.clip(stop, start + 1, data.shape[1]))
            data = data[:, start:stop]

        leadfield = wf.G_white
        n_chans, n_columns = leadfield.shape
        blocks = leadfield.reshape(n_chans, -1, self._n_orient).transpose(1, 0, 2)
        u, sig, vt = np.linalg.svd(blocks, full_matrices=False)
        observable = sig > sig[:, :1] * 1e-10
        projected = (u.transpose(0, 2, 1) @ data) * observable[:, :, None]
        energy = np.sum(projected**2, axis=(1, 2))
        best = int(energy.argmax())
        total_energy = np.sum(data**2)
        gof = energy / total_energy if total_energy else np.zeros_like(energy)
        inverse_sig = np.divide(
            1, sig[best], out=np.zeros_like(sig[best]), where=observable[best]
        )
        kernel = np.zeros((n_columns, n_chans))
        start = best * self._n_orient
        kernel[start : start + self._n_orient] = (vt[best].T * inverse_sig) @ u[best].T

        self.dipole_index = best
        self.gof = float(gof[best])

        self.inverse_operators = [
            InverseOperator(kernel @ wf.sensor_transform, self.name)
        ]
        return self
