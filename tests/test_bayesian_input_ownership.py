"""Direct numerical calls must also accept read-only sensor arrays."""

import numpy as np
import pytest

from invert import Solver


@pytest.mark.parametrize(
    "name", ["bcs", "gamma-map", "source-map-msp", "gamma-map-msp"]
)
def test_sensor_input_is_read_only(name, monkeypatch):
    rng = np.random.default_rng(59)
    data = rng.normal(size=(5, 12))
    data.flags.writeable = False
    model = Solver(name)
    model.leadfield = rng.normal(size=(5, 7))
    if name == "bcs":
        model._col_norms = np.linalg.norm(model.leadfield, axis=0)
        model.leadfield_norm = model.leadfield / model._col_norms
        result = model.calc_bcs_solution(data, max_iter=2)
    elif name == "gamma-map":
        model.sigma_s = np.eye(7)
        result = model.make_gamma_map_inverse_operator(data, 0.1, max_iter=2)
    else:
        monkeypatch.setattr(
            model, "get_smooth_prior_cov", lambda gain, order: (gain, np.eye(7))
        )
        result = model.make_source_map_inverse_operator(data, 0.1, max_iter=2)
    assert np.isfinite(result).all()
