import mne
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from invert import Solver
from invert.simulate.spatial import sample_oriented_gain
from invert.solver_registry import get_orientation_capabilities, iter_solver_specs
from invert.solvers.base import BaseSolver


def test_cortical_loose_prior_endpoints_and_kernel(
    forward_model_free_surface, simulated_evoked_free_surface
):
    fwd, ev = forward_model_free_surface, simulated_evoked_free_surface

    def fitted(**kwargs):
        s = Solver("mne", **kwargs)
        s.make_inverse_operator(fwd, ev, alpha=0.1)
        return s

    fixed = fitted(orientation="fixed").apply_inverse_operator(ev)
    np.testing.assert_allclose(
        fitted(loose=0).apply_inverse_operator(ev).data, fixed.data, rtol=1e-10
    )
    free = fitted(orientation="free").apply_inverse_operator_vector(ev)
    np.testing.assert_allclose(
        fitted(loose=1).apply_inverse_operator_vector(ev).data,
        free.data,
        rtol=1e-9,
        atol=1e-10,
    )
    loose = fitted(loose=0.35)
    prior = np.tile([0.35, 0.35, 1.0], fwd["nsource"])
    G = loose._sensor_transform @ loose.forward["sol"]["data"]
    expected = (
        (prior[:, None] * G.T)
        @ np.linalg.inv((G * prior) @ G.T + loose.alphas[0] * np.eye(len(G)))
        @ loose._sensor_transform
    )
    np.testing.assert_allclose(loose.inverse_operators[0].data[0], expected, atol=1e-10)
    with pytest.raises(ValueError):
        fitted(loose=1.1)


def test_pca_training_epochs_and_reference(
    forward_model_discrete_free, simulated_evoked_discrete_free
):
    fwd, ev = forward_model_discrete_free, simulated_evoked_discrete_free
    # Opposite polarity trials cancel under averaging and retain the same direction.
    epochs = mne.EpochsArray(np.stack([ev.data, -ev.data]), ev.info, verbose=False)
    first = Solver("mne", orientation="pca")
    first.make_inverse_operator(
        fwd, orientation_data=epochs, alpha=0.1, noise_cov=mne.make_ad_hoc_cov(ev.info)
    )
    second = Solver("mne", orientation="pca")
    shifted = fwd.copy()
    offset = np.random.default_rng(42).normal(size=(1, 3 * fwd["nsource"]))
    shifted["sol"]["data"] = shifted["sol"]["data"] + offset
    second.make_inverse_operator(
        shifted,
        orientation_data=ev.copy().reorder_channels(ev.ch_names[::-1]),
        alpha=0.1,
        noise_cov=mne.make_ad_hoc_cov(ev.info),
    )
    np.testing.assert_allclose(
        abs(
            np.sum(
                first.orientation_directions_ * second.orientation_directions_, axis=-1
            )
        ),
        1.0,
        atol=1e-9,
    )
    np.testing.assert_allclose(
        first.forward["source_nn"], first.orientation_directions_
    )
    with pytest.raises(ValueError, match="zero data"):
        first.make_inverse_operator(
            fwd, orientation_data=mne.EvokedArray(np.zeros_like(ev.data), ev.info)
        )


def test_sensor_units_leave_mixed_whitened_metric_invariant():
    info = mne.create_info(["e1", "e2", "m1", "m2"], 100, ["eeg", "eeg", "mag", "mag"])
    noise = np.array(
        [[2, 0.2, 0.1, 0], [0.2, 1, 0, 0.1], [0.1, 0, 1.5, 0.4], [0, 0.1, 0.4, 1.0]]
    )
    proj = np.eye(4)
    proj[:2, :2] -= 0.5
    scale = np.array([1e-6, 1e-6, 1e-13, 1e-13])
    a, _ = BaseSolver._whitener_for_channels(noise, proj, info)
    b, _ = BaseSolver._whitener_for_channels(noise * scale[:, None] * scale, proj, info)
    a = a @ proj
    b = (b @ proj) * scale
    assert a.shape[0] == b.shape[0] == 3
    np.testing.assert_allclose(a.T @ a, b.T @ b, atol=1e-10)


def test_simulated_directions_reproject_under_basis_change(forward_model_discrete_free):
    fwd = forward_model_discrete_free
    n = fwd["nsource"]
    rotate = Rotation.random(n, random_state=17).as_matrix()
    copy = fwd.copy()
    copy["source_nn"] = rotate.transpose(0, 2, 1).reshape(-1, 3)
    G = fwd["sol"]["data"]
    copy["sol"]["data"] = np.einsum(
        "mni,nij->mnj", G.reshape(len(G), n, 3), rotate
    ).reshape(G.shape)
    a, q = sample_oriented_gain(fwd, np.random.default_rng(17))
    b, q2 = sample_oriented_gain(copy, np.random.default_rng(17))
    np.testing.assert_allclose(q, q2)
    np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-12)


def test_grid_scan_matches_single_dipole_projection(
    forward_model_discrete_free, simulated_evoked_discrete_free
):
    fwd, ev = forward_model_discrete_free, simulated_evoked_discrete_free
    solver = Solver("ecd", orientation="free")
    solver.make_inverse_operator(fwd, ev)
    G = solver._sensor_transform @ fwd["sol"]["data"]
    Y = solver._sensor_transform @ ev.data
    bases = G.reshape(len(G), -1, 3).transpose(1, 0, 2)
    explained = np.array(
        [np.linalg.norm(b @ np.linalg.pinv(b, rcond=1e-10) @ Y) ** 2 for b in bases]
    )
    assert solver.dipole_index == explained.argmax()
    np.testing.assert_allclose(solver.gof, explained.max() / np.linalg.norm(Y) ** 2)
    assert np.isfinite(solver.apply_inverse_operator_vector(ev).data).all()


@pytest.mark.parametrize(
    "sid",
    [
        s.solver_id
        for s in iter_solver_specs(include_internal=False)
        if "free" not in get_orientation_capabilities(s.solver_id)["modes"]
    ],
)
def test_unsupported_free_rejected_during_fit(
    sid, forward_model_free_surface, simulated_evoked_free_surface
):
    solver = Solver(sid, orientation="free")
    with pytest.raises(ValueError, match="does not support orientation='free'"):
        solver.make_inverse_operator(
            forward_model_free_surface, simulated_evoked_free_surface, alpha=0.1
        )


def test_mixed_prior_topology_and_volume_laterality(sensor_info):
    from invert.forward import create_forward_model
    from invert.util import build_source_adjacency
    from invert.util.util import pos_from_forward_info

    fwd = create_forward_model(
        info=sensor_info,
        src="mixed",
        sampling="ico1",
        grid_mm=10,
        volume_labels=["Left-Thalamus-Proper", "Right-Thalamus-Proper"],
        add_interpolator=False,
    )
    info = sensor_info
    ev = mne.EvokedArray(
        np.random.default_rng(16).normal(size=(len(info.ch_names), 8)), info, tmin=-0.01
    )
    solver = Solver("mne", loose={"surface": 0, "volume": 1})
    solver.make_inverse_operator(fwd, ev, alpha=0.1)
    stc = solver.apply_inverse_operator_vector(ev)
    assert type(stc) is mne.MixedVectorSourceEstimate
    np.testing.assert_allclose(stc.times, ev.times, rtol=0, atol=1e-14)
    cut = sum(len(v) for v in stc.vertices[:2])
    normals = solver.forward["source_nn"].reshape(-1, 3, 3)[:cut, -1]
    normal_signal = np.einsum("ni,nit->nt", normals, stc.data[:cut])
    np.testing.assert_allclose(
        stc.data[:cut], normals[:, :, None] * normal_signal[:, None], atol=1e-10
    )
    assert np.any(stc.data[cut:])
    adjacency = build_source_adjacency(fwd["src"])
    for boundary in np.cumsum([len(v) for v in stc.vertices])[:-1]:
        assert adjacency[:boundary, boundary:].nnz == 0
    pos, meta = pos_from_forward_info(fwd)
    assert meta["coord_frame"] == "mni"
    split = cut + len(stc.vertices[2])
    assert np.all(pos[cut:split, 0] < 0) and np.all(pos[split:, 0] > 0)
