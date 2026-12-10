"""Offline checks for vector resolution constraints and experimental RAP."""

import mne
import numpy as np
import pytest

from invert.solvers.minimum_norm.backus_gilbert import SolverBackusGilbert
from invert.solvers.music.generalized_iterative import SolverGeneralizedIterative


@pytest.fixture(scope="module")
def free_gain():
    info = mne.create_info(
        ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "O1", "O2"], 200, "eeg"
    )
    info.set_montage("standard_1020")
    src = mne.setup_volume_source_space(
        pos={
            "rr": np.array(
                [[0.02, 0.01, 0.04], [-0.02, 0.02, 0.05], [0.01, -0.02, 0.04]]
            ),
            "nn": np.tile([0.0, 0.0, 1.0], (3, 1)),
        },
        sphere=(0.0, 0.0, 0.0, 0.08),
        verbose=False,
    )
    sphere = mne.make_sphere_model(r0=(0.0, 0.0, 0.0), head_radius=0.09, verbose=False)
    return mne.make_forward_solution(
        info, None, src, sphere, meg=False, verbose=False
    ), info


def rotated_forward(forward):
    fwd = forward.copy()
    rng = np.random.default_rng(42)
    bases = np.linalg.qr(rng.normal(size=(3, 3, 3)))[0]
    gain = fwd["sol"]["data"].reshape(-1, 3, 3)
    fwd["sol"]["data"] = np.einsum("mni,nji->mnj", gain, bases).reshape(-1, 9)
    fwd["source_nn"] = bases.reshape(-1, 3)
    return fwd


@pytest.mark.parametrize("depth", [False, True])
def test_uniform_cartesian_field_is_reproduced(free_gain, depth):
    forward, info = free_gain
    data = forward["sol"]["data"] @ np.tile(np.eye(3), (3, 1))
    evoked = mne.EvokedArray(data, info)
    solver = SolverBackusGilbert(orientation="free", use_depth_weighting=depth)
    solver.make_inverse_operator(rotated_forward(forward))
    actual = solver.apply_inverse_operator_vector(evoked).data
    np.testing.assert_allclose(actual, np.tile(np.eye(3), (3, 1, 1)), atol=1e-10)


@pytest.mark.parametrize("depth", [False, True])
def test_bg_cartesian_output_invariant_to_local_basis(free_gain, depth):
    forward, info = free_gain
    evoked = mne.EvokedArray(np.random.default_rng(81).normal(size=(8, 12)), info)
    predictions = []
    for fwd in [forward, rotated_forward(forward)]:
        solver = SolverBackusGilbert(orientation="free", use_depth_weighting=depth)
        solver.make_inverse_operator(fwd)
        predictions.append(solver.apply_inverse_operator_vector(evoked).data)
    np.testing.assert_allclose(*predictions, atol=1e-11)


def test_rap_projector_and_exclusions():
    rng = np.random.default_rng(41)
    data = rng.normal(size=(5, 2)) @ rng.normal(size=(2, 23))
    projector = SolverGeneralizedIterative.get_covariance_rap(data, 2)
    np.testing.assert_allclose(projector, data @ np.linalg.pinv(data), atol=1e-12)
    gains = [np.column_stack((data[:, :2], np.zeros(5)))]
    scores = SolverGeneralizedIterative.get_source_rap(
        projector, np.eye(5), gains, [(0, 0)]
    )
    assert np.isnan(scores[0, 0]) and np.isnan(scores[0, 2])
    assert scores[0, 1] == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("power", "weighted"), [(1.0, False), (2.0, False), (2.0, True)]
)
def test_loreta_penalty_matches_edge_or_laplacian_energy(
    free_gain, monkeypatch, power, weighted
):
    from scipy.sparse import csr_matrix

    from invert.solvers.minimum_norm import loreta

    forward, _ = free_gain
    fixed = mne.convert_forward_solution(
        forward, surf_ori=True, force_fixed=True, use_cps=False
    )
    adjacency = csr_matrix([[0.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
    monkeypatch.setattr(loreta, "build_source_adjacency", lambda *a, **kw: adjacency)
    solver = loreta.SolverLORETA(
        laplacian_power=power,
        sensitivity_weighting=weighted,
        use_noise_whitener=False,
        use_trace_normalization=False,
    )
    solver.make_inverse_operator(fixed, alpha=0.1)
    edges = np.array([[1.0, -1.0, 0.0], [0.0, 1.0, -1.0]])
    penalty_factor = edges if power == 1 else edges.T @ edges
    gain = solver.leadfield
    if weighted:
        penalty_factor = penalty_factor @ np.diag(np.linalg.norm(gain, axis=0))
    augmented = np.vstack([gain, np.sqrt(solver.alphas[0]) * penalty_factor])
    expected = np.linalg.pinv(augmented)[:, : gain.shape[0]]
    np.testing.assert_allclose(
        solver.inverse_operators[0].data[0], expected, atol=1e-11
    )


def test_bg_metric_matches_millimetre_kernel(free_gain):
    from scipy.spatial.distance import cdist

    forward, _ = free_gain
    fixed = mne.convert_forward_solution(
        forward, surf_ori=True, force_fixed=True, use_cps=False
    )
    solver = SolverBackusGilbert(use_depth_weighting=False, distance_scale_mm=2)
    solver.make_inverse_operator(fixed)
    gain = solver.leadfield
    integrated = gain.sum(axis=1)
    distances = cdist(fixed["source_rr"], fixed["source_rr"]) * 500
    expected = []
    for row in distances:
        energy = gain @ np.diag(1 + row) @ gain.T
        w = np.linalg.lstsq(energy, integrated, rcond=None)[0]
        expected.append(w / (integrated @ w))
    np.testing.assert_allclose(
        solver.inverse_operators[0].data[0], expected, atol=1e-11
    )


@pytest.mark.parametrize("normalized", [False, True])
def test_lcmv_matches_generalized_max_power(free_gain, monkeypatch, normalized):
    from scipy.linalg import eigh

    from invert.solvers.beamformers import lcmv

    forward, info = free_gain
    rng = np.random.default_rng(42)
    data = mne.EvokedArray(rng.normal(size=(8, 40)), info)
    noise = np.diag(np.arange(1.0, 9.0))
    covariance = mne.Covariance(noise, info.ch_names, [], [], 40)
    a = rng.normal(size=(8, 8))
    loaded = a @ a.T + np.eye(8)
    monkeypatch.setattr(
        lcmv, "build_covariance_candidates", lambda **kw: ([loaded], [0.1], {})
    )
    solver = lcmv.SolverLCMV(
        orientation="free", reduce_rank=False, use_depth_weighting=False
    )
    solver.make_inverse_operator(
        forward, data, noise_cov=covariance, weight_norm=normalized
    )
    actual = solver.inverse_operators[0].data[0]
    for i, block in enumerate(np.split(solver.leadfield, 3, axis=1)):
        z = np.linalg.solve(loaded, block)
        gram = block.T @ z
        num, den = (gram, z.T @ noise @ z) if normalized else (np.eye(3), gram)
        q = eigh(num, den)[1][:, -1]
        q /= np.linalg.norm(q)
        expected = z @ q / (q @ gram @ q)
        if normalized:
            expected /= np.sqrt(expected @ noise @ expected)
        np.testing.assert_allclose(
            actual[i] * np.sign(actual[i] @ expected), expected, rtol=1e-8, atol=1e-10
        )


@pytest.mark.parametrize("order", [1, 2, 3])
def test_hoc_reference_unit_gain(free_gain, monkeypatch, order):
    from invert.solvers.beamformers import hocmv

    forward, info = free_gain
    fixed = mne.convert_forward_solution(
        forward, surf_ori=True, force_fixed=True, use_cps=False
    )
    rng = np.random.default_rng(811)
    data = mne.EvokedArray(rng.normal(size=(8, 40)), info)
    a = rng.normal(size=(8, 8))
    loaded = a @ a.T + 2 * np.eye(8)
    monkeypatch.setattr(
        hocmv, "build_covariance_candidates", lambda **kw: ([loaded], [0.1], {})
    )
    solver = hocmv.SolverHOCMV(formulation="reference", reduce_rank=False)
    solver.make_inverse_operator(fixed, data, order=order)
    gain = solver.leadfield / np.linalg.norm(solver.leadfield, axis=0)
    expected = np.linalg.solve(np.linalg.matrix_power(loaded, order), gain)
    expected /= np.sum(expected * gain, axis=0)
    np.testing.assert_allclose(
        solver.inverse_operators[0].data[0], expected.T, rtol=1e-8, atol=1e-10
    )


@pytest.mark.parametrize("depth", [False, True])
def test_hoc_reference_physical_conversion_with_colored_noise(free_gain, depth):
    from invert.solvers.beamformers.hocmv import SolverHOCMV

    forward, info = free_gain
    fixed = mne.convert_forward_solution(
        forward, surf_ori=True, force_fixed=True, use_cps=False
    )
    physical = fixed["sol"]["data"].copy()
    rng = np.random.default_rng(413)
    data = mne.EvokedArray(rng.normal(size=(8, 40)), info)
    noise = mne.Covariance(np.diag(np.arange(1.0, 9.0)), info.ch_names, [], [], 40)
    solver = SolverHOCMV(
        formulation="reference", reduce_rank=False, use_depth_weighting=depth
    )
    solver.make_inverse_operator(fixed, data, noise_cov=noise, order=2, alpha=0.1)
    impulses = mne.EvokedArray(physical, info)
    stc = solver.apply_inverse_operator(impulses)
    np.testing.assert_allclose(np.diag(stc.data), solver.leadfield_norms_, rtol=1e-8)
    physical_estimate = stc.data / solver.leadfield_norms_[:, None]
    np.testing.assert_allclose(np.diag(physical_estimate), 1.0, rtol=1e-8)
