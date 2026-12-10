"""Equation and inference checks for neural sensor coordinates."""

import importlib

import mne
import numpy as np
import pytest
from scipy.linalg import logm

from invert import Solver
from invert.simulate import SimulationConfig
from invert.solvers.neural_networks.covcnn import SolverCovCNN, _feature_space_gcv


def test_covcnn_tangent_uses_common_identity_reference():
    solver = SolverCovCNN(use_shrinkage=False)
    solver.cov_type = "riemann"
    x = np.random.default_rng(42).normal(size=(3, 10)) + 4
    expected = logm(np.cov(x, bias=True))
    np.testing.assert_allclose(solver.compute_covariance(x), expected, atol=1e-12)


def test_covcnn_power_projection_uses_synchronous_samples():
    solver = SolverCovCNN(use_shrinkage=False)
    solver.cov_type = "recipsiicos"
    solver.leadfield = np.eye(2)
    x = np.array([[0.0, 1.0, 3.0, 4.0], [1.0, 3.0, 5.0, 8.0]])
    # Identity leadfield spans just the two diagonal power components.
    expected = np.diag(np.log(x.var(axis=1)))
    np.testing.assert_allclose(solver.compute_covariance(x), expected, atol=1e-12)
    np.testing.assert_allclose(
        solver.compute_covariance(np.tile(x, 3)), expected, atol=1e-12
    )


@pytest.mark.parametrize("rectangular", [True, False])
def test_gcv_scores_in_transformed_coordinates(rectangular):
    solver = SolverCovCNN()
    rng = np.random.default_rng(23)
    transform = rng.normal(size=(3, 4))
    if not rectangular:
        transform = np.diag([2.0, 3.0, 0.0])
    solver._sensor_transform = transform
    solver._leadfield_orig = rng.normal(size=(transform.shape[1], 6))
    g = transform @ solver._leadfield_orig
    y = transform @ rng.normal(size=(transform.shape[1], 10))
    solver.alphas = [0.01, 1.0, 100.0]
    ops = [g.T @ np.linalg.inv(g @ g.T + a * np.eye(3)) for a in solver.alphas]
    rank = np.linalg.matrix_rank(transform)
    scores = [
        np.linalg.norm(y - g @ w @ y) ** 2 / (rank - np.trace(g @ w)) ** 2 for w in ops
    ]
    expected = ops[np.argmin(scores)] @ y
    np.testing.assert_allclose(
        _feature_space_gcv(solver, y, g, ops), expected, atol=1e-10
    )
    assert solver._sensor_transform is transform


@pytest.mark.parametrize(
    "solver_id", ["covcnn", "covcnn-kl", "covcnn-kl-flexomp", "fc", "lstm", "cnn"]
)
def test_neural_subset_and_rank_reduction(
    solver_id, forward_model, simulated_evoked, monkeypatch
):
    torch = pytest.importorskip("torch")
    torch.manual_seed(42)
    solver = Solver(solver_id)
    module = importlib.import_module(
        type(solver).__module__.replace("covcnn_kl_flexomp", "covcnn_kl")
    )
    monkeypatch.setattr(module, "get_torch_device", lambda: torch.device("cpu"))
    names = forward_model.ch_names[:-1]
    diag = np.arange(len(names), dtype=float)
    cov = mne.Covariance(np.diag(diag), names, [], [], 100)
    config = SimulationConfig(
        batch_size=4,
        batch_repetitions=1,
        n_sources=1,
        n_orders=0,
        n_timepoints=20,
        random_seed=42,
    )
    solver.make_inverse_operator(forward_model.copy(), config, epochs=1, noise_cov=cov)
    assert solver._sensor_transform.shape == (len(names) - 1, len(names))
    first = solver.apply_inverse_operator(simulated_evoked.copy()).data
    second = solver.apply_inverse_operator(simulated_evoked.copy()).data
    assert np.isfinite(first).all() and np.any(first)
    np.testing.assert_allclose(first, second)


def test_explicit_feature_takes_precedence_over_oas(forward_model, monkeypatch):
    from sklearn.covariance import OAS

    solver = SolverCovCNN()
    for method in ("create_generator", "build_model", "train_model"):
        monkeypatch.setattr(solver, method, lambda: None)
    with pytest.warns(UserWarning, match="Shrinkage applies only to basic"):
        solver.make_inverse_operator(
            forward_model.copy(), SimulationConfig(), cov_type="riemann"
        )
    x = np.random.default_rng(42).normal(size=(4, 9))
    np.testing.assert_allclose(
        solver.compute_covariance(x), logm(np.cov(x, bias=True)), atol=1e-12
    )
    solver.cov_type = "basic"
    np.testing.assert_allclose(solver.compute_covariance(x), OAS().fit(x.T).covariance_)


def test_covcnn_parcel_basis_uses_transformed_leadfield(
    forward_model, simulated_evoked, monkeypatch
):
    from types import SimpleNamespace

    from invert.solvers.neural_networks import covcnn

    torch = pytest.importorskip("torch")
    torch.manual_seed(42)
    monkeypatch.setattr(covcnn, "get_torch_device", lambda: torch.device("cpu"))
    n = forward_model["nsource"]
    basis = np.eye((n + 1) // 2)[np.arange(n) // 2]
    parcel = SimpleNamespace(
        B=basis,
        compress_data=lambda x: basis.T @ x,
        decompress_data=lambda x: basis @ x,
    )
    names = forward_model.ch_names
    noise = mne.Covariance(
        np.diag(np.arange(len(names), dtype=float)), names, [], [], 100
    )
    config = SimulationConfig(
        batch_size=4,
        batch_repetitions=1,
        n_sources=1,
        n_orders=0,
        n_timepoints=20,
        random_seed=42,
    )
    solver = SolverCovCNN()
    solver.make_inverse_operator(
        forward_model.copy(), config, epochs=1, parcellator=parcel, noise_cov=noise
    )
    result = solver.apply_inverse_operator(simulated_evoked.copy()).data
    assert np.isfinite(result).all() and np.any(result)
    np.testing.assert_allclose(result[0], result[1])


def test_cnn_one_retained_sensor_is_not_centered_away(
    forward_model, simulated_evoked, monkeypatch
):
    torch = pytest.importorskip("torch")
    torch.manual_seed(42)
    from invert.solvers.neural_networks import cnn

    monkeypatch.setattr(cnn, "get_torch_device", lambda: torch.device("cpu"))
    names = forward_model.ch_names
    diag = np.zeros(len(names))
    diag[0] = 1.0
    noise = mne.Covariance(np.diag(diag), names, [], [], 100)
    config = SimulationConfig(
        batch_size=4,
        batch_repetitions=1,
        n_sources=1,
        n_orders=0,
        n_timepoints=20,
        random_seed=42,
    )
    solver = Solver("cnn")
    solver.make_inverse_operator(
        forward_model.copy(), config, epochs=1, noise_cov=noise
    )
    assert solver._sensor_transform.shape == (1, len(names))
    x, _ = next(solver.generator)
    assert np.isfinite(x).all() and np.any(x)
    evoked = simulated_evoked.copy()
    evoked.data[:, 0] = 0
    result = solver.apply_inverse_operator(evoked).data
    assert np.isfinite(result).all() and np.any(result)
    np.testing.assert_array_equal(result[:, 0], 0)


@pytest.mark.parametrize("sid", ["cnn", "fc", "lstm"])
@pytest.mark.parametrize("legacy", [False, True])
def test_square_transform_training_features(sid, legacy, monkeypatch):
    pytest.importorskip("torch")
    from types import SimpleNamespace

    rng = np.random.default_rng(42)
    raw = rng.normal(size=(2, 3, 7))
    target = rng.normal(size=(2, 5, 7))
    transform = np.array([[1.0, 2.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 3.0]])
    solver = Solver(sid, legacy_preprocessing=legacy)
    mod = importlib.import_module(type(solver).__module__)

    def batches():
        while True:
            yield raw.copy(), target.copy(), None

    monkeypatch.setattr(
        mod, "SimulationGenerator", lambda *a, **kw: SimpleNamespace(generate=batches)
    )
    solver.forward = None
    solver.simulation_config = None
    solver._sensor_transform = transform
    solver.create_generator()
    got = next(solver.generator)[0]
    expected = raw.copy() if legacy and sid == "cnn" else transform @ raw
    if not legacy or sid == "cnn":
        if sid != "fc":
            expected -= expected.mean(axis=1, keepdims=True)
        expected /= np.linalg.norm(expected, axis=1, keepdims=True)
    if not legacy or sid != "lstm":
        expected /= np.max(np.abs(expected), axis=(1, 2), keepdims=True)
    np.testing.assert_allclose(got, expected.swapaxes(1, 2), atol=1e-6)
