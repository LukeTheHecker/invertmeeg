"""Scale and support invariants found during the November 2026 math audit."""

import numpy as np
import pytest

from invert.solvers.minimum_norm.gft_minimum_l1_norm import SolverGFTMinimumL1Norm
from invert.solvers.minimum_norm.minimum_l1_l2_norm import SolverMinimumL1L2Norm
from invert.solvers.minimum_norm.minimum_l1_norm import SolverMinimumL1Norm
from invert.solvers.music.music import SolverMUSIC


def _small_solver(kind):
    rng = np.random.default_rng(4)
    leadfield = rng.normal(size=(8, 12))
    data = rng.normal(size=(8, 10))
    if kind == "l1":
        solver = SolverMinimumL1Norm()
        solve = solver.fista
    elif kind == "l21":
        solver = SolverMinimumL1L2Norm()
        solve = solver.fista_eeg
    else:
        solver = SolverGFTMinimumL1Norm()
        solve = solver.fista
        solver.U = np.linalg.qr(rng.normal(size=(12, 5)))[0]
        solver.mode_weights = np.linspace(1, 2, 5)
    solver.leadfield = leadfield
    return solve, data


@pytest.mark.parametrize("kind", ["l1", "l21", "gft_l1"])
@pytest.mark.parametrize("factor", [1e-10, 1e-15])
def test_nonzero_small_signal_homogeneity(kind, factor):
    solve, data = _small_solver(kind)
    reference = solve(data, center_data=False, tol=1e-10, max_iter=3000)
    scaled = solve(data * factor, center_data=False, tol=1e-10, max_iter=3000)
    assert np.linalg.norm(reference) > 0
    np.testing.assert_allclose(scaled / factor, reference, rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize("kind", ["l1", "l21", "gft_l1"])
def test_exact_zero_returns_source_shape(kind):
    solve, data = _small_solver(kind)
    result = solve(np.zeros_like(data), center_data=False)
    assert result.shape == (12, 10)
    assert np.count_nonzero(result) == 0


@pytest.mark.parametrize("threshold, expected_support", [(0.95, [0]), (0.5, [0, 1])])
def test_music_preserves_score_ranking(threshold, expected_support):
    scores = np.array([0.9, 0.6, 0.2, 0.1])
    leadfield = np.vstack([scores, np.sqrt(1 - scores**2), np.zeros(scores.size)])
    data = np.array([[1.0, 2.0, -1.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    solver = SolverMUSIC()
    solver.leadfield = leadfield

    kernel = solver.make_music(data, n=1, stop_crit=threshold)

    np.testing.assert_allclose(solver.subspace_scores_, scores)
    # The threshold can select multiple candidates. If none qualifies, choose
    # the best actual subspace match, independently of its source index.
    active = np.flatnonzero(np.linalg.norm(kernel, axis=1) > 0)
    np.testing.assert_array_equal(active, expected_support)


def test_group_threshold_tiny_rows():
    rows = np.array([[0.0, 0.0], [3.0, 4.0], [6.0, 8.0]]) * 1e-18
    result = SolverMinimumL1L2Norm._group_soft_threshold(rows, 5e-18)
    np.testing.assert_allclose(
        result, [[0.0, 0.0], [0.0, 0.0], [3e-18, 4e-18]], atol=1e-32
    )


def test_gft_large_penalty_can_select_zero():
    solve, data = _small_solver("gft_l1")
    estimate = solve(data, center_data=False, l1_reg=1e6)
    np.testing.assert_array_equal(estimate, np.zeros_like(estimate))


def test_group_solver_returns_converged_update():
    solver = SolverMinimumL1L2Norm()
    solver.leadfield = np.eye(2)
    data = np.eye(2)
    estimate = solver.fista_eeg(
        data, center_data=False, l1_spatial=0.1, l2_temporal=0.0, tol=0.2
    )
    np.testing.assert_allclose(estimate, 0.9 * data)


def test_music_zero_data_has_no_support():
    solver = SolverMUSIC()
    solver.leadfield = np.eye(3)
    assert not solver.make_music(np.zeros((3, 8)), n=1, stop_crit=0.95).any()
