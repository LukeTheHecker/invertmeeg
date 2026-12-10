"""Paired free-vector BG and experimental RAP probes on cached HCP EEG geometry."""

import argparse
import json
from pathlib import Path

import mne
import numpy as np

from invert.benchmark.runner import evaluate_all
from invert.solvers.minimum_norm.backus_gilbert import SolverBackusGilbert
from invert.solvers.music.generalized_iterative import SolverGeneralizedIterative
from invert.util import build_source_adjacency


def run(assets):
    mne.set_log_level("ERROR")
    info = mne.io.read_info(assets / "hcp_ico2-info.fif")
    free = mne.read_forward_solution(assets / "hcp_ico2_free-fwd.fif")
    fixed = mne.convert_forward_solution(free, surf_ori=True, force_fixed=True)
    pos = 1000 * free["source_rr"]
    adj = build_source_adjacency(free["src"])
    rng = np.random.default_rng(20261210)
    bg = SolverBackusGilbert(orientation="free")
    bg.make_inverse_operator(free)
    kernel = bg.inverse_operators[0].data[0].reshape(len(pos), 3, -1)
    result = {
        "bg_min_rank": int(np.linalg.matrix_rank(kernel).min()),
        "bg": [],
        "rap": [],
    }
    for _ in range(40):
        active = rng.choice(len(pos), 2, replace=False)
        signal = rng.normal(size=(2, 60))
        directions = rng.normal(size=(2, 3))
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        for name, fwd in [("bg", free), ("rap", fixed)]:
            truth = np.zeros((len(pos), 60))
            truth[active] = signal
            currents = truth
            if name == "bg":
                currents = np.zeros((len(pos), 3, 60))
                currents[active] = directions[:, :, None] * signal[:, None]
                currents = currents.reshape(-1, 60)
                truth = abs(truth)
            data = fwd["sol"]["data"] @ currents
            data += 0.1 * data.std() * rng.normal(size=data.shape)
            evoked = mne.EvokedArray(data, info)
            solver = bg
            if name == "rap":
                solver = SolverGeneralizedIterative()
                try:
                    solver.make_inverse_operator(
                        fwd, evoked, inverse_type="RAP", n=2, n_orders=0
                    )
                except TypeError as exc:
                    if "cannot unpack non-iterable int" not in str(exc):
                        raise
                    result[name].append({"error": str(exc)})
                    continue
            prediction = solver.apply_inverse_operator(evoked).data
            scores = evaluate_all(truth, prediction, adj, adj, pos, pos)
            result[name].append(scores)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(run(args.assets), indent=2, allow_nan=False) + "\n"
    )
