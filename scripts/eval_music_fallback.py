"""Check whether MUSIC falls back to the best score regardless of column order."""

import argparse
import json
from pathlib import Path

import numpy as np

from invert.solvers.music.music import SolverMUSIC


def run():
    rng = np.random.default_rng(20261210)
    hits = 0
    peak_scores = []
    for _ in range(100):
        gain = rng.normal(size=(16, 50))
        target = rng.integers(gain.shape[1])
        data = gain[:, [target]] @ rng.normal(size=(1, 80))
        data += rng.normal(scale=0.1, size=data.shape)
        direction = np.linalg.svd(data, full_matrices=False)[0][:, 0]
        scores = abs(direction @ gain) / np.linalg.norm(gain, axis=0)
        assert scores.argmax() == target and scores.max() < 1
        solver = SolverMUSIC()
        solver.leadfield = gain
        kernel = solver.make_music(data, n=1, stop_crit=1.0)
        selected = np.flatnonzero(np.linalg.norm(kernel, axis=1))
        assert len(selected) == 1
        hits += int(selected[0] == target)
        peak_scores.append(float(scores[selected[0]]))
    return dict(
        seed=20261210, trials=len(peak_scores), hits=hits, selected_scores=peak_scores
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(), indent=2) + "\n")
