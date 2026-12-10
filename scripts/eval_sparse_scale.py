"""Measure scale equivariance on the frozen seed-42 November HCP scenarios."""

import argparse
import json
from pathlib import Path

import mne
import numpy as np

from invert import Solver
from invert.benchmark.runner import evaluate_all
from invert.util import build_source_adjacency


def run(assets):
    mne.set_log_level("ERROR")
    info = mne.io.read_info(assets / "hcp_ico2-info.fif")
    fwd = mne.read_forward_solution(assets / "hcp_ico2_fixed-fwd.fif")
    fwd = mne.convert_forward_solution(fwd, surf_ori=True, force_fixed=True)
    pos = 1000 * fwd["source_rr"]
    adj = build_source_adjacency(fwd["src"])
    records = []
    with np.load(assets / "l1_small_amplitude_inputs.npz") as batch:
        for key in sorted(k for k in batch if k.endswith("__x")):
            scenario = key.removesuffix("__x")
            for sample, (data, truth) in enumerate(
                zip(batch[key], batch[scenario + "__y"], strict=True)
            ):
                for name in ("mce", "l1l2", "gft-l1"):
                    for scale in (1.0, 1e-10, 1e-15, 0.0):
                        solver = Solver(name)
                        evoked = mne.EvokedArray(data * scale, info)
                        solver.make_inverse_operator(fwd.copy(), evoked)
                        pred = solver.apply_inverse_operator(evoked).data
                        if not np.isfinite(pred).all() or (not scale and np.any(pred)):
                            raise ValueError("Invalid prediction")
                        if scale == 1:
                            reference = pred
                        normalized = pred / scale if scale else pred
                        scores = (
                            evaluate_all(truth, normalized, adj, adj, pos, pos)
                            if np.any(pred)
                            else None
                        )
                        if scores:
                            scores = {
                                k: float(v) if np.isfinite(v) else None
                                for k, v in scores.items()
                            }
                        records.append(
                            dict(
                                solver=name,
                                scenario=scenario,
                                sample=sample,
                                scale=scale,
                                relative_error=float(
                                    np.linalg.norm(normalized - reference)
                                    / np.linalg.norm(reference)
                                )
                                if scale
                                else None,
                                scores=scores,
                            )
                        )
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(run(args.assets), indent=2, allow_nan=False) + "\n"
    )
