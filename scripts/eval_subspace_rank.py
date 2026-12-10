"""Measure recovery after PCA whitening drops two sensor directions."""

import argparse
import json
from pathlib import Path

import mne
import numpy as np

from invert import Solver


def evaluate(assets, samples):
    fwd = mne.read_forward_solution(assets / "hcp_ico2_fixed-fwd.fif", verbose=False)
    fwd = mne.convert_forward_solution(
        fwd, surf_ori=True, force_fixed=True, verbose=False
    )
    info = mne.io.read_info(assets / "hcp_ico2-info.fif", verbose=False)
    gain = fwd["sol"]["data"]
    rng = np.random.default_rng(20261210)
    q = np.linalg.qr(rng.normal(size=(len(info.ch_names), len(info.ch_names))))[0][
        :, 2:
    ]
    cov = mne.Covariance(q @ q.T, info.ch_names, [], [], 40)
    rows = []
    for source in rng.choice(gain.shape[1], samples, replace=False):
        signal = gain[:, [source]] @ rng.normal(size=(1, 40))
        data = signal + 0.1 * signal.std() * q @ rng.normal(size=(q.shape[1], 40))
        evoked = mne.EvokedArray(data, info, verbose=False)
        for name in ("subspace-sbl", "subspace-sbl-plus", "ssm", "chimera"):
            row = dict(solver=name, source=int(source))
            try:
                model = Solver(name).make_inverse_operator(
                    fwd,
                    evoked,
                    noise_cov=cov,
                    **({} if name == "chimera" else {"n": 1}),
                )
                estimate = model.apply_inverse_operator(evoked).data
                if not np.isfinite(estimate).all() or not estimate.any():
                    raise ValueError("Invalid estimate")
                peak = np.linalg.norm(estimate, axis=1).argmax()
                row.update(
                    peak=int(peak),
                    error_mm=float(
                        1000
                        * np.linalg.norm(
                            fwd["source_rr"][peak] - fwd["source_rr"][source]
                        )
                    ),
                )
            except Exception as exc:
                row["error"] = repr(exc)
            rows.append(row)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--samples", type=int, default=32)
    args = parser.parse_args()
    mne.set_log_level("ERROR")
    rows = evaluate(args.assets, args.samples)
    args.output.write_text(json.dumps(rows, indent=2) + "\n")
    raise SystemExit(int(any("error" in row for row in rows)))
