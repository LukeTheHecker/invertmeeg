"""Probe the Vesper DC switch on single-sample cortical snapshots."""

import argparse
import json
from pathlib import Path

import mne
import numpy as np
from scipy import sparse

from invert import Solver
from invert.solvers.music.vesper import _patch_dictionary


def evaluate(assets):
    fwd = mne.read_forward_solution(assets / "hcp_ico2_fixed-fwd.fif", verbose=False)
    fwd = mne.convert_forward_solution(
        fwd, surf_ori=True, force_fixed=True, verbose=False
    )
    info = mne.io.read_info(assets / "hcp_ico2-info.fif", verbose=False)
    gain = fwd["sol"]["data"]
    # Remove each injected vertex from its neighborhood in turn. Its patch
    # should remain a unit point mass even at the largest diffusion order.
    graph = mne.spatial_src_adjacency(fwd["src"], verbose=False).tocsr()
    rows = []
    for source in np.random.default_rng(20261210).choice(
        gain.shape[1], 32, replace=False
    ):
        evoked = mne.EvokedArray(gain[:, [source]], info, verbose=False)
        mask = np.ones(gain.shape[1])
        mask[source] = 0
        keep = sparse.diags(mask)
        atoms = _patch_dictionary(keep @ graph @ keep)
        mass = np.asarray(atoms.sum(axis=0)).ravel()[source :: gain.shape[1]]
        row = dict(source=int(source), mass_error=float(np.max(np.abs(mass - 1))))
        for dc in (True, False):
            model = Solver("vesper", include_dc=dc).make_inverse_operator(fwd, evoked)
            result = model.apply_inverse_operator(evoked).data
            if not np.isfinite(result).all():
                raise ValueError("Nonfinite estimate")
            if dc:
                row["peak"] = int(np.abs(result[:, 0]).argmax())
            else:
                row["leakage"] = float(np.linalg.norm(result))
        rows.append(row)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    mne.set_log_level("ERROR")
    rows = evaluate(args.assets)
    args.output.write_text(json.dumps(rows, indent=2) + "\n")
    raise SystemExit(int(any(row["leakage"] or row["mass_error"] for row in rows)))
