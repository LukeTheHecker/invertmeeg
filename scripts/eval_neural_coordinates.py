"""Paired CPU retraining screen using the project's simulation and benchmark metrics."""

import argparse
import importlib
import json
from pathlib import Path
from unittest.mock import patch

import mne
import numpy as np
import torch

from invert import Solver
from invert.benchmark.runner import evaluate_all, pos_from_forward_info
from invert.simulate import SimulationConfig, SimulationGenerator


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("assets", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--solvers",
        nargs="+",
        default=["covcnn", "covcnn-kl", "covcnn-kl-flexomp", "cnn", "lstm", "fc"],
    )
    parser.add_argument(
        "--modes", nargs="+", default=["identity", "colored", "reduced", "subset"]
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[1210, 1211, 1212])
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    mne.set_log_level("ERROR")
    fwd = mne.read_forward_solution(args.assets / "hcp_ico1_fixed-fwd.fif")
    fwd = mne.convert_forward_solution(
        fwd, surf_ori=True, force_fixed=True, use_cps=True
    )
    info = mne.io.read_info(args.assets / "hcp_ico1-info.fif")
    pos, _ = pos_from_forward_info(fwd)
    adj = mne.spatial_src_adjacency(fwd["src"])

    def config(seed, count):
        return SimulationConfig(
            batch_size=count,
            batch_repetitions=1,
            n_sources=(1, 3),
            n_orders=0,
            n_timepoints=40,
            n_timecourses=100,
            random_seed=seed,
        )

    x, y, _ = next(SimulationGenerator(fwd, config=config(999, 24)).generate())
    rows = []
    for seed in args.seeds:
        for label in args.solvers:
            sid, _, feature = label.partition("/")
            for mode in args.modes:
                torch.manual_seed(seed)
                np.random.seed(seed)
                row = dict(seed=seed, solver=label, dataset=mode)
                names = info.ch_names[:-2] if mode == "subset" else info.ch_names
                n = len(names)
                cov = np.fromfunction(lambda i, j: 0.6 ** abs(i - j), (n, n))
                if mode == "reduced":
                    cov[-1, :] = 0
                    cov[:, -1] = 0
                noise = (
                    None
                    if mode == "identity"
                    else mne.Covariance(cov, names, [], [], 100)
                )
                try:
                    solver = Solver(sid)
                    if feature:
                        solver.use_shrinkage = False
                    module = importlib.import_module(
                        type(solver).__module__.replace(
                            "covcnn_kl_flexomp", "covcnn_kl"
                        )
                    )

                    def seeded_generator(forward, config, seed=seed):
                        # FC reconstructs its config without the seed.
                        return SimulationGenerator(
                            forward,
                            config=config.model_copy(update={"random_seed": seed}),
                        )

                    opts = {"cov_type": feature} if feature else {}
                    with (
                        patch.object(
                            module, "get_torch_device", lambda: torch.device("cpu")
                        ),
                        patch.object(module, "SimulationGenerator", seeded_generator),
                    ):
                        solver.make_inverse_operator(
                            fwd.copy(),
                            config(seed, 16),
                            noise_cov=noise,
                            epochs=20,
                            **opts,
                        )
                        row["shape"] = list(solver._sensor_transform.shape)
                        scores = []
                        for xx, yy in zip(x, y, strict=True):
                            pred = solver.apply_inverse_operator(
                                mne.EvokedArray(xx.copy(), info)
                            ).data
                            assert np.isfinite(pred).all()
                            metrics = evaluate_all(yy, pred, adj, adj, pos, pos)
                            scores.append(
                                {
                                    key: float(metrics[key])
                                    for key in [
                                        "Mean_Localization_Error",
                                        "EMD",
                                        "sd",
                                        "average_precision",
                                        "correlation",
                                    ]
                                }
                            )
                        row["scores"] = scores
                except Exception as exc:
                    row["error"] = repr(exc)
                rows.append(row)
                print(seed, label, mode, row.get("error", "ok"), flush=True)
                args.out.write_text(json.dumps(rows, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
