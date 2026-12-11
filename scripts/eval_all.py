"""Run Invert's standard accuracy benchmark, optionally on a reproducible subset."""

import argparse
import json
from pathlib import Path

from invert.benchmark import BenchmarkRunner
from invert.benchmark.datasets import BENCHMARK_DATASETS
from invert.forward import create_forward_model, get_info

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solvers", nargs="+")
    parser.add_argument(
        "--solver-params",
        type=Path,
        help="JSON mapping of solver IDs to BenchmarkRunner overrides",
    )
    parser.add_argument("--datasets", nargs="+", choices=BENCHMARK_DATASETS)
    parser.add_argument("--samples", type=int, default=50)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--jobs", type=int, default=-1)
    parser.add_argument(
        "--output", type=Path, default=Path("results/benchmark_results.json")
    )
    args = parser.parse_args()
    info = get_info(kind="biosemi32")
    fwd = create_forward_model(sampling="ico2", info=info)
    runner = BenchmarkRunner(
        fwd,
        info,
        n_samples=args.samples,
        solvers=args.solvers,
        categories=None if args.solvers else ["beamformer", "bayesian", "music"],
        datasets={k: BENCHMARK_DATASETS[k] for k in args.datasets}
        if args.datasets
        else None,
        n_jobs=args.jobs,
        random_seed=args.seed,
        solver_params=json.loads(args.solver_params.read_text())
        if args.solver_params
        else None,
    )
    runner.run()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    runner.save(args.output, compact=True)
