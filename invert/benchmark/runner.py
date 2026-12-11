from __future__ import annotations

import gzip
import importlib.util as _ilu
import json
import logging
import os
import random
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any

import mne
import numpy as np
from pydantic import BaseModel, BeforeValidator
from pydantic_core import to_json
from tqdm import tqdm

_spec = _ilu.spec_from_file_location(
    "invert.evaluate.evaluate",
    str(Path(__file__).resolve().parents[1] / "evaluate" / "evaluate.py"),
)
assert _spec is not None
assert _spec.loader is not None
_eval_mod = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_eval_mod)
evaluate_all = _eval_mod.evaluate_all
from invert.simulate import NMMSimulator, SimulationConfig, SimulationGenerator  # noqa: E402
from invert.solver_registry import (  # noqa: E402
    get_solver_class,
    get_solver_spec,
    iter_solver_specs,
)
from invert.solvers.base import BaseSolver  # noqa: E402
from invert.util.source_adjacency import build_source_adjacency  # noqa: E402
from invert.util.util import pos_from_forward_info  # noqa: E402

from .datasets import BENCHMARK_DATASETS, DatasetConfig  # noqa: E402
from .depth_tuning import (  # noqa: E402
    RECOMMENDED_DEPTH_BY_CATEGORY,
    RECOMMENDED_DEPTH_BY_SOLVER,
    build_depth_solver_params,
)

logger = logging.getLogger(__name__)

_RANK_EXCLUDED_METRICS = frozenset({"spatial_dispersion", "local_correlation"})


def _read_results_file(path: Path) -> dict:
    payload = path.read_bytes()
    return json.loads(gzip.decompress(payload) if path.suffix == ".gz" else payload)


def _write_results_file(path: Path, data: dict) -> None:
    payload = to_json(data, indent=2, inf_nan_mode="null")
    if path.suffix == ".gz":
        payload = gzip.compress(payload, mtime=0)
    path.write_bytes(payload)


def _ranked_metric_names(metric_names: set[str]) -> list[str]:
    """Return the metrics that should contribute to leaderboard ranking."""
    return sorted(name for name in metric_names if name not in _RANK_EXCLUDED_METRICS)


def _evaluation_protocol_metadata() -> dict[str, Any]:
    return {
        "version": 2,
        "time_sampling": {"kind": "all"},
        "covariance": "per_recording",
        "correlation_location": "exact_vertex",
        "mixed_cortical_activity_target": "patches",
        "localization_signal": "magnitude",
        "correlation_signal": "unsigned",
        "excluded_from_ranking": sorted(_RANK_EXCLUDED_METRICS),
    }


def _expects_simulation_config(solver_cls: type[BaseSolver]) -> bool:
    """Return True if solver.make_inverse_operator expects a SimulationConfig.

    Neural-network solvers in this codebase train from simulated data and expose
    a signature like: make_inverse_operator(forward, simulation_config, ...).
    """
    import inspect

    try:
        sig = inspect.signature(solver_cls.make_inverse_operator)
    except TypeError, ValueError:
        return False

    params = list(sig.parameters.values())
    # params[0] is "self"; params[1] is typically "forward"
    for p in params[2:]:
        if p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            continue
        return p.name == "simulation_config"
    return False


def _default_nn_batch_size(forward: mne.Forward) -> int:
    """Default ANN training batch size: ~12x number of dipoles (min 4096).

    Larger batches provide more diverse training data per epoch, which
    significantly improves ANN solver quality (see ann_testbench round-2/3).
    """
    try:
        n_dipoles = int(forward["nsource"])
    except Exception:
        return 1
    return max(4096, 12 * n_dipoles)


def _generate_solver_categories() -> dict[str, list[str]]:
    """Automatically generate solver categories from solver_registry.

    Categories are determined by the solver's module path. The directory
    name is used directly as the category, except for a few renames
    (beamformers -> beamformer) and minimum_norm which splits out loreta.
    Top-level solver files (e.g. random_noise.py) go to "other".
    """
    # directory name -> category name (identity if not listed)
    _DIR_TO_CATEGORY = {
        "beamformers": "beamformer",
    }

    categories: dict[str, list[str]] = {}

    for spec in iter_solver_specs(include_internal=False, include_unavailable=True):
        module_path = spec.module_path
        solver_id = spec.solver_id

        # Extract directory from module path
        # e.g., "invert.solvers.beamformers.esmv" -> "beamformers"
        parts = module_path.split(".")
        if len(parts) < 4 or parts[0] != "invert" or parts[1] != "solvers":
            # Top-level solver files (random_noise.py, etc.)
            categories.setdefault("other", []).append(solver_id)
            continue

        directory = parts[2]

        # Special split: loreta variants out of minimum_norm
        if directory == "minimum_norm" and "loreta" in solver_id:
            category = "loreta"
        else:
            category = _DIR_TO_CATEGORY.get(directory, directory)

        categories.setdefault(category, []).append(solver_id)

    for category in categories:
        categories[category].sort()

    return categories


SOLVER_CATEGORIES = _generate_solver_categories()


def get_solver_category(solver_name: str) -> str:
    """Get the category for a solver (accepts any alias).

    Parameters
    ----------
    solver_name : str
        The solver's canonical id or any known alias.

    Returns
    -------
    str
        The category name, or "other" if not found in any category.
    """
    try:
        sid = get_solver_spec(solver_name).solver_id
    except ValueError:
        return "other"
    for category, solvers in SOLVER_CATEGORIES.items():
        if sid in solvers:
            return category
    return "other"


def resolve_solvers(
    solvers: list[str] | None = None,
    categories: list[str] | None = None,
    exclude: list[str] | None = None,
) -> list[str]:
    """Resolve a list of solver names from explicit names and/or categories.

    Parameters
    ----------
    solvers : list of str, optional
        Explicit solver names or aliases (e.g. ``["MNE", "Champagne"]``).
    categories : list of str, optional
        Category names to include (e.g. ``["beamformer", "loreta"]``).
        Use ``"all"`` to include every registered (non-internal) solver.
    exclude : list of str, optional
        Solver names or aliases to exclude from the result.

    Returns
    -------
    list of str
        Deduplicated, order-preserved list of canonical solver_ids.
    """
    result: list[str] = []
    seen: set[str] = set()

    exclude_ids: set[str] = set()
    if exclude:
        for name in exclude:
            exclude_ids.add(get_solver_spec(name).solver_id)

    if categories:
        for cat in categories:
            if cat == "all":
                names = [
                    spec.solver_id
                    for spec in iter_solver_specs(
                        include_internal=False, include_unavailable=True
                    )
                ]
            elif cat in SOLVER_CATEGORIES:
                names = SOLVER_CATEGORIES[cat]
            else:
                raise ValueError(
                    f"Unknown category {cat!r}. "
                    f"Available: {sorted(SOLVER_CATEGORIES)} or 'all'"
                )
            for n in names:
                if n not in seen and n not in exclude_ids:
                    seen.add(n)
                    result.append(n)

    if solvers:
        for name in solvers:
            sid = get_solver_spec(name).solver_id
            if sid not in seen and sid not in exclude_ids:
                seen.add(sid)
                result.append(sid)

    return result


# Default solvers when nothing is specified
_DEFAULT_SOLVERS = ["mne", "eloreta", "lcmv", "champagne-mackay", "random-noise"]


# ---------------------------------------------------------------------------
# Worker functions for parallelization (must be at module level for pickling)
# ---------------------------------------------------------------------------


def _split_solver_params(
    solver_params: dict[str, Any] | None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Split params into init/make/apply dictionaries using prefixes."""
    init_params: dict[str, Any] = {}
    make_params: dict[str, Any] = {}
    apply_params: dict[str, Any] = {}
    if not solver_params:
        return init_params, make_params, apply_params
    for key, value in solver_params.items():
        if key.startswith("init__"):
            init_params[key.removeprefix("init__")] = value
        elif key.startswith("apply__"):
            apply_params[key.removeprefix("apply__")] = value
        elif key.startswith("make__"):
            make_params[key.removeprefix("make__")] = value
        else:
            make_params[key] = value
    return init_params, make_params, apply_params


def _compute_and_apply_worker(
    idx: int,
    solver_module: str,
    solver_class: str,
    forward: mne.Forward,
    info: mne.Info,
    x_sample: np.ndarray,
    y_sample: np.ndarray,
    adjacency,
    pos: np.ndarray,
    require_data: bool,
    noise_cov: mne.Covariance | None = None,
    solver_params: dict[str, Any] | None = None,
) -> tuple[int, dict]:
    """Worker for computing fresh inverse operator per sample.

    Returns (sample_idx, metrics_dict) for ordering results.
    """
    import importlib

    mod = importlib.import_module(solver_module)
    solver_cls = getattr(mod, solver_class)
    init_params, make_params, apply_params = _split_solver_params(solver_params)
    solver = solver_cls(**init_params)

    evoked = mne.EvokedArray(x_sample, info, tmin=0.0, verbose=0)
    _make_inverse_operator_with_covariance(
        solver=solver,
        forward=forward,
        require_data=require_data,
        evoked=evoked,
        alpha=make_params.pop("alpha", "auto"),
        noise_cov=noise_cov,
        make_kwargs=make_params,
    )
    stc = solver.apply_inverse_operator(evoked, **apply_params)
    y_pred = stc.data
    quantity = getattr(solver, "output_quantity_", None)
    if quantity == "vector_magnitude":
        y_sample = np.abs(y_sample)
    metrics = evaluate_all(y_sample, y_pred, adjacency, adjacency, pos, pos)
    if quantity == "band_power":
        # A fitted band-power map contains no temporal waveform.
        metrics.update(correlation=np.nan, local_correlation=np.nan)
    return idx, metrics


def _make_mne_covariance(
    noise_cov: np.ndarray,
    info: mne.Info,
    *,
    nfree: int = 1,
) -> mne.Covariance:
    """Build an MNE covariance with channel metadata from info."""
    cov = np.asarray(noise_cov, dtype=float)
    ch_names = list(info["ch_names"])
    if cov.ndim != 2 or cov.shape[0] != cov.shape[1]:
        msg = f"noise_cov must be square, got shape {cov.shape}"
        raise ValueError(msg)
    if cov.shape[0] != len(ch_names):
        msg = f"noise_cov has shape {cov.shape}, but info has {len(ch_names)} channels"
        raise ValueError(msg)
    return mne.Covariance(
        data=cov,
        names=ch_names,
        bads=list(info.get("bads", [])),
        projs=list(info.get("projs", [])),
        nfree=int(max(nfree, 1)),
    )


def _make_inverse_operator_with_covariance(
    *,
    solver: BaseSolver,
    forward: mne.Forward,
    require_data: bool,
    evoked: mne.Evoked | None,
    alpha: str | float,
    noise_cov: mne.Covariance | None,
    make_kwargs: dict[str, Any] | None = None,
) -> None:
    """Compute an inverse operator using an MNE covariance object."""
    kwargs = dict(make_kwargs or {})
    if evoked is not None and (
        solver.orientation == "pca"
        or (
            solver.orientation == "auto"
            and forward["sol"]["ncol"] == 3 * forward["nsource"]
        )
    ):
        kwargs.setdefault("orientation_data", evoked)
    if require_data:
        assert evoked is not None
        solver.make_inverse_operator(
            forward, evoked, alpha=alpha, noise_cov=noise_cov, **kwargs
        )
    else:
        solver.make_inverse_operator(
            forward, alpha=alpha, noise_cov=noise_cov, **kwargs
        )


class TimingInfo(BaseModel):
    total_seconds: float
    make_inverse_operator_seconds: float | None = None
    apply_inverse_seconds: float | None = None


# JSON represents undefined scores as null. Accept both current and legacy artifacts.
MetricValue = Annotated[
    float, BeforeValidator(lambda value: np.nan if value is None else value)
]


class SampleMetrics(BaseModel):
    mle: MetricValue
    emd: MetricValue
    sd: MetricValue
    ap: MetricValue
    correlation: MetricValue
    local_correlation: float | None = None
    case_id: int | None = None
    error: str | None = None

    @classmethod
    def failed(cls, exc: Exception):
        return cls(
            mle=np.nan,
            emd=np.nan,
            sd=np.nan,
            ap=np.nan,
            correlation=np.nan,
            error=f"{type(exc).__name__}: {exc}",
        )


class AggregateStats(BaseModel):
    valid_count: int | None = None
    mean: MetricValue
    std: MetricValue
    median: MetricValue
    # Optional for compact dashboard exports.
    worst_10_pct: float | None = None  # 10th/90th percentile of worst predictions


class BenchmarkResult(BaseModel):
    solver_name: str
    dataset_name: str
    category: str | None = None
    metrics: dict[str, AggregateStats]
    samples: list[SampleMetrics]
    timing: TimingInfo | None = None
    case_count: int | None = None

    def complete(self, metric: str) -> bool:
        return (
            self.case_count is None
            or self.metrics[metric].valid_count == self.case_count
        )


class BenchmarkRunner:
    def __init__(
        self,
        forward: mne.Forward,
        info: mne.Info,
        solvers: list[str] | None = None,
        categories: list[str] | None = None,
        exclude_solvers: list[str] | None = None,
        datasets: dict[str, DatasetConfig] | None = None,
        n_samples: int = 50,
        n_jobs: int | None = None,
        random_seed: int | None = None,
        solver_params: dict[str, dict[str, Any]] | None = None,
        depth_by_category: dict[str, float] | None = None,
        depth_by_solver: dict[str, float] | None = None,
    ):
        self.forward = forward
        self.info = info
        if solvers is None and categories is None:
            exclude_ids: set[str] = set()
            if exclude_solvers:
                for name in exclude_solvers:
                    exclude_ids.add(get_solver_spec(name).solver_id)
            self.solvers = [s for s in _DEFAULT_SOLVERS if s not in exclude_ids]
        else:
            self.solvers = resolve_solvers(
                solvers=solvers, categories=categories, exclude=exclude_solvers
            )
        self.datasets = datasets or dict(BENCHMARK_DATASETS)
        self.n_samples = n_samples
        self.random_seed = random_seed
        # Normalize solver_params keys to canonical solver_ids.
        explicit_solver_params = {
            get_solver_spec(k).solver_id: v for k, v in (solver_params or {}).items()
        }
        # Apply package depth defaults unless explicitly disabled via {}.
        resolved_depth_by_category = (
            dict(RECOMMENDED_DEPTH_BY_CATEGORY)
            if depth_by_category is None
            else dict(depth_by_category)
        )
        resolved_depth_by_solver = (
            dict(RECOMMENDED_DEPTH_BY_SOLVER)
            if depth_by_solver is None
            else dict(depth_by_solver)
        )
        self.solver_params = build_depth_solver_params(
            solvers=self.solvers,
            depth_by_category=resolved_depth_by_category,
            depth_by_solver=resolved_depth_by_solver,
            base_solver_params=explicit_solver_params,
        )

        # Auto-detect n_jobs if not specified
        if n_jobs is None:
            cpu_count = os.cpu_count()
            self.n_jobs = max(1, cpu_count - 1) if cpu_count is not None else 1
        elif n_jobs == -1:
            self.n_jobs = os.cpu_count() or 1
        else:
            self.n_jobs = max(1, n_jobs)

        self._results: list[BenchmarkResult] = []

    def _generate_default_batch(self, ds_config: DatasetConfig):
        """Generate a batch using the default SimulationGenerator."""
        sim_kwargs: dict[str, Any] = dict(
            batch_size=self.n_samples,
            n_sources=ds_config.n_sources,
            n_orders=ds_config.n_orders,
            snr_range=ds_config.snr_range,
            n_timepoints=ds_config.n_timepoints,
            source_spatial_model=ds_config.source_spatial_model,
            patch_rank=ds_config.patch_rank,
            simulation_mode=getattr(ds_config, "simulation_mode", "patches"),
            random_seed=self.random_seed,
            estimate_noise_cov=True,
            return_noise_cov=True,
        )
        if getattr(ds_config, "background_beta", None) is not None:
            sim_kwargs["background_beta"] = ds_config.background_beta
        if getattr(ds_config, "background_mixture_alpha", None) is not None:
            sim_kwargs["background_mixture_alpha"] = ds_config.background_mixture_alpha
        if getattr(ds_config, "amplitude_range", None) is not None:
            sim_kwargs["amplitude_range"] = ds_config.amplitude_range
        if getattr(ds_config, "amplitude_distribution", None) is not None:
            sim_kwargs["amplitude_distribution"] = ds_config.amplitude_distribution
        if getattr(ds_config, "correlation_mode", None) is not None:
            sim_kwargs["correlation_mode"] = ds_config.correlation_mode
        if getattr(ds_config, "correlation_modes", None) is not None:
            sim_kwargs["correlation_modes"] = ds_config.correlation_modes
        if getattr(ds_config, "correlation_mode_weights", None) is not None:
            sim_kwargs["correlation_mode_weights"] = ds_config.correlation_mode_weights
        if getattr(ds_config, "noise_temporal_beta", None) is not None:
            sim_kwargs["noise_temporal_beta"] = ds_config.noise_temporal_beta
        if getattr(ds_config, "noise_low_rank_dim", None) is not None:
            sim_kwargs["noise_low_rank_dim"] = ds_config.noise_low_rank_dim
        if getattr(ds_config, "source_extent", None) is not None:
            sim_kwargs["source_extent"] = ds_config.source_extent

        sim_config = SimulationConfig(**sim_kwargs)
        gen = SimulationGenerator(self.forward, config=sim_config)
        batch = next(gen.generate_batches())
        batch._sim_config = sim_config  # expose for NN training path
        return batch

    def _generate_nmm_batch(self, ds_config: DatasetConfig):
        """Generate a batch using the NMMSimulator."""
        nmm_kwargs: dict[str, Any] = dict(
            batch_size=self.n_samples,
            n_sources=ds_config.n_sources,
            snr_range=ds_config.snr_range,
            duration_s=ds_config.duration_s,
            sfreq=ds_config.sfreq,
            spike_mode=ds_config.spike_mode,
            coupling_strength=ds_config.coupling_strength,
            n_pool=ds_config.n_pool,
            correlation_mode=ds_config.correlation_mode or "realistic",
            estimate_noise_cov=True,
            return_noise_cov=True,
            random_seed=self.random_seed,
        )
        if getattr(ds_config, "source_extent", None) is not None:
            nmm_kwargs["source_extent"] = ds_config.source_extent
        if getattr(ds_config, "noise_temporal_beta", None) is not None:
            nmm_kwargs["noise_temporal_beta"] = ds_config.noise_temporal_beta
        if getattr(ds_config, "noise_low_rank_dim", None) is not None:
            nmm_kwargs["noise_low_rank_dim"] = ds_config.noise_low_rank_dim

        gen = NMMSimulator(self.forward, **nmm_kwargs)
        batch = next(gen.generate())

        # Build a SimulationConfig so NN solvers can generate training data.
        sim_kwargs: dict[str, Any] = dict(
            batch_size=self.n_samples,
            n_sources=ds_config.n_sources,
            snr_range=ds_config.snr_range,
            n_timepoints=int(ds_config.duration_s * ds_config.sfreq),
            estimate_noise_cov=True,
            return_noise_cov=True,
            random_seed=self.random_seed,
        )
        if getattr(ds_config, "source_extent", None) is not None:
            sim_kwargs["source_extent"] = ds_config.source_extent
        if getattr(ds_config, "noise_temporal_beta", None) is not None:
            sim_kwargs["noise_temporal_beta"] = ds_config.noise_temporal_beta
        if getattr(ds_config, "noise_low_rank_dim", None) is not None:
            sim_kwargs["noise_low_rank_dim"] = ds_config.noise_low_rank_dim
        if getattr(ds_config, "correlation_mode", None) is not None:
            sim_kwargs["correlation_mode"] = ds_config.correlation_mode
        batch._sim_config = SimulationConfig(**sim_kwargs)
        return batch

    def run(
        self, *, on_result: Callable[[BenchmarkResult], None] | None = None
    ) -> list[BenchmarkResult]:
        pos, _ = pos_from_forward_info(self.forward)
        adjacency = build_source_adjacency(self.forward["src"], verbose=0)
        results = []

        # Total number of (dataset, solver) combinations for overall progress
        total_combinations = len(self.datasets) * len(self.solvers)

        with tqdm(
            total=total_combinations, desc="Overall Progress", position=0
        ) as pbar_overall:
            for ds_name, ds_config in self.datasets.items():
                logger.info("Dataset: %s", ds_name)

                # Generate all samples for this dataset once
                recording_info = self.info
                if getattr(ds_config, "simulator_type", "default") == "nmm":
                    batch = self._generate_nmm_batch(ds_config)
                    recording_info = self.info.copy()
                    # This generator samples its own time grid, independently
                    # of the sampling frequency used to build the template.
                    with recording_info._unlock():
                        recording_info["sfreq"] = ds_config.sfreq
                        lowpass = recording_info["lowpass"]
                        if lowpass is not None:
                            recording_info["lowpass"] = min(
                                lowpass, ds_config.sfreq / 2
                            )
                else:
                    batch = self._generate_default_batch(ds_config)
                x_batch, y_batch, sim_info = batch.x, batch.y, batch.info
                y_eval_batch = (
                    batch.y_patches if batch.y_patches is not None else y_batch
                )
                noise_covs = [
                    _make_mne_covariance(
                        sim_info.iloc[j]["noise_cov_est_scaled"],
                        recording_info,
                        nfree=1,
                    )
                    for j in range(len(sim_info))
                ]
                for solver_name in self.solvers:
                    logger.info("  Solver: %s", solver_name)
                    spec = get_solver_spec(solver_name)
                    solver_cls = get_solver_class(solver_name)
                    init_params, make_params, apply_params = _split_solver_params(
                        self.solver_params.get(solver_name, {})
                    )
                    merged_init = {**spec.default_kwargs, **init_params}
                    solver = solver_cls(**merged_init)

                    # Best-effort determinism for fair comparisons when a seed is provided.
                    if self.random_seed is not None:
                        seed = int(self.random_seed)
                        random.seed(seed)
                        np.random.seed(seed)
                        try:  # torch is optional
                            import torch  # type: ignore[import-not-found]

                            torch.manual_seed(seed)
                            if torch.cuda.is_available():
                                torch.cuda.manual_seed_all(seed)
                        except Exception:
                            pass

                    # Neural-network solvers train from SimulationConfig and then
                    # apply the trained model to each sample.
                    t_solver_start = time.perf_counter()
                    timing_info: TimingInfo | None = None

                    if _expects_simulation_config(solver_cls):
                        train_sim_config = batch._sim_config.model_copy(
                            update={
                                "batch_size": _default_nn_batch_size(self.forward),
                                "random_seed": None
                                if self.random_seed is None
                                else int(
                                    np.random.SeedSequence(self.random_seed)
                                    .spawn(1)[0]
                                    .generate_state(1)[0]
                                ),
                            }
                        )
                        logger.info(
                            "ANN training batch_size=%d for %s",
                            int(train_sim_config.batch_size),
                            solver_name,
                        )
                        params = dict(make_params)
                        free_input = (
                            self.forward["sol"]["ncol"] == 3 * self.forward["nsource"]
                        )
                        needs_pca = solver.orientation == "pca" or (
                            solver.orientation == "auto"
                            and self.forward["src"].kind != "surface"
                        )
                        if (
                            free_input
                            and needs_pca
                            and "orientation_data" not in params
                        ):
                            # Shared training directions must be fitted independently of the test set.
                            calibration = train_sim_config.model_copy(
                                update={"batch_size": 1}
                            )
                            calibration_batch = next(
                                SimulationGenerator(
                                    self.forward, config=calibration
                                ).generate_batches()
                            )
                            params["orientation_data"] = mne.EvokedArray(
                                calibration_batch.x[0], recording_info, verbose=False
                            )
                        alpha = params.pop("alpha", "auto")
                        t_make = time.perf_counter()
                        solver.make_inverse_operator(
                            self.forward, train_sim_config, alpha=alpha, **params
                        )
                        make_seconds = time.perf_counter() - t_make
                        t_apply = time.perf_counter()
                        sample_metrics: list[SampleMetrics] = []
                        for i in tqdm(
                            range(self.n_samples),
                            desc=f"{ds_name}/{solver_name}",
                            position=1,
                            leave=False,
                        ):
                            try:
                                evoked = mne.EvokedArray(
                                    x_batch[i], recording_info, tmin=0.0, verbose=0
                                )
                                stc = solver.apply_inverse_operator(
                                    evoked, **apply_params
                                )
                                y_pred = stc.data
                                metrics = evaluate_all(
                                    y_eval_batch[i],
                                    y_pred,
                                    adjacency,
                                    adjacency,
                                    pos,
                                    pos,
                                )
                                sample_metrics.append(self._metrics_from_dict(metrics))
                            except Exception as exc:
                                logger.exception(
                                    "%s/%s case %d failed", ds_name, solver_name, i
                                )
                                sample_metrics.append(SampleMetrics.failed(exc))
                        apply_seconds = time.perf_counter() - t_apply
                        total_seconds = time.perf_counter() - t_solver_start
                        timing_info = TimingInfo(
                            total_seconds=total_seconds,
                            make_inverse_operator_seconds=make_seconds,
                            apply_inverse_seconds=apply_seconds,
                        )

                    else:
                        # Independent recordings can have different noise covariances.
                        # Merge default_kwargs as init__ prefixed keys so the
                        # worker receives them through _split_solver_params.
                        merged_params = {
                            f"init__{k}": v for k, v in spec.default_kwargs.items()
                        }
                        merged_params.update(self.solver_params.get(solver_name, {}))

                        sample_metrics = self._run_parallel_compute(
                            spec.module_path,
                            spec.class_name,
                            self.forward,
                            recording_info,
                            x_batch,
                            y_eval_batch,
                            adjacency,
                            pos,
                            solver.require_data,
                            ds_name,
                            solver_name,
                            noise_covs,
                            merged_params,
                        )
                        total_seconds = time.perf_counter() - t_solver_start
                        timing_info = TimingInfo(total_seconds=total_seconds)

                    result = self._aggregate(solver_name, ds_name, sample_metrics)
                    result.timing = timing_info
                    results.append(result)
                    if on_result is not None:
                        on_result(result)
                    pbar_overall.update(1)
                    pbar_overall.set_postfix(
                        {"dataset": ds_name, "solver": solver_name}
                    )

        self._results = results
        return results

    def _run_parallel_compute(
        self,
        solver_module: str,
        solver_class: str,
        forward: mne.Forward,
        info: mne.Info,
        x_batch: np.ndarray,
        y_batch: np.ndarray,
        adjacency,
        pos: np.ndarray,
        require_data: bool,
        ds_name: str,
        solver_name: str,
        noise_covs: list[mne.Covariance] | None = None,
        solver_params: dict[str, Any] | None = None,
    ) -> list[SampleMetrics]:
        """Fit and apply the public solver independently for every recording."""

        def run_case(i):
            try:
                _, metrics = _compute_and_apply_worker(
                    i,
                    solver_module,
                    solver_class,
                    forward,
                    info,
                    x_batch[i],
                    y_batch[i],
                    adjacency,
                    pos,
                    require_data,
                    noise_covs[i] if noise_covs else None,
                    solver_params,
                )
                return self._metrics_from_dict(metrics)
            except Exception as exc:
                logger.exception("%s/%s case %d failed", ds_name, solver_name, i)
                return SampleMetrics.failed(exc)

        indices = range(len(x_batch))
        if self.n_jobs == 1:
            return [run_case(i) for i in indices]
        with ThreadPoolExecutor(max_workers=self.n_jobs) as executor:
            return list(executor.map(run_case, indices))

    @staticmethod
    def _metrics_from_dict(m: dict) -> SampleMetrics:
        return SampleMetrics(
            mle=float(m["Mean_Localization_Error"]),
            emd=float(m["EMD"]),
            sd=float(m["sd"]),
            ap=float(m["average_precision"]),
            correlation=float(m["correlation"]),
            local_correlation=m.get("local_correlation"),
        )

    @staticmethod
    def _aggregate(
        solver_name: str,
        dataset_name: str,
        samples: list[SampleMetrics],
    ) -> BenchmarkResult:
        # Metrics where higher is better (worst = 10th percentile)
        # Others are lower is better (worst = 90th percentile)
        higher_is_better = {"average_precision", "correlation"}

        arrays = {
            "mean_localization_error": np.array([s.mle for s in samples]),
            "emd": np.array([s.emd for s in samples]),
            "spatial_dispersion": np.array([s.sd for s in samples]),
            "average_precision": np.array([s.ap for s in samples]),
            "correlation": np.array([s.correlation for s in samples]),
        }
        for i, sample in enumerate(samples):
            sample.case_id = i
        arrays["local_correlation"] = np.array(
            [s.local_correlation for s in samples], dtype=float
        )
        metrics = {}
        for key, arr in arrays.items():
            # For higher-is-better metrics, worst 10% = 10th percentile (lowest)
            # For lower-is-better metrics, worst 10% = 90th percentile (highest)
            arr = arr[np.isfinite(arr)]
            count = len(arr)
            worst_pct = (
                10 if key in higher_is_better or key == "local_correlation" else 90
            )
            metrics[key] = AggregateStats(
                valid_count=count,
                mean=float(np.mean(arr)) if count else np.nan,
                std=float(np.std(arr)) if count else np.nan,
                median=float(np.median(arr)) if count else np.nan,
                worst_10_pct=float(np.percentile(arr, worst_pct)) if count else np.nan,
            )
        return BenchmarkResult(
            solver_name=solver_name,
            dataset_name=dataset_name,
            category=get_solver_category(solver_name),
            metrics=metrics,
            samples=samples,
            case_count=len(samples),
        )

    def _compute_best_solvers(self) -> dict[str, Any]:
        """Compute best solver per dataset for each metric.

        Returns
        -------
        dict
            Structure: {dataset_name: {metric_name: {"solver": solver_name, "value": metric_value}}}
        """
        # Metrics where lower is better
        lower_is_better = {"mean_localization_error", "emd"}
        # Metrics where higher is better
        higher_is_better = {"average_precision", "correlation"}

        datasets = sorted(set(r.dataset_name for r in self._results))
        all_metrics: set[str] = set()
        for r in self._results:
            all_metrics.update(r.metrics.keys())
        ranked_metrics = _ranked_metric_names(all_metrics)

        best_solvers: dict[str, Any] = {}
        for dataset in datasets:
            best_solvers[dataset] = {}
            for metric in ranked_metrics:
                # Find all results for this dataset
                dataset_results = [
                    r for r in self._results if r.dataset_name == dataset
                ]

                if not dataset_results:
                    continue

                # Get metric values for all solvers on this dataset
                # Filter out NaN values
                solver_values = {}
                for r in dataset_results:
                    if metric in r.metrics:
                        value = r.metrics[metric].mean
                        if np.isfinite(value) and r.complete(metric):
                            solver_values[r.solver_name] = value

                if not solver_values:
                    continue

                # Determine best based on metric type
                if metric in lower_is_better:
                    best_solver = min(solver_values.items(), key=lambda x: x[1])
                elif metric in higher_is_better:
                    best_solver = max(solver_values.items(), key=lambda x: x[1])
                else:
                    # Default to lower is better if unknown
                    best_solver = min(solver_values.items(), key=lambda x: x[1])

                best_solvers[dataset][metric] = {
                    "solver": best_solver[0],
                    "value": round(best_solver[1], 4),
                }

        return best_solvers

    def _compute_average_ranks(
        self,
    ) -> tuple[dict[str, dict[str, float]], dict[str, float]]:
        """Compute per-dataset and global average ranks for each solver.

        For each (dataset, metric) pair, solvers are ranked 1..N (best=1).
        Per-dataset rank: average rank across metrics for that dataset.
        Global rank: average of the per-dataset ranks.

        Returns
        -------
        tuple
            (per_dataset_ranks, global_ranks) where:
            - per_dataset_ranks: {dataset_name: {solver_name: avg_rank}}
            - global_ranks: {solver_name: avg_rank}
        """
        higher_is_better = {"average_precision", "correlation"}

        datasets = sorted(set(r.dataset_name for r in self._results))
        all_metrics: set[str] = set()
        for r in self._results:
            all_metrics.update(r.metrics.keys())
        ranked_metrics = _ranked_metric_names(all_metrics)

        # Collect ranks per dataset: dataset -> solver_name -> list of ranks
        dataset_solver_ranks: dict[str, dict[str, list[float]]] = {}

        for dataset in datasets:
            dataset_results = [r for r in self._results if r.dataset_name == dataset]
            dataset_solver_ranks[dataset] = {}
            for metric in ranked_metrics:
                # Gather (solver, value) pairs, skip NaN
                solver_values = []
                for r in dataset_results:
                    if metric in r.metrics:
                        val = r.metrics[metric].mean
                        if np.isfinite(val) and r.complete(metric):
                            solver_values.append((r.solver_name, val))

                if not solver_values:
                    continue

                if metric in higher_is_better:
                    solver_values.sort(key=lambda x: x[1], reverse=True)
                else:
                    solver_values.sort(key=lambda x: x[1], reverse=False)

                # Dense ranking: tied values get the same rank
                rank = 1
                for i, (solver_name, val) in enumerate(solver_values):
                    if i > 0 and val != solver_values[i - 1][1]:
                        rank = i + 1
                    dataset_solver_ranks[dataset].setdefault(solver_name, []).append(
                        rank
                    )

        # Per-dataset ranks: average across metrics for each dataset
        per_dataset_ranks: dict[str, dict[str, float]] = {}
        for dataset in datasets:
            per_dataset_ranks[dataset] = {
                name: round(float(np.mean(ranks)), 2)
                for name, ranks in sorted(
                    dataset_solver_ranks[dataset].items(),
                    key=lambda x: np.mean(x[1]),
                )
                if len(ranks) == len(ranked_metrics)
            }

        # Global ranks: average of per-dataset ranks
        solver_dataset_ranks: dict[str, list[float]] = {}
        for _dataset, solver_ranks in per_dataset_ranks.items():
            for solver_name, avg_rank in solver_ranks.items():
                solver_dataset_ranks.setdefault(solver_name, []).append(avg_rank)

        global_ranks = {
            name: round(float(np.mean(ranks)), 2)
            for name, ranks in sorted(
                solver_dataset_ranks.items(), key=lambda x: np.mean(x[1])
            )
            if len(ranks) == len(datasets)
        }

        return per_dataset_ranks, global_ranks

    def save(
        self,
        path: str | Path,
        *,
        compact: bool = False,
        name: str | None = None,
        description: str | None = None,
        ineligible_solvers: dict[str, str] | None = None,
        provenance: dict | None = None,
    ) -> None:
        path = Path(path)

        per_dataset_ranks, global_ranks = self._compute_average_ranks()

        datasets_payload = {
            key: cfg.model_dump() if isinstance(cfg, BaseModel) else dict(cfg)  # type: ignore[arg-type]
            for key, cfg in self.datasets.items()
        }

        for config in datasets_payload.values():
            config["n_samples"] = self.n_samples
            if config.get("simulator_type") == "nmm":
                config["n_timepoints"] = int(config["duration_s"] * config["sfreq"])

        m_electrodes: int | None = None
        n_leadfield_columns: int | None = None
        n_sources_space: int | None = None
        n_orient: int | None = None
        try:
            lf = self.forward["sol"]["data"]
            m_electrodes = int(lf.shape[0])
            n_leadfield_columns = int(lf.shape[1])
        except Exception:
            m_electrodes = None
            n_leadfield_columns = None

        try:
            raw_nsource = self.forward.get("nsource")  # type: ignore[call-arg]
            if raw_nsource is not None:
                n_sources_space = int(raw_nsource)
        except Exception:
            n_sources_space = None

        if n_sources_space is None:
            try:
                src = self.forward.get("src")  # type: ignore[call-arg]
                if isinstance(src, (list, tuple)):
                    n_sources_space = int(
                        sum(
                            len(s.get("vertno", [])) for s in src if isinstance(s, dict)
                        )
                    )
            except Exception:
                n_sources_space = None

        if (
            n_sources_space is not None
            and n_leadfield_columns is not None
            and n_sources_space > 0
            and n_leadfield_columns % n_sources_space == 0
        ):
            n_orient = int(n_leadfield_columns // n_sources_space)

        pos_coord_frame = None
        pos_original_units = None
        try:
            _pos, pos_info = pos_from_forward_info(self.forward, verbose=0)
            pos_coord_frame = pos_info.get("coord_frame")
            pos_original_units = pos_info.get("original_units")
        except Exception:
            pos_coord_frame = None
            pos_original_units = None

        if compact:
            # Omit duplicate summaries while retaining the paired measurement records.
            output = {
                "ranks": per_dataset_ranks,
                "global_ranks": global_ranks,
                "metadata": {
                    "name": name,
                    "description": description,
                    "timestamp": datetime.now().isoformat(),
                    "n_samples": self.n_samples,
                    "random_seed": self.random_seed,
                    "solvers": self.solvers,
                    "m": m_electrodes,
                    "n": n_sources_space,
                    "m_electrodes": m_electrodes,
                    "n_sources": n_sources_space,
                    "n_leadfield_columns": n_leadfield_columns,
                    "n_orient": n_orient,
                    "pos_units": "m",
                    "pos_coord_frame": pos_coord_frame,
                    "pos_original_units": pos_original_units,
                    "evaluation_protocol": _evaluation_protocol_metadata(),
                    "ineligible_solvers": ineligible_solvers or {},
                    "provenance": provenance or {},
                },
                "datasets": datasets_payload,
                "results": [
                    {
                        "solver_name": r.solver_name,
                        "dataset_name": r.dataset_name,
                        "category": r.category,
                        "metrics": {
                            metric: {
                                "valid_count": stats.valid_count,
                                "mean": float(stats.mean),
                                "std": float(stats.std),
                                "median": float(stats.median),
                                "worst_10_pct": (
                                    float(stats.worst_10_pct)
                                    if stats.worst_10_pct is not None
                                    else None
                                ),
                            }
                            for metric, stats in r.metrics.items()
                        },
                        "timing": r.timing.model_dump() if r.timing else None,
                        "case_count": r.case_count,
                        "samples": [s.model_dump() for s in r.samples],
                    }
                    for r in self._results
                ],
            }
            _write_results_file(path, output)
            logger.info("Compact results saved to %s", path)
            return

        # Full payload (includes per-sample metrics)
        summary = {}
        for r in self._results:
            key = f"{r.solver_name} | {r.dataset_name}"
            summary[key] = {m: round(s.mean, 4) for m, s in r.metrics.items()}

        best_solvers = self._compute_best_solvers()
        output = {
            "summary": summary,
            "best_solvers": best_solvers,
            "ranks": per_dataset_ranks,
            "global_ranks": global_ranks,
            "metadata": {
                "name": name,
                "description": description,
                "timestamp": datetime.now().isoformat(),
                "n_samples": self.n_samples,
                "random_seed": self.random_seed,
                "solvers": self.solvers,
                "m": m_electrodes,
                "n": n_sources_space,
                "m_electrodes": m_electrodes,
                "n_sources": n_sources_space,
                "n_leadfield_columns": n_leadfield_columns,
                "n_orient": n_orient,
                "pos_units": "m",
                "pos_coord_frame": pos_coord_frame,
                "pos_original_units": pos_original_units,
                "evaluation_protocol": _evaluation_protocol_metadata(),
                "ineligible_solvers": ineligible_solvers or {},
                "provenance": provenance or {},
            },
            "datasets": datasets_payload,
            "results": [r.model_dump() for r in self._results],
        }
        _write_results_file(path, output)
        logger.info("Results saved to %s", path)

    @classmethod
    def load(cls, path: str | Path) -> list[BenchmarkResult]:
        path = Path(path)
        data = _read_results_file(path)
        results = []
        for r in data["results"]:
            # Populate category if missing (for backward compatibility)
            if "category" not in r or r["category"] is None:
                r["category"] = get_solver_category(r["solver_name"])
            # Add correlation if missing (backward compatibility)
            for sample in r.get("samples", []):
                if "correlation" not in sample:
                    sample["correlation"] = float("nan")
            results.append(BenchmarkResult(**r))
        return results

    @classmethod
    def update_summary_statistics(cls, path: str | Path) -> None:
        """Update summary statistics (including best_solvers) for an existing results file.

        This is useful when you want to regenerate the summary from existing results
        without re-running the benchmark.

        Parameters
        ----------
        path : str or Path
            Path to the benchmark results JSON file.
        """
        path = Path(path)
        data = _read_results_file(path)
        results = []
        for r in data["results"]:
            # Populate category if missing (for backward compatibility)
            if "category" not in r or r["category"] is None:
                r["category"] = get_solver_category(r["solver_name"])
            # Add correlation if missing (backward compatibility)
            for sample in r.get("samples", []):
                if "correlation" not in sample:
                    sample["correlation"] = float("nan")
            results.append(BenchmarkResult(**r))

        # Create a temporary runner instance to use the _compute_best_solvers method
        # We need to set _results manually
        temp_runner = cls.__new__(cls)
        temp_runner._results = results

        # Recompute summary
        summary = {}
        for r in results:
            key = f"{r.solver_name} | {r.dataset_name}"
            summary[key] = {m: round(s.mean, 4) for m, s in r.metrics.items()}

        # Compute best solvers and ranks
        best_solvers = temp_runner._compute_best_solvers()
        per_dataset_ranks, global_ranks = temp_runner._compute_average_ranks()

        # Update the data structure
        data["summary"] = summary
        data["best_solvers"] = best_solvers
        data["ranks"] = per_dataset_ranks
        data["global_ranks"] = global_ranks

        # Write back
        _write_results_file(path, data)
        logger.info("Updated summary statistics in %s", path)
