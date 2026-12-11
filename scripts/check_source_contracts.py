"""Exercise registry orientation and output contracts on coarse real source spaces."""

import argparse
import json
import logging
from pathlib import Path

import mne
import numpy as np

from invert import Solver
from invert.forward import create_forward_model, get_info
from invert.simulate import SimulationConfig
from invert.solver_registry import get_orientation_capabilities, iter_solver_specs


def check(spec, fwd, evoked, mode):
    options = dict(orientation=mode, n_reg_params=1)
    if spec.solver_id == "tf-mxne":
        options.update(wsize=16, tstep=4, max_iter=10, tol=1e-3, debias=False)
    if spec.solver_id == "irmxne":
        options.update(max_iter=25, n_mxne_iter=2, debias=False)
    if spec.solver_id == "lcmv" and mode == "free":
        options["free_orientation_collapse"] = "amplitude"
    if mode == "loose" and fwd["src"].kind in {"volume", "discrete"}:
        options["loose"] = 1.0
    solver = Solver(spec.solver_id, **options)
    fit = dict(
        alpha=0.2 if spec.solver_id in {"tf-mxne", "irmxne"} else 0.01,
        epochs=1,
        n=2,
        k=2,
        orientation_data=evoked,
    )
    data = evoked.copy()
    if "torch" in spec.requires:
        data = SimulationConfig(
            batch_size=2,
            batch_repetitions=1,
            n_sources=1,
            n_orders=0,
            n_timepoints=32,
            random_seed=42,
        )
        fit.update(size_validation_set=2, n_dense_units=8, loss="mse")
    solver.make_inverse_operator(fwd, data, **fit)
    stc = solver.apply_inverse_operator(evoked.copy())
    assert (
        stc.data.shape == (fwd["nsource"], len(evoked.times))
        and np.isfinite(stc.data).all()
    )
    assert all(
        np.array_equal(v, s["vertno"])
        for v, s in zip(stc.vertices, fwd["src"], strict=True)
    )
    assert np.allclose(stc.times, evoked.times)
    assert stc.subject == fwd["src"]._subject
    classes = {
        "surface": mne.SourceEstimate,
        "mixed": mne.MixedSourceEstimate,
        "discrete": mne.VolSourceEstimate,
        "volume": mne.VolSourceEstimate,
    }
    assert type(stc) is classes[fwd["src"].kind], type(stc).__name__
    cls = type(stc).__name__
    if mode in {"free", "loose"} and spec.solver_id != "dics":
        vector = solver.apply_inverse_operator_vector(evoked.copy())
        vector_classes = {
            "surface": mne.VectorSourceEstimate,
            "mixed": mne.MixedVectorSourceEstimate,
            "discrete": mne.VolVectorSourceEstimate,
            "volume": mne.VolVectorSourceEstimate,
        }
        assert type(vector) is vector_classes[fwd["src"].kind]
        assert vector.subject == stc.subject
        np.testing.assert_allclose(vector.times, evoked.times, atol=1e-14)
        for v, s in zip(vector.vertices, fwd["src"], strict=True):
            np.testing.assert_array_equal(v, s["vertno"])
        assert (
            vector.data.shape == (fwd["nsource"], 3, len(evoked.times))
            and np.isfinite(vector.data).all()
        )
        cls += " / " + type(vector).__name__
    return cls


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subjects-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--solvers", nargs="+")
    args = parser.parse_args()
    mne.set_log_level("ERROR")
    logging.getLogger("invert").setLevel(logging.ERROR)
    info = get_info("biosemi16", sfreq=200)
    evoked = mne.EvokedArray(
        np.random.default_rng(42).normal(scale=1e-6, size=(16, 32)), info, tmin=-0.025
    )
    evoked.set_eeg_reference("average", projection=True).apply_proj()
    labels = ["Left-Thalamus-Proper", "Right-Thalamus-Proper"]
    common = dict(
        info=info,
        subjects_dir=args.subjects_dir,
        sampling="ico1",
        fixed_ori=False,
        grid_mm=8,
        add_interpolator=False,
    )
    spaces = {
        "surface": create_forward_model(**common),
        "discrete": create_forward_model(
            info=info, subject=None, src="discrete", grid_mm=25
        ),
        "one_volume": create_forward_model(
            src="volume", volume_labels=labels[:1], **common
        ),
        "two_volumes": create_forward_model(
            src="volume", volume_labels=labels, **common
        ),
        "mixed": create_forward_model(src="mixed", volume_labels=labels, **common),
    }
    failed = []
    with args.output.open("w") as out:
        for spec in iter_solver_specs(include_internal=False, include_unavailable=True):
            if args.solvers and spec.solver_id not in args.solvers:
                continue
            caps = get_orientation_capabilities(spec.solver_id)
            results = {}
            if caps["available"]:
                for geometry, fwd in spaces.items():
                    modes = ["pca"] + (["fixed"] if geometry == "surface" else [])
                    modes += [m for m in caps["modes"] if m in {"free", "loose"}]
                    for mode in modes:
                        key = f"{geometry}/{mode}"
                        try:
                            results[key] = check(spec, fwd, evoked, mode)
                        except Exception as exc:
                            results[key] = f"ERROR {type(exc).__name__}: {exc}"
                            failed.append(f"{spec.solver_id}/{key}: {results[key]}")
            out.write(
                json.dumps(
                    dict(solver=spec.solver_id, capabilities=caps, results=results)
                )
                + "\n"
            )
            out.flush()
    if failed:
        raise SystemExit("\n".join(failed))


if __name__ == "__main__":
    main()
