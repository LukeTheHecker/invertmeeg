"""Measure physical basis invariance, EEG reference invariance and anatomical coordinates."""

import argparse
import json
import logging
import os
from pathlib import Path

import mne
import numpy as np
from scipy.spatial.transform import Rotation

from invert import Solver
from invert.forward import get_info
from invert.simulate import SimulationGenerator
from invert.solver_registry import get_solver_class, iter_solver_specs
from invert.util.util import pos_from_forward_info


def relative_error(reference, other):
    denom = np.linalg.norm(reference)
    if denom == 0:
        return None
    return float(np.linalg.norm(other - reference) / denom)


def orientation_check(solver_id, forwards, evoked, init_options, fit_options):
    result = {}
    scalars, vectors = [], []
    for forward in forwards:
        solver = Solver(solver_id, orientation="free", **init_options)
        try:
            solver.make_inverse_operator(
                forward, evoked.copy(), alpha=0.1, **fit_options
            )
            scalars.append(solver.apply_inverse_operator(evoked.copy()).data)
        except (ValueError, RuntimeError, IndexError, KeyError) as exc:
            result["fit_or_scalar_error"] = f"{type(exc).__name__}: {exc}"
            return result
        try:
            vectors.append(solver.apply_inverse_operator_vector(evoked.copy()).data)
        except (ValueError, RuntimeError, IndexError, KeyError) as exc:
            result["vector_error"] = f"{type(exc).__name__}: {exc}"
    # Absolute scalar amplitudes also allow the arbitrary sign of an optimal dipole.
    result["scalar_abs_relative_error"] = relative_error(
        np.abs(scalars[0]), np.abs(scalars[1])
    )
    if len(vectors) == 2:
        result["cartesian_relative_error"] = relative_error(*vectors)
    return result


def check_basis(info):
    rng = np.random.default_rng(12011)
    sphere = mne.make_sphere_model(r0=(0, 0, 0.043), head_radius=0.09)
    src = mne.setup_volume_source_space(pos=30, sphere=(0, 0, 0.045, 0.065))
    fwd = mne.make_forward_solution(info, trans=None, src=src, bem=sphere, meg=False)
    n = fwd["nsource"]
    m = len(info.ch_names)
    gain = fwd["sol"]["data"].reshape(m, n, 3)
    # Columns of each R are the new axes in the original coordinate system.
    rotations = Rotation.random(n, random_state=rng).as_matrix()
    rotated = fwd.copy()
    rotated_gain = np.einsum("mni,nij->mnj", gain, rotations).reshape(m, 3 * n)
    rotated["sol"]["data"] = rotated_gain
    rotated["_orig_sol"] = rotated_gain.copy()
    rotated["source_nn"] = rotations.transpose(0, 2, 1).reshape(3 * n, 3)
    current = rng.normal(size=(n, 3, 50)) * 1e-9
    data = gain.reshape(m, -1) @ current.reshape(-1, 50)
    local = np.einsum("nij,nit->njt", rotations, current).reshape(-1, 50)
    evoked = mne.EvokedArray(data, info)
    evoked.set_eeg_reference("average", projection=True).apply_proj()
    specs = iter_solver_specs(include_internal=False, include_unavailable=True)
    candidates = [
        spec.solver_id
        for spec in specs
        if not spec.requires
        and get_solver_class(spec.solver_id).SUPPORTS_VECTOR_ORIENTATION
    ]
    results = {}
    for name in candidates:
        init = {"wsize": 16, "tstep": 4} if name == "tf-mxne" else {}
        results[name] = orientation_check(name, (fwd, rotated), evoked, init, {})
    for method in ("eloreta", "wmne", "epifocus"):
        if hasattr(Solver(method), "vector_weights"):
            results[f"{method}_block"] = orientation_check(
                method, (fwd, rotated), evoked, {"vector_weights": "block"}, {}
            )
    for normalized in (False, True):
        label = f"lcmv_amplitude_weight_norm_{normalized}"
        results[label] = orientation_check(
            "lcmv",
            (fwd, rotated),
            evoked,
            {"free_orientation_collapse": "amplitude"},
            {"weight_norm": normalized},
        )
    # An average reference removes this arbitrary common sensor potential.
    # Both gains are identical after applying the evoked's EEG projector.
    offset_fwd = fwd.copy()
    offset_gain = gain.reshape(m, -1) + rng.normal(size=(1, 3 * n)) * gain.std()
    offset_fwd["sol"]["data"] = offset_gain
    offset_fwd["_orig_sol"] = offset_gain.copy()
    directions = []
    for forward in (fwd, offset_fwd):
        solver = Solver("mne", orientation="pca")
        solver.make_inverse_operator(forward, evoked.copy(), alpha=0.1)
        directions.append(solver._orientation_q)
    cosine = np.abs(np.sum(directions[0] * directions[1], axis=1))
    angle = np.degrees(np.arccos(np.clip(cosine, 0, 1)))
    return {
        "n_locations": int(n),
        "n_channels": m,
        "n_times": 50,
        "public_specs": len(specs),
        "core_specs_claiming_vector": len(candidates),
        "sensor_relative_error_after_rotation": relative_error(
            data, rotated_gain @ local
        ),
        "pca_reference_change_median_degrees": float(np.median(angle)),
        "pca_reference_change_max_degrees": float(angle.max()),
        "solvers": results,
    }


def check_anatomy(info, subjects_dir):
    fs = subjects_dir / "fsaverage"
    vol = mne.setup_volume_source_space(
        "fsaverage",
        pos=10,
        volume_label=["Left-Thalamus-Proper", "Right-Thalamus-Proper"],
        mri="aseg.mgz",
        subjects_dir=subjects_dir,
        bem=fs / "bem/fsaverage-inner_skull-bem.fif",
        add_interpolator=False,
    )
    surf = mne.setup_source_space(
        "fsaverage", spacing="ico1", subjects_dir=subjects_dir, add_dist=False
    )
    results = {}
    for name, spaces in (
        ("one_volume", vol[:1]),
        ("two_volumes", vol),
        ("mixed", surf + vol),
    ):
        fwd = mne.make_forward_solution(
            info,
            trans=fs / "bem/fsaverage-trans.fif",
            src=mne.SourceSpaces(spaces),
            bem=fs / "bem/fsaverage-5120-5120-5120-bem-sol.fif",
            meg=False,
        )
        evoked = mne.EvokedArray(
            np.random.default_rng(42).normal(size=(len(info.ch_names), 25)) * 1e-6, info
        )
        solver = Solver("mne", orientation="free")
        solver.make_inverse_operator(fwd, evoked, alpha=0.1)
        result = {
            "mne_src_kind": fwd["src"].kind,
            "locations": int(fwd["nsource"]),
            "scalar_class": type(solver.apply_inverse_operator(evoked)).__name__,
            "vector_class": type(solver.apply_inverse_operator_vector(evoked)).__name__,
        }
        try:
            pos, meta = pos_from_forward_info(fwd)
            result["reported_frame"] = meta["coord_frame"]
            if meta["coord_frame"] == "mni":
                ref_mm = mne.head_to_mni(
                    fwd["source_rr"],
                    "fsaverage",
                    fwd["mri_head_t"],
                    subjects_dir=subjects_dir,
                )
                result["mean_coordinate_error_mm"] = float(
                    np.linalg.norm(1000 * pos - ref_mm, axis=1).mean()
                )
        except (IndexError, ValueError, KeyError) as exc:
            result["coordinate_error"] = f"{type(exc).__name__}: {exc}"
        try:
            SimulationGenerator(fwd)
            result["simulation_initialized"] = True
        except (IndexError, ValueError, RuntimeError) as exc:
            result["simulation_error"] = f"{type(exc).__name__}: {exc}"
        results[name] = result
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subjects-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    subjects_dir = args.subjects_dir.resolve()
    os.environ["SUBJECTS_DIR"] = str(subjects_dir)
    mne.set_log_level("ERROR")
    logging.getLogger("invert").setLevel(logging.ERROR)
    info = get_info("biosemi16", sfreq=200)
    result = {
        "mne": mne.__version__,
        "numpy": np.__version__,
        "basis": check_basis(info),
        "anatomy": check_anatomy(info, subjects_dir),
    }
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
