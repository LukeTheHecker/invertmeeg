"""Paired individual-head and template inverse study. See docs/modules/forward.md."""

import argparse
import json
import resource
import sys
import time
from pathlib import Path

import mne
import nibabel as nib
import numpy as np
import ot
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from invert import Solver
from invert.forward import create_forward_model


def head_transform(root):
    """Approximate fiducials on the supplied scalp, in FreeSurfer surface RAS."""
    scalp, _ = nib.freesurfer.read_geometry(root / "bem/outer_skin.surf")
    x, y, z = scalp.T
    mid = scalp[(abs(x) < 10) & (z > -20) & (z < 30)]
    ears = scalp[(abs(y) < 20) & (z > -25) & (z < 20)]
    nose = mid[mid[:, 1].argmax()]
    left, right = ears[ears[:, 0].argmin()], ears[ears[:, 0].argmax()]
    mri_head = mne.transforms.get_ras_to_neuromag_trans(
        nose / 1000, left / 1000, right / 1000
    )
    return mne.transforms.Transform("head", "mri", np.linalg.inv(mri_head))


def bem_solution(subjects, subject, modality):
    model = mne.make_bem_model(
        subject,
        subjects_dir=subjects,
        ico=2 if subject == "fsaverage" else None,
        conductivity=(0.3, 0.006, 0.3) if modality == "eeg" else (0.3,),
    )
    return mne.make_bem_solution(model)


def sensor_info(cache, modality):
    (path,) = cache.glob(f"fsaverage_ico4_{modality}_????????????????_*-fwd.fif")
    raw = mne.read_forward_solution(path)["info"]
    count = min(40, len(raw.ch_names))
    picks = np.linspace(0, len(raw.ch_names) - 1, count).round().astype(int)
    info = mne.create_info(
        [raw.ch_names[i] for i in picks], 200, "eeg" if modality == "eeg" else "mag"
    )
    with info._unlock():
        info["chs"] = [raw["chs"][i] for i in picks]
        info["dev_head_t"] = raw["dev_head_t"]
        info["dig"] = raw.get("dig")
    return info


def build_templates(fs, info, modality):
    bem = bem_solution(fs, "fsaverage", modality)
    common = dict(
        info=info,
        subjects_dir=fs,
        bem=bem,
        sampling="ico2",
        fixed_ori=False,
        add_interpolator=False,
    )
    surf = create_forward_model(**common)
    gray = [
        f"{side}-{label}"
        for side in ("Left", "Right")
        for label in (
            "Cerebral-Cortex",
            "Thalamus-Proper",
            "Caudate",
            "Putamen",
            "Pallidum",
            "Hippocampus",
            "Amygdala",
            "Accumbens-area",
        )
    ]
    volume = create_forward_model(
        src="volume", grid_mm=12, volume_labels=gray, single_volume=True, **common
    )
    mixed = create_forward_model(
        src="mixed",
        grid_mm=12,
        volume_labels=["Left-Thalamus-Proper", "Right-Thalamus-Proper"],
        **common,
    )
    sphere_info = info
    if modality == "eeg" and not info.get("dig"):
        # Forward FIFs can retain digitized electrode locations without the
        # original headshape point cloud. Fit the sphere to those electrodes.
        sphere_info = mne.create_info(info.ch_names, info["sfreq"], "eeg")
        montage = mne.channels.make_dig_montage(
            ch_pos={ch["ch_name"]: ch["loc"][:3] for ch in info["chs"]},
            coord_frame="head",
        )
        sphere_info.set_montage(montage)
    try:
        sphere = mne.make_sphere_model(r0="auto", head_radius="auto", info=sphere_info)
        sphere_kind = "fitted_sphere"
    except RuntimeError, ValueError:
        sphere = mne.make_sphere_model(r0=(0, 0, 0.04), head_radius=0.09)
        sphere_kind = "nominal_sphere"
    grid = create_forward_model(
        info=info, src="discrete", subject=None, bem=sphere, grid_mm=12
    )
    conductor = create_forward_model(**{**common, "bem": sphere})
    return {
        "template": surf,
        "volume": volume,
        "mixed": mixed,
        sphere_kind: grid,
        "sphere_cortex": conductor,
    }


def truth_forward(subjects, head, info, modality, rng):
    bem = bem_solution(subjects, head, modality)
    pose = head_transform(subjects / head)
    common = dict(
        info=info,
        subjects_dir=subjects,
        subject=head,
        trans=pose,
        bem=bem,
        fixed_ori=False,
    )
    subject = create_forward_model(sampling="ico2", **common)
    truth = create_forward_model(sampling="ico3", **common)
    # Deep sites are physical synthetic dipoles, sampled inside the individual conductor.
    rr = rng.uniform([-0.024, -0.020, -0.006], [0.024, 0.008, 0.025], (16, 3))
    nn = rng.normal(size=rr.shape)
    nn /= np.linalg.norm(nn, axis=1, keepdims=True)
    src = mne.setup_volume_source_space(pos=dict(rr=rr, nn=nn))
    deep = create_forward_model(src=src, **common)
    return subject, truth, deep, pose


def trials(fwd, deep, info, rng, reps, background=None):
    xyz = 1000 * fwd["source_rr"]
    fixed = (
        mne.convert_forward_solution(fwd, surf_ori=True, force_fixed=True)
        if fwd["sol"]["ncol"] != len(xyz)
        else fwd
    )
    G = fixed["sol"]["data"]
    t = np.linspace(-1, 1, 24)
    wave = np.array([np.sin(2 * np.pi * t), np.cos(3 * np.pi * t)]) * np.exp(-2 * t * t)
    for rep in range(reps):
        first = int(rng.integers(len(xyz)))
        for kind in (
            ["focal", "patch", "pair", "deep"]
            if deep is not None
            else ["focal", "patch", "pair"]
        ):
            idx = np.array([first])
            true = xyz[idx]
            directions = fixed["source_nn"][idx]
            field = G[:, idx].copy()
            if kind == "patch":
                neighbors = np.argsort(np.linalg.norm(xyz - xyz[first], axis=1))[:5]
                field = G[:, neighbors].mean(axis=1, keepdims=True)
            elif kind == "pair":
                second = rng.choice(
                    np.flatnonzero(np.linalg.norm(xyz - xyz[first], axis=1) > 50)
                )
                idx = np.array([first, second])
                true, directions, field = xyz[idx], fixed["source_nn"][idx], G[:, idx]
            elif kind == "deep":
                site = int(rng.integers(deep["nsource"]))
                true = 1000 * deep["source_rr"][[site]]
                directions = rng.normal(size=(1, 3))
                directions /= np.linalg.norm(directions)
                field = deep["sol"]["data"][:, 3 * site : 3 * site + 3] @ directions.T
            signal = field @ wave[: len(true)] * 1e-8

            def noise(signal=signal):
                if background is None:
                    e = rng.normal(size=signal.shape)
                else:
                    start = rng.integers(background.shape[1] - len(t) + 1)
                    e = background[:, start : start + len(t)].copy()
                return e * np.linalg.norm(signal) / (np.linalg.norm(e) * np.sqrt(10))

            support = xyz[neighbors] if kind == "patch" else true
            train, test = [mne.EvokedArray(signal + noise(), info) for _ in range(2)]
            null = mne.EvokedArray(noise(), info)
            if "eeg" in info.get_channel_types():
                for evoked in (train, test, null):
                    evoked.set_eeg_reference("average", projection=True).apply_proj()
            yield (
                rep,
                kind,
                true,
                directions,
                support,
                wave[: len(true)],
                train,
                test,
                null,
            )


def fit(fwd, mode, train):
    solver = Solver("mne", orientation=mode, n_reg_params=1, depth=0.8)
    solver.make_inverse_operator(fwd, orientation_data=train, alpha=0.05)
    return solver


def score(solver, fwd, trial):
    rep, kind, true, dirs, support, wave, _, test, null = trial
    xyz = 1000 * fwd["source_rr"]
    vector = solver.effective_orientation_ in ("free", "loose")
    if vector:
        current = solver.apply_inverse_operator_vector(test).data
    else:
        scalar = solver.apply_inverse_operator(test).data
        if solver.effective_orientation_ == "pca":
            axes = solver.orientation_directions_
        else:
            axes = solver.forward["source_nn"]
        current = scalar[:, None] * axes[:, :, None]
    power = np.sum(current**2, axis=(1, 2))
    peak = int(power.argmax())
    candidates = [peak]
    if len(true) > 1:
        mask = np.linalg.norm(xyz - xyz[peak], axis=1) > 30
        candidates.append(int(np.argmax(np.where(mask, power, -np.inf))))
    distance = cdist(true, xyz)
    rows, permutation = linear_sum_assignment(distance[:, candidates])
    picked = np.asarray(candidates)[permutation]
    nearest = np.argmin(distance, axis=1)
    amplitude = power / power.sum()
    support_distance = cdist(support, xyz)
    emd = (
        float(amplitude @ support_distance[0])
        if len(support) == 1
        else float(
            ot.emd2(
                np.full(len(support), 1 / len(support)), amplitude, support_distance
            )
        )
    )

    # Recover the signed waveform along its dominant physical direction.
    angular, temporal = [], []
    for i, site in enumerate(nearest):
        u, _, vt = np.linalg.svd(current[site], full_matrices=False)
        # Direction about an unobservable axis is not identifiable in MEG.
        gain = fwd["sol"]["data"][:, 3 * site : 3 * site + 3]
        if (
            gain.shape[1] == 3
            and np.linalg.matrix_rank(gain, tol=np.linalg.norm(gain, 2) * 1e-3) == 3
        ):
            angular.append(np.rad2deg(np.arccos(np.clip(abs(u[:, 0] @ dirs[i]), 0, 1))))
        temporal.append(abs(np.corrcoef(vt[0], wave[i])[0, 1]))
    null_data = solver.apply_inverse_operator(null).data
    return dict(
        rep=rep,
        source=kind,
        peak_mm=float(distance[rows, picked].mean()),
        floor_mm=float(distance.min(axis=1).mean()),
        emd_mm=emd,
        spread_mm=float(amplitude @ support_distance.min(axis=0)),
        leakage_20mm=float(amplitude[support_distance.min(axis=0) > 20].sum()),
        depth_bias_mm=float(
            (
                np.linalg.norm(xyz[picked] - [0, 0, 40], axis=1)
                - np.linalg.norm(true - [0, 0, 40], axis=1)
            ).mean()
        ),
        angle_deg=float(np.mean(angular)) if angular else None,
        waveform_r=float(np.mean(temporal)),
        null_peak=float(np.max(np.sum(null_data**2, axis=1))),
        signal_peak=float(power.max()),
    )


def evaluate(models, cases, head, modality, output):
    for name, fwd in models.items():
        modes = (
            ("fixed", "loose", "pca", "free")
            if name == "template"
            else ("fixed",)
            if name == "individual"
            else ("free",)
        )
        for mode in modes:
            start = time.monotonic()
            solver = None if mode == "pca" else fit(fwd, mode, cases[0][-3])
            rows = []
            for case in cases:
                rows.append(
                    score(
                        solver if solver is not None else fit(fwd, mode, case[-3]),
                        fwd,
                        case,
                    )
                )
            # Use even repetitions as a disjoint null calibration set.
            calibration = [row["null_peak"] for row in rows if row["rep"] % 2 == 0]
            cutoff = float(np.quantile(calibration, 0.95))
            for row in rows:
                row.update(
                    head=head,
                    modality=modality,
                    model=name,
                    orientation=mode,
                    n_locations=fwd["nsource"],
                    null_above_calibration=row["null_peak"] > cutoff
                    if row["rep"] % 2
                    else None,
                    fit_apply_seconds=time.monotonic() - start,
                )
                output.write(json.dumps(row) + "\n")
            output.flush()
            print(
                head,
                modality,
                name,
                mode,
                round(time.monotonic() - start, 2),
                flush=True,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subjects", type=Path, required=True)
    parser.add_argument("--fs-subjects", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--somato", type=Path)
    parser.add_argument("--sample-forward", type=Path)
    parser.add_argument(
        "--heads",
        nargs="+",
        default="100610 101006 101107 101309 101915 102109 102311".split(),
    )
    parser.add_argument("--modalities", nargs="*", default=["eeg", "meg"])
    parser.add_argument("--reps", type=int, default=4)
    args = parser.parse_args()
    mne.set_log_level("ERROR")
    with args.output.open("w") as out:
        for modality in args.modalities:
            info = sensor_info(args.subjects / "_forward_cache", modality)
            models = build_templates(args.fs_subjects, info, modality)
            for head in args.heads:
                rng = np.random.default_rng(418731 + int(head))
                subject, truth, deep, pose = truth_forward(
                    args.subjects, head, info, modality, rng
                )
                pose_model = create_forward_model(
                    info=info,
                    sampling="ico2",
                    fixed_ori=False,
                    trans=pose,
                    subjects_dir=args.fs_subjects,
                    bem=bem_solution(args.fs_subjects, "fsaverage", modality),
                )
                cases = list(trials(truth, deep, info, rng, args.reps))
                evaluate(
                    {**models, "individual": subject, "pose_control": pose_model},
                    cases,
                    head,
                    modality,
                    out,
                )
        if args.somato:
            ev = mne.read_evokeds(args.somato / "evoked-ave.fif", condition=0)
            fwd = mne.read_forward_solution(args.somato / "forward-fwd.fif")
            picks = np.linspace(0, len(fwd.ch_names) - 1, 40).round().astype(int)
            names = [
                fwd.ch_names[i]
                for i in picks
                if fwd.ch_names[i] in ev.ch_names
                and fwd.ch_names[i] not in ev.info["bads"]
            ]
            ev.pick(names).reorder_channels(names)
            fwd.pick_channels(names, ordered=True)
            models = build_templates(args.fs_subjects, ev.info, "meg")
            cases = list(
                trials(
                    fwd,
                    None,
                    ev.info,
                    np.random.default_rng(418731),
                    args.reps,
                    ev.data[:, ev.times < 0],
                )
            )
            evaluate(models, cases, "somato", "meg-background", out)
        if args.sample_forward:
            original = mne.read_forward_solution(args.sample_forward)
            for modality in ("eeg", "mag"):
                picks = mne.pick_types(
                    original["info"],
                    meg="mag" if modality == "mag" else False,
                    eeg=modality == "eeg",
                    exclude="bads",
                )
                picks = picks[
                    np.linspace(0, len(picks) - 1, min(len(picks), 40))
                    .round()
                    .astype(int)
                ]
                info = mne.create_info(
                    [original.ch_names[i] for i in picks], 200, modality
                )
                with info._unlock():
                    info["chs"] = [original["info"]["chs"][i] for i in picks]
                    info["dev_head_t"] = original["info"]["dev_head_t"]
                    info["dig"] = original["info"].get("dig")
                truth = original.copy().pick_channels(info.ch_names, ordered=True)
                models = build_templates(
                    args.fs_subjects, info, "eeg" if modality == "eeg" else "meg"
                )
                cases = list(
                    trials(truth, None, info, np.random.default_rng(418731), args.reps)
                )
                evaluate(
                    {**models, "individual": truth}, cases, "sample", modality, out
                )
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(
        "Peak RSS MiB", round(rss / (1024**2 if sys.platform == "darwin" else 1024), 1)
    )


if __name__ == "__main__":
    main()
