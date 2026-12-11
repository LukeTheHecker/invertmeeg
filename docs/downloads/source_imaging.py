"""Reconstruct the same EEG response on cortex, volume, mixed and spherical grids.

Install invertmeeg[export]. Supply a FreeSurfer subjects directory containing
fsaverage, or let MNE fetch its template. Run this file with --help for options.
"""

import argparse
from pathlib import Path

import mne
import nibabel as nib
import numpy as np

from invert import Solver
from invert.forward import create_forward_model, get_info


def reconstruct(evoked, output, subjects_dir=None, grid_mm=10.0):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    common = dict(
        info=evoked.info,
        subjects_dir=subjects_dir,
        sampling="ico2",
        grid_mm=grid_mm,
        fixed_ori=False,
        add_interpolator=False,
    )
    labels = ["Left-Thalamus-Proper", "Right-Thalamus-Proper"]
    estimates = {}
    for kind in ("surface", "volume", "mixed", "discrete"):
        if kind == "discrete":
            fwd = create_forward_model(
                info=evoked.info, subject=None, src=kind, grid_mm=grid_mm
            )
        else:
            fwd = create_forward_model(
                src=kind, volume_labels=labels if kind == "mixed" else None, **common
            )
        # An STC records vertex IDs. Keep their physical coordinates and frames,
        # including the custom head grid, so another process can locate them.
        grid_path = output / f"{kind}-src.fif.gz"
        fwd["src"].save(grid_path, overwrite=True)
        grid = mne.read_source_spaces(grid_path)
        for space, restored in zip(fwd["src"], grid, strict=True):
            assert space["coord_frame"] == restored["coord_frame"]
            np.testing.assert_array_equal(space["vertno"], restored["vertno"])
            np.testing.assert_allclose(space["rr"], restored["rr"], atol=1e-8)
        if kind != "discrete":
            mne.write_trans(
                output / f"{kind}-trans.fif", fwd["mri_head_t"], overwrite=True
            )
        modes = (
            ("fixed", "loose", "free")
            if kind == "surface"
            else ("loose",)
            if kind == "mixed"
            else ("free",)
        )
        for mode in modes:
            solver = Solver("mne", orientation=mode, depth=0.8)
            solver.make_inverse_operator(fwd, evoked, alpha=0.05)
            stc = (
                solver.apply_inverse_operator
                if mode == "fixed"
                else solver.apply_inverse_operator_vector
            )(evoked)
            stem = output / f"{kind}-{mode}"
            stc.save(stem, ftype="h5", overwrite=True)
            saved = mne.read_source_estimate(str(stem) + "-stc.h5")
            assert type(saved) is type(stc)
            assert saved.subject == stc.subject
            np.testing.assert_allclose(saved.times, stc.times, atol=1e-14)
            np.testing.assert_allclose(saved.data, stc.data)
            for original, reloaded in zip(stc.vertices, saved.vertices, strict=True):
                np.testing.assert_array_equal(original, reloaded)
            if kind in {"volume", "mixed"}:
                scalar = saved.magnitude()
                volume_src = grid
                if kind == "mixed":
                    scalar = scalar.volume()
                    volume_src = mne.SourceSpaces(
                        [space for space in grid if space["type"] == "vol"]
                    )
                img = scalar.as_volume(
                    volume_src, mri_resolution=False, format="nifti1"
                )
                path = stem.with_suffix(".nii.gz")
                nib.save(img, path)
                reloaded = nib.load(path)
                np.testing.assert_allclose(reloaded.affine, img.affine, atol=1e-5)
                np.testing.assert_allclose(
                    reloaded.header.get_zooms()[:3], grid_mm, rtol=1e-5
                )
                # Check that every active grid index maps to its anatomical voxel.
                for space, vertices, block in zip(
                    volume_src,
                    scalar.vertices,
                    np.split(
                        scalar.data, np.cumsum([len(v) for v in scalar.vertices])[:-1]
                    ),
                    strict=True,
                ):
                    voxels = np.unravel_index(vertices, space["shape"], order="F")
                    np.testing.assert_allclose(
                        np.asarray(reloaded.dataobj)[voxels],
                        block,
                        rtol=1e-6,
                        atol=1e-25,
                    )
                    head_xyz = space["rr"][vertices]
                    head_to_mri = np.linalg.inv(fwd["mri_head_t"]["trans"])
                    mri_xyz = mne.transforms.apply_trans(head_to_mri, head_xyz)
                    ras = mne.transforms.apply_trans(space["mri_ras_t"], mri_xyz) * 1000
                    np.testing.assert_allclose(
                        nib.affines.apply_affine(img.affine, np.array(voxels).T),
                        ras,
                        atol=0.001,
                    )
            estimates[stem.name] = (type(saved).__name__, stc.data.shape)
    return estimates


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subjects-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--evoked",
        type=Path,
        help="Evoked FIF with digitized head points for the sphere.",
    )
    parser.add_argument("--grid-mm", type=float, default=10)
    args = parser.parse_args()
    mne.set_log_level("WARNING")
    if args.evoked:
        evoked = mne.read_evokeds(args.evoked, condition=0)
    else:
        info = get_info("biosemi64", sfreq=200)
        evoked = mne.EvokedArray(
            np.random.default_rng(42).normal(scale=1e-6, size=(len(info.ch_names), 20)),
            info,
            tmin=-0.025,
        )
    if "eeg" in evoked.get_channel_types():
        evoked.set_eeg_reference("average", projection=True).apply_proj()
    print(reconstruct(evoked, args.output, args.subjects_dir, args.grid_mm))
