import os

import mne


def _get_fsaverage_dir(*, verbose=0) -> str:
    """Return a local fsaverage directory without forcing downloads.

    MNE's ``fetch_fsaverage`` always performs a manifest check and will attempt
    to download missing files. In sandboxed/offline environments this can fail
    even when the required forward-model assets are already present.

    This helper prefers local installations (via env vars) and falls back to
    ``fetch_fsaverage`` only when necessary.
    """
    env_candidates = []
    for key in ("INVERT_FSAVERAGE_DIR", "MNE_FSAVERAGE_DIR"):
        value = os.environ.get(key)
        if value:
            env_candidates.append(value)

    subjects_dir = os.environ.get("SUBJECTS_DIR")
    if subjects_dir:
        env_candidates.append(os.path.join(subjects_dir, "fsaverage"))

    mne_data = os.environ.get("MNE_DATA")
    if mne_data:
        env_candidates.append(os.path.join(mne_data, "MNE-fsaverage-data", "fsaverage"))

    # Common default (real user home, not necessarily the process HOME).
    user_home = os.path.expanduser("~")
    env_candidates.append(
        os.path.join(user_home, "mne_data", "MNE-fsaverage-data", "fsaverage")
    )

    required = [
        os.path.join("bem", "fsaverage-trans.fif"),
        os.path.join("bem", "fsaverage-5120-5120-5120-bem-sol.fif"),
    ]
    for cand in env_candidates:
        if not cand:
            continue
        if all(os.path.exists(os.path.join(cand, rel)) for rel in required):
            return cand

    # Fall back to MNE (may download in non-sandboxed environments).
    fs_dir = mne.datasets.fetch_fsaverage(verbose=verbose)
    return str(fs_dir)


def create_forward_model(
    sampling="ico3",
    info=None,
    fixed_ori=None,
    conductivity=None,
    n_jobs=1,
    verbose=0,
    *,
    src="surface",
    subject="fsaverage",
    subjects_dir=None,
    bem=None,
    trans=None,
    grid_mm=10.0,
    volume_labels=None,
    single_volume=False,
    mindist=5.0,
    add_interpolator=True,
):
    """Build a surface, MRI-linked volume, mixed, or head-coordinate grid forward.

    Pass an MNE SourceSpaces in `src` to reuse an existing grid. With the
    default fsaverage template the packaged transform and BEM are used. An
    individual MRI requires its sensor-to-MRI transform. With subject=None,
    src="discrete" fits a spherical conductor to the supplied digitization,
    or accepts a caller-supplied sphere. Grid spacing and mindist are in mm.
    Cortical-only forwards default to fixed normals. Other spaces default to
    three components. Set fixed_ori=False for loose, PCA or vector cortex.
    """
    from pathlib import Path

    if info is None:
        info = get_info()
    if bem is not None and conductivity is not None:
        raise ValueError("Supply either a conductor or its conductivity")
    if subject is None:
        if (
            isinstance(src, mne.SourceSpaces)
            and src.kind != "discrete"
            and trans is None
        ):
            raise ValueError(
                "Supply the head-to-MRI transform for the anatomical source space"
            )
        if isinstance(src, str) and src != "discrete":
            raise ValueError("An MRI-linked source space requires subject anatomy")
        if bem is None:
            bem = mne.make_sphere_model(info=info, verbose=verbose)
        if isinstance(src, str):
            if (
                not isinstance(bem, dict)
                or not bem.get("is_sphere")
                or not bem.get("layers")
            ):
                raise ValueError(
                    "A discrete grid requires a layered sphere with an inner radius"
                )
            sphere = (*bem["r0"], bem["layers"][0]["rad"])
            src = mne.setup_volume_source_space(
                pos=grid_mm,
                sphere=sphere,
                mindist=mindist,
                exclude=0.1,
                verbose=verbose,
            )
    else:
        if subject == "fsaverage" and subjects_dir is None:
            subjects_dir = str(Path(_get_fsaverage_dir(verbose=verbose)).parent)
        root = (
            Path(mne.utils.get_subjects_dir(subjects_dir, raise_error=True)) / subject
        )
        if trans is None:
            if subject != "fsaverage":
                raise ValueError(
                    "Supply the head-to-MRI transform for individual anatomy"
                )
            trans = root / "bem/fsaverage-trans.fif"
        if bem is None:
            if subject == "fsaverage" and conductivity is None:
                bem = root / "bem/fsaverage-5120-5120-5120-bem-sol.fif"
            else:
                model = mne.make_bem_model(
                    subject,
                    ico=4,
                    conductivity=conductivity or (0.3, 0.006, 0.3),
                    subjects_dir=root.parent,
                    verbose=verbose,
                )
                bem = mne.make_bem_solution(model, verbose=verbose)
        if isinstance(src, str):
            if src not in {"surface", "volume", "mixed"}:
                raise ValueError(
                    "src must be surface, volume, mixed or an MNE SourceSpaces"
                )
            if src == "mixed" and not volume_labels:
                raise ValueError(
                    "Specify volume_labels for a mixed cortical/subcortical model"
                )
            spaces = []
            if src in {"surface", "mixed"}:
                spaces.extend(
                    mne.setup_source_space(
                        subject,
                        spacing=sampling,
                        subjects_dir=root.parent,
                        add_dist=False,
                        n_jobs=n_jobs,
                        verbose=verbose,
                    )
                )
            if src in {"volume", "mixed"}:
                spaces.extend(
                    mne.setup_volume_source_space(
                        subject,
                        pos=grid_mm,
                        bem=bem,
                        subjects_dir=root.parent,
                        mri="aseg.mgz" if volume_labels else "T1.mgz",
                        volume_label=volume_labels,
                        single_volume=single_volume,
                        mindist=mindist,
                        add_interpolator=add_interpolator,
                        verbose=verbose,
                    )
                )
            src = mne.SourceSpaces(spaces)
    if not isinstance(src, mne.SourceSpaces):
        raise TypeError("src must be a supported name or mne.SourceSpaces")
    fixed = src.kind == "surface" if fixed_ori is None else fixed_ori
    if fixed and src.kind != "surface":
        raise ValueError("Fixed cortical normals require a surface source space")
    fwd = mne.make_forward_solution(
        info,
        trans=trans,
        src=src,
        bem=bem,
        mindist=mindist,
        n_jobs=n_jobs,
        verbose=verbose,
    )
    if fixed:
        fwd = mne.convert_forward_solution(
            fwd, surf_ori=True, force_fixed=True, use_cps=True, verbose=verbose
        )
    return fwd


def get_info(kind="easycap-M10", sfreq=1000):
    """Create some generic mne.Info object.

    Parameters
    ----------
    kind : str
        kind, for examples see:
            https://mne.tools/stable/generated/mne.channels.make_standard_montage.html#mne.channels.make_standard_montage

    Return
    ------
    info : mne.Info
        The mne.Info object

    https://mne.tools/stable/generated/mne.create_info.html#mne.create_info
    https://mne.tools/stable/auto_tutorials/simulation/plot_creating_data_structures.html
    """
    montage = mne.channels.make_standard_montage(kind)
    info = mne.create_info(
        montage.ch_names, sfreq, ch_types=["eeg"] * len(montage.ch_names), verbose=0
    )
    info.set_montage(kind)
    return info


def create_muse_montage(sfreq=256):
    """Create a montage for the Muse headband (4 electrodes).

    The Muse headband uses 4 dry EEG electrodes positioned at:
    - TP9 (left temporal)
    - AF7 (left frontal)
    - AF8 (right frontal)
    - TP10 (right temporal)

    The positions are extracted from the standard_1020 montage.

    Parameters
    ----------
    sfreq : float
        Sampling frequency in Hz (default: 256 Hz for Muse)

    Return
    ------
    info : mne.Info
        The mne.Info object with Muse montage
    montage : mne.channels.DigMontage
        The montage object (useful for visualization)

    Example
    -------
    >>> info, montage = create_muse_montage()
    >>> montage.plot()  # Visualize electrode positions
    >>> fwd = create_forward_model(info=info, sampling='ico3')
    """
    # Muse electrode names
    ch_names = ["TP9", "AF7", "AF8", "TP10", "Fpz"]  # Fpz is the reference electrode

    # Load standard 10-20 montage which contains these positions
    standard_montage = mne.channels.make_standard_montage("standard_1020")

    # Extract positions for Muse channels
    standard_pos = standard_montage.get_positions()
    ch_pos = {ch: standard_pos["ch_pos"][ch] for ch in ch_names}

    # Create custom montage with Muse positions
    montage = mne.channels.make_dig_montage(
        ch_pos=ch_pos,
        nasion=standard_pos["nasion"],
        lpa=standard_pos["lpa"],
        rpa=standard_pos["rpa"],
        coord_frame="head",
    )

    # Create Info object
    info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types="eeg")
    info.set_montage(montage)

    return info, montage


def create_8channel_montage(sfreq=1000):
    """Create an evenly spaced 8-channel EEG montage.

    This montage uses 8 electrodes evenly distributed across the scalp:
    - Fp1, Fp2 (frontal)
    - C3, Cz, C4 (central)
    - P3, P4 (parietal)
    - Oz (occipital)

    The positions are extracted from the standard_1020 montage.

    Parameters
    ----------
    sfreq : float
        Sampling frequency in Hz (default: 1000 Hz)

    Return
    ------
    info : mne.Info
        The mne.Info object with 8-channel montage
    montage : mne.channels.DigMontage
        The montage object (useful for visualization)

    Example
    -------
    >>> info, montage = create_8channel_montage()
    >>> montage.plot()  # Visualize electrode positions
    >>> fwd = create_forward_model(info=info, sampling='ico3')
    """
    # Select 8 evenly distributed channels
    ch_names = ["Fp1", "Fp2", "C3", "Cz", "C4", "P3", "P4", "Oz"]

    # Load standard 10-20 montage
    standard_montage = mne.channels.make_standard_montage("standard_1020")

    # Extract positions for selected channels
    standard_pos = standard_montage.get_positions()
    ch_pos = {ch: standard_pos["ch_pos"][ch] for ch in ch_names}

    # Create custom montage
    montage = mne.channels.make_dig_montage(
        ch_pos=ch_pos,
        nasion=standard_pos["nasion"],
        lpa=standard_pos["lpa"],
        rpa=standard_pos["rpa"],
        coord_frame="head",
    )

    # Create Info object
    info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types="eeg")
    info.set_montage(montage)

    return info, montage
