# Choosing source locations and orientation

A source space defines where a dipole can be. Its orientation model specifies which current directions the inverse can recover at each location. A free-orientation cortical model keeps the cortical vertices and estimates up to three observable components at each one. A volumetric model also changes the candidate locations. Skull conductivity, sensor registration and the choice of conductor affect both models.

| Source locations | Forward builder arguments | Available anatomical information |
|---|---|---|
| Cortical surface | `src="surface", fixed_ori=False` | Surface normals support fixed and loose constraints. Omitting `fixed_ori` produces a fixed cortical forward. |
| MRI grid | `src="volume", grid_mm=8` | Coordinates and voxel transforms come from the subject MRI. The default grid lies inside the inner skull. Supply segmentation labels to restrict the tissue. |
| One or more labeled structures | `src="volume", volume_labels=["Left-Thalamus-Proper", "Right-Thalamus-Proper"]` | Each label has its own vertex array. Set `single_volume=True` to pool the mask. |
| Cortex with deep structures | `src="mixed", volume_labels=["Left-Thalamus-Proper", "Right-Thalamus-Proper"]` | The two hemispheres precede the volume compartments. |
| Head-coordinate grid | `subject=None, src="discrete", grid_mm=10` | A layered sphere is fitted to digitized head points. A caller can supply a sphere in `bem`. Grid coordinates are physical head coordinates. |

The default anatomy is fsaverage. For an individual MRI, supply `subject`, `subjects_dir` and the measured head-to-MRI `trans`. Pass `bem` to reuse a conductor or an MNE `SourceSpaces` object as `src` to reuse an exact grid. A fixed cortical forward has discarded its tangential gain components. Retain the original free forward to compare orientations.

## Fit on one response and apply on another

```python
from invert import Solver
from invert.forward import create_forward_model

forward = create_forward_model(info=evoked.info, fixed_ori=False)
solver = Solver("mne", orientation="free", depth=0.8)
solver.make_inverse_operator(forward, training_evoked, noise_cov=noise_cov, alpha=0.05)
current = solver.apply_inverse_operator_vector(evoked)
amplitude = current.magnitude()
```

Use `orientation="fixed"` for signed cortical normal current. Use `Solver("mne", loose=0.2)` for a cortical tangential variance of 0.2 relative to the normal variance. The cortical endpoints 0 and 1 select the fixed and unrestricted priors. For a mixed forward, `loose={"surface": 0.2, "volume": 1.0}` leaves all volume directions available. Vector output uses Cartesian axes in the forward coordinate frame. Single-location MEG measurements can have an unobservable direction.

For a signed scalar inverse with learned directions, use `orientation="pca"` and pass `orientation_data=training_epochs` to `make_inverse_operator`. Each fitted direction uses the selected good channels, the data projector and the noise metric. Epochs contribute separate time samples. The fitted Cartesian directions are available in `orientation_directions_` and the fitted policy in `effective_orientation_` and the scalar output quantity in `output_quantity_`. Independent orientation-training data allow evaluation on a new response. Fitting and scoring the same response is an adaptive analysis.

## Solver and output contracts

```python
from invert.solver_registry import get_orientation_capabilities

print(get_orientation_capabilities("lcmv"))
```

On an already fixed forward, `auto` uses its supplied directions. On free surface input, most solvers default to cortical normals. On free volume input, native vector methods retain the components and scalar solvers require fit data for PCA. An explicit unsupported orientation raises at fit time.

- MNE, wMNE, EPIFOCUS, Backus–Gilbert and the supported mixed-norm estimators provide a physical vector estimate or its magnitude. MNE also supports loose priors.
- LCMV defaults to the optimal signed direction. Set `free_orientation_collapse="amplitude"` at construction to retrieve the Cartesian vector or its magnitude. Unit-noise normalization uses the local noise-gain matrix.
- DICS fits local band power to the selected frequency window and replicates the fitted power over the output time axis. A time-varying current cannot be recovered from this map.
- ECD scans each candidate location and estimates its observable moment components by least squares. One dipole is chosen for the fit window. Use independent data on application to estimate the selected dipole’s time course.
- eLORETA, wMNE and EPIFOCUS apply component-wise weights in the forward's physical Cartesian frame by default. This preserves their established weighting on Cartesian grids when the input uses a different local basis. With `vector_weights="block"`, eLORETA iterates a full symmetric weight at each location, while wMNE and EPIFOCUS use one gain norm per location. The measured MEG phantom showed that the choice can change localization, especially with whitening.
- Scalar beamformers and learned models accept a scalar forward, including one fitted using PCA. The registry reports which methods implement native free orientation and which output they return.

## Saving and inspecting estimates

Install the export extra with `pip install "invertmeeg[export]"`. Save scalar or Cartesian vector STCs with `stc.save("estimate", ftype="h5")` and read them with `mne.read_source_estimate("estimate-stc.h5")`. HDF5 retains compartments, vertices, subject and timing. For an MRI-linked grid, `stc.magnitude().as_volume(forward["src"], mri_resolution=False)` exports a NIfTI on its original grid. For mixed estimates, use `stc.magnitude().volume()` and the volume compartments. The head-coordinate discrete grid can be saved as an STC. Anatomical NIfTI requires an MRI-linked grid.

Run the example with `python docs/downloads/source_imaging.py --subjects-dir /path/to/subjects --output /path/to/estimates`. It applies the same evoked response to each model, reloads every estimate, and checks grid spacing, physical voxel coordinates and activity after NIfTI export. Supply `--evoked recording-ave.fif` to use your own sensor data. The simulated sensor values in the default example exercise the file workflow. [Runnable example](../downloads/source_imaging.py)

The paired localization study is available in `scripts/eval_source_geometry.py`. It requires individual FreeSurfer anatomy and sensor forwards. The deterministic basis and anatomy probe in `scripts/eval_source_orientation.py` runs on a local fsaverage installation.

The downloadable example saves each grid as `*-src.fif.gz` and each anatomical registration as `*-trans.fif`. Load the grid with `mne.read_source_spaces` to recover the physical position for every ordered STC vertex, including on an anonymous head grid.

## Choosing a model without individual MRI

For a cortical hypothesis, keep the three-component forward and compare fixed MNE with `Solver("mne", loose=0.2)` on the same recordings. In a paired simulation with seven individual head models, relaxing the cortical normal reduced mean peak error from 45.2 to 41.9 mm for EEG and from 37.5 to 30.5 mm for MEG. Fully free cortex yielded 45.2 and 33.1 mm respectively. Peak error and the spread of reconstructed activity favored different choices in some EEG conditions.

Include a masked volume or selected deep compartments when the scientific question allows activity away from the cortical mesh. On a separately reserved MNE sample participant, the free template volume yielded 25.9 mm mean peak error for EEG and 29.2 mm for MEG. These measurements used injected sources, a fixed regularization setting and at most 40 sensors per modality. Individual recordings can have different registration, noise and spatial resolution.

## API reference

::: invert.forward
    options:
      show_root_heading: false
      show_source: true
      members_order: source
