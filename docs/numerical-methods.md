# Numerical methods

## Solver changes in 1.5

Recompute inverse operators when moving from 1.4. Retrain neural models if
their input representation changes. For exact reproduction of an older
analysis, keep its package version, parameters, forward and covariance.
The [leaderboard](benchmarks.md) records an earlier implementation.

### Bayesian source estimates

[Wipf and Nagarajan](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/07/draft.pdf)
distinguish a penalty on source amplitudes from optimization of the marginal
likelihood. In the notation below, D is the transformed gain, including the
optional patch basis, and C is the sum of noise covariance and
`D diag(gamma) D.T`. Let q be the mean squared posterior coefficient over
time and z the corresponding diagonal of `D.T inv(C) D`.

| Solver | Variance update | Default |
| --- | --- | --- |
| Source-MAP | `q ** (1 - p/2)` | `p=1`, the convex row-norm penalty |
| Source-MAP-MSP | Same update on patch coefficients | `p=0.5`, a nonconvex sparse patch penalty |
| Gamma-MAP and Gamma-MAP-MSP | `sqrt(q / z)` on observable components | Evidence update |

Pass `p` to `make_inverse_operator` for Source-MAP. Setting it to 0.5
restores the earlier exponent choice, while retaining the corrected equation.
The patch dictionary is an Invert adaptation. The final filter maps through
the same basis used for fitting. Relative source weights are no longer
renormalized against a fixed noise variance after fitting.

The public API uses relative regularization. During weight estimation it
matches the data's RMS sensor energy to that of a unit-variance latent
prior. The resulting linear filter acts on the original measurements.
Direct numerical kernel methods take an absolute noise variance in the
supplied data units. The optional smooth prior uses a symmetric covariance
square root so that changing component powers preserves positive
semidefiniteness.

BCS and VB-SBL use aligned sensor coordinates throughout. Supply the intended
EEG reference via projections. SSM and its derivatives avoid physical
channel-type scaling after PCA whitening. Without whitening, mixed-type
detection applies the same scaling to data and candidate fields.

### Champagne

- `champagne-low-snr` uses the LowSNR update. Select
  `champagne-convexity` for the update formerly used under that name.
- `champagne-convexity-nl-full` learns a full sensor noise covariance with
  the FUN geometric update. The MacKay variant combines that noise step
  with a different source rule. Use the diagonal variant when independent
  sensor noise is the intended model.
- Scalar and diagonal learning use consistent posterior statistics.
  NL-Champagne evaluates convergence using the same temporal averaging
  convention as its fitted covariance.

Colored whitening, regularization, stopping, pruning and temporal extensions
are implementation choices. Agreement of an individual update with a
paper does not imply identical end-to-end estimates.

### Spatial and sparse filters

| Method | Behavior and alternatives |
| --- | --- |
| LCMV | Optimal free orientation solves the generalized power problem on observable directions, including the noise metric for normalized weights. |
| Backus–Gilbert | Uses forward positions and a 1 mm distance scale. Set `distance_scale_mm=1000` for flatter weighting. The free-orientation extension imposes Cartesian constraints instead of copying a scalar response into three components. |
| MUSIC | Inspect `subspace_scores_` for the projection scores before thresholding. Fallback selection uses those scores. The reconstructed amplitudes also depend on the fit. |
| L1 and mixed norms | Small nonzero inputs survive the zero check. Group shrinkage uses the row norm. The graph solver returns one row per source even for a zero solution. |
| Vesper | DC exclusion also applies to single samples. Diffusion preserves the mass of isolated vertices. |

Two published variants are explicit choices because their results differ
substantially from the historical defaults.

```python
from invert import Solver

hoc = Solver("hocmv", formulation="reference")
loreta = Solver("loreta", laplacian_power=2, sensitivity_weighting=True)
```

HOCMV reference mode uses the paper's column-normalized gain. With weight
normalization disabled, divide scalar output rows by the corresponding
nonzero `leadfield_norms_` for physical unit gain. The legacy default keeps
the first-order direction. HOCMCMV is a separate legacy per-location filter.
Its cited scalar reference does not specify joint multiple constraints.

The weighted LORETA option implements the squared-Laplacian penalty on the
source mesh. The default retains the graph-gradient penalty. Mesh geometry
and regularization affect both solutions.

### Neural and hybrid methods

FC, LSTM and the historical CNN now match training and inference coordinates.
Use `legacy_preprocessing=True` on these constructors for the older feature
conventions. The historical CNN uses a dense encoder and bidirectional LSTM.
CovCNN honors explicit covariance features. Use the basic feature with
shrinkage for OAS. The Riemannian feature uses a common identity reference.
APSE uses conditional second moments and accounts for overlapping patches.
These models include package-specific design choices.

---

## Projection, rank, regularization and depth

These corrections were introduced in invertmeeg 1.4.0.

## SSP and sensor rank

Pass the data object when constructing an inverse if its SSP projections differ
from those stored in the forward model:

```python
solver = Solver("mne")
solver.make_inverse_operator(forward, evoked, noise_cov=noise_cov)
stc = solver.apply_inverse_operator(evoked)
```

The shared sensor pipeline uses the data's projections, falling back to the
forward's projections. It aligns projector channels with the retained forward
channels and applies SSP even when no noise covariance is supplied. Invalid
projection metadata raises an error instead of silently disabling projection.
The shared signal-rank reduction removes SSP components before estimating or
truncating the signal subspace. GCV and trace normalization use the retained
sensor rank, including when the projection matrix remains square.

This matters for an average EEG reference or artifact SSP: removed components
must not consume the retained signal rank or contribute to residual degrees of
freedom. Noise whitening still uses the projected noise covariance. These are
consistent with [MNE's rank and projection conventions](https://mne.tools/stable/generated/mne.beamformer.make_lcmv.html).

## ESMV

ESMV variants honor the requested integer signal rank. Automatic rank uses
scale-normalized spectra and a determinant-based corner calculation. The
covariance-weighted subspace is dimensionless; iterative ESMV computes its
inverse in normalized covariance units. Changing the units of the data should
scale source amplitudes by the same factor without changing the selected
subspace or iterative weights. The `rank` setting controls signal-subspace
truncation; it is distinct from the rank of the noise whitener.

## Regularization

Existing solver defaults and regularization grids are retained. Proposed global
switches to RGCV with gamma 0.3 or condition-number loading with target 10 showed
scenario-dependent losses in paired benchmarks.

For minimum-norm solvers, RGCV and R1GCV remain explicit options:

```python
solver = Solver("sloreta", regularisation_method="RGCV", rgcv_gamma=0.3)
```

RGCV uses the trace of the squared influence operator. With colored noise,
that operator need not be symmetric in the original sensor coordinates, so its
squared Frobenius norm is not a valid substitute. sLORETA now routes these
methods through the shared selector while applying its standardization only
after selecting the underlying MNE kernel.

## MNE depth prior

```python
solver = Solver("mne", depth=0.8, depth_limit=10.0)
```

`depth=None` preserves the existing default. Explicit `depth=0` selects an
identity source prior; values between 0 and 1 increase compensation for low
sensitivity sources. `depth_limit` must be at least 1. The prior is computed
after channel selection, SSP and noise whitening. For free orientation, each
three-column source block shares a prior based on its largest squared singular
value, preserving invariance to rotation of that source's orientation basis.

With effective gain `G`, block sensitivity `s`, exponent `d` and limit `l`, the
prior is `R = max(s / max(s), 1 / l**2)**(-d)`. The kernel is
`R G.T (G R G.T + alpha I)^-1`, mapped back through the sensor transform. This
also restores physical source amplitudes when trace normalization is used.
Explicit `depth` replaces the legacy `use_depth_weighting` leadfield scaling
for MNE. It does not combine the two weighting mechanisms.

The depth prior is optional because its accuracy tradeoffs depend on source
configuration and noise. The paired validation report accompanies the change
in the repository's `results/deferred_numerics/2026-11-14/` directory.

## Accuracy tradeoffs in 1.5

A paired simulation check against commit `a8179d7` used seed 418731 and
24 cases in each of six scenarios per method. Entries average the scenario
means over finite pairs for each metric. Localization error requires detectable
peaks and can be undefined. These results describe this simulation mix only.

| Solver | Localization error (mm), old → new | Average precision | Correlation |
| --- | --- | --- | --- |
| Source-MAP | 32.42 → 37.84 | .284 → .182 | .583 → .577 |
| Source-MAP-MSP | 40.28 → 31.89 | .167 → .257 | .436 → .376 |
| Gamma-MAP | 26.75 → 25.07 | .357 → .419 | .485 → .532 |
| Gamma-MAP-MSP | 31.08 → 30.64 | .272 → .354 | .455 → .585 |

Several changes exceed the usual 2% regression threshold. Source-MAP keeps
the source penalty even where the previous update localized better. In the
separate focal test, the convex patch setting missed the localization target,
so the patch default remains nonconvex. Free Backus–Gilbert also lost precision
in a multi-source test when replacing replicated scalar outputs with Cartesian
constraints. Neural changes can move focal and distributed accuracy in opposite
directions. Validate the chosen method on representative data before migration.

Strong regularization can suppress every patch in nonconvex Source-MAP-MSP.
In the tangential orientation fixture, PCA returned zero for every seed at
`alpha=0.1`. Earth mover's distance is undefined for zero mass. The orientation
comparison uses `alpha=0.01` for both fits and requires finite distances for
every seed. Check for empty estimates when choosing regularization.
The solver warns if every fitted filter is zero on nonzero input.
