# Implementation plan: camera images, several datasets and viewpoints

**Status: nice to have, not scheduled.** Written 2026-12-04. Branch `multi-viewpoint` (from main 962c4e7). Requirements: `feature-request.md` (R1–R4).

## 1. Design

### 1.1 Three layers

```
lines     what the Sun emits        wavelength window, sources (ffno, kurucz_lte)       → synthesis
views     where it is seen from     μ, azimuth, geometry                               → rays, n·v, dz/μ
datasets  who measured it           view × lines × instrument (response, PSF, pixels)  → residuals
```

### 1.2 Forward model and derivatives

```
controls → atmosphere (Cartesian) → equilibrium (HSEMHS) → FFNO populations on the height mesh     once per state
  for each view v:      footprint atmosphere and populations (shear), n_v·v, path dz/μ_v
    for each line ℓ used by a dataset of v:   I_vℓ = synthesis on ℓ's fine intrinsic grid        once per (v, ℓ)
    for each dataset d of v:   m_d = C_d · S_d · R_d(I_vℓ)                                         linear
                               r_d = √w_d · mask_d · (m_d − data_d) / σ_d
objective = Σ_d ‖r_d‖² + regularization
```

- R_d: spectral response, a sparse matrix (measured points × intrinsic wavelengths) per (dataset, line).
- S_d: spatial PSF on the sky grid (a 2-D kernel, any azimuth).
- C_d: camera map, footprint grid → the dataset's square sky pixels (R1), including roll, offset, field of view.
- VJP: each dataset's adjoint chain (Cᵀ, Sᵀ, Rᵀ) gives a cotangent on I_vℓ; the synthesis VJP of each view adds into
  one footprint cotangent per view; `footprint_vjp!` maps each view to the Cartesian atmosphere and population
  cotangents, which are **summed over views before the single FFNO VJP and equilibrium adjoint**.
- JVP: one equilibrium and FFNO JVP; then per view the footprint shear, synthesis JVP and the linear chain.
- LM: the residual is the stacked [r_d]; JᵀJ is the sum over datasets, so the matrix-free LM is unchanged apart from
  the stacking.

### 1.3 The camera map (R1)

Observer direction n = (sin θ cos φ, sin θ sin φ, μ). A footprint point (ξ, η) at z_ref = 0 lands on the sky at
s∥ = μ (ξ cos φ + η sin φ), s⊥ = −ξ sin φ + η cos φ, then rotated by the roll angle and shifted by the offset. A camera
pixel is a square of side p in (s∥, s⊥) after roll. Its value is the mean of the footprint intensity over its preimage,
computed by supersampling (k × k points per pixel, periodic bilinear interpolation on the footprint grid). The map is
linear; its adjoint scatters with the same weights. Pixels whose centre maps outside one box period are flagged in the
mask (their values come from the periodic wrap). The default pixel is min(dx, dy), the default roll 0 (image axes along
and across the tilt), the default field of view the bounding rectangle of the projected box.

For a dataset the camera is the instrument's: its pixel scale, roll angle (the detector axes relative to the box),
pointing offset and, for mirrored images, a flip of one axis, all from the configuration. Observed images enter exactly
as recorded; the code never asks the user to rotate, shear, deproject or resample them.

### 1.4 Configuration

```toml
[[lines]]
name = "ca8542"
start_angstrom = 8539.0
step_angstrom = 0.01
count = 600
normalization = 3.0e-05
sources = [{ mode = "ffno" }]

[[views]]
name = "earth"
mu = 0.92
azimuth_deg = 12.0
geometry = "inclined"

[[datasets]]
name = "crisp_8542"
view = "earth"
lines = ["ca8542"]
file = "crisp_8542.h5"            # intensity, sigma, wavelength_m (measured points), optional mask, time
stokes = ["I"]
weight = 1.0
spectral_response = { type = "fpi", file = "crisp_8542_profiles.h5" }   # gaussian | fpi | filters | file
spatial = { psf = "file", psf_file = "crisp_psf.h5", pixel_arcsec = 0.058, observer_distance_au = 1.0,
            roll_deg = 0.0, offset_m = [0.0, 0.0], flip = "none", supersample = 4 }   # flip: none | x | y

[outputs.camera]                  # forward and inversion outputs: camera image of every view (R1)
pixel_m = 48e3
roll_deg = 0.0
supersample = 4
```

- **Legacy translation.** A configuration with `[[regions]]`, `[view]`, `[observation]` and no `[[datasets]]` becomes
  one view, one line per region and one dataset with the Gaussian observation model, its data on the footprint grid (a
  camera map that is the identity). All existing paths run through this translation, and must give identical numbers.
- `vlos` controls are refused with more than one view (R3).
- **Native log τ with several views (decided).** The atmosphere and the control nodes stay on log τ₅₀₀ at μ = 1
  (vertical columns). The equilibrium gives z(τ) in every column; from that height structure, on the population
  height mesh, each view builds its rays: the footprint shear, n·v and path dz/μ of the native-z inclined path. A
  vertical view keeps today's log-τ synthesis. A native log-τ input with μ < 1 (one view's rays) is refused when more
  than one view is configured.
- **Grid resolution (decided).** The atmosphere grid is built at the finest dataset's pixel on the Sun. At start-up
  every dataset's footprint sampling is checked: pixel p (on the Sun, after the distance conversion) must satisfy
  p ≥ min(dx, dy) across the tilt; a finer dataset is refused with the spacing it needs.
- **Stray light (decided)** is corrected in the data before the run; it is not part of the dataset model.

### 1.5 Distribution

The intrinsic spectra per (view, line) are small next to the atmosphere (252² × 600 × 4 B ≈ 150 MB). First version:
gather them on the root rank (`gather_spectrum`), apply R, S and C there, and scatter the cotangents back; the
footprint shear stays as now. Distributed camera maps and shear (halo exchange along the tilt) are Phase 7, only if
measurements show the root as a bottleneck.

## 2. Code map

| Piece | Where | Change |
|---|---|---|
| Views | `Types.jl` (`ViewGeometry`), `ViewAngle.jl` | named views; camera geometry (sky basis, footprint → sky) |
| Camera map | new `Camera.jl` | `CameraMap`, apply, adjoint, mask, coordinates |
| Spectral response | new `SpectralResponse.jl` | sparse matrices: Gaussian, FPI, filters, file; adjoint |
| Spatial PSF | `Observations.jl` | 2-D kernels (Gaussian, Airy, file) on the sky grid; replaces the separability rule |
| Datasets | new `Datasets.jl` | `DatasetConfig`, `DatasetObservation`, residual and its adjoint per dataset |
| Config | `IO.jl` | `[[lines]]`, `[[views]]`, `[[datasets]]`, `[outputs.camera]`; legacy translation |
| Forward | `DistributedForward.jl` | footprint state and synthesis per view; datasets after synthesis |
| Gradients | `ProductionGradients.jl` | dataset adjoints; per-view `footprint_vjp!`; sum before population VJP |
| Tangents / LM | `ForwardTangents.jl`, `MatrixFreeResiduals.jl`, `MatrixFreeLM.jl` | per-view JVP; stacked residuals |
| Outputs | `Execution.jl` | camera images; per-dataset synthetic data, residuals, χ² |

## 3. Phases

Every phase ends with the full Julia suite and the Python suite (the FFNO services are touched only through the
inversion), and a check that legacy example configurations give identical outputs.

| Phase | Content | Exit |
|---|---|---|
| 1 | **Camera map and forward camera output (R1).** `Camera.jl`, `[outputs.camera]`, `intensity_sky` with coordinates, mask and mapping attributes. | 252² box at μ = 0.3 → 76 × 252; mean conserved; adjoint test; identity at μ = 1; a forward run of en024048 at μ = 0.3 written and plotted |
| 2 | **Spectral responses.** Gaussian, FPI (CRISP-like Airy transmission from etalon parameters, or tabulated), filtergram sets, file; non-uniform measured points; adjoints. `regions.psf_type` finally applied. | Each response reproduces a direct convolution; adjoint tests; a Gaussian response equals today's spectral Gaussian |
| 3 | **Datasets and legacy translation (R2, R4).** `[[lines]]`, `[[views]]` (one view), `[[datasets]]`; residual per dataset; χ² per dataset in outputs; data on instrument pixels through C_d. | Old configs identical to main; a one-view, two-dataset forward/inversion (CRISP-like 8542 + HMI-like 6173 from one synthesis) runs; gradient vs finite differences |
| 4 | **Several views (R3).** Footprint state and synthesis per view, built from the equilibrium's z on the height mesh (also for a log-τ μ = 1 atmosphere); sum of cotangents before the FFNO VJP; per-view JVP; stacked LM; `vlos` refused. | Two-view gradient vs finite differences, for a native-z and a log-τ μ = 1 atmosphere; FFNO calls per iteration unchanged from one view |
| 5 | **2-D spatial PSFs** on the sky grid (Gaussian at any azimuth, Airy, file). | Matches the separable Gaussian where that is allowed today; any azimuth accepted |
| 6 | **Synthetic validation.** en024048 with MULTI3D populations → CRISP Hα, 8542; DKIST 8542; HMI 6173 (Earth view); PHI 6173 (second view), each with its response, PSF, pixels, roll and noise, written as the instruments would record them. The inversion grid at the finest dataset's resolution. Invert: CRISP alone, Earth datasets, all datasets. | Each dataset fitted within its noise; vx and vz errors with all datasets ≤ Earth-only |
| 7 | **Scaling** (only if needed): distributed camera maps and shear. | Root memory and time per iteration within the run's budget on Olivia-sized cubes |

Later, separate requests: calibration parameters (intensity scale and co-alignment offsets per dataset; stray light is
corrected beforehand), time differences between datasets, polarised synthesis, pointing from ephemerides.

## 4. Tests

- Camera: identity at μ = 1; shape and extent at μ = 0.3 for φ = 0°, 90°, 30°; mean intensity conserved; a delta at
  footprint (ξ, η) lands at the predicted sky pixel; adjoint dot-product ⟨C x, y⟩ = ⟨x, Cᵀ y⟩; mask of the periodic
  wrap.
- Spectral responses: normalisation; Gaussian equals the current spectral convolution; adjoints; non-uniform points.
- Datasets: legacy configs identical (synthesis and atmosphere outputs, objective); χ² sums to the total; per-dataset
  weights; a dataset on another pixel grid; a rolled and a mirrored camera image fitted as recorded; a dataset finer
  than the grid refused.
- Views: two views at μ = 1 and the same azimuth give twice the one-view objective for duplicated data; gradient of a
  two-view objective against finite differences; the population model is called once per state.
- End to end: Phase 6.

## 5. Decisions (2026-12-04)

1. **Native log τ at μ = 1 with several views:** allowed. Nodes stay on log τ; z comes from the equilibrium; every
   view is computed from that height structure (§1.4, Phase 4).
2. **Resolution:** the atmosphere grid is always built at the best resolution of the datasets; a dataset finer than the
   grid is refused (§1.4).
3. **Stray light:** corrected in the data beforehand; not modelled. Intensity scale and co-alignment offsets remain a
   later request.
4. **Camera images as taken:** the code applies the instrument's scale, roll, offset and flip (§1.3); the user never
   rotates, shears or resamples data.
