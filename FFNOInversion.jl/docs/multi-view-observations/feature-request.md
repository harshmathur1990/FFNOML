# Feature request: observations from several viewpoints and instruments, and camera images

**Status: implementation and validation on `multi-camera-observations`.** Requirements written 2026-12-04; implementation started 2026-12-07 from main `75fccb2`. See [the phased plan](implementation-plan.md) and [configuration guide](README.md).

## 1. Summary

FFNOInversion inverts one spectral cube, seen from one viewpoint, on the atmosphere's own pixels. Real data of one
region come from several instruments and, with Solar Orbiter, from more than one viewpoint, each with its own lines,
spectral and spatial resolution, pixels and noise. This request asks for:

1. **Camera images.** A forward run at μ < 1 writes what a camera with square pixels would record: the box foreshortened
   by μ along the tilt, not the deprojected footprint grid.
2. **Several datasets in one inversion.** Any instrument can contribute any spectral region, from any viewpoint, with
   its own spectral response, PSF, pixels, field of view, noise and weight. One atmosphere is fitted to all of them.
3. **Several viewpoints.** Datasets taken from different directions (Earth, Solar Orbiter) constrain the same 3-D
   atmosphere along different rays.

Existing configurations and outputs must stay exactly as they are.

**Decisions (2026-12-04).** (1) The atmosphere may be on log τ₅₀₀ at μ = 1 with the nodes there; z comes from the
equilibrium and every view is computed from it. (2) The grid is always built at the best resolution of the datasets.
(3) Stray light is corrected in the data beforehand. (4) Camera images are accepted as taken; the code, not the user,
applies the instrument's scale, roll, offset and flip.

## 2. Use cases

| Dataset | Viewpoint | Line(s) | Spectral response | Pixels (approx.) |
|---|---|---|---|---|
| SST/CRISP | Earth | Hα, Ca II 8542 (any) | Fabry–Pérot transmission at its tuning points | 0.058″ ≈ 42 km |
| DKIST (ViSP, VTF, DL-NIRSP) | Earth | Ca II 8542 (any) | slit spectrograph or Fabry–Pérot profile | ≈ 0.03″ ≈ 22 km |
| SDO/HMI | Earth | Fe I 6173 | 6 filtergram profiles | 0.5″ ≈ 360 km |
| Solar Orbiter/PHI | Solar Orbiter | Fe I 6173 | 6 filtergram profiles | depends on distance |

- Hα from SST only; Ca II 8542 from SST and DKIST together; photospheric lines from HMI and PHI. In principle any
  instrument can give any region; nothing in the design may tie a line to an instrument.
- SST, DKIST and HMI see the region from (practically) the same direction; Solar Orbiter from a different one. Two
  views of Fe I 6173 constrain two components of the photospheric velocity, and the height structure.
- A forward user at μ = 0.3 wants to look at an image as a telescope would show it, without deprojecting by hand.

## 3. Current behaviour and its limits

- **One view per run** (`[view]`, `Grid3D.view`). Inclined native-z runs synthesize on the footprint grid: rays through
  each footprint (ξ, η), Doppler shift n·v, path dz/μ (`docs/viewing-angle`).
- **Outputs on the footprint grid.** At μ = 0.3 a 252 × 252 box of 48 km pixels is written as 252 × 252 pixels of
  48 km; by contract (`docs/viewing-angle` §7) sky images are the caller's job.
- **One observation model** (`observation_model::GaussianPSFObservation`): one spectral Gaussian and one separable
  spatial Gaussian for all regions. A spatial PSF at an azimuth other than 0, 90, 180, 270° is refused (not separable on
  the footprint grid). `regions.psf_type` (`fpi`, `file`) is parsed but not applied.
- **One observed cube** on the synthesis wavelength grid and on the atmosphere's pixels; uniform wavelength steps.
- **Native log-τ atmospheres** are the rays of one view by contract.

## 4. Requirements

### R1 Camera images (forward)

- Optional `[outputs.camera]`: square pixels given in metres on the Sun, or in arcsec with the observer distance.
- The image is the footprint intensity mapped onto the sky plane: compressed by μ along the tilt direction, rotated by
  an optional roll angle. At μ = 0.3, φ = 0 and 48 km pixels, the 12.1 Mm box becomes 76 × 252 pixels (3.6 × 12.1 Mm).
- Each camera pixel is the area average of the footprint intensity it covers (mean intensity conserved).
- The default field of view is the whole projected box; with periodic boundaries, pixels outside one period are filled
  by wrapping and flagged in a mask.
- Written next to the existing footprint `intensity` (which is unchanged), with the sky coordinates, the mask and the
  footprint → sky mapping.
- At μ = 1, pixel = dx = dy and no roll, the camera image equals the footprint image.

### R2 Datasets

- A run has `[[lines]]` (what is synthesized: wavelength window, sources), `[[views]]` (μ, azimuth, geometry) and
  `[[datasets]]` (instrument × view × line).
- Each dataset carries: its view, its line(s), its measured wavelengths (non-uniform allowed), its spectral response,
  its spatial operator (PSF, pixel size, roll, offset, field of view), its Stokes components, its data, σ, masks and a
  dataset weight.
- Spectral response types: Gaussian, Fabry–Pérot (CRISP, VTF), filtergram profiles (HMI, PHI), profiles from a file.
- Spatial PSF types: none, Gaussian, Airy, from a file; at any azimuth.
- **Camera images are accepted as taken.** The user does no deprojection, rotation, shear or resampling: the data
  stay on the instrument's own square pixels and in its own orientation, and the dataset's camera operator (R1) maps
  the model onto them from the instrument's pixel scale, roll angle, pointing offset and, if its images are mirrored,
  a flip.
- **The atmosphere grid is built at the best resolution** of the datasets: its spacing is no coarser than the finest
  dataset's pixel on the Sun (for DKIST about 22 km). Coarser instruments average over it through their camera
  operator. A dataset whose pixels are finer than the grid emits a warning and
  uses conservative piecewise-constant resampling, without adding physical resolution.
- **Stray light is corrected in the data beforehand**; the inversion does not model it.

### R3 Several viewpoints

- Any number of views; each dataset names one.
- The equilibrium and the FFNO populations are computed once per state, whatever the number of views and datasets.
- The objective is Σ_d χ²_d; outputs report χ² per dataset.
- Velocity controls are the Cartesian vx, vy, vz when more than one view is used (`vlos` is one view's n·v).
- **The atmosphere may be given on log τ₅₀₀ at μ = 1** (vertical columns, the inversion's usual input), with the control
  nodes on that log τ. The equilibrium gives z, and every view, vertical or inclined, is computed from that height
  structure.

### R4 Compatibility and performance

- A configuration without `[[lines]]`, `[[views]]`, `[[datasets]]`, `[outputs.camera]` behaves bit for bit as now.
- Synthesis cost grows with (views × lines), not with the number of datasets; the FFNO cost does not grow.
- Every new operator is linear in the intensity with an exact adjoint, and works distributed over MPI ranks.

## 5. Out of scope for the first version (recorded for later)

- Polarised synthesis (Stokes Q, U, V; Zeeman): datasets carry their Stokes set, but only I is synthesized.
- Time differences between datasets (cadences, Solar Orbiter's light-travel time): first version assumes simultaneous
  data and records each dataset's time.
- Calibration parameters fitted in the inversion: intensity scale per dataset and co-alignment offsets (a later
  phase). Stray light is not modelled at all (corrected beforehand, R2).
- Pointing from ephemerides (μ, azimuth, roll and distance computed from the target's coordinates and the spacecraft
  position): the user gives them.

## 6. Acceptance

- R1: the 76 × 252 example above; mean intensity conserved; adjoint dot-product test; identity at μ = 1.
- R2/R3: a synthetic en024048 test with CRISP Hα and 8542, DKIST 8542, HMI 6173 (Earth view) and PHI 6173 (second
  view), made from MULTI3D populations: inverting all datasets fits each within its noise, and recovers vx and vz at
  least as well as the Earth datasets alone.
- R4: the full Julia and Python suites pass; existing example configurations give identical outputs.
