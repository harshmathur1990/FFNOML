# Views, cameras and spherical geometry

The atmosphere is always vertical columns, and the equilibrium and the networks always work on them. Off disk centre,
the spectra are computed along slanted rays sampled from those columns.

## Views

The **normal view** (μ = 1, named `"normal"`) is always computed, directly on the columns. Inclined views are listed
in `[[views]]`:

```toml
[[views]]
name = "limb"
mu = 0.5              # cos θ, 0 < μ < 1
azimuth_deg = 90.0    # direction of the tilt, from +x toward +y
geometry = "inclined" # or "spherical", below
```

Each view is sampled along its rays x = ξ + z tan θ (cos φ, sin φ), periodic across the box, on one height mesh: the
native z axis, or the mean equilibrium height of each native level, or `[camera_rays] z_m = [...]` (top first).
Thermodynamic fields are interpolated logarithmically, velocities and populations linearly, and the Doppler shift is
n·v. The derivatives include the moving column heights.

Without camera datasets an inversion fits the observation file on the normal view, and listed views are computed
for the outputs only. Outputs: the normal view at the root of both files when it is used (or
`[outputs] normal_view = true`), each inclined view in `views/<name>/`: spectra with the ray origins `x_m`, `y_m` in
the synthesis file, the atmosphere and populations on the ray mesh in the atmosphere file.

## Camera datasets

To fit images on an instrument's own pixels, replace `[[regions]]` by named `[[lines]]` and add `[[datasets]]`:

```toml
[[lines]]
name = "ca8542"
start_angstrom = 8539.0
step_angstrom = 0.02
count = 401
normalization = 4.227725e-5
sources = [{mode = "ffno"}]

[[datasets]]
name = "camera_ca"
view = "limb"                       # "normal" or a [[views]] name
lines = ["ca8542"]                  # one line per dataset
file = "inputs/camera_ca.h5"        # intensity, sigma, wavelength_m; optional mask
weight = 1.0
storage_order = "python"
wavelength_frame = "air"
spectral_response = {type = "fpi", file = "inputs/transmission.h5"}
spatial = {pixel_arcsec = 0.059, observer_distance_au = 1.0, roll_deg = 0.0, offset_m = [0.0, 0.0], flip = "none", integration_subpixels = 2}
```

| Key | Meaning |
|---|---|
| `file` | `intensity`, `sigma` (time, Stokes, wavelength, y, x) and `wavelength_m`; names via `intensity_dataset`, `sigma_dataset`, `wavelength_dataset`, a zero `mask_dataset` excludes samples. Measured wavelengths may be non-uniform |
| `spectral_response` | `{type = "none"}` (linear sampling), `"gaussian"` with `fwhm_angstrom`, `"fpi"` with `finesse` and `free_spectral_range_angstrom` (an ideal etalon), or a `file` with `wavelength_m` and `transmission` (measured sample, wavelength) per measured sample |
| `spatial.pixel_arcsec` or `pixel_m` | detector pixel size; arcseconds need `observer_distance_au` or `observer_distance_m` |
| `spatial.origin_m`, `roll_deg`, `offset_m`, `flip` | registration of the detector on the box (`flip = "x"`, `"y"`, `"none"`) |
| `spatial.nx`, `ny` | detector size (default: the data's) |
| `spatial.integration_subpixels` | subpixels per pixel before the PSF |
| `spatial.psf` | `"none"`, `"gaussian"` (`fwhm_m` or `fwhm_x_m`, `fwhm_y_m`, `psf_angle_deg`), `"file"` (`psf_file`, an odd 2-D `kernel`), `"airy"` (`wavelength_m`, `aperture_m`, `observer_distance_m`) |
| `spatial.include_periodic_fill` | fit pixels that see periodic copies of the box (masked by default) |
| `wavelength_angstrom` | forward runs without a data file: the measured wavelengths |

The camera integrates the exact overlap of the projected footprint with each pixel, and its transpose uses the same
weights. No pixel may be finer than the larger grid spacing (a finer one gives a warning: it adds no resolution); a
finer atmosphere grid is fine. Each dataset's residual is √w · mask · (model − data)/σ. Several instruments may share a
line and view; a second observer is another view. Camera datasets need `vx`, `vy`, `vz` controls, not `vlos`.
`datasets/<name>/` of the synthesis file holds each synthetic image cube, with the residuals in an inversion.

## Spherical geometry

`geometry = "spherical"` places the box on the curved Sun and looks at it from an observer, as a real camera does.
Columns are radial and a height is a shell r = R + z.

| Section | Keys |
|---|---|
| `[spherical.box]` | the box centre in heliographic Stonyhurst (`center_hgs_deg`) or helioprojective (`center_hpc_arcsec` with `center_view`) coordinates, `rotation_deg` of x from heliographic west |
| `[[views]]`, `geometry = "spherical"` | `observer_hgs` (`lon_deg`, `lat_deg`, `distance_au` or `distance_m`), or `HGLN_OBS`, `HGLT_OBS`, `DSUN_OBS` from the datasets' FITS headers |
| its `[[datasets]]` | the pointing as a FITS WCS (`spatial.wcs_fits`, or the keys in `spatial.wcs`), `nx`, `ny`, `integration_subpixels`, a PSF in angle (`fwhm_arcsec` or `fwhm_x_arcsec`, `fwhm_y_arcsec`, `psf_angle_deg`; `"airy"`; or `psf_file`) |
| `[spherical]` | `work_unit_cells` (32), `max_step_m` (one column), `max_ray_memory_gib`, `rsun_m` |
| `[outputs]` | `spherical_samples = true` writes every ray sample |

One ray is traced per detector subpixel: deep rays start at I = S at the bottom, grazing rays cross the whole chord,
rays that miss or leave above the limb are masked. The atmosphere is read on one height grid for every column (a z
input, or the fixed population mesh), so the mesh must be fixed. The spectra and their derivatives do not depend on
the number of ranks or threads. Tools: `FFNOInversion.jl/tools/plan_spherical_box.jl` (the smallest box for a
detector), `map_to_box.jl` (an initial atmosphere in the box), `observer.py`.

## Polarization reference frames

Q, U and V of a ray (`[observation] stokes`, `[physics] formal_solver`) are defined against a
right-handed frame (e1, e2, n̂), n̂ toward the observer: positive Q along e1, positive U at 45° from e1 toward e2. The
field (`Bx`, `By`, `Bz` in the atmosphere's own basis, as the velocity) enters the line opacity as its strength, cos γ
and sin²γ of its inclination to n̂, and sin²γ cos 2χ, sin²γ sin 2χ of its azimuth χ from e1 (`project_field`,
`ray_field!`, `sample_ray_field!`).

| Geometry | e1, e2 |
|---|---|
| columns and inclined views | the view's sky axes, the camera map's before roll and flip: e1 = (μ cos φ, μ sin φ, −sin θ), e2 = (−sin φ, cos φ, 0); x̂ and ŷ in the vertical view |
| camera datasets | the detector axes: a roll ρ turns (Q, U) by 2ρ, a flip negates U (`camera_stokes!`, after the camera map; I and V are unchanged) |
| spherical views | the observer's helioprojective axes at each ray, +Tx (solar west) and +Ty (solar north), carried into each sample's local box basis; the planar reference ray keeps them. A spherical dataset's Q and U stay on these axes, whatever the rotation of its detector's WCS |
