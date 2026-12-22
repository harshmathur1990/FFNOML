# Views, cameras and spherical geometry

The atmosphere's columns are vertical, or the lines of sight of an inclined main view. The networks always see
vertical columns. Every other view is computed along rays sampled from the columns.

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

Without camera datasets an inversion fits the observation file on the main view (the normal view unless
`[observation] view` names another, below), and listed views are computed for the outputs only. Outputs: the normal view at the root of both files when it is used (or
`[outputs] normal_view = true`), each inclined view in `views/<name>/`: spectra with the ray origins `x_m`, `y_m` in
the synthesis file, the atmosphere and populations on the ray mesh in the atmosphere file.

## The main view

`[observation] view = "limb"` makes a Cartesian view the main view: the observation file is fitted on it, its spectra
are at the root of the outputs, and the velocity and field controls are in its frame. On a log τ₅₀₀ or log m axis the
atmosphere's columns are then its lines of sight (`[atmosphere] columns = "main"`, the default): one column per
observed pixel, its nodes on log τ₅₀₀ along the line of sight, as a 1.5-D inversion of off-centre data places them. You
make the input atmosphere on the observation's own x, y grid; the solar geometry is FFNOML's.

- **The equilibrium** runs on the slanted columns (HSEMHS's footprint grid): τ and m along the line of sight, column HSE
  with μ g, and the Poisson balance of the slanted columns (`model = "mhs"`).
- **The networks** see vertical columns: every level of the population mesh is moved by −t z (t = tan θ (cos φ, sin φ),
  periodic bilinear interpolation) before them and their populations by +t z back, with exact derivatives.
- **Other views**, the normal view included, are sampled from the slanted columns with their slant relative to the
  main view's. The normal view is computed only when a dataset sees it or `[outputs] normal_view = true`.

`[atmosphere] columns = "normal"` keeps vertical columns (nodes on the vertical axis) and samples the main view along
rays; on z the columns are vertical either way (HSEMHS's height modes solve on (x, y, z)), and τ₅₀₀ is along the line
of sight.

**From the pointing.** Give the main view's `center_hpc_arcsec` = [Tx, Ty] and `roll_deg` (the image axes from solar west
and north, counterclockwise) instead of `mu` and `azimuth_deg`, and the observed pixel (`[observation] pixel_arcsec`
with `observer_distance_au`, or `pixel_m`): FFNOML computes μ and the limbward direction, and the column spacing (a
pixel across the tilt, a pixel/μ along it). The columns are a rectangular grid only when the limbward direction lies
along an image axis. Otherwise `[observation] rotation = "user"` stops with the angle to rotate the data by, and
`rotation = "ffno"` rotates the observation onto an aligned grid (`interpolation` `"nearest"`, `"linear"` or `"cubic"`;
pixels outside the detector get no weight; Q and U turn with the image) and writes the main view's spectra and the
atmosphere back on the detector (`detector/` in both files). An atmosphere rotated here gives its velocity and field in
the observer's frame. For arbitrary pointing or large fields of view use spherical geometry (below).

**The observer's frame.** Velocities and fields are given and written as the observer of the main view sees them: `vlos`
along the line of sight (positive toward the observer), `vx_sky`, `vy_sky` along the image axes, and `Blos`, `Bhor` (the
transverse strength) and `azi` (its azimuth on the sky from the image's +x axis, radians). The image axes are e1, the
image of the local +x axis, and e2 = n × e1. The controls, the vertical regularization of vlos, B, inclination (to the
line of sight) and azimuth, the input datasets and the outputs use them; HSEMHS, the networks and the synthesis use the
local Bx, By, Bz and vx, vy, vz. At μ = 1 they are vz, vx, vy, Bz, the horizontal field and its azimuth from +x.

## Observations

`[[observations]]` describes a run by its data files. What a file knows (wavelengths, Stokes components, pointing,
observer, date) is read from it; you give the noise, the spectral response and the PSF. The geometry is spherical.

```toml
[[lines]]
name = "ca8542"

[[observations]]
name = "crisp"
file = "crisp_8542_im.fits"
line = "ca8542"
scan = 52                                        # of a time series (default 1)
crop = {x = [601, 640], y = [601, 640]}          # detector pixels, 1-based (default: all)
stokes = ["I"]                                   # default: what the file holds; the same in every observation
noise = 0.005                                    # fraction of the continuum, or one value per Stokes component
noise_at = [{angstrom = [8541.9, 8542.3], noise = 0.002}]   # smaller: these wavelengths count more
spectral_response = {type = "sst_fpi"}
psf = {type = "airy", aperture_m = 0.97}
```

| Key | Meaning |
|---|---|
| `file` | FITS: SOLARNET cubes (SSTRED's `_im.fits`), Solar Orbiter/PHI level-2 Stokes files, SDO/HMI `hmi.S_720s` (any file of the set); HDF5: `intensity` (time, Stokes, wavelength, y, x), `wavelength_m`, optional `sigma`, the WCS and observer keys and `BUNIT` as root attributes; La Palma `.icube`/`.fcube` |
| `noise`, `noise_at` | the standard deviation in units of the line's continuum. Required in an inversion unless the HDF5 file has `sigma` |
| `continuum` | the quiet Sun's continuum in the file's unit, for data that are neither absolute (per Hz) nor in units of it (`I_CONT`) |
| `spectral_response` | required: as for the camera datasets below, or `"none"`. `sst_fpi` takes the date from the file |
| `psf` | required: `{type = "gaussian", fwhm_arcsec = ...}` (or `fwhm_x_arcsec`, `fwhm_y_arcsec`, `psf_angle_deg`), `{type = "airy", aperture_m = ...}`, `{type = "file", file = ...}`, or `"none"` |
| `offset_arcsec` | [x, y] added to the file's pointing, to align the observations with each other. `FFNOInversion.suggest_offset(reference, target)` finds it from the magnetograms (or the continua) of two observations |
| `pointing` | for a file without a WCS (La Palma cubes): `pixel_arcsec`, `roll_deg` (the image axes from solar west and north, counterclockwise), and `center_hpc_arcsec`, `date` or `observer_hgs` where the file does not have them |
| `weight`, `integration_subpixels` | as for the camera datasets below |

A line's grid (`start_angstrom`, `step_angstrom`, `count`) is optional: by default the step is a third of the smallest
observed step, or finer, so that it is also at most a third of the response's FWHM, and the grid extends beyond the data
by the response's half-width and 4 points. A response from a file (`"fpi"`, `"file"`) needs the grid it was made for.
`sources` defaults to the FFNO lines and `normalization` to the observed continuum: the highest mean intensity over the
central 128 × 128 pixels of the first absolute observation of the line. Give it when that is not quiet Sun (a sunspot),
and for relative data.

The initial atmosphere stands on a box on the Sun, which is planned from the observations' footprints:

```bash
julia --project=FFNOInversion.jl FFNOInversion.jl/tools/map_to_box.jl run.toml box.h5 --prior falc_column.h5
```

`box.h5` is the run's `initial_atmosphere_file`; it records the box, so `[grid]` and `[spherical.box]` are not needed.
Make it again when the observations, their crop or their offsets change. Toward the limb the box is much longer than the
field of view, because the rays cross the whole height of the population mesh.

### The observer's frame

You give and read velocities and magnetic fields as one observer sees them: `vlos` along the line of sight (positive
toward the observer), `vx_sky`, `vy_sky` along the image axes, and `Blos`, `Bhor` and `azi` (radians). That observer is the
first observation's, or:

```toml
[frame]
reference = "phi"      # an observation's name, or "sun"
```

- **An observation**: e1 is the +x axis of its image on the sky, e2 = n × e1. The direction n changes from column to
  column over the curved Sun; every column has its own axes, taken where it crosses the photosphere (z = 0).
- **`"sun"`**: the same names as seen from directly above: `vlos` is the vertical velocity, `vx_sky`, `vy_sky` and `azi` are on the
  box's x and y axes.

The controls, their regularization, the initial atmosphere's datasets (`[atmosphere.datasets]` `vlos`, `vx_sky`, `vy_sky`, `Blos`,
`Bhor`, `azi`) and the outputs use this frame. The outputs also hold the box's own `vx`, `vy`, `vz`, `Bx`, `By`, `Bz`, and the axes in the
group `observer_axes` (`mu`, `n`, `e1`, `e2` of every column).

**Node depths.** Control nodes in log τ₅₀₀ or log column mass count along the reference's line of sight: a node at q lies at
q + log₁₀ μ on its column's own axis, with μ of that column at z = 0. The columns themselves stay radial, and the
equilibrium is solved on them. Below μ = 0.1 the shift keeps its value there (one dex). With `reference = "sun"`, and for
nodes in height, there is no shift.

**On each instrument's pixels.** The atmosphere file has a group `detector/<observation>/` per observation. Each pixel holds
the radial column that its line of sight meets at z = 0, interpolated between the four columns around that point, with
the velocity and field in that instrument's own frame, and `mu`. The values are not those along the slanted line of sight: high
in the atmosphere and toward the limb the ray crosses other columns. The vertical axis is the column's own; divide τ by
`mu` for the optical depth along the line of sight. Pixels off the disc are NaN.

`map_to_box.jl` carries the observer-frame datasets too. A `--prior` column is taken to be in the run's frame. `--maps` are in
the frame of their own observer and image (`--maps-wcs`) and are turned into the run's.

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
spectral_response = {type = "sst_fpi"}   # the SST instrument of this line
spatial = {pixel_arcsec = 0.059, observer_distance_au = 1.0, roll_deg = 0.0, offset_m = [0.0, 0.0], flip = "none", integration_subpixels = 2}
```

| Key | Meaning |
|---|---|
| `file` | `intensity`, `sigma` (time, Stokes, wavelength, y, x) and `wavelength_m`; names via `intensity_dataset`, `sigma_dataset`, `wavelength_dataset`, a zero `mask_dataset` excludes samples. Measured wavelengths may be non-uniform |
| `spectral_response` | `{type = "none"}` (linear sampling), `"gaussian"` with `fwhm_angstrom`, `"sst_fpi"` (CRISP, CRISP2 or CHROMIS: made for the line, below), `"fpi"` with a STiC profile `file` (below), or `"file"` with `wavelength_m` and `transmission` (measured sample, wavelength) per measured sample |
| `weight` | the dataset's weight in the data term: the weighted mean of the datasets' own mean squared residuals, so equal weights count equally whatever the numbers of pixels and wavelengths. Every forward run logs each dataset's share |
| `spatial.pixel_arcsec` or `pixel_m` | detector pixel size; arcseconds need `observer_distance_au` or `observer_distance_m` |
| `spatial.origin_m`, `roll_deg`, `offset_m`, `flip` | registration of the detector on the box (`flip = "x"`, `"y"`, `"none"`) |
| `spatial.nx`, `ny` | detector size (default: the data's) |
| `spatial.integration_subpixels` | subpixels per pixel before the PSF |
| `spatial.psf` | `"none"`, `"gaussian"` (`fwhm_m` or `fwhm_x_m`, `fwhm_y_m`, `psf_angle_deg`), `"file"` (`psf_file`, an odd 2-D `kernel`), `"airy"` (`wavelength_m`, `aperture_m`, `observer_distance_m`) |
| `spatial.include_periodic_fill` | fit pixels that see periodic copies of the box (masked by default) |
| `wavelength_angstrom` | forward runs without a data file: the measured wavelengths |

The camera integrates the exact overlap of the projected footprint with each pixel, and its transpose uses the same
weights. No pixel may be finer than the larger grid spacing (a finer one gives a warning: it adds no resolution); a
finer atmosphere grid is fine. Each dataset's residual is mask · (model − data)/σ, scaled by its weight and number of fitted samples. Several instruments may share a
line and view; a second observer is another view.
`datasets/<name>/` of the synthesis file holds each synthetic image cube, with the residuals in an inversion.

**The `sst_fpi` response** needs no file: the etalon profile is computed for the line, on its own wavelength grid, and
applied as the `fpi` response below. The instrument is CHROMIS below 5000 Å, else CRISP, or CRISP2 from 1 August 2025
when `date = "YYYY-MM-DD"` is given; the date also picks CRISP's filters before 2018. Etalons, converging beam and
prefilters are those of the SSTRED pipeline. The run log gives the instrument, the FWHM and the prefilter. Optional keys:
`instrument`, `date`, `prefilter` = [centre Å, FWHM Å, cavities], and `erh`, `erl`, added to the reflectivities of the high-
and low-resolution etalon. CHROMIS's reflectivities are nominal, not measured with wavelength.

**The `fpi` response** is STiC's: the synthesized spectrum times the prefilter, convolved with the instrument profile,
divided by the prefilter again. The file is the one STiC's `region` lines name (NetCDF-4): `iprof`, the profile sampled
with the step of the line's wavelength grid and centred, and `pref` = prefilter centre [Å], FWHM [Å] and number of
cavities. Synthesize a grid finer than the data and longer by a few points at both ends, as STiC's `prepare_data.py`
does: beyond the grid the end points are repeated, and only the measured wavelengths enter χ². The profile has no
wavelength scale of its own, so it must be made for the grid's step.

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
| the observation file of an inclined main view | its image axes (e1 the image of the local +x axis, e2 = n × e1): the view's Q and U are turned onto them before the fit (`ImageFrameObservation`) |
| camera datasets | the detector axes: a roll ρ turns (Q, U) by 2ρ, a flip negates U (`camera_stokes!`, after the camera map; I and V are unchanged) |
| spherical views | along the rays, the observer's helioprojective axes at each ray, +Tx (solar west) and +Ty (solar north), carried into each sample's local box basis; the planar reference ray keeps them. A spherical dataset's Q and U are then turned to its detector's axes: by twice the angle of the WCS's +x axis from +Tx, and U negated when the image is mirrored (`detector_stokes_matrix`) |
