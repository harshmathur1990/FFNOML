# Views, cameras and spherical geometry

A run synthesizes what instruments see of the atmosphere, or fits what they recorded. `[[observations]]` list the
instruments, one table per data file and line; without any, a forward run writes the spectra of every column seen from
directly above. The networks always see vertical columns.

## Observations

`[[observations]]` describes a run by its data files. What a file knows (wavelengths, Stokes components, pointing,
observer, date) is read from it; you give the noise, the spectral response and the PSF. The geometry is spherical unless `geometry = "cartesian"` forces the flat
approximation (below).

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
| `group`, `storage_order` | of an HDF5 file: the group that holds the observation (default: the root), and `"julia"` when its axes are stored reversed, as FFNOInversion's outputs are. So `group = "datasets/<name>"`, `storage_order = "julia"`, `continuum = 1.0` reads a synthesized observation back |
| `noise`, `noise_at` | the standard deviation in units of the line's continuum. Required in an inversion unless the HDF5 file has `sigma` |
| `continuum` | the quiet Sun's continuum in the file's unit, for data that are neither absolute (per Hz) nor in units of it (`I_CONT`) |
| `spectral_response` | required: `"none"` (linear sampling), `{type = "gaussian", fwhm_angstrom = ...}`, `{type = "sst_fpi"}` (CRISP, CRISP2 or CHROMIS: made for the line, below), `{type = "fpi", file = ...}` with a STiC profile file (below), or `{type = "file", file = ...}` with `wavelength_m` and `transmission` (measured sample, wavelength) |
| `psf` | required: `{type = "gaussian", fwhm_arcsec = ...}` (or `fwhm_x_arcsec`, `fwhm_y_arcsec`, `psf_angle_deg`), `{type = "airy", aperture_m = ...}`, `{type = "file", file = ...}`, or `"none"` |
| `offset_arcsec` | [x, y] added to the file's pointing, to align the observations with each other. `FFNOInversion.suggest_offset(reference, target)` finds it from the magnetograms (or the continua) of two observations |
| `pointing` | for a file without a WCS (La Palma cubes): `pixel_arcsec`, `roll_deg` (the image axes from solar west and north, counterclockwise), and `center_hpc_arcsec`, `date` or `observer_hgs` where the file does not have them |
| `mask` | a dataset of the HDF5 file or an extension of the FITS file, of the intensity's shape or of its images' (x, y): zero excludes a sample |
| `weight` | the observation's weight in the data term: the weighted mean of the observations' own mean squared residuals, so equal weights count equally whatever the numbers of pixels and wavelengths. Every forward run logs each one's share |
| `integration_subpixels` | subpixels per pixel before the PSF (1) |
| `include_periodic_fill` | `true`: also fit pixels that see periodic copies of the box (masked by default) |
| `wavelength_angstrom`, `nx`, `ny` | instead of `file`, in a forward run: the instrument to synthesize, with its `pointing` (or `view`, below) and `stokes` (default `["I"]`); the line then needs its `normalization` |

**The wavelength zero.** The wavelengths are used as the file gives them. When the data are read, the core of the field's
mean profile is compared with the line's rest wavelength (H, Ca II, Fe I 6173, 6301, 6302), after the Sun's rotation at the
pointing: the one the synthesis centres the line on (`[physics] line_center`: laboratory for `"air"`, the default, the
atom file's for `"atom"`; Fe I always laboratory). More than 2 km/s gives a warning: the fitted `vlos` then holds the shift, and you subtract the zero from it afterwards (for example from the
convective blueshift of Fe I 6173 at your μ). A second warning says when the lines of a run have different zeros, which no
later subtraction removes. Data synthesized with the atom files (MULTI3D, RH) put Hα 7.3 km/s and Ca II 8542 −1.1 km/s from
the laboratory wavelengths: fit them with `line_center = "atom"`.

A line's grid (`start_angstrom`, `step_angstrom`, `count`) is optional: by default the step is a third of the smallest
observed step, or finer, so that it is also at most a third of the response's FWHM, and the grid extends beyond the data
by the response's half-width and 4 points. A response from a file (`"fpi"`, `"file"`) needs the grid it was made for.
`sources` defaults to the FFNO lines and `normalization` to the observed continuum: the highest mean intensity over the
central 128 × 128 pixels of the first absolute observation of the line. Give it when that is not quiet Sun (a sunspot),
and for relative data.

The initial atmosphere stands on a box on the Sun that `tools/map_to_box.jl` plans from the observations and writes the
atmosphere into: [The box on the Sun](#the-box-on-the-sun).

**Forced Cartesian geometry.** With `geometry = "cartesian"` every observation is a flat view: one μ, parallel rays. μ, the
azimuth and the detector's placement and turn come from the pointings, on the plane that touches the Sun at the field
centre of the reference, the first observation (`[frame] reference = "<name>"` takes another). The columns run along the
reference's line of sight, one per pixel: a pixel apart across the tilt, a pixel/μ along it, on the box axis nearest to
the limbward direction of its image. The observer's frame (`azi`, `vx_sky`, `vy_sky`) has its first axis along the +x axis of the
reference's detector on the sky, as in spherical runs; a turned detector is taken into account by its dataset's camera
map, never by resampling the data. `[frame] reference = "sun"` keeps the columns and the frame vertical. The run log says by how many
pixels the flat geometry misses the curved Sun at the corners of each field. `map_to_box.jl` with `--prior` writes the
column on the grid of the detectors; an atmosphere on the reference's own pixels is used as it is.

Data without a pointing, such as a synthetic cube, give the view instead (Cartesian geometry only):

```toml
geometry = "cartesian"

[[observations]]
name = "synthetic"
file = "synthetic_mu08.h5"
line = "ha"
view = {mu = 0.8, azimuth_deg = 30.0, pixel_m = 4.8e4}
continuum = 1.0                  # the file is in units of the line's normalization
noise = 0.01
spectral_response = "none"
psf = "none"                     # or, besides the angles, fwhm_m, fwhm_x_m, fwhm_y_m
```

`azimuth_deg` is the direction of the tilt from +x toward +y of the atmosphere's box. The detector is centred on the box,
its +x axis along the image of the box's; `roll_deg` turns it counterclockwise, `offset_m` = [x, y] moves it on the sky
and `flip` mirrors it. Without `file`, `nx` and `ny` the detector bounds the whole box.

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

## Views

The columns are vertical, or in Cartesian geometry the lines of sight of the reference observation, the **main view**.
Any other view is computed along rays sampled from the columns.

- **Rays.** A flat view is sampled along x = ξ + z tan θ (cos φ, sin φ), periodic across the box, on one height mesh: the
  native z axis, or the mean equilibrium height of each native level, or `[camera_rays] z_m = [...]` (top first).
  Thermodynamic fields are interpolated logarithmically, velocities and populations linearly, and the Doppler shift is
  n·v. The derivatives include the moving column heights.
- **Columns along the reference's lines of sight** (Cartesian geometry on a log τ₅₀₀ or log m axis): the nodes lie on
  log τ₅₀₀ along the line of sight, as a 1.5-D inversion of off-centre data places them. The equilibrium runs on the
  slanted columns (HSEMHS's footprint grid): τ and m along the line of sight, column HSE with μ g, and the Poisson balance
  of the slanted columns (`model = "mhs"`). For the networks every level of the population mesh is moved by −t z
  (t = tan θ (cos φ, sin φ), periodic bilinear interpolation) and their populations by +t z back, with exact
  derivatives. On z the columns are vertical (HSEMHS's height modes solve on (x, y, z)) and τ₅₀₀ is along the line of
  sight. `[frame] reference = "sun"` keeps them vertical on every axis.
- **The observer's frame.** Velocities and fields are given and written as the observer of the main view sees them: `vlos`
  along the line of sight (positive toward the observer), `vx_sky`, `vy_sky` along the image axes, and `Blos`, `Bhor` (the
  transverse strength) and `azi` (its azimuth on the sky from the image's +x axis, radians). The image axes are e1, the
  image of the local +x axis, and e2 = n × e1. The controls, the vertical regularization of vlos, B, inclination (to the
  line of sight) and azimuth, the input datasets and the outputs use them; HSEMHS, the networks and the synthesis use the
  local Bx, By, Bz and vx, vy, vz. Seen from directly above they are vz, vx, vy, Bz, the horizontal field and its azimuth
  from +x.

**Views no observation has.** `[outputs] views = ["normal", {name = "limb", mu = 0.5, azimuth_deg = 90.0}]` also writes the
spectra of every column and the atmosphere along the rays of other views: `"normal"` is seen from directly above (μ = 1, at
the root of the files), the others are flat views in `views/<name>/`, with the ray origins `x_m`, `y_m` in the synthesis
file. They are not fitted.

**What an observation's image is.** In flat geometry the camera integrates the exact overlap of the projected columns with
each pixel, and its transpose uses the same weights; no pixel may be finer than the larger grid spacing (a finer one
gives a warning: it adds no resolution). In spherical geometry every subpixel is a ray. Then come the PSF, the integration
of the subpixels and the spectral response. `datasets/<name>/` of the synthesis file holds each synthetic image cube, with
the residuals in an inversion. Each observation's residual is mask · (model − data)/σ, scaled by its weight and number of
fitted samples.

**The `sst_fpi` response** needs no file: the etalon profile is computed for the line, on its own wavelength grid, and
applied as the `fpi` response below. The instrument is CHROMIS below 5000 Å, else CRISP, or CRISP2 from 1 August 2025
(the date is the file's, or `date = "YYYY-MM-DD"`); it also picks CRISP's filters before 2018. Etalons, converging beam and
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

The default for observations: the box stands on the curved Sun and each observer looks at it as a real camera does.
Columns are radial and a height is a shell r = R + z.

### The box on the Sun

A spherical run needs to know where on the Sun its box stands: the centre, the rotation of its x axis, its size and its
grid spacing. The run takes the box from one of two places:

| The initial atmosphere is | The box comes from |
|---|---|
| an HDF5 file written by `tools/map_to_box.jl` (real data: SST, PHI, HMI) | the file, its group `spherical_box`. Nothing about the box goes in the run configuration |
| a MULTI3D or MURaM snapshot | `[spherical.box]` in the run configuration, required: a snapshot does not say where on the Sun it stands |

An HDF5 atmosphere without the group `spherical_box` is refused. When both the file and `[spherical.box]` give a box,
they must be the same box.

**Inverting observations.** Write the initial atmosphere into the box with `map_to_box.jl`, from the repository root, with
the run configuration of the inversion:

```bash
# one column in every box column, such as FAL-C
julia --project=FFNOInversion.jl FFNOInversion.jl/tools/map_to_box.jl inversion.toml box.h5 --prior falc_column.h5

# or the columns of a 1.5-D inversion on the detector pixels, such as STiC's
julia --project=FFNOInversion.jl FFNOInversion.jl/tools/map_to_box.jl inversion.toml box.h5 \
      --maps stic_atmos.h5 --maps-wcs crisp_8542_im.fits --maps-hdu 1 \
      --reference-height-m 0 --velocity-projection los --view crisp
```

then set `[inputs] initial_atmosphere_file = "box.h5"`. The box is planned from the observations' footprints: the centre
in the middle of the rays, x along the detector's +x axis, dx and dy from the finest pixel footprints, and the size to
hold every ray, the PSF and a margin of 2 columns. Toward the limb the box is much longer than the field of view, because
the rays cross the whole height of the population mesh, which must be fixed (`[population.mesh]`). Make `box.h5` again
when the observations, their crop or their offsets change.

| Option | Meaning |
|---|---|
| `--prior FILE` | one column: the vertical axis and every field of `[atmosphere.datasets]`, 1-D, in the run's frame |
| `--maps FILE` | observer-frame columns (z, y, x) on detector pixels. Each box column takes the column seen where its radial line crosses `--reference-height-m` (default 0), an approximation for slanted rays |
| `--maps-wcs FITS`, `--maps-hdu N` | the pointing of the maps: the WCS of that FITS file and HDU (default: the view's first dataset, HDU 1) |
| `--velocity-projection` | `los` (default): the maps' vz is the line-of-sight velocity and is carried along the line of sight; `radial`: vz = v_los/μ |
| `--view NAME` | the observation to plan from (default: the first) |

Give exactly one of `--prior` and `--maps`. The file names above are examples.

**Planning the box first** (optional). `tools/plan_spherical_box.jl` plans the same box and reports what a run on it
holds: footprints, rays, samples, memory per rank, the coverage of the columns and, for an inversion, the controls and
the LM vectors. It writes `[spherical.box]` and `[grid]`:

```bash
julia --project=FFNOInversion.jl FFNOInversion.jl/tools/plan_spherical_box.jl inversion.toml --out plan.toml --ranks 32
```

Its options are `--view`, `--margin-cells` (2), `--dx-m`, `--dy-m`, `--ranks` (1), `--threads`, `--levels`,
`--weak-rays` and `--weak-height-m`; the file's header explains them. Merge `plan.toml` into the run configuration and
`map_to_box.jl` writes the atmosphere into exactly that box instead of planning its own.

### `[spherical.box]`: placing the box yourself

Give it for a MULTI3D or MURaM snapshot, or to stand the box elsewhere than the plan from the footprints would: another
centre, or x along solar west instead of the detector's axis.

| Key | Meaning |
|---|---|
| `center_hgs_deg` | [longitude, latitude] of the box centre in heliographic Stonyhurst coordinates, degrees: a point on the Sun, [0, 0] the disc centre seen from Earth |
| `center_hpc_arcsec` | instead: [Tx, Ty] in helioprojective arcsec, where a telescope points. The centre is where that line of sight meets the photosphere, so it must be on the disc |
| `center_view` | with `center_hpc_arcsec`: the observation whose observer sees the centre there (not needed with one spherical observation) |
| `rotation_deg` | the box's +x axis from solar west toward solar north at the centre, degrees (default 0: x west, y north) |
| `nx`, `ny` | the number of columns. Only checked against the atmosphere's: they do not crop or resize it |

Give exactly one of `center_hgs_deg` and `center_hpc_arcsec`. A centre at a pole has no west: give it as
`center_hgs_deg = [lon, ±90]`.

```toml
[spherical.box]
center_hpc_arcsec = [300.0, 200.0]   # 300″ west, 200″ north
center_view = "crisp"
rotation_deg = 15.0
```

For a snapshot the centre and rotation are enough: its columns are the snapshot's. For observations `map_to_box.jl` needs
the whole box, with `nx`, `ny` and `[grid] dx_m`, `dy_m`: give the centre and rotation, run `plan_spherical_box.jl`, which
keeps them and adds the size and spacing, and merge its output before `map_to_box.jl`.

### Rays

| Section | Keys |
|---|---|
| `[spherical]` | `work_unit_cells` (32), `max_step_m` (one column), `max_ray_memory_gib`, `rsun_m` |
| `[outputs]` | `spherical_samples = true` writes every ray sample |

One ray is traced per detector subpixel: deep rays start at I = S at the bottom, grazing rays cross the whole chord,
rays that miss or leave above the limb are masked. The atmosphere is read on one height grid for every column (a z
input, or the fixed population mesh), so the mesh must be fixed. The spectra and their derivatives do not depend on
the number of ranks or threads. `FFNOInversion.jl/tools/observer.py` writes the observer (HGLN_OBS, HGLT_OBS, DSUN_OBS)
into a FITS header that lacks it.

## Polarization reference frames

Q, U and V of a ray (an observation's `stokes`, `[physics] formal_solver`) are defined against a
right-handed frame (e1, e2, n̂), n̂ toward the observer: positive Q along e1, positive U at 45° from e1 toward e2. The
field (`Bx`, `By`, `Bz` in the atmosphere's own basis, as the velocity) enters the line opacity as its strength, cos γ
and sin²γ of its inclination to n̂, and sin²γ cos 2χ, sin²γ sin 2χ of its azimuth χ from e1 (`project_field`,
`ray_field!`, `sample_ray_field!`).

| Geometry | e1, e2 |
|---|---|
| columns and inclined views | the view's sky axes, the camera map's before roll and flip: e1 = (μ cos φ, μ sin φ, −sin θ), e2 = (−sin φ, cos φ, 0); x̂ and ŷ in the vertical view |
| observations in Cartesian geometry | the detector axes: a roll ρ turns (Q, U) by 2ρ, a flip negates U (`camera_stokes!`, after the camera map; I and V are unchanged) |
| spherical views | along the rays, the observer's helioprojective axes at each ray, +Tx (solar west) and +Ty (solar north), carried into each sample's local box basis; the planar reference ray keeps them. A spherical dataset's Q and U are then turned to its detector's axes: by twice the angle of the WCS's +x axis from +Tx, and U negated when the image is mirrored (`detector_stokes_matrix`) |
