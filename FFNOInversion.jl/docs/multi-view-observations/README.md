# Camera datasets and viewpoints

The camera route fits images on each instrument's own pixels. The
atmosphere is in Cartesian vertical columns on its native axis; controls can
remain on vertical logtau500. HSEMHS gives the geometrical heights used for
inclined rays. The single-view `[view]` table has been removed: a configuration
containing it is rejected, and so is an input file tagged with `view_mu` ≠ 1.

## Views

Everything is a view. The normal view (μ = 1, named `"normal"`) is always
computed, directly on the vertical columns; its spectra are bit-identical to
the vertical synthesis. `[[views]]` lists only inclined views: `name`, `mu`
(0 < μ < 1), `azimuth_deg` and `geometry` (default `"inclined"`). Each is
sampled along rays from the vertical columns (see [Height mesh and
derivatives](#height-mesh-and-derivatives)).

`[[views]]` may be used with `[[regions]]` or `[[lines]]`, with or without
`[[datasets]]`. A dataset may name `view = "normal"` or any listed view.
Without datasets an inversion fits the observation file on the model grid,
with `[observation.gaussian_psf]`: that is the normal view's observation.
Listed views are then computed for the outputs only; derivatives skip every
view no dataset sees.

```toml
[[views]]
name = "limb"
mu = 0.5
azimuth_deg = 90.0
```

The grid cells need not be square, but no camera pixel may be finer than the larger of `dx_m` and `dy_m`.

See [the phased plan](implementation-plan.md) for validation gates, and
[the example](../../../../examples/inversion_run/inversion_cameras.toml) for a
joint SST Halpha/Ca II and HMI Fe I 6173 configuration.

## Configuration

Replace `[[regions]]` with named `[[lines]]`. Their wavelength grids,
normalizations and `sources` have the existing meanings. Set instrument
transmission in datasets, not in a line's `psf_type`.

```toml
[[lines]]
name = "ca8542"
start_angstrom = 8539.0
step_angstrom = 0.02
count = 401
normalization = 4.227725e-5
sources = [{mode = "ffno"}]

[[views]]
name = "earth"
mu = 0.7
azimuth_deg = 15.0
geometry = "inclined"

[[datasets]]
name = "sst_ca"
view = "earth"
lines = ["ca8542"]
file = "inputs/sst_ca.h5"
weight = 1.0
storage_order = "python"
wavelength_frame = "air"
spectral_response = {type = "fpi", file = "inputs/crisp_ca_transmission.h5"}
spatial = {pixel_arcsec = 0.059, observer_distance_au = 1.0, roll_deg = 0.0, offset_m = [0.0, 0.0], flip = "none", integration_subpixels = 2}
```

Each dataset names one line. Several spectral windows are several datasets;
several instruments can name the same line/view. A second observer is another
view and datasets referencing it. The implementation currently synthesizes all
configured lines for each view, and reuses those spectra for every instrument
at that view. Equilibrium and FFNO calls do not scale with dataset/view count.

Fe I 6173 uses `mode="kurucz_lte"` and a suitable line list. Production
Wittmann/Kurucz has analytic JVP and VJP support, including the native EOS,
partition functions, LTE level populations, continuum, broadening and Voigt
profile. For the NLTE EOS, metals remain in LTE at the supplied electron
density, whose derivative is included. Both L-BFGS and analytic LM can therefore
fit mixed Kurucz/FFNO camera datasets. The equilibrium and population backends
must also supply analytic derivatives; matrix-free LM currently supports
vertical column HSE on logtau/logm. Stokes I is the only supported component.

The Kurucz derivative adapter compiles forward AD of the installed, pinned
Wittmann scalar source with the same EOS defaults as its synthesis backend.
It caches the native library and EOS context, and uses no finite differences.
Use the supported compiler environment (loadgcc.sh on Hyades); no GPU is needed
to build it. Dependency pins are unchanged. Validation tests compare its primal
values and derivatives with independent native forward evaluations.

The atmosphere's physical grid is never stretched to imitate detector pixels.
`pixel_arcsec` converts with the supplied observer distance; alternatively use
`pixel_m`. For inversions, detector dimensions default to those of the data.
Set `origin_m` (the lower detector pixel edge), `roll_deg`, `offset_m` and
`flip="x"|"y"|"none"` from the actual image registration. Do not manually
rotate or deproject observations. There is no ephemeris/WCS reader yet.
Without `origin_m`, the detector begins at the bounding rectangle of the
projected atmospheric box. Image coordinates retain the atmospheric origin.

The sky basis is parallel/perpendicular to the viewing tilt. Roll and flip act
on that basis. `offset_m` is a pointing offset in the resulting detector basis.
Supply either observer_distance_au or observer_distance_m for arcsecond scales.
These are projected sampling scales, not diffraction resolution.

## Data and transmission files

Observation arrays have logical shape `(time, Stokes, wavelength, y, x)` or omit
time. With default `storage_order="python"`, h5py-written files are read in
that order; `storage_order="julia"` follows the existing logical Julia file
contract. Datasets are `intensity`, `sigma`, `wavelength_m`; override their names
with intensity_dataset, sigma_dataset and wavelength_dataset. Optional
mask_dataset has the same shape, with zero excluding a sample. Nonfinite data
and invalid sigma are permitted only under an explicit zero mask. Intensity
and sigma use `[outputs].intensity_units`, divided by the line normalization.
Measured wavelengths may be nonuniform. Specify their air/vacuum frame.

Transmission files contain:

- `wavelength_m`: increasing air wavelengths in metres;
- `transmission`: `(measured sample, response wavelength)` in h5py order.

There is one profile per measured sample. These can be CRISP FPI profiles or
HMI filter transmissions, including asymmetric profiles. Responses are
interpolated onto the selected line's intrinsic grid, multiplied by trapezoidal
wavelength weights, then normalised per measured sample. Supply a sufficiently
wide and finely sampled intrinsic window: omitted transmission wings cannot
be reconstructed by normalisation. `storage_order="julia"` can be set in the
response table for Julia-order matrices.

Other spectral types are `none` (linear spectral sampling), `gaussian` with
fwhm_angstrom, and `fpi` with finesse and free_spectral_range_angstrom. An
analytic FPI is an ideal single-etalon Airy transmission; use measured profiles
for a calibrated multi-etalon instrument. No convolution across different line
windows occurs. Unit conversion from intrinsic per-wavelength intensity to the
configured per-frequency intensity happens before spectral integration.

For forward mode without observation files, provide wavelength_angstrom in each
dataset and explicit spatial nx/ny if the automatic projected extent is not
wanted. File paths in datasets and response/PSF tables are relative to the TOML.
Existing atmosphere, line-list and output paths retain their existing rules.

## Spatial response and boundaries

The camera integrates exact overlaps of projected, piecewise constant footprint
pixels. The linear transpose uses exactly the same weights. Optional
integration_subpixels refines the sky grid before the PSF and averages it into
physical detector pixels afterwards. This is a discretisation control, not an
extra atmospheric resolution or additional independent data.

Spatial PSF choices:

- `psf="none"`;
- `psf="gaussian"`, fwhm_m or fwhm_x_m/fwhm_y_m, optional psf_angle_deg;
- `psf="file"`, psf_file containing an odd-sized, nonnegative 2-D `kernel`
  sampled at pixel_m/integration_subpixels, h5py `(y,x)` by default;
- `psf="airy"`, wavelength_m, aperture_m, observer_distance_m and optional
  airy_radius_lambdad (default 4): a normalised finite Airy kernel.

The sky grid includes PSF halos before detector integration. Inclined rays and
camera sampling use periodic lateral atmospheric boundaries. Detector coverage
flags partial projected pixels and periodic fill; these are masked by default.
Set include_periodic_fill=true only when deliberately fitting periodic data.
An observed region should sit inside a larger atmospheric box, allowing space
for inclined-ray travel and PSF support. An intensity map on a bounding
rectangle does not have the same unweighted mean as a rotated footprint;
conservation refers to area integrals over matching physical domains.

Detector pixels finer than either atmospheric spacing are allowed with a
setup warning. The existing conservative overlap map resamples the piecewise
constant footprint onto those pixels; this does not add physical resolution
or smooth subcell structure. Its sparse weights are built once, and its forward
and transpose applications reuse their buffers. The atmosphere and populations
remain on their original grid; no refined 3-D cubes are allocated. An atmospheric
grid finer than the detector is also supported (use a PSF); χ² is computed on
the detector grid only.

## Height mesh and derivatives

Use `[camera_rays] z_m=[...]` for a fixed, top-first ray integration mesh covering
the formation regions. The mesh is shared by views and stays fixed throughout
the inversion. By default native-z keeps its mesh; native logtau/logm uses the
initial equilibrium's mean height at each native level. That default is useful
for testing, but production work must check height resolution and coverage.

Thermodynamic fields interpolate logarithmically, velocities and populations
linearly. Interpolation weights differentiate through the equilibrium's moving
column heights. Values outside a column's height range use constant endpoint
extension with zero height derivative there; this is not a coronal extension.
The population backend can separately have its existing extended height mesh.
Do not mistake either mesh for the detector grid. Interpolation derivatives are
piecewise analytic and change branch at knots; numerical checks should avoid
exact knots.

CG/LM still sees the complete coupled Jacobian through JVP/VJP operations.
Camera residuals are internally packed and padded onto the atmosphere's MPI
tiling. Padding has zero weights. Only unpacked dataset images are written as
scientific products. Geometry and image operators initially stage on the root;
ray formal synthesis is distributed over MPI columns and Julia threads. No
nested MPI jobs, extra GPU services or disk-backed host arrays are introduced.

## Outputs and objective

The normal view is written at the root of the synthesis file (`intensity`,
`normalization`, `wavelength_m`) and of the atmosphere file (all fields and
populations) when the calculation uses it: no inclined views, a dataset on
`"normal"`, or an inversion of the observation file. `[outputs] normal_view =
true` writes it in any run; `normal_view = false` in a run that uses it is an
error.

Each inclined view is written to `views/<name>/`:

- synthesis file: `intensity`, `normalization`, `wavelength_m`, and `x_m`,
  `y_m`, the ray origins at z = 0, with `view_*` attributes;
- atmosphere file: `z_m` (the ray mesh), and temperature, vx, vy, vz, vturb,
  pgas, rho, ne, B, `h_*` and populations on that mesh.

Both files carry the attribute `normal_view_written` (0 or 1); the synthesis
file also carries `views`, the comma-separated view names.

`datasets/<name>/intensity` contains each camera's synthetic image cube.
Each group also carries wavelength_m, x_m, y_m, coverage, pixel scale, view and
axis/unit metadata. Inversions add residual_sigma, active_mask,
chi2_unweighted, weighted_residual_sum_squares and objective_contribution.

For dataset weight w, mask amplitude m and uncertainty sigma, the residual is
`sqrt(w)*m*(model-data)/sigma`. The existing objective convention divides the
sum of all squared residuals by the total count of active data samples,
then adds the already-weighted atmospheric regularisation. Dataset objective
contributions sum to objective_data. These weighted quantities are not an
ordinary unweighted spectral chi-square.

A changed camera/spectral/ray configuration invalidates an optimiser restart.
Use a fresh run to change the observation geometry. Atmosphere output remains
Cartesian; velocity controls are vx/vy/vz, not one observer's vlos.
