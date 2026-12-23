# Inputs and outputs

A run has two scientific inputs and two outputs; the TOML file and the model factory only configure them.

| | File | Key | Used in |
|---|---|---|---|
| input | the atmosphere | `[inputs] initial_atmosphere_file` | forward and inversion |
| input | the observations | `[[observations]] file` | inversion |
| output | the spectra | `[outputs] synthesis_file` | both |
| output | the atmosphere | `[outputs] atmosphere_file` | both |

Outputs are overwritten: use a new run directory per experiment.

## The atmosphere

Vertical columns on one of three axes, chosen by `[atmosphere] vertical_coordinate`:

| Dataset | Shape | Units | |
|---|---|---|---|
| `logtau_500` | (z) | log₁₀ τ at 500 nm | `"log10tau500"` runs |
| `log10m` | (z) | log₁₀ of kg m⁻² (g cm⁻² with a `units` attribute) | `"log10m"` runs |
| `z_m`, `x_m`, `y_m` | (z), (x), (y) | m, z positive up | `"z"` runs; `x_m`, `y_m` optional otherwise |
| `temperature` | (time, z, y, x) or (z, y, x) | K | required |
| `vx`, `vy`, `vz`, or `vlos` with `vx_sky`, `vy_sky` | as temperature | m s⁻¹ | required: the local frame (z up, x and y the box axes) or [the observer's frame](views.md#the-observers-frame) (vlos positive toward the observer; vx_sky, vy_sky zero when absent) |
| `vturb` | as temperature | m s⁻¹ | optional, zero when absent |
| `Bx`, `By`, `Bz`, or `Blos`, `Bhor`, `azi` | as temperature | T (azi in radians) | optional, all three or none; local or the observer's frame |
| `ne`, `rho`, `pgas` | as temperature | m⁻³, kg m⁻³, Pa | optional, forward only |
| `hydrogen_populations` | (level, z, y, x), time optional first | m⁻³ | optional, forward only; the last level the protons |

The shapes are as NumPy writes them; set `storage_order = "python"` for such files. The vertical axis may run either
way; it is stored top first inside the code. Dataset names are mapped in `[atmosphere.datasets]`. The horizontal axes
must be uniform and the vertical axis strictly monotonic.

| | `"log10tau500"` | `"log10m"` | `"z"` |
|---|---|---|---|
| equilibrium | heights from HSEMHS per column | heights and τ₅₀₀ per column | τ₅₀₀ per column |
| pressure boundary | τ-hydrostatic top closure | P = g m | `[equilibrium.column_z]` anchor and `P_ref_pa` |
| control nodes | `log_tau_nodes` | `log_m_nodes` | `z_nodes_m` |
| formal solution | on ln τ₅₀₀ with χ₅₀₀ | on m with χ/ρ | on height |

### A given atmosphere

In a forward run, any of `ne`, `rho`, `pgas` and `hydrogen_populations` replaces the equilibrium: what is given is
used as given, and the rest comes from the EOS. `ne`, `rho` and `pgas` together reproduce a simulation's own
thermodynamic state; the EOS is LTE, so values it fills in can differ from a non-LTE simulation's.

| Missing | From |
|---|---|
| ρ | the hydrogen populations; else (mass per H)(P/kT − nₑ)/Σ abundances with nₑ and P; else the EOS at (T, P) |
| P | (n_H Σ abundances + nₑ) k T; else the P at which the EOS gives the given nₑ or ρ |
| nₑ, neutral H, protons | the EOS at (T, P) |
| χ₅₀₀ | the continuum opacity at 500 nm from T, nₑ and hydrogen |

The heights follow from ρ and χ₅₀₀, and every column has z(τ₅₀₀ = 1) = 0. On a log τ axis the axis must fit the
given state. These runs also write `column_mass`.

### Simulation snapshots

Forward runs can read a snapshot directly, with `atmos_directory` in place of the HDF5 file and its datasets:

- `atmos_model_format = "multi3d"`: a MULTI3D run's `mesh` and `atm3d` (nₑ, T, velocities, ρ, and hydrogen
  populations when present). The orientation is the file's, so results line up with MULTI3D's own outputs.
- `atmos_model_format = "iris"`: IRIS/MURaM FITS cubes (`lgtg`, `ux`, `uy`, `uz`, `lgr`, `lgp`, heights in the
  `z-coordinate` extension), with y reversed as `scripts/convert_iris_sim_fits_to_ffno_hdf5.py` does.

Both are given atmospheres on a z axis; `temperature_floor_k` raises cold cells. `scripts/build_input_ltau.py` and
`build_input_logm.py` build HDF5 inputs on log τ or log m from a snapshot.

## The observations

FITS files of SST (SSTRED), Solar Orbiter/PHI and SDO/HMI and La Palma cubes are read as they are
([Observations](views.md#observations)). Any other data go into an HDF5 file, at its root or in a group per observation:

| Dataset or attribute | Shape | |
|---|---|---|
| `intensity` | (time, Stokes, wavelength, y, x), time optional | one line; NaN where there are no data |
| `wavelength_m` | (wavelength) | m, air; need not be uniform |
| `sigma` | as `intensity` | optional, positive; otherwise give `noise` |
| a mask, named by `mask` | as `intensity`, or (y, x) | optional: 0 excludes a sample |
| `BUNIT` | attribute | `"W m^-2 Hz^-1 sr^-1"`, `"erg s^-1 cm^-2 Hz^-1 sr^-1"`, or `"I_CONT"`; for any other unit give `continuum` |
| `CTYPE1`, `CRPIX1`, `CRVAL1`, `CDELT1`, `CROTA2`, … | attributes | the pointing as a FITS WCS (HPLN-TAN, HPLT-TAN) |
| `HGLN_OBS`, `HGLT_OBS`, `DSUN_OBS`, or `DATE-OBS` and `INSTRUME` | attributes | the observer, or the date for an instrument at the Earth |

Synthetic data without a pointing need forced Cartesian geometry and a `view`. The shapes are as NumPy writes them;
`storage_order = "julia"` in the observation reads the axes in the reversed order of FFNOInversion's own outputs, so a
synthesized observation can be read back.

The data term is the weighted sum of squared residuals divided by the number of active data points; the
regularization is added to it. `total = data + regularization` in the log.

## The synthesis file

| Dataset / attribute | |
|---|---|
| `intensity` | (time, Stokes, wavelength, y, x), every column's spectra on the lines' own grid, in `intensity_units` divided by `normalization` (attribute `units`) |
| `wavelength_m` | the lines' wavelengths, one after the other, in `wavelength_frame` |
| `normalization` | the divisor per wavelength |
| `objective_total`, `objective_data`, `objective_regularization` | inversions |
| `views/<name>/`, `datasets/<name>/` | other views, and the observations' images |
| `execution_mode`, `axis_order`, `stokes` (the Stokes axis, e.g. `I,Q,U,V`), `formal_solver`, `wavelength_frame`, `views`, `normal_view_written`, `provenance_toml` | attributes |

## The atmosphere file

| Dataset / attribute | |
|---|---|
| the native axis (`logtau_500`, `log10m` or `z_m`), `x_m`, `y_m` | |
| `temperature`, `vx`, `vy`, `vz`, `vturb`, `Bx`, `By`, `Bz` | the fitted (or input) atmosphere in the local frame, (time, z, y, x) |
| `vlos`, `vx_sky`, `vy_sky`, `Blos`, `Bhor`, `azi` | the same velocity and field in the observer's frame (the controls' frame), with the frame in attributes |
| `pgas`, `rho`, `ne`, `z`, `logtau500`, `chi500` | from the equilibrium or the given atmosphere |
| `populations/<species>` | the network populations, (level, z, y, x), m⁻³, as predicted (before the [population limits](physics.md#population-limits)) |
| `views/<name>/` | each inclined view along its rays |
| `vertical_coordinate`, `vertical_order`, `execution_mode`, `solver_termination`, `provenance_toml` | attributes; the provenance holds the configuration, the parallel layout, the EOS and the control mapping |
