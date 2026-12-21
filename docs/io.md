# Inputs and outputs

A run has two scientific inputs and two outputs; the TOML file and the model factory only configure them.

| | File | Key | Used in |
|---|---|---|---|
| input | the atmosphere | `[inputs] initial_atmosphere_file` | forward and inversion |
| input | the observations | `[inputs] observation_file` | inversion |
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
| `vx`, `vy`, `vz` | as temperature | m s⁻¹ | required |
| `vturb` | as temperature | m s⁻¹ | optional, zero when absent |
| `Bx`, `By`, `Bz` | as temperature | T | optional, all three or none |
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

| Dataset | Shape | |
|---|---|---|
| `intensity` | (time, Stokes, wavelength, y, x), time optional | in `intensity_units` divided by the region `normalization` |
| `sigma` | as `intensity` | positive |
| `wavelength_weights` | (wavelength, Stokes), time optional | 0 excludes a wavelength |
| `spatial_weights` | (y, x), time optional | 0 excludes a pixel |

Shapes as above in Julia order; with `storage_order = "python"` in `[atmosphere]` the arrays of a NumPy file are
reversed, e.g. (x, y, wavelength, Stokes) on disk. The wavelengths are those of the `[[regions]]`, concatenated, and
the pixels those of the atmosphere: nothing is interpolated. A synthesis file can be read back as observations.
Camera data on their own detector pixels are configured as datasets ([Views and cameras](views.md)).

The data term is the weighted sum of squared residuals divided by the number of active data points; the
regularization is added to it. `total = data + regularization` in the log.

## The synthesis file

| Dataset / attribute | |
|---|---|
| `intensity` | (time, Stokes, wavelength, y, x) after the PSF, in `intensity_units` divided by `normalization` (attribute `units`) |
| `wavelength_m` | the regions' wavelengths, in `wavelength_frame` |
| `normalization` | the divisor per wavelength |
| `objective_total`, `objective_data`, `objective_regularization` | inversions |
| `views/<name>/`, `datasets/<name>/` | inclined views and camera datasets |
| `execution_mode`, `axis_order`, `stokes` (the Stokes axis, e.g. `I,Q,U,V`), `formal_solver`, `wavelength_frame`, `views`, `normal_view_written`, `provenance_toml` | attributes |

## The atmosphere file

| Dataset / attribute | |
|---|---|
| the native axis (`logtau_500`, `log10m` or `z_m`), `x_m`, `y_m` | |
| `temperature`, `vx`, `vy`, `vz`, `vturb`, `Bx`, `By`, `Bz` | the fitted (or input) atmosphere, (time, z, y, x) |
| `pgas`, `rho`, `ne`, `z`, `logtau500`, `chi500` | from the equilibrium or the given atmosphere |
| `populations/<species>` | the network populations, (level, z, y, x), m⁻³, as predicted (before the [population limits](physics.md#population-limits)) |
| `views/<name>/` | each inclined view along its rays |
| `vertical_coordinate`, `vertical_order`, `execution_mode`, `solver_termination`, `provenance_toml` | attributes; the provenance holds the configuration, the parallel layout, the EOS and the control mapping |
