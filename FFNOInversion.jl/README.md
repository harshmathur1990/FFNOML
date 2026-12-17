# FFNOInversion.jl

`FFNOInversion.jl` is the Julia forward-synthesis and inversion layer of FFNOML.
It takes a 3D solar atmosphere (temperature, velocities, optional magnetic field),
obtains its pressure, density, electron density and geometry (from HSEMHS by hydrostatic balance, or in forward
synthesis from whichever of those the input supplies), predicts NLTE level populations
with the trained FFNO3D networks, synthesizes Stokes I spectra for several spectral
regions at once, and, in inversion mode, fits the atmosphere to observed spectra
with a spatially coupled, bounded L-BFGS solver.

The whole volume is treated as one problem: columns are coupled through the FFNO
Fourier layers, the spatial PSF and horizontal regularization, so the inversion is
not a set of independent 1D fits.

**First run?** Follow the [starter guide](../examples/inversion_run/START_HERE.md).
It walks through the run directory, input files, Olivia submission and outputs.
This README is the reference for everything the guide leaves out.

## Contents

- [What one evaluation does](#what-one-evaluation-does)
- [Status](#status)
- [Run contract: two inputs, two outputs](#run-contract-two-inputs-two-outputs)
- [Native vertical coordinates](#native-vertical-coordinates)
- [Configuration reference](#configuration-reference)
- [The model factory](#the-model-factory)
- [Running](#running)
- [Physics and numerics](#physics-and-numerics)
- [Parallel runtime](#parallel-runtime)
- [Package layout](#package-layout)
- [Tests and validation](#tests-and-validation)
- [Design documents and reports](#design-documents-and-reports)
- [Known limitations](#known-limitations)

## What one evaluation does

Every forward evaluation, and every objective evaluation inside the inversion,
runs the same phases in the same order on every MPI rank:

```text
control maps (inversion only)
   │  node values in depth (STiC cubic Hermite) on each rank's tile, or A_start + corrections
   ▼
equilibrium                 Pgas, rho, ne, z (or log10 tau500) and chi500: HSEMHS from T (and B), or a given atmosphere (forward only)
   ▼
population mesh             columns mapped onto a training-like height mesh, extended above (TR + corona) and below
   ▼
FFNO3D populations          persistent FSDP or batched AD service, one model per species
   ▼
mixed synthesis             FFNO NLTE lines + Kurucz LTE lines + continuum, per region, on the vertical columns (normal view)
   ▼
inclined views ([[views]])  state and populations sampled along slanted rays from the vertical columns; Doppler n·v
   ▼
observation model           Gaussian spectral/spatial PSF on the full grid, or camera datasets ([[datasets]])
   ▼
objective (inversion only)  weighted chi-square + vertical/horizontal regularization
```

One-rank development runs and multi-rank production runs use the same
`HybridForwardModel` and `forward!` code path.

## Status

| Area | State |
| --- | --- |
| Forward synthesis (`mode = "forward"`) | Production. Native log10 tau500, native log10 column mass or native z atmospheres. |
| Inversion (`mode = "inversion"`) | Bounded L-BFGS with matrix-free gradients, or globally coupled analytic LM (dense for small problems, matrix-free Krylov for full maps). L-BFGS supports: STiC-style node model (node values, cubic Hermite in depth), ε-active set, history reset on a failed line search, patience-based stagnation stops, an optional (or adaptive) diagonal Gauss-Newton preconditioner, soft stops, checkpoints and restart across topologies. Tested on FALC (RH Hα and Ca II 8542; [report](docs/reports/falc-inversion-experiments/README.md)) and on Bifrost en024048 385. |
| Equilibrium | HSEMHS column HSE (`column-hse-ltau`, `column-hse-logm`, `column-hse-z`). MHS Poisson modes (`model = "mhs"`) are rejected until HSEMHS-integration Phase 4. |
| Populations | FFNO3D through the persistent FSDP GPU service (H and Ca II, 6 levels each in the example factory; at least two GPU ranks), or on small GPUs or CPUs the [batched service](#batched-forward-service-small-gpus); on an [adaptive height mesh](#the-adaptive-mesh) by default. |
| Gradient | Matrix-free adjoint, including the HSEMHS equilibrium adjoint (cost independent of the number of controls). |
| Spectral lines | FFNO: any line of the H and Ca II atoms, found from the region (Lyman, Balmer, Paschen and Brackett lines up to n = 5; Ca II H, K and the infrared triplet). Validated for H alpha and Ca II 8542 only. LTE: any Kurucz line list. |
| Views | The normal view (μ = 1) always; inclined views (`[[views]]`, μ < 1) sampled along rays from the vertical columns, all native coordinates, forward and inversion ([Views](#views)). Spherical views (`geometry = "spherical"`): the box on the curved Sun, one ray per detector subpixel from a real observer, disc centre to the limb, forward and inversion ([Spherical views](#spherical-views)). |
| Stokes / redistribution | Stokes I, non-PRD (Release 1). The type boundaries for PRD and full Stokes exist (ADR-004) but are not implemented. |
| Clusters | Olivia (Slurm `accel` partition, NVIDIA GPUs), or [Hyades CPU MPI with Eagle7 batched GPUs](docs/hyades-batched-lm.md) for forward synthesis and inversion; any MPI machine for CPU tests. |

The legacy native force-balance (HE3D/MHS) backend has been removed. HSEMHS is the
only equilibrium backend (ADR-012).

## Run contract: two inputs, two outputs

A run has exactly two scientific inputs and two scientific outputs (ADR-006). The
TOML file only configures paths and options; it is not a scientific input. The model
factory supplies checkpoints and atom data; it is not a scientific input either.

| | File | Used in |
| --- | --- | --- |
| Input 1 | initial atmosphere (`[inputs] initial_atmosphere_file`) | forward and inversion |
| Input 2 | observations (`[inputs] observation_file`) | inversion only |
| Output 1 | synthesis (`[outputs] synthesis_file`) | both |
| Output 2 | atmosphere (`[outputs] atmosphere_file`) | both |

Output files are overwritten. Use a new run directory or new output names per
experiment.

### Initial atmosphere (HDF5)

| Dataset | Shape | Units | Notes |
| --- | --- | --- | --- |
| `logtau_500` | `(z)` | log10 tau at 500 nm | log-tau runs only; strictly monotonic |
| `log10m` | `(z)` | log10 kg m⁻², or g cm⁻² with a `units` attribute | log-m runs only; strictly monotonic |
| `z_m` | `(z)` | m, positive upward | z runs only; either order |
| `x_m`, `y_m` | `(x)`, `(y)` | m | required for z runs, optional for log tau; uniform and increasing |
| `temperature` | `(time,z,y,x)` or `(z,y,x)` | K | required |
| `vx`, `vy`, `vz` | as temperature | m/s | all three required |
| `vturb` | as temperature | m/s | optional; zero when not mapped |
| `Bx`, `By`, `Bz` | as temperature | T | optional, all three or none; absent means B = 0 |
| `ne` | as temperature | m⁻³ | optional, forward only |
| `rho` | as temperature | kg m⁻³ | optional, forward only |
| `pgas` | as temperature | Pa | optional, forward only |
| `hydrogen_populations` | `(level,z,y,x)`, optionally with time first | m⁻³ | optional, forward only; the last level is the protons |

Dataset names are configurable in `[atmosphere.datasets]`. Set
`[atmosphere] storage_order = "python"` for files written by NumPy/h5py or C, so
row-major dimensions are reversed on read; use `"julia"` (the default) for
HDF5.jl files. `[inputs] time_index` (1-based) selects the snapshot.

Inputs may be stored bottom-first or top-first. They are reversed once on read so
that inside the package index `k = 1` is always the top of the atmosphere.

In an inversion, and in a forward run given none of the optional thermodynamic fields, pressure, density and electron
density are reconstructed by HSEMHS. Given any of them, a forward run uses them instead: see
[A given atmosphere](#a-given-atmosphere-nₑ-ρ-p-and-hydrogen-populations-any-axis). A starting atmosphere must already satisfy
the physical bounds configured for the controls.

[`../scripts/build_input_ltau.py`](../scripts/build_input_ltau.py) builds a native
log-tau input from a Bifrost snapshot. It writes `log10tau500`, `temperature`,
`velocity_{x,y,z}` and `B_{x,y,z}` in Python order, so map those names in
`[atmosphere.datasets]` and check that the units match the table above.
[`../scripts/build_input_logm.py`](../scripts/build_input_logm.py) does the same for a
native log column-mass input, with `log10m` in place of `log10tau500`.

### Observations (HDF5, inversion only)

| Dataset | Shape | Notes |
| --- | --- | --- |
| `intensity` | `(time,Stokes,wavelength,y,x)` or without time | same wavelength grid as the configured regions |
| `sigma` | as `intensity` | strictly positive |
| `wavelength_weights` | `(wavelength,Stokes)`, optionally with time | zero excludes a wavelength or Stokes component |
| `spatial_weights` | `(y,x)`, optionally with time | zero excludes a pixel |

Names are configurable in `[observation.datasets]`. The observation grid must match
the atmosphere's spatial grid. Nothing is interpolated.

### Synthesis output

| Dataset / attribute | Content |
| --- | --- |
| `intensity` | `(time,Stokes,wavelength,y,x)` after the configured PSF |
| `wavelength_m` | concatenated region wavelengths (m), in the frame of `[outputs] wavelength_frame` |
| `objective_total`, `objective_data`, `objective_regularization` | inversion only |
| `views/<name>/` | each inclined view: `intensity`, `normalization`, `wavelength_m`, `x_m`, `y_m` (ray origins at z = 0), `view_*` attributes ([Views](#views)) |
| `datasets/<name>/` | each camera dataset's image cube and metadata |
| `execution_mode`, `axis_order`, `wavelength_frame`, `provenance_toml` | attributes |
| `normal_view_written` (0/1), `views` (comma-separated names) | attributes |

`intensity`, `normalization` and `wavelength_m` at the root are the normal view's, written when the run uses it or
`[outputs] normal_view = true`.

### Atmosphere output

| Dataset / attribute | Content |
| --- | --- |
| `logtau_500` or `z_m`, `x_m`, `y_m` | native axes |
| `temperature`, `vx`, `vy`, `vz`, `vturb`, `Bx`, `By`, `Bz` | recovered (or input) fields, `(time,z,y,x)` |
| `pgas`, `rho`, `ne`, `z`, `logtau500`, `chi500` | equilibrium or given atmosphere, `(time,z,y,x)` |
| `column_mass` | runs with a given atmosphere only, kg m⁻², `(time,z,y,x)` |
| `populations/<species>` | FFNO populations, `(level,z,y,x)`, m⁻³ |
| `views/<name>/` | each inclined view along its rays: `z_m` (ray mesh), `x_m`, `y_m`, temperature, vx, vy, vz, vturb, pgas, rho, ne, B, `h_*`, populations |
| `vertical_coordinate`, `vertical_unit`, `vertical_order = "top_first"` | attributes |
| `normal_view_written` (0/1) | attribute: whether the root fields (the normal view) were written |
| `execution_mode`, `solver_termination`, `provenance_toml` | attributes |

`provenance_toml` records the configuration hash, parallel topology, equilibrium
mode and final status, EOS provenance, and the control mapping.

## Native vertical coordinates

`[atmosphere] vertical_coordinate` chooses the native grid. Everything else follows
from it:

| | `"log10tau500"` | `"log10m"` | `"z"` |
| --- | --- | --- | --- |
| Example configs | `forward.toml`, `inversion.toml` | `forward_logm.toml` | `forward_z.toml`, `inversion_z.toml` |
| Vertical dataset | `logtau500` | `log10m`: m in kg m⁻², or g cm⁻² with a `units` attribute | `z_m`, plus `x_m` and `y_m` |
| HSEMHS mode | `column-hse-ltau`: heights derived per column | `column-hse-logm`: heights and log10 tau500 derived per column | `column-hse-z`: log10 tau500 derived per column |
| Pressure boundary | HSEMHS tau-hydrostatic top closure (`[equilibrium.column_ltau]`) | P = g m (`[equilibrium.column_logm]`) | `[equilibrium.column_z] anchor`, `P_ref_pa` |
| FFNO populations | on the `[population.mesh]` height mesh, then interpolated back, unless `enabled = false` | as log tau | as log tau |
| Formal solution | optical depth integrated on the native log tau500 grid using chi500 | optical depth integrated on the native log m grid using rho, dτ = (χ/ρ) dm | optical depth integrated in geometric height |
| Above and below the column | on the mesh: corona above, hydrostatic extension below ([Population mesh](#population-mesh)) | as log tau | as log tau |
| Control nodes | `log_tau_nodes` | `log_m_nodes` | `z_nodes_m` |
| Regularization length | `length_scale_dex` (default 1) | `length_scale_dex` (default 1) | `length_scale_m` (default 1e5 m = 100 km) |

A native height axis is never treated as log tau, and a column-dependent derived log
tau is never collapsed into one shared vector.

On a log m grid the axis is the vertical column mass, one column per pixel, as on a log tau
grid. Both `z` and `logtau500` are written as derived fields, and the axis is written as
`log10m` [dex of kg m⁻²].

Without any given thermodynamics the axis sets the pressure, P = g m, and ρ comes from the EOS. With them, see below.

### A given atmosphere: nₑ, ρ, P and hydrogen populations, any axis

In forward synthesis, `datasets.ne` (m⁻³), `datasets.rho` (kg m⁻³), `datasets.pgas` (Pa) and `datasets.hydrogen_populations` (m⁻³, file axes
`(level,z,y,x)` optionally preceded by time, the last level the protons) are accepted in any combination, on any of the three axes. **If any of them is given,
HSEMHS is not used.** It solves only when none is given, and always in an inversion. `[equilibrium]` is then optional and its column sections are ignored.

A given field is never replaced. What is missing is found in this order, with Wittmann's composition, as in RH (`MULTIatmos`, `convertScales`):

| Missing | Comes from |
| --- | --- |
| ρ | the populations, n_H = Σ n, ρ = (mass per H) n_H; else, with nₑ and P, (mass per H)(P/kT − nₑ)/Σ abundances; else the EOS at (T, P) |
| P | (n_H Σ abundances + nₑ) k T when nₑ and n_H are known, n_H from the populations or ρ; else the P at which the EOS gives the given nₑ or ρ |
| nₑ | the EOS at (T, P) |
| neutral H, protons | the EOS at (T, P) |
| χ₅₀₀ | Muspel's continuum at 500 nm from T, nₑ, neutral H and protons |

nₑ is never derived from P and ρ by subtraction: in the photosphere it is a small difference of large numbers. The EOS here is the Wittmann library used by synthesis,
and it is LTE, so what it supplies can be far from a model's real values where the model is not in LTE. For a simulation's own thermodynamics, give
`ne`, `rho` and `pgas` together: the FFNO then receives its T, v, nₑ and ρ unchanged. Fields given together need not agree, and each is used as given; a difference above
0.3 dex between the given ρ or P and the value the other given fields imply is logged, as it usually means a mistake in the input.

The geometry follows from ρ and χ₅₀₀:

- Log m axis: dz = −2 Δm/(ρₖ₋₁+ρₖ), τ₁ = (χ₅₀₀/ρ) m, dτ = χ₅₀₀ |dz|.
- Log τ axis: dz = −2 Δτ/(χ₅₀₀ₖ₋₁+χ₅₀₀ₖ). The axis must fit the atmosphere as given: take it from a z run with the same input, otherwise the heights are wrong.
- Height axis: the axis itself, τ₁ = χ₅₀₀ |Δz|/2, 0 if that exceeds 1.
- On the mass and τ axes every column has z(τ = 1) = 0 (RH's rule, column by column, not HSEMHS's mean over the cube). Those columns are therefore not aligned with
  each other by pressure.

These runs also write `column_mass` [kg m⁻²] to the atmosphere output, as in RH: P₁/g at the top and dm = (ρₖ₋₁+ρₖ)/2 · |dz| below it. On a
log m axis it is the axis.

The continuum and neutral H in the broadening of FFNO and Kurucz lines use the given hydrogen when there is any, and Stark broadening uses nₑ. FFNO still predicts the line
populations, and the lower-level populations of Kurucz LTE lines still come from Wittmann at (T, P). The population mesh's corona and deep extension use the HSEMHS EOS
table: set `[equilibrium] eos_table_file`, or `[population.mesh] enabled = false`.

### An IRIS/MURaM FITS atmosphere

In forward synthesis, `[atmosphere] atmos_model_format = "iris"` with `atmos_directory = "..."` reads one snapshot's FITS cubes, `<code>_<run>_<quantity>_<snap>.fits`, instead of
`[inputs] initial_atmosphere_file` and `[atmosphere.datasets]`. The quantities are `lgtg`, `ux`, `uy`, `uz`, `lgr` and `lgp`, with heights in the `z-coordinate` extension and units from the
headers. It is read as `scripts/convert_iris_sim_fits_to_ffno_hdf5.py` reads it: index 1 is the top, and (x, y) of the file becomes (x, reversed y) with `uy` kept as it is, so results line up with
that script's predictions. It is a given atmosphere on a native z grid, with ρ and P as given and nₑ from the EOS at (T, P), so HSEMHS isn't used. The horizontal spacing comes
from the headers, and `[grid]`, if set, must agree. The population mesh needs `[equilibrium] eos_table_file`, and it gives the FFNO only the mesh's heights.
Cells colder than `[atmosphere] temperature_floor_k` (3250 K by default, as the script; 0 keeps the file's temperatures) are raised to it, and only the temperature changes. `storage_order` and `[atmosphere.datasets]` are ignored. The script's resampling is not applied: this runs on the cubes' own grid.

### A MULTI3D atmosphere

In forward synthesis, `[atmosphere] atmos_model_format = "multi3d"` with `atmos_directory = "..."` reads the snapshot directory of a MULTI3D run, with its `mesh` and `atm3d`, instead of
`[inputs] initial_atmosphere_file` and `[atmosphere.datasets]`. `atm3d` holds nₑ [cm⁻³], T [K], vx, vy, vz [km s⁻¹] and ρ [g cm⁻³], Float32 in Fortran order (x, y, z). When its size shows six more
fields, those are the hydrogen populations [cm⁻³], the last the protons, and they are used as well. Index 1 is the top, and (x, y) and the velocities stay as they are in the file, so results
line up with MULTI3D's own outputs for the snapshot and with the predictions of `ffno/pipeline.py`, with no y flip, unlike the IRIS route. In most snapshots the mesh's y falls with the index; only the size of its spacing is used, as in `ffno/pipeline.py`. It is a given atmosphere on a native z grid, so HSEMHS isn't used: P follows
from nₑ and ρ or the populations. Heights and the horizontal spacing come from `mesh`, and `[grid]`, if set, must agree. The population mesh needs `[equilibrium] eos_table_file`, and it gives the FFNO only the mesh's heights.
The file's temperatures are kept unless `[atmosphere] temperature_floor_k` asks for a floor, and only the temperature then changes. `storage_order` and `[atmosphere.datasets]` are ignored.
Positive `vz` is upward, the default of `vz_positive`.

## Configuration reference

The checked-in configs in [`../examples/inversion_run`](../examples/inversion_run)
are commented and complete. `scripts/dry_run.jl` prints the parsed configuration.
Unknown keys in `[equilibrium]` and its subsections are errors. With a given atmosphere, `[equilibrium]` is optional and its column sections are ignored.

### Top level, `[inputs]`, `[outputs]`

| Key | Meaning |
| --- | --- |
| `mode` | `"inversion"` (default) or `"forward"`. `[solver] max_iterations = 0` also selects forward. |
| `[inputs] initial_atmosphere_file`, `observation_file`, `time_index` | input paths (relative to the run directory) and 1-based snapshot |
| `[inputs] initial_controls_checkpoint` | LM only: a fresh run takes its start controls from this LM checkpoint (another run's), not from sampling the initial atmosphere. Only the accepted control values are used; damping, step radius and history start afresh. The initial atmosphere still sets the grid, and its control layout and reference must match the checkpoint's (the run that wrote it must have used the same initial atmosphere and controls). Ignored, with a log line, when the run resumes its own checkpoint. A follow-on job can point it at a running job's checkpoint and depend on that job: the checkpoint is written after every accepted iteration, so it holds the latest state even if that job stops without writing its outputs |
| `[outputs] synthesis_file`, `atmosphere_file` | output paths |
| `[outputs] normal_view` | `true` writes the normal view (μ = 1) at the root of both files even when only inclined views are needed; `false` is an error when the run uses the normal view. Default: written when used ([Views](#views)) |
| `[outputs] wavelength_frame` | `"air"` (default) or `"vacuum"`: the frame of the written `wavelength_m`, recorded in the file attribute `wavelength_frame`. A label only: `[[regions]] start_angstrom` stays air and synthesis runs on the vacuum grid in either frame |
| `[outputs] intensity_units` | `"si"` (J s⁻¹ m⁻² Hz⁻¹ sr⁻¹, RH's; default) or `"cgs"` (erg s⁻¹ cm⁻² Hz⁻¹ sr⁻¹, STiC's): the per-frequency unit (I_ν = I_λ λ²/c, vacuum λ) of the written synthesis and of the observation file's `intensity` and `sigma`, before the region `normalization` divides them. A written synthesis can be read back as an observation. The file records it in the `units` attribute of `intensity` and the divisor per wavelength in `normalization` |

### `[atmosphere]`

`vertical_coordinate`, `storage_order` and the `[atmosphere.datasets]` name map
(`logtau500` or `z_m`, `x_m`, `y_m`, `temperature`, `vx`, `vy`, `vz`, optional
`vturb`, `Bx`, `By`, `Bz`). There is no top-pressure or top-density option: configs
that still contain `pressure_top_pa` or `pressure_top_dataset` are rejected.

Optional `ne` (m⁻³), `rho` (kg m⁻³), `pgas` (Pa) and `hydrogen_populations` datasets in `[atmosphere.datasets]` are taken as the truth, **in forward synthesis only**: an inversion
always takes them from the EOS, and `load_config` refuses them there. The routes are in the table under
[A given atmosphere](#a-given-atmosphere-nₑ-ρ-p-and-hydrogen-populations-any-axis). See also [Equilibrium](#equilibrium).

`vz_positive` says what a positive `vz` means in the input files. `"up"` (default) is the code's own sign, as in the
Bifrost/MULTI3D files the FFNO was trained on (rising hot granules have positive `vz`). `"down"` negates `vz` on input
and on output (attribute `vz_positive`) and mirrors `vz` control bounds. Only that sign changes: z is positive upward
and τ increases downward in every run, and `vx`, `vy`, B, the grid, the `[[views]]` azimuths, observations and `vlos`
are untouched. Positive line-of-sight velocity (toward the observer) is a blue shift in every line model. Top-first or
bottom-first storage of the arrays needs no setting and no sign change.

### `[equilibrium]`

| Key | Meaning |
| --- | --- |
| `backend` | must be `"HSEMHS"` |
| `model` | `"column_hse"`; `"mhs"` is reserved for Phase 4 |
| `gravity_m_s2` | surface gravity (default 274.0) |
| `eos_table_file` | HSEMHS EOS table, e.g. a link to `HSEMHS/cache/eos_table_fullz.h5` |
| `eos_model` | `"lte"` (default, Wittmann) or `"nlte"` (HSEMHS's experimental `eos.model`: the hydrogen ionization of the Bifrost hion runs); `eos_table_file` must be a table of that model, e.g. `HSEMHS/cache/eos_table_nlte.h5` for `"nlte"`. It sets the equilibrium's P, ρ, nₑ and χ₅₀₀, so the FFNO inputs and the τ scale, and the population mesh's extensions. In synthesis (`build_synthesis_setup(...; nlte_hydrogen=synthesis_hydrogen(equilibrium))`, which an NLTE config requires) the continuum's hydrogen and neutral H in line broadening come from the table's n_HI and n_p, used with the equilibrium's nₑ, and the Kurucz LTE lines put the metals in LTE at that nₑ (`witt_kurucz_populations_given_ne`; rebuild the Wittmann library). The adjoints differentiate these through (T, P, nₑ) as they do Wittmann's. A given atmosphere (e.g. IRIS/MURaM T, P, ρ) takes what it leaves out, nₑ and the hydrogen, from the same NLTE EOS, kept in `h_neutral`/`h_proton` for the synthesis. Outside the table (e.g. a corona above its top temperature) the EOS is the model the table was built from (`WittBifrostEOS.table_model`, from its metadata with checksums), through the run's Wittmann library. `"lte"` leaves every result bit-for-bit as before |
| `on_nonconvergence` | `"reject_trial"` (an inversion trial is rejected) or `"abort"` |
| `[equilibrium.column_ltau] align`, `[equilibrium.column_logm] align` | `"ptot"` (P + B²/2μ₀ equal at one height) or `"none"` |
| `[equilibrium.column_ltau] align_reference`, `[equilibrium.column_logm] align_reference` | with `align = "ptot"`, the total pressure the columns are aligned on: `"initial"` (default) fixes it at the median bottom total pressure of the initial atmosphere's equilibrium (in `prepare_equilibrium`, the same on a restart; recorded in the provenance), `"median"` takes the median of each reconstruction (HSEMHS's default), a number is ln of the pressure in Pa. The median of many columns is not differentiable at the scale of a solver step and its derivative is taken as the middle column's, so with `"median"` the height derivatives, and everything computed from the heights, are wrong on a large map (93% in every column on 252² for 1 K steps; the LM steps of job 3342798 gained 0.1–0.6% of their predicted reduction) |
| `[equilibrium.column_z]` | `anchor` (`bottom`, `top`, `height`), `P_ref_pa` (required), `z_ref_m`, `tau_top` (`exp_tail`, `half_cell`, `zero`), and the HSEMHS integrator options `n_sub`, `adapt`, `rk_tol`, `n_sub_max`, `H_max_m` |

These options use HSEMHS's names, defaults and semantics. HSEMHS is the authority
on the pressure boundary, and the boundary is not an inversion control.
`prepare_equilibrium` checks that the EOS table was built with the same partition
functions and abundances as the Wittmann library used by synthesis.

### `[grid]`

`dx_m`, `dy_m`: horizontal spacing in metres. With explicit `x_m`/`y_m` datasets
they are optional, and must agree with the axes to 1e-9 when given. `dx_m` and `dy_m`
may differ; with camera datasets neither may be coarser than the finest camera pixel.

### `[[regions]]` and `[[regions.sources]]`

Each `[[regions]]` table is one spectral window, synthesized simultaneously with the
others:

| Key | Meaning |
| --- | --- |
| `start_angstrom`, `step_angstrom`, `count` | uniform air-wavelength grid (Å), whatever `[outputs] wavelength_frame` writes |
| `normalization` | positive number: the observation file and the written synthesis both hold `[outputs] intensity_units` divided by it, for every Stokes parameter (1: plain SI or cgs). Overlapping regions must state the same value |
| `psf_type`, `psf_file` | `"none"`, `"fpi"` or `"file"`; a file is required unless `none` (see [Known limitations](#known-limitations)) |

Each region has one or more sources:

| `mode` | Keys | Meaning |
| --- | --- | --- |
| `"ffno"` | none | NLTE lines from FFNO populations through Muspel: every line of the factory's `ATOM_FILES` centred in the region |
| `"kurucz_lte"` | `linelist_file` | LTE lines from a Kurucz list, Wittmann EOS |

An FFNO source names no line. `ffno_region_lines` reads the atom files and takes every bound-bound transition whose
centre lies on the region's grid, within 20 × 2.5 km/s of its ends; its two population levels are the atom's levels
by increasing energy, which is the FFNO's level order. Preflight and production both choose through it, and preflight prints
what it found. A region with both Ca II H and K synthesizes both. A region with no line centre, such as a far wing alone,
is an error that lists the available lines. Below 200 nm the grid is in vacuum, as `_air_to_vacuum_nm` treats it. `species` and `line` keys in
older configs are ignored with a warning.

Resonance lines (lower level the lowest of the ion: Lyman lines, Ca II H and K) need PRD, which is not implemented,
so their core and near wings are not trustworthy; preflight marks them. Only H alpha and Ca II 8542 have been compared
with RH or MULTI3D; the other lines use the same populations without such a comparison.

Sources in one region share a single formal solution, so blends are synthesized
together: Kurucz lines inside an FFNO line's window (Fe I 656.92 nm next to H alpha,
Si I 853.62 nm next to Ca II 854.2 nm) add their opacity and emissivity to the FFNO
line's. Every model writes emissivity in one unit (kW m⁻³ sr⁻¹ nm⁻¹, Muspel's), so the
synthesized intensity is in kW m⁻² sr⁻¹ nm⁻¹ before the output conversion. Every region
has one continuum, which does not depend on the order of the sources: Muspel's with hydrogen from
the EOS, which reads no FFNO populations. A Kurucz line of the FFNO
transition's own ion within 0.1 nm of it (H alpha, Ca II 854.2 nm in a full Kurucz list)
is dropped and logged, so the FFNO line is not added a second time in LTE. A region
with only LTE sources does not call FFNO.

K94 damping constants of zero mean "not given", as in RH: radiative damping becomes
A_ul and Stark broadening is off. Van der Waals broadening of a Kurucz line is, in
this order (`KuruczLine.vdw_recipe`):

1. ABO (Anstee, Barklem & O'Mara) with σ and α given in the γ_vdW field as σ.α
   (a value ≥ 20: σ in a₀² is the integer part, α the fraction; RH's convention);
2. ABO from RH's tables (`data/barklem`, s-p, p-d and d-f) for a neutral atom whose
   level labels give the valence-electron orbitals (RH reads them the same way);
3. the list's log γ_vdW when non-zero;
4. Unsöld (γ = C T^0.3 n_H, collisions with H and He).

ABO gives γ = C(σ, α) T^((1−α)/2) n_H, as RH computes it. RH itself puts Unsöld
before the list's γ_vdW; here a value in the list is used.

FFNO atom lines (Muspel atom files) take the same theory through a
`{type: VanderWaals_ABO}` broadening entry. With `σ` and `α` (numbers or
`{value: ...}`) they are used as given, as in RH's `ABO_EXPL`. Without them they come
from the tables for a neutral atom whose level labels give s-p, p-d or d-f, as in RH's
`BARKLEM`; otherwise the entry falls back to Unsöld with a warning. As in RH, each ABO
entry adds Unsöld broadening by helium. Ca II and H I lines are outside the tables, so
for them σ and α must be given or Unsöld is used.

### `[population.mesh]`

| Key | Default | Meaning |
| --- | --- | --- |
| `enabled` | true | predict the FFNO populations on the mesh, on every axis and in both modes; `false` feeds the FFNO the native grid (forward runs only) |
| `refinement` | forward: `"adaptive"` (`"fixed"` when `heights_m` is given); inversion: `"fixed"` | `adaptive`: the mesh is built for each atmosphere ([below](#the-adaptive-mesh)), forward runs only; `fixed`: the generated mesh, or `heights_m` |
| `bottom_m`, `top_m` | −1 Mm, 14 Mm | mesh limits |
| `extend` | true | adaptive: from `bottom_m` to `top_m`; `false`: only between the columns' own lowest and highest point (no corona or deep extension) |
| `lnT_step`, `log_ne_step`, `log_rho_step`, `velocity_step_m_s` | 0.05, 0.1, 0.1, 1000 | adaptive: largest change per mesh step of ln T, log10 nₑ, log10 ρ and each velocity component |
| `min_spacing_m`, `max_spacing_m`, `growth` | 10 km, 200 km (fixed: 100 km), 1.2 | adaptive: spacing limits, and the largest ratio of neighbouring steps |
| `heights_m` | – | an explicit mesh [m], top first (fixed) |
| `spacing_m`, `uniform_top_m` | 20 km, 4.5 Mm | fixed: uniform spacing up to this height |
| `stretch` | 1.01 | fixed: spacing above it grows by this factor per point, up to `max_spacing_m` |
| `nabla` | 0.13 | d ln T / d ln P of the extension below a column's bottom |
| `corona_temperature_k` | 1 MK | temperature of the corona above a column's top; 0 holds the top values instead |
| `corona_transition_m` | 240 km | height over which the corona reaches that temperature |
| `interpolation` | `"linear"` | column <-> mesh inside the column: `"linear"`, or `"cubic"` (natural cubic splines in z of ln T, v, log nₑ, log ρ and back of ln n). Linear has a kink in the objective wherever a column point crosses a mesh height, where L-BFGS can stall; cubic is smooth |

**An inversion runs the FFNO only on a fixed mesh**: `load_config` refuses `enabled = false` and `refinement = "adaptive"`
when the run is an inversion, and `"fixed"` is the default there; use it with `interpolation = "cubic"`. On the fixed mesh
every column has the same heights and the heights are no control, so the FFNO VJP is asked without a height cotangent
(`VJP ... FIXED_HEIGHTS`) and the height operator keeps one shared quadrature. Asking for the height cotangent builds
per-column Fourier weights, about three times the GPU memory (Olivia job 3239365 ran out of its 95 GB per GPU that way).
The adaptive mesh is rebuilt from every trial atmosphere, so the objective jumps between iterations and the gradient (which
holds the mesh fixed) disagrees with finite differences (cosine 0.20 on FALC, against 0.999997 on the fixed mesh); linear
interpolation leaves kinks where L-BFGS stalls (found on FALC at mesh point 397 ↔ column point 63). The adaptive mesh
remains the default for forward runs, and forward runs may also switch the mesh off.

The defaults lie inside the range of the training grids. See [Population mesh](#population-mesh). `PopulationMeshConfig()` called
directly in Julia still builds the fixed mesh; only configurations read from TOML default to the adaptive one.

### `[population.given]` (forward only)

Populations read from files instead of predicted, for testing the synthesis and the rest of the code on populations known to be right, such as
MULTI3D's. Species not listed still come from the FFNO; when every species is listed, no GPU service starts.

```toml
[population.given]
format = "multi3d"          # MULTI3D out_pop; or "hdf5"
orientation = "auto"        # or identity, flip_x, flip_y, rotate_180, transpose, transpose_flip_x, transpose_flip_y, transpose_rotate_180
# tau500 = ".../tau500"     # default: MULTI3D's tau500 beside the first file, or in its directory's parent
# min_correlation = 0.5     # auto: the least correlation the chosen orientation may have

[population.given.files]
H = "/.../bifrost_data/cbh24/s0957/H/out_pop"
CA = "/.../bifrost_data/cbh24/s0957/CA/out_pop"
```

| Key | Default | Meaning |
| --- | --- | --- |
| `format` | `"multi3d"` | `"multi3d"`: `out_pop`, Float32 Fortran (x, y, z, level), top first, the NLTE levels [cm⁻³] first, what follows not read; the grid is `multi3d.input`'s beside the file, else the atmosphere's. `"hdf5"`: `populations/<species>` of a forward run's atmosphere output, (level, z, y, x) [m⁻³], checked with its `logtau500` |
| `files` | required | one file per species, by the model factory's species names; relative paths are taken from the configuration's directory |
| `orientation` | `"auto"` | how the file's columns map onto the atmosphere's: `auto` finds it from tau500; a named one is used as given, with a warning if another correlates better |
| `tau500` | beside the file | MULTI3D's tau500 cube (Float32 or Float64, (x, y, z)) for the orientation check |
| `min_correlation` | 0.5 | `auto` refuses unless the best orientation reaches this and leads the next by 0.1 |

The populations must be on the atmosphere's own grid: the same levels (a MULTI3D file needs a height axis, and a `mesh` beside it or in its parent
must have the atmosphere's heights) and the same columns, perhaps rotated or mirrored. Before anything starts, rank 0 checks each file's size
against its grid and the species' level count, then picks the orientation: at the level where the median tau500 is closest to 1 it correlates
log10 tau500 with the atmosphere's temperature under every rotation and mirror the grid shape allows (at a fixed height tau500 grows with the
temperature, through H⁻). A tau500 that falls with the index means the file is bottom first, and its levels are reversed. It then reads the
populations, refuses any that are not finite or negative, and prints every finding as `GIVEN_POPULATIONS ...` lines, which the outputs'
`provenance_toml` keeps under `given_populations`. Given populations skip the population mesh and `[physics] ffno_population_limit` and
`ffno_no_inversion`. The factory must build its populations with `launch_fsdp_population_models`, which hands them over; a run whose factory
does not is refused.

`scripts/preflight_given_populations.jl CONFIG.toml MODEL_FACTORY.jl` runs the checks alone, with `--read` also reading the populations.

### Views

The atmosphere input is always vertical columns on its native axis (log10 tau500, log10 m or z). A `[view]` table is
an error, and so is an input file tagged with `view_mu` ≠ 1. Every spectrum is a view:

- **The normal view** (μ = 1, named `"normal"`) is always computed, directly on the vertical columns: the vertical
  synthesis, bit for bit.
- **Inclined views** are listed in `[[views]]`: `name`, `mu` (cos θ, 0 < μ < 1), `azimuth_deg` (φ from +x toward +y,
  default 0) and `geometry` (default `"inclined"`). Each is synthesized along slanted rays sampled from the vertical
  columns, on the ray height mesh `[camera_rays] z_m` (top first) or, by default, the native z axis or the mean
  equilibrium height of each native level. The Doppler shift uses n·v.

```toml
[[views]]
name = "earth"
mu = 0.8
azimuth_deg = 0.0
```

`[[views]]` works with `[[regions]]` or `[[lines]]`, with or without `[[datasets]]`. A dataset may name `"normal"` or
any listed view. Without datasets an inversion fits the observation file on the model grid, with
`[observation.gaussian_psf]`: that is the normal view's observation. Listed views are then computed for the outputs
only, and derivatives skip every view no dataset sees. Camera datasets: [`docs/multi-view-observations`](docs/multi-view-observations/README.md).

The grid cells need not be square: no camera pixel may be finer than the larger of `dx_m` and `dy_m` (for 30 × 60 km
pixels a 30 × 30 km grid, or finer). A finer grid is fine (use a PSF), and χ² is computed on the detector grid only. `vlos` controls equal `vz` and are rejected with
camera datasets: use `vx`, `vy`, `vz`.

Outputs ([Synthesis output](#synthesis-output), [Atmosphere output](#atmosphere-output)):

- The normal view is written at the root of both files when the calculation uses it (no inclined views, a dataset on
  `"normal"`, or an inversion of the observation file), or when `[outputs] normal_view = true`. `normal_view = false`
  in a run that uses the normal view is an error.
- Each inclined view is written to `views/<name>/` of the synthesis file (`intensity`, `normalization`, `wavelength_m`,
  and `x_m`, `y_m`: the ray origins at z = 0, with `view_*` attributes) and of the atmosphere file (`z_m`, the ray mesh,
  and temperature, vx, vy, vz, vturb, pgas, rho, ne, B, `h_*` and populations on it).
- Camera datasets are written to `datasets/<name>/` of the synthesis file.
- Both files carry the attribute `normal_view_written` (0 or 1); the synthesis file also carries `views`, the
  comma-separated view names.

### Spherical views

`geometry = "spherical"` places the atmosphere on the Sun and looks at it from an observer, as a camera does. FFNO,
HSE/MHS and the populations are unchanged (vertical columns); only the views' formal solution follows the geometry.
Design, decisions and validation: [`docs/spherical-geometry`](docs/spherical-geometry/implementation.md). Example:
[`configs/example_spherical_views.toml`](configs/example_spherical_views.toml) (μ = 0.5 beside its Cartesian view).

- **The box** (`[spherical.box]`): its centre in HGS (`center_hgs_deg`) or HPC (`center_hpc_arcsec` with
  `center_view`), x toward heliographic west turned by `rotation_deg`; dx and dy at z = 0, R = 695 700 km. Columns are
  radial and a height is a shell r = R + z, up to the mesh top. An initial atmosphere file written by a spherical run
  records its box (group `spherical_box`); snapshots need the TOML box.
- **A spherical view** (`[[views]]`, `geometry = "spherical"`): the observer `observer_hgs` (`lon_deg`, `lat_deg`,
  `distance_au` or `distance_m`), or `HGLN_OBS`, `HGLT_OBS`, `DSUN_OBS` in the datasets' FITS headers (Carrington
  headers: `tools/observer.py`). μ and azimuth follow from the geometry and vary over the field.
- **Its datasets**: the pointing is a FITS WCS (`spatial.wcs_fits`, or the same keys in `spatial.wcs`; both must
  agree); `nx`, `ny`, `integration_subpixels`, and a PSF in angle (`psf` = `"none"`, `"gaussian"` with `fwhm_arcsec`
  or `fwhm_x_arcsec`, `fwhm_y_arcsec`, `psf_angle_deg`, `"airy"`, or a `psf_file`). One ray
  per subpixel; rays that leave the box sideways read periodic copies with `include_periodic_fill = true`, otherwise
  their pixels are masked. Ray classes: deep (incident I = S at the bottom), grazing (between the bottom shell and the
  photosphere, the whole chord, I = 0), miss and off-limb (masked; prominences are out of scope).
- **The atmosphere** is read on one height grid shared by every column: a native z grid (MULTI3D snapshots, given
  populations) or the fixed population mesh (log τ500 or column-mass inputs, and every inversion).
- `[spherical]`: `work_unit_cells` (the least width of a work unit, default 32), `max_step_m` (the largest horizontal
  step along a ray, default one column), `max_ray_memory_gib` (the ceiling per rank), `rsun_m`.
- **Inversions** hold the controls no valid ray reaches at their start (when every dataset is spherical), and the
  objective's JVP and VJP run through the rays.
- **Tools**: `tools/plan_spherical_box.jl` (the smallest box for a detector, coverage, memory per rank),
  `tools/map_to_box.jl` (an initial atmosphere in the box), `tools/observer.py`.
- **Outputs**: `datasets/<name>/` with `intensity`, `mask`, `validity`, `tx_arcsec`, `ty_arcsec` per pixel and
  `rays/` (class, entry and deepest μ and HGS position, wrapped) per subpixel; `[outputs] spherical_samples = true`
  adds every ray sample.

### `[physics]`, `[observation]`

| Key | Meaning |
| --- | --- |
| `[physics] redistribution` | `"non_prd"` |
| `[physics] line_center` | where FFNO line profiles are centred. `"reference"` (default): the laboratory wavelength in `FFNO_REFERENCE_NM`, H alpha at 656.28 nm and Ca II 8542 at 854.209 nm (air); a line not tabulated there uses the atom's. `"atom"`: the atom file's level energies, as RH with unmodified atoms. Kurucz lines keep their list's wavelengths |
| `[physics] ffno_population_limit` | largest total of a species' FFNO levels synthesis reads, as a multiple of what ρ holds (default `1.09`; `0` turns it off). See [FFNO population limits](#ffno-population-limits) |
| `[physics] ffno_no_inversion` | cap the upper level where the line opacity would turn negative (default `true`) |
| `[physics] continuum_populations` | only `"eos"` (default): one Muspel continuum per region, hydrogen from the EOS. `"ffno"` is refused. |
| `[observation] stokes` | `["I"]` |
| `[observation.datasets]` | names of `intensity`, `sigma`, `wavelength_weights`, `spatial_weights` |
| `[observation.gaussian_psf]` | `spatial_fwhm_x_m`, `spatial_fwhm_y_m`, `spectral_fwhm_nm` (0 disables a direction) |

The PSF applies to forward runs too: set the FWHM values to 0 for unblurred spectra.

### `[regularization]`

| Key | Meaning |
| --- | --- |
| `horizontal_order` | 1 or 2 (derivative order of the horizontal penalty) |
| `[regularization.vertical] types` | seven types for the slots `(Temp, Vlos, vturb, B, inc, azi, pgas_boundary)`: 0 none, 1 first derivative, 2 deviation from the depth mean, 3 deviation from zero, 4 second derivative (default `[4, 1, 3, 0, 0, 0, 1]`) |
| `[regularization.vertical] regularize`, `weights` | global multiplier (default 0.1) and seven relative weights (default `[1, 1, 1, 0.1, 0.1, 0.1, 1]`) |
| `[regularization.vertical] length_scale_dex` / `length_scale_m` | vertical length unit for derivatives (defaults 1 dex / 1e5 m) |
| `[regularization.horizontal]` | per-variable strengths (`temperature`, `vx`, `vy`, `vz`, ...) |
| `[regularization.scales]` | per-variable scales the fields are divided by before penalizing |

Without `[regularization]` an inversion is fully regularized with these defaults; set `regularize = 0.0`
(or all types to 0) for none. On a z grid the derivatives are per `length_scale_m`, 100 km unless given.
Temperature types 2 and 3 are normalized to 0. Regularization is evaluated on the
full recovered atmosphere, independent of the chi-square weights (ADR-007).

### `[inversion]` controls

| Key | Default | Meaning |
| --- | --- | --- |
| `node_model` | `"value"` | `"value"` (STiC's `depth_model = 0`): the node values are the atmosphere, interpolated in depth; the start atmosphere only gives the initial node values (sampled linearly at the nodes). `"correction"`: the nodes carry corrections, linear in depth, added to the start atmosphere |
| `node_interpolation` | `"hermite"` (value), `"linear"` (correction) | `"hermite"`: STiC's monotone cubic Hermite (`hermpol`, `depth_interpolation = 2`), slope 0 at the first two and the last node, constant beyond the end nodes; or `"linear"` |

With value nodes the column above the top node holds its value, and the population mesh adds the transition region and
corona above the column top (`[population.mesh]`), so the top node also sets where the transition region starts. On FALC
(RH Hα), 10 nodes per variable at log τ500 = −8, −7, −6, −5, −4, −3, −2, −1, 0, 1.5 fitted to χ² 0.125 where 6 nodes stopped at
2.96 ([report](docs/reports/falc-inversion-experiments/README.md)).

Repeat `[[inversion.controls]]` for each inverted variable:

| Key | Meaning |
| --- | --- |
| `variable` | `temperature`, `vx`, `vy`, `vz`, `vlos` (alias of `vz`), `vturb`, `Bx`, `By`, `Bz` |
| `log_tau_nodes` or `z_nodes_m` | vertical node positions (must match the native coordinate) |
| `control_nx`, `control_ny` | coarse horizontal control-map size |
| `lower`, `upper` | physical bounds of the full field (points carried past them are held at the bound) |
| `scale` | unit scaling of this variable's parameters |

### `[solver]`

`method = "lbfgs"` (default) selects bounded L-BFGS ([details](#l-bfgs)).
`method = "lm"` selects the globally coupled analytic-Jacobian Levenberg–Marquardt solver
[described below](#analytic-lm-including-full-maps). The following tables describe L-BFGS.

| Key | Default | Meaning |
| --- | --- | --- |
| `max_iterations` | 50 | iterations of this run (a resumed run counts from its checkpoint) |
| `history_length` | 10 | L-BFGS pairs kept |
| `gradient_tolerance` | 1e-6 | stop when the projected gradient's largest entry is below it |
| `step_tolerance` | 1e-10 | stop when the accepted step (scaled units) is below it |
| `objective_tolerance` | 1e-12 | an accepted step that changes the objective by at most this × max(\|objective\|, 1) counts towards a stagnation stop |
| `objective_patience` | 1 | stop only after this many consecutive accepted iterations meet `objective_tolerance`; a failed line search resets the count, a resume rebuilds it from the checkpoint's history. With 1, one slow iteration ends the run (it stopped three Bifrost jobs far from a fit) |
| `initial_step`, `backtracking_factor`, `armijo_coefficient`, `maximum_line_search_trials` | 1, 0.5, 1e-4, 20 | backtracking Armijo line search |
| `reset_history` | true | a line search that fails along the L-BFGS direction clears the history and is retried once along the projected gradient; the run ends with `line_search_failed` only when that also fails |
| `active_set_tolerance` | 1e-3 | scaled units: a parameter this close to a bound with the gradient pushing it out is held at the bound when the direction is formed (Bertsekas' ε-active set; 0 is the plain rule) |
| `maximum_forward_evaluations`, `curvature_tolerance` | ∞, 1e-10 | evaluation budget; smallest sᵀy accepted into the history |
| `checkpoint_every`, `checkpoint_path` | 1, "" | checkpoint interval and file |
| `preconditioner` and `preconditioner_*` | `"none"` | [below](#preconditioner) |

#### Preconditioner

| Key | Default | Meaning |
| --- | --- | --- |
| `preconditioner` | `"none"` | `"none"`: plain L-BFGS. `"gauss_newton_diagonal"`: the diagonal Gauss-Newton preconditioner from the start. `"adaptive"`: plain until the run stalls (the `objective_patience` stop, or a line search that fails along the gradient), then per node, at the next stall per parameter; a stall there ends the run |
| `preconditioner_grouping` | `"node"` | for `"gauss_newton_diagonal"`: `"node"` (one curvature per variable and node, the mean over the columns) or `"parameter"` (each parameter its own) |
| `preconditioner_min_probes`, `preconditioner_max_probes`, `preconditioner_tolerance` | 2, 32, 0.2 | probes are drawn one at a time until the curvature's relative standard error is at most the tolerance (node: the largest over the groups; parameter: the 90th percentile over the parameters) |
| `preconditioner_floor` | 1e-3 | smallest curvature as a fraction of the largest; bounds the inverse-diagonal ratio, not physical step ratios |
| `preconditioner_max_step` | 1.0 | cap the initial trial displacement in scaled controls by scaling the entire direction; `Inf` disables the cap. The independent gradient recovery uses the same cap |
| `preconditioner_refresh` | 0 | iterations between new estimates (0: only at stage initialization); history resets retain the diagonal |

Each probe costs one forward model and one adjoint; the regularization's curvature is a local finite-difference
approximation requiring no forward model. Hermite controls and full-field clamps make this composition nonquadratic.
Probe loops respect evaluation budgets and soft stops. Logs include raw data, raw regularization and floored curvature
per variable/node, plus the fraction replaced by the floor. History resets retain the diagonal and retry without
diagonal scaling, avoiding repeated expensive probes at the same accepted point. The run log
shows the error after each probe, `LBFGS preconditioner probes=K seconds=... log10 curvature per node: temperature=[...]
vz=[...] ...` and, in adaptive mode, `stalled (objective_patience) with preconditioner=none: switching to the diagonal
Gauss-Newton preconditioner, grouping=node`. The adaptive stage is kept beside the checkpoint
(`<checkpoint_path>.preconditioner`), so a resumed run continues at the stage it reached; combine `"adaptive"` with
`objective_patience = 1`, or the switch may never come. Measured effect so far ([L-BFGS](#l-bfgs)): FALC joint Hα + Ca 8542
data χ² 1.30 against 2.42 without it; on a 21 × 21 Bifrost crop it was slower than plain L-BFGS when on from the start.

Only the projected-gradient condition sets `converged = true`. Objective patience and small-step stops retain
their `objective_tolerance` and `step_tolerance` termination reasons but set `converged = false`: these are
stagnation diagnostics, not proof of stationarity. Such checkpoints can be resumed. The unit-metric gradient
mapping and physical step/gradient statistics are logged per variable; the mapping is not automatically
normalized for domain size. Projected Armijo trials must have a strictly negative predicted directional change.

For a one-rank, at-most-128-control reference experiment, `scripts/compare_global_solvers.jl` compares production
L-BFGS (plain and diagonally preconditioned) with a globally accepted dense finite-difference LM step. It checks
variable-block directional derivatives, includes every regularization residual and writes initial Jacobian singular
values. The `self` mode synthesizes a reachable target from an exact control vector with regularization disabled;
`observations` retains configured observations and priors. This is a development benchmark, not a production solver.

#### Analytic LM, including full maps

```toml
[solver]
method = "lm"                  # or "lbfgs"
jacobian = "analytic"           # finite differences are rejected
linear_solver = "krylov"        # "auto" (default), "dense", or "krylov"
max_iterations = 40
cg_max_iterations = 20
cg_relative_tolerance = 0.1
curvature_probes = 2
preconditioner = "block_diagonal" # Krylov default; "diagonal" retains Jacobi
preconditioner_block_shape = [7, 7, 7] # x, y, native-depth node planes
preconditioner_block_size = 2048 # maximum controls per block
preconditioner_shrinkage = 0.5   # off-diagonal sketch weight, in [0,1)
initial_damping = 0.01
maximum_scaled_step = 1.0
checkpoint_path = "outputs/lm.checkpoint"
resume = "if_present"
```

Use `krylov` for full maps. It applies the complete analytic residual operators `Jv` and `Jᵀw`
without forming J or JᵀJ, solving `(2JᵀJ + λD) delta = -2Jᵀr` with preconditioned conjugate gradients.
Data and regularization residuals remain rank-owned. Control/Krylov vectors are replicated as in the existing
control-map runtime; dot products count those vectors once, while residual norms reduce distributed contributions.
The FFNO's spatial coupling, pressure alignment/gauge and observation transforms remain in the operators.

Every trial updates one global atmosphere. After the global step cap and box projection, actual/predicted
**total** objective decrease determines acceptance. Truncated CG steps can be accepted by that test, but reaching
its iteration limit is not convergence. Rejected trials retain the scaling diagonal and rebuild the accepted
forward tape before further products. A configured number of adjoint probes estimates the full residual Gram
diagonal, including regularization. The default block preconditioner also retains probe correlations
between variables and neighbouring columns/depth nodes in each control-grid tile. The default
`preconditioner_block_shape = [7,7,7]` gives 1225-control blocks for five variables on ten matching node planes.
A dimension the shape does not divide is balanced: the fewest tiles within the shape, with sizes differing
by at most one (ten planes at depth 7 give 5+5, not 7+3).
The depth coordinate is the native inversion coordinate, not necessarily geometrical height.
Different horizontal control grids or coordinate kinds form separate families; unequal variable node
lists use the sorted union of native node positions. A tile exceeding `preconditioner_block_size`
is rejected during preflight rather than silently split. Use `[1,1,0]` for the previous whole-column
grouping (0 means all depth planes); only that legacy mode retains flat size-cap splitting.
The blocks are estimated from the same probes, so no extra GPU derivative calls are needed.
Positive diagonal shrinkage keeps the blocks SPD even with only two probes. This is an approximate
block Gram matrix, not exact local response functions; more probes can improve the estimate at extra
VJP cost. Compact Woodbury factors avoid storing dense blocks. `preconditioner = "diagonal"` restores
Jacobi; `curvature_probes = 0` uses identity scaling and scalar preconditioning. These options affect
Krylov only; dense LM uses its direct factorization. Logs count JVPs, adjoints,
CG iterations, damping trials and full forward evaluations separately.

`auto` chooses dense LM at or below `maximum_parameters` (default 256), otherwise Krylov. Dense LM is the
small-problem oracle: it assembles globally coupled analytic adjoint rows on root and enforces
`maximum_jacobian_bytes` (default 1 GB), with a data-only lower bound before any global gather. Dense mode
performs an adjoint per active data residual and is unsuitable for millions of controls. Both backends use
individual regularization residuals, not the square root of an aggregate penalty, and neither accepts columns
independently.

A portable run-directory example is [inversion_lm.toml](../examples/inversion_run/inversion_lm.toml):
H/Ca only, explicit LTE EOS, fixed cubic mesh, and five ten-node 8 × 8 control maps (3,200 controls).
It defaults to one Julia process; enable MPI for the [Hyades/Eagle7 batched route](docs/hyades-batched-lm.md).
The mixed Kurucz examples retain L-BFGS as their configured solver. Production Kurucz LTE opacities now supply
analytic derivatives through native forward AD of the pinned Wittmann implementation and Julia AD of continuum,
broadening and line preparation. An LM configuration must still satisfy the equilibrium and fixed-mesh requirements.

The full-map case [configs/bifrost_252_matrix_free_lm.toml](configs/bifrost_252_matrix_free_lm.toml) has 252 × 252
independent control columns and ten nodes each in temperature, vx, vy, vz and vturb: **3,175,200 controls**.
It references the existing local Bifrost joint H/Ca observations and FALC start. Its comments identify the existing
model factory/asset directory. [docs/matrix-free-lm.md](docs/matrix-free-lm.md) describes the operators and validation.

Krylov currently supports **column HSE on log-tau and column-mass grids**, through the new recorded HSEMHS tangent.
It differentiates moving column heights, cubic population-mesh knots and back-mapping queries, deep/corona
extensions, FFNO forward AD, Muspel line/continuum preparation and the formal solution. Spectral/spatial PSFs
and vertical/horizontal regularization have matching tangents and pullbacks. The population mesh must be fixed.
Native-z HSE tangents remain unsupported by Krylov; dense LM and L-BFGS retain their existing supported paths.

Both LM backends reject derivative backends without analytic support rather than falling back to numerical
perturbations. Production Kurucz LTE opacities with supported Wittmann EOS states, simple analytic fixture lines and
the production Muspel H/Ca path are supported. The Kurucz native AD code requires the corrected pinned Wittmann
sources and a C++ compiler (`CXX`, default `g++`). NLTE hydrogen analytic derivatives currently require states inside its EOS table.
AD follows active branches: at flat Hermite nodes, quantile ties or other nonsmooth switches it is a branch
linearization, not a classical derivative valid in every direction. Default node interpolation is unchanged.

Additional options are `minimum_damping`, `maximum_damping`, `damping_floor`, `damping_floor_rule`, `acceptance_ratio`,
`maximum_damping_trials`, `gradient_tolerance`, `step_tolerance`, `objective_tolerance`, `objective_patience`,
`maximum_forward_evaluations`, `checkpoint_every` and the shared stop/deadline/resume keys below. Only gradient
tolerance marks convergence. Checkpoints retain accepted controls, damping, backend and patience state;
LM/L-BFGS and dense/Krylov checkpoints cannot be interchanged. `--finish` supports either LM backend.

`damping_policy` sets how damping changes after an accepted trial. `"legacy"` (the default) halves it whenever the
gain ratio exceeds 0.75. `"cg_aware"` halves it only when the CG solve also reached `cg_relative_tolerance`, holds
it when CG stopped at `cg_max_iterations` or the ratio is 0.25–0.75, and doubles it below 0.25 (the trial stays
accepted). A high ratio means the quadratic model fits along the step, not that the linear system was solved, so
under `legacy` capped solves drive damping towards `minimum_damping`. Rejected trials multiply damping by 4 under
both. The policy is not stored in the checkpoint: a resumed run uses the configured policy with the saved damping.

`damping_floor_rule` sets the floor of the Krylov LM's curvature diagonal D, the probe estimate of diag(2J'J) that
scales the damping term and builds the preconditioner. `"median"` (the default) floors D at its median over the
controls not held at a bound; `"max"` (the rule before 17 Dec 2026) floors it at `damping_floor` times its largest
entry. Under `"max"` one outlier control, such as a column with a strongly zig-zagging temperature, can set the
largest entry, so that nearly every entry of D is floored: the preconditioner is then close to the identity and the
damping is scaled by that outlier. On the en024048 Hα + Ca II map (job 3382655) this capped every CG solve and the
first iteration after switching to `"median"` reduced the objective from 302.3 to 253.5. The rule is not stored in
the checkpoint. Dense LM always uses `damping_floor` times the largest entry of the exact diagonal.

`step_limit_policy` sets the step limit. Each trial's step is the CG solve scaled down uniformly until no scaled
control changes by more than the radius (infinity norm, in units of each control's `scale`), then projected onto the
bounds. `"fixed"` (the default) uses `maximum_scaled_step` for every trial. `"adaptive"` starts from
`maximum_scaled_step` and changes the radius between trials. After an accepted trial with gain ratio above 0.75 it
grows by 1.5 (up to `maximum_step_radius`, default 4), but only when the radius set the step length: when the raw step
fit inside it, or bound projection shortened the component that set it, the radius is held. It is also held after a
ratio of 0.25–0.75, and halved below 0.25 or after a rejection (down to `minimum_step_radius`, default 0.01). A
rejected direction is retried shorter, at the same damping, up to `step_contractions` times (default 2), rescaling the
raw CG solve. Only after that does damping rise by 4 and a new CG solve start. A retry with no bound clipping in it or
the trial before reuses that trial's product J s, rescaled; otherwise the base point is linearized again before a new
product. This is a step-length rule along the CG direction, not a trust-region subproblem solve. The radius and policy
are saved in the checkpoint (schema 1.1.0). A checkpoint without them, or one written under the fixed policy,
resumes an adaptive run from `maximum_scaled_step`, and the log says so. `"line_search"` (matrix-free solver only)
searches the step length along each CG direction. Every new direction starts at `maximum_scaled_step`. An accepted
trial there is doubled, one forward run each, while a doubling adds at least `line_search_min_gain` (default 0.01) of
the gain made so far, up to `line_search_max_step` radii (default 8) and never past the raw CG step. A rejected trial
is halved at the same damping down to `line_search_min_step` radii (default 1/64); only then does the damping rise by 4
for a new solve. On the 21 x 21 centre crop of the en024048 joint inversion the gain kept growing up to 3-4 radii, and
six iterations gained 54% more than the fixed radius for 21 instead of 12 forward runs. Each longer step logs
`LM line_search step=... total=... gain=... kept=...`. Each trial logs the largest raw control
change (variable, node, control x/y, scaled and physical), the per-variable median/p90/p99/max of the raw step, and
the radius, scale factor, projection change and radius update.

`debug_dump = "<directory>"` (Krylov only; default `""`, off; a relative path is resolved against the working directory, like
`checkpoint_path`) makes rank 0 write `<directory>/iteration_NNNN.h5` after each iteration's trials, in scaled control
units: the base point (`x`, `gradient`, floored curvature `diagonal`, bound-`active` mask, scaled `lower`/`upper`, the
control `layout` per variable: offset, count, shape), each CG solve's raw step (`solve_<s>/raw`, with its CG
iterations, residual, reason and damping), and per trial (`trial_<t>`) the radius, `alpha`, projected step, clipped
count, `linear` (-g·delta), `curvature` (|J delta|²), predicted, actual, ratio and outcome. The data part of the model
and of the actual decrease is split per column (global x × y maps `chi2_base`, `linear_map` = -2 Σ r·J delta,
`curvature_map`, `chi2_trial`) and per (wavelength, Stokes) (`*_profile`); the regularization parts are trial
attributes, so the maps plus those attributes add up to `linear`, `curvature`, predicted and actual. Delta is not stored:
it is clamp(x + alpha raw, lower, upper) - x. A file is about four control vectors (~100 MB at 3.2M controls); the dump
does not change the iterates. `scripts/lm_debug_dump_summary.py DIR` prints the split per trial (top-column shares,
per-variable and clipped-control parts of -g·delta) and saves the predicted and actual per-column maps as PNG.

The project pins the published HSEMHS and WittBifrostEOS revisions supplying `tangent_embedded!` and native
`WittDifferentialContext`/`hydrogen_with_derivatives`. Native AD libraries compile lazily
on the executing node using `CXX` (the validation commands use `CXX=g++`).

`scripts/validate_analytic_lm_mpi.jl` checks one/four-rank agreement and cross-topology restart; set
`LM_VALIDATION_LINEAR_SOLVER=krylov` for matrix-free LM. `test/matrix_free_large_map_worker.jl` is an opt-in
manufactured CPU check at the full control count, not a test of solar accuracy or the full-network memory cost.

#### Stopping and resuming

| Key | Meaning |
|---|---|
| `stop_file` | path (relative to the run directory); when it exists the run stops before the next iteration |
| `restart_file` | LM only (needs `checkpoint_path`): when it exists after an iteration's checkpoint the run ends with `termination = restart_requested`; on Olivia the batch script sets it (`FFNO_RESTART_FILE`, default `<run>/outputs/RESTART`, replacing this key) |
| `deadline` | unix time by which the outputs must be written; on Olivia the batch script sets it from the job's end (`FFNO_JOB_END_EPOCH`) unless this key is given |
| `walltime_margin` | stop when less than this × the longest iteration so far (default 1.5) ... |
| `walltime_reserve_seconds` | ... plus this reserve for the final outputs (default 600) is left before `deadline` |
| `resume` | `false` (default), `true` (resume from `checkpoint_path`), or `"if_present"` (resume when the checkpoint exists) |

A soft stop (`termination = stop_requested` or `walltime`) ends at an iteration
boundary like a converged run: the checkpoint is saved and the atmosphere and
synthesis outputs are written. To continue, resubmit with `resume = "if_present"`
(remove the stop file first). `scripts/invert.jl --finish` (`FFNO_INVERSION_FINISH=1`
for the Olivia batch script) does not iterate: it writes the outputs of the
checkpoint's parameters, for a run killed before it wrote them. To use committed code
without a new job, update the submitted checkout and `touch <run>/outputs/RESTART`: after the
current iteration's checkpoint, `run_olivia_inversion.sbatch` copies it to
`restart/inversion_<job>_segment<n>.checkpoint`, prepares the Julia project again and
starts a fresh run from that copy (`FFNO_INITIAL_CONTROLS_CHECKPOINT`, as
`[inputs] initial_controls_checkpoint`: damping, step radius and iteration count start
afresh) in the same allocation. Rank 0 prints one
`LBFGS iteration=...` line per iteration (objective, data and regularization terms,
projected gradient, step, seconds).

`method = "prototype_pattern_search"` is the derivative-free Phase 5 reference
solver (`maximum_evaluations`, `minimum_step`, `step_shrink`,
`improvement_tolerance`, ...). It is for validation, not production.

### `[parallel]`

| Key | Meaning |
| --- | --- |
| `enabled` | use MPI |
| `decomposition` | `"x_slabs"` (required by HSEMHS when MPI is enabled) or `"cartesian_2d"` |
| `threads_per_rank` | Julia threads per rank; the Olivia batch script sets it from `cpus-per-task`, so leave it out of copied configs |
| `min_columns_per_rank` | smallest tile width |
| `gpu_launcher_rank` | rank that launches and talks to the GPU service (0) |
| `gpu_connect_timeout_seconds`, `gpu_status_timeout_seconds` | GPU-service connect and status timeouts |
| `gpu_diagnostic_interval_seconds`, `gpu_diagnostics_directory` | periodic per-rank diagnostics |

The `FFNO_GPU_*` environment variables override these (ADR-009).

## The model factory

`scripts/invert.jl CONFIG.toml MODEL_FACTORY.jl` includes the factory file, which
must define `FFNO_INVERSION_FACTORY::InversionModelFactory`. The factory keeps
deployment details (checkpoint paths, atom files, EOS library) out of the scientific
inputs. [`../examples/inversion_run/model_factory.jl`](../examples/inversion_run/model_factory.jl)
is the production example. Its `build_production_model`:

1. builds the Wittmann EOS used by synthesis from `inputs/wittmann/libwitt_ffno.so`
   and `inputs/pf_Kurucz.input`;
2. prepares the HSEMHS equilibrium (`prepare_equilibrium`);
3. launches one persistent FSDP service for H and Ca
   (`launch_fsdp_population_models`, with `population_mesh_options(config)`);
4. reconstructs the initial equilibrium, predicts populations once into
   `workspace.populations` (`predict_distributed_populations!`) and builds the cached synthesis setup
   (`build_synthesis_setup`) on `distributed.local_atmosphere`;
5. returns a `HybridForwardModel`.

On an error it aborts all MPI ranks (`abort_on_rank_failure`) rather than leaving
them blocked in a collective. The file also returns the asset lists
(`assets`, `generated_assets`) that the Olivia preflight checks before submission.
The example factory loads both H and Ca even when only one is used by the lines.

## Running

### Install

Use Julia 1.12 (the manifest is resolved with 1.12.3). From this directory:

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. scripts/build_wittmann_backend.jl
```

`Project.toml` pins HSEMHS (from `harshmathur1990/1DHSE3dMHS`, subdirectory `HSEMHS`), WittBifrostEOS (the equation of
state both use: Wittmann's C++ EOS with HSEMHS's shim, the NLTE hydrogen correction, χ₅₀₀ and the EOS tables;
`harshmathur1990/WittBifrostEOS`) and Muspel (`harshmathur1990/Muspel.jl`, commit `01ec68d`) by Git revision.
`build_wittmann_backend.jl` builds WittBifrostEOS's libwitt (`WittBifrostEOS.build_libwitt`, with `$CXX`, default
`g++`) into `deps/libwitt_ffno.<ext>`, or into the path given as its argument. Build it on the architecture that will
load it. `WittmannEOS(library, pf)` uses that file, and WittBifrostEOS's tables and models use it too unless they already
loaded one; `WittmannEOS()` takes WittBifrostEOS's own library and partition functions.

For MPI runs, point MPI.jl at the system MPI with `MPIPreferences.use_system_binary()`.
The Olivia scripts do this for you.

### Locally

```bash
# unit, integration and contract tests (mock populations, no GPU)
julia --project=. -e 'using Pkg; Pkg.test()'

# parse a configuration and print a one-line summary
julia --project=. scripts/dry_run.jl configs/example_intensity_nonprd.toml

# forward or inversion run
julia --project=. --threads=auto scripts/invert.jl CONFIG.toml MODEL_FACTORY.jl
```

Production runs need a GPU service. Use FSDP on Olivia, or the batched service on
[Hyades/Eagle7](docs/hyades-batched-lm.md).

### On Olivia

Keep the code in a permanent checkout and each run in its own directory:

```bash
repo=/cluster/projects/nn2834k/<username>/FFNOML
run=/cluster/work/projects/nn2834k/<username>/ffnoml_forward_001
mkdir -p "$run"
cp -R "$repo/examples/inversion_run/." "$run/"
# link inputs, atoms, partition functions, EOS table and checkpoints (see START_HERE.md)
```

```bash
FFNOML_RUN_DIR="$run" FFNO_INVERSION_CONFIG="$run/forward.toml" \
  bash "$repo/FFNOInversion.jl/scripts/submit_olivia_inversion.sh"
```

`submit_olivia_inversion.sh` runs a login-node preflight
(`preflight_olivia_inversion.jl` through `run_olivia_login_preflight.sh`, with a
separate login-only Julia depot). The preflight prints the mode, files, regions and
sources, outputs and Slurm topology, then checks datasets, shapes, line lists, PSF
files, factory assets and the rank layout. `sbatch` is called only after it prints
`Sanity check OK`. Extra arguments (for example `--account=...`) pass through to
`sbatch`.

Inside the job, `run_olivia_inversion.sbatch` sources the run's
`olivia_runtime_environment.sh`, recreates a run-local Julia project, writes the MPI
preferences, compiles the Wittmann library natively, and prints
`FFNO_OLIVIA_JULIA_ENVIRONMENT_READY` before launching the distributed ranks. Do not
compile the library on the login node: login and accelerator nodes have different
CPU architectures. The default allocation is 8 nodes × 4 GPUs with two threaded
Julia ranks per node. Any other layout is given as sbatch options to the submit
helper; the Julia ranks per node and the GPU service's torchrun processes per node
then follow the allocation, and the preflight checks that layout (x slabs per Julia
rank, an FSDP world of nodes × GPUs per node no wider than nx or ny÷2+1, CPUs per
node). For example, one GPU on each of 32 nodes (useful when whole nodes are busy;
the FSDP traffic then all crosses the network):

```bash
bash "$repo/FFNOInversion.jl/scripts/submit_olivia_inversion.sh" \
  --nodes=32 --ntasks=32 --ntasks-per-node=1 --gpus-per-node=1 --cpus-per-task=64
```

For inversion, add `inputs/observations.h5`, use `inversion.toml` (or
`inversion_z.toml`), and choose new output names if you want to keep the forward
result.

### Fresh Olivia installation

```bash
bash scripts/bootstrap_olivia_regression.sh --help
```

The bootstrap prepares a runtime-test directory, installs Julia packages on a
compute node and submits the full regression chain. See
[`docs/reports/olivia-runtime-test-guide.md`](docs/reports/olivia-runtime-test-guide.md)
and [`../examples/runtime_test_run`](../examples/runtime_test_run/README.md).

### GPU-service diagnostics

All off by default; set them when submitting:

| Variable | Effect |
| --- | --- |
| `FFNO_FSDP_DIAGNOSTICS=1` (or `2`) | per-rank logs of versions, input shapes and finiteness, GPU memory and progress through every model block (`2`: every submodule). Slow. |
| `FFNO_FSDP_CORE_DUMPS=1` | raise the core limit and run each rank in its own directory |
| `FFNO_POPULATION_MODEL_ORDER=H,CA` | order in which species are requested |
| `FFNO_FSDP_TRACEBACK_INTERVAL` | periodic Python stack dumps. Leave unset: it crashed every rank in job 2622023 |

### GPU-service precision (inference only)

| Variable | Default | Effect |
| --- | --- | --- |
| `FFNO_FSDP_PRECISION` | `float32` | `bf16`: the FSDP service runs bfloat16 weights and activations; FFTs, normalisation statistics, heights and quadrature, frequency MLPs and the last head layer stay float32 |
| `FFNO_BATCHED_PRECISION` | `float32` | `bf16`: the batched service runs under bfloat16 autocast |

- Inputs and outputs are float32 in both; `scripts/ffno_fsdp_service_ssh.sh` and the batched launchers pass the
  variables on. Both services report it in their start-up line (`..._SERVICE_LISTENING ... precision=bf16`).
- bf16 is refused at start-up on a GPU without native bfloat16 (a T4, for example); the MI100 and H200 have it.
- Measured on en024048_385 (MI100): populations 0.005–0.01 dex from float32 (median), line-core scores against MULTI3D
  unchanged (H 5.50 → 5.52 %, Ca II 6.31 → 6.26 %), GPU memory a third (batched) to a half (FSDP JVP) lower, no
  speed-up. JVPs and VJPs differ from float32 by about 10 % (relative L2, cosine ≥ 0.996): **not yet validated for
  inversions** (adjoint consistency, finite differences and LM convergence untested). Use float32 for inversions.
- Training is float32 only; bf16 applies to trained weights. In float32 the services are bit-for-bit what they were
  before bf16 existed (report: `docs/bf16-inference-model-identity.md` in FFNOML-Paper-Scripts).

## Physics and numerics

### Equilibrium

`src/Equilibrium.jl` holds the routes to pressure, density, electron density and
the derived vertical coordinate. With HSEMHS, `prepare_equilibrium` runs once (collective);
`reconstruct_equilibrium!` runs every evaluation and fills `pgas`, `rho`, `ne`, `z`,
`logtau500` and `chi500` from T (and B) without touching T, B, velocities or vturb.
It returns an `EquilibriumOutcome` that is identical on every rank and does not throw
for physics failures (EOS envelope, non-finite or folded columns). Instead
`outcome.valid` is false. A forward run then stops with an error, and so does an inversion for now: rejecting the
trial step, which `on_nonconvergence = "reject_trial"` will select, arrives with HSEMHS-integration Phase 4.

In forward synthesis, any of nₑ, ρ, P or the hydrogen populations in the input replaces all of this: see [A given atmosphere](#a-given-atmosphere-nₑ-ρ-p-and-hydrogen-populations-any-axis).

FFNO owns MPI and threading and passes HSEMHS its communicator. HSEMHS solves on
x slabs, which is why `decomposition = "x_slabs"` is required.

### Population mesh

The FFNO checkpoints were trained on simulation height grids: one set of heights for
every column, 12–30 km spacing in the photosphere and chromosphere, bottoms
1–2.5 Mm below the surface, and tops up to 14 Mm. A 95-point log-tau column has 30 km to several Mm
spacing and a different height at every point, which is far outside that. Fed
directly, H n2 is about 100× off in the chromosphere. A 1-D model on z has the same problem with its uneven levels.

`MeshPopulationModel` (`src/PopulationMesh.jl`) therefore maps each column onto a
height mesh using its heights (one mesh for all columns), calls the FFNO there, and interpolates
the populations back. It is on for every axis and in both modes, unless `[population.mesh] enabled = false`.
The rule is the same for every species and both axes:

- **inside the column:** ln T, log nₑ and log ρ log-linear in z, velocities linear;
- **above its top (corona):** only where the mesh must extrapolate. ln T rises linearly in z from the column's top value to
  `corona_temperature_k` over `corona_transition_m`, then stays there; a column already hotter keeps its temperature. P is
  integrated hydrostatically upward from the top state (RK4, g = `gravity_m_s2`), ρ and nₑ come from the HSEMHS EOS table, and
  velocities are held. Above the table's low-pressure end the last state is held. With `corona_temperature_k = 0` the top values
  are held instead;
- **below its bottom:** only where the mesh must extrapolate. Hydrostatic downward from the bottom state with
  d ln T / d ln P = `nabla`, ρ and nₑ from the HSEMHS EOS table, velocities held;
- **back to the column:** populations log-linear in z.

The VJP is the transpose of these maps and the JVP their tangent (finite differences of the top and bottom values in
the corona and the deep extension). The extensions exist only for the FFNO: synthesis uses the column's own levels.

Under MPI (`launch_fsdp_population_models`) every rank builds the mesh features of its own columns, including the
extensions and, for the adaptive mesh, the spacing its columns need (the minimum over the ranks gives the mesh). Rank 0
gathers only these mesh features, predicts, and scatters the mesh populations, which each rank interpolates back to its
own heights. The result is the same, bit for bit, as rank 0 doing the column work for the gathered atmosphere, which a
`RootDistributedPopulationModel` built without `mesh` still does. The run log times the stages:
`FORWARD stage=populations rank-mesh seconds features=… gather=… predict=… scatter=… columns=…`.

The corona matters because the FFNO is not local in height: its deep populations respond to what fills the mesh above. For
FALC, which stops at 2.16 Mm, holding the 100,000 K top values to 14 Mm made total H up to 15× too high in the photosphere, and
changing a corona from 1 MK to 0.5 MK doubled it at 250 km. Columns that already reach the mesh top, like Bifrost cubes on log τ,
never use it.

#### The adaptive mesh

The FFNO's GPU memory grows with the number of mesh levels. The adaptive mesh (default) has only the levels the atmosphere needs:
each column is sampled every `min_spacing_m`/2 as the FFNO sees it (inside, corona and deep extension); per interval the spacing
keeping each step's change of ln T, log nₑ, log ρ and the velocities within `lnT_step`, `log_ne_step`, `log_rho_step`,
`velocity_step_m_s` is taken, the smallest over all columns, clamped to [`min_spacing_m`, `max_spacing_m`] and graded by `growth`.
It is rebuilt for every atmosphere (`adaptive_population_mesh`; the log prints `POPULATION_MESH adaptive heights=…`). In an
inversion the mesh can therefore change between iterations; the gradient treats its levels as fixed.

FALC with the final (zaug) H and Ca II networks, H alpha and Ca II 8542 against RH and against a 1401-level reference mesh
(`data/ffnoml/models/zaug/falc/adaptive_mesh`, 25 Nov 2026; CPU and GPU identical):

| Mesh | Levels | H alpha core vs RH | Ca 8542 core vs RH | rms vs reference, H / Ca |
|---|---|---|---|---|
| FALC's own grid (`enabled = false`) | 82 | +12.7 % | +38.0 % | 8.4 / 8.4 % |
| FALC's points + extensions to −1 and 14 Mm | 236 | −2.5 % | +13.5 % | 0.11 / 0.99 % |
| adaptive, `extend = false` (12 settings) | 58–342 | +11.5 … +12.8 % | +30 … +39 % | ≈ 8 / 5–9 % |
| fixed | 452 | −2.6 % | +15.5 % | 0.13 / 0.19 % |
| **adaptive (default)** | **204** | −2.6 % | +15.6 % | 0.09 / 0.19 % |

The extent of the column the FFNO sees decides the lines, not the resolution inside it: adding points only within FALC's range
does not move the lines from the 82-point result, and cutting the mesh at 3 or 5 Mm or at −0.1 Mm moves them by 2–7 %. Keep
`extend = true` and `bottom_m`/`top_m` at the training range; the adaptive mesh saves levels by spacing the extensions
coarsely.

### Views

The normal view (μ = 1) is synthesized directly on the vertical columns. Each inclined view of `[[views]]` has the
direction to the observer n = (sin θ cos φ, sin θ sin φ, μ); `MultiViewSynthesizer` samples the state and the
populations along its rays x = ξ + t z (t = tan θ (cos φ, sin φ), ray origins (ξ, η) at z = 0, periodic) on one fixed
height mesh, `[camera_rays] z_m` or the mean equilibrium heights, and solves the formal solution along each ray with
the Doppler shift n·v. Thermodynamic fields are interpolated logarithmically, velocities and populations linearly; the
derivatives include the moving column heights. The FFNO always sees the vertical columns. Configuration: [Views](#views);
design and validation: [`docs/multi-view-observations`](docs/multi-view-observations/README.md). The earlier single-view
`[view]` route (ADR-013, [`docs/viewing-angle`](docs/viewing-angle/README.md)) has been removed.

### Spherical views (parallel synthesis)

Each spherical view traces its rays once at setup (shell crossings, at most one column sideways between samples) and
keeps per-ray constants only; the samples and their interpolation weights are recomputed, identically, as each ray
is solved. The rays are grouped in
work units, tiles near disc centre or strips along the rays' horizontal travel (the layout with more units), and each
unit's rays in 16 fixed pieces. Ranks own contiguous pieces balanced by samples × wavelengths, sharing a unit when
there are fewer units than ranks; every thread of a rank pulls rays (synthesis, JVP) or pieces (VJP). On a native
height grid each rank sends its own columns straight to the ranks whose units read them. The pullback sums a unit's
pieces in piece order along the ranks that hold them, so spectra, JVP and VJP are bit-identical for any number of
ranks and threads. en024048 at μ = 0.5 (157 641 rays, 241 + 321 wavelengths) takes 30 s on 48 ranks × 16 threads.
Details: [`docs/spherical-geometry`](docs/spherical-geometry/implementation.md) §7.

### Synthesis

`build_synthesis_setup` reads and caches all line physics outside the pixel loops:
Muspel atoms, continuum and Voigt tables, Kurucz line selections and the Wittmann
partition functions. Configured air wavelengths stay on the observation side and
are converted to vacuum for line physics; `[outputs] wavelength_frame` only chooses the
frame written to the file. Muspel lines use the exact Voigt profile
outside the table range.

The formal solver (`src/Synthesis.jl`) is a short-characteristic solution with the
source function linear in τ, integrated from the bottom (I = S) to the top. Two
details matter for log-tau grids:

- On a native log10 tau500 grid the optical depth is integrated in ln τ500 using
  HSEMHS's chi500, not in height. A 0.1 dex step can span the whole transition
  region (9 600 km in one column of the 504 × 504 run), and the height trapezoid
  would assign the cool point's opacity to hot gas.
- Steps where ln χ or ln η changes by more than 1 are split into sub-steps (at most
  256) with χ and η log-linear inside, so the emergent intensity is not set by the
  coronal source function.

Every region has one continuum, whatever its sources: Muspel's at the region's central wavelength, from T, nₑ and neutral H and protons
from the EOS at (T, P), forward and inversion alike. FFNO populations never enter it, and `[physics] continuum_populations = "ffno"` is
refused. The only FFNO populations synthesis reads are the line's own two levels: neutral H in van der Waals broadening comes from the EOS too.
In a given atmosphere both come from the input instead. Lower-level populations of Kurucz LTE lines stay Wittmann's.

### FFNO population limits

The FFNO can predict impossible populations in gas far from its training data: in `ar098192` at about 1 MK and high density, H totals up to 22,000 times the hydrogen present, and inverted Hα levels. Thin gas absorbs almost nothing but still emits, so these cells gave Hα up to 44 times the continuum, and near-zero opacity gave negative intensities. Before each FFNO line's opacity and emissivity, for Hα and Ca II, at every temperature:

- If the total of the species' levels exceeds `ffno_population_limit` × ρ/(mass per H) × abundance, all its levels are scaled down to that total. The mass per H is the Wittmann EOS's and the abundance the atom file's.
- With `ffno_no_inversion`, nᵤ is capped at nₗ Blu/Bul, where the line opacity is zero.

The inversion gradients follow both limits. They apply only to what synthesis reads: the FFNO's own populations are what the atmosphere file holds. `synthesis.h5` records both settings as attributes.

The default comes from the 49 MULTI3D outputs in `bifrost_data`. The H total reaches at most 1.086 of ρ/(mass per H) in 23 of the 25 H outputs. The other two, `en024031_by100_helium/109` and `qs006003_sap/689`, exceed it only in cool gas, up to 2.6e5 and 88 times, which looks like a problem in those runs and has not been traced. Ca is 1.031 everywhere. Hα is inverted in one cell of all 25, and Ca II 8542 in none.

FFNO line profiles are centred by `[physics] line_center`. By default that is the reference wavelength, such as H alpha 656.28 nm and Ca II
854.209 nm (air); only the profile's detuning moves, and the Doppler width and the transition's strength stay the atom's. With `"atom"` it is the atom
file's level energies, about +0.16 Å at H alpha and -0.03 Å at Ca II from those references, so results differ from RH's by the differences between the
two codes' atom files (+0.08 and -0.03 Å). Air wavelengths convert to vacuum with the same formula as RH's `air_to_vacuum`. RH's `vacuum_to_air`, which
labels its air output, is not its inverse: it differs by 3 mÅ at H alpha and 5 mÅ at Ca II, so comparisons at that level belong on vacuum axes.

Doppler widths include `vturb` in quadrature, in FFNO and Kurucz lines alike (`vturb` is not an FFNO input, so populations do
not respond to it). The Wittmann adjoint is local in depth: perturbing a level recomputes only that level.

Columns are synthesized in parallel with one workspace per Julia thread.

### Observation model and objective

`GaussianPSFObservation` convolves the full spectral-spatial cube with Gaussian
kernels, halo-aware across MPI tiles, without resizing it. The data term is a
normalized chi-square with `(wavelength, Stokes)` and 2D spatial weights. Zero
weights exclude wavelengths, Stokes components or pixels. Regularization is added as
a separate, separately reported term.

### Inversion mapping

The optimizer parameters `p` are physical node values on coarse control maps (`control_nx` × `control_ny`, interpolated
horizontally to the grid). With `node_model = "value"` (default) the atmosphere at each trial is the nodes interpolated
in depth (cubic Hermite, constant beyond the end nodes); the start atmosphere is sampled linearly at the nodes once, for
the initial values, and nothing else of it is kept. With `node_model = "correction"`

```text
A = A_start + interpolate(p − p_initial)
```

so the first evaluation uses the unsmoothed input atmosphere and the nodes carry only corrections. Each trial is rebuilt
from an immutable, rank-owned copy of the baseline, so updates do not accumulate.

Points of the full field carried past a physical bound are held at the bound (and their gradient masked), so a single
point at a bound does not block every step. A trial whose equilibrium does not converge, or whose FFNO input contains
NaN or Inf, is infeasible: its objective is infinite and the line search backtracks (`populations rejected
reason=nonfinite_features` in the log). `refine_control_maps` starts a new stage from an accepted atmosphere with finer
control maps; use it with fresh optimizer history.

### L-BFGS

`lbfgs_invert!` is a bounded (projected) L-BFGS with a backtracking Armijo line search. Rank 0 forms the direction and
decides on each trial; all ranks run every forward model and adjoint.

- **Bounds:** the direction is formed with the ε-active set: parameters within `active_set_tolerance` of a bound with
  the gradient pushing them out are held there, so a parameter a hair above its bound does not shrink every step.
- **Failed line search:** the history (built under earlier curvature) is cleared and the search is retried along the
  projected gradient; only a second failure ends the run (`reset_history`).
- **Stopping:** only `gradient_tolerance` marks convergence. `step_tolerance` and `objective_patience` consecutive
  iterations below `objective_tolerance` stop with `converged = false`. With a relative tolerance the absolute threshold scales with χ²: 1e-5 is about Δχ² < 1e-3 at
  χ² ≈ 100.
- **Preconditioner:** the plain two-loop recursion scales every parameter alike (sᵀy/yᵀy). Curvatures differ by orders of
  magnitude: on FALC photospheric T at log τ −1 had log10 curvature 3.4, most chromospheric nodes, velocities and vturb
  −0.2 or less, so after 100 iterations on Bifrost the chromosphere, vz and vturb had hardly moved. The Gauss-Newton
  preconditioner starts the recursion from D⁻¹ (scaled by sᵀy/yᵀD⁻¹y), D = diag(2/N JᵀJ) + diag(H_reg):
  - the data part by Hutchinson's estimator: E[(Jᵀz)²] over Rademacher probes z in data space, each Jᵀz one adjoint
    with the residual replaced by w z/σ (`objective_gradient!(...; probe = k)`, signs from SplitMix64);
  - the regularization part is estimated from two regularization gradients (`regularization_curvature`), without
    a forward model. Hermite controls and full-field clamps make the control-space composition nonquadratic. Without it a parameter the
    data barely see but a penalty holds (T at the end nodes, vturb) looked free and took runaway steps;
  - the floor (`preconditioner_floor` × the largest entry) bounds inverse-diagonal ratios. The separate
    `preconditioner_max_step` caps the initial global trial displacement in scaled controls; the floor does not bound physical step ratios.

  `"adaptive"` spends the probes only when plain L-BFGS has stalled. Evidence so far: on FALC joint Hα + Ca 8542 the
  preconditioned run reached data χ² 1.30 at iteration 115 (plain: 2.42 at its end, iteration 122), with Hα χ² 2.37 against
  4.43, but T at log τ −5 was +605 K off FALC against +265 K; on a 21 × 21 Bifrost crop, on from the start, it was behind plain
  L-BFGS (data χ² 34.0 against 25.0 at iteration 110).

### Gradients

`HybridAdjointObjectiveGradient` assembles the gradient without a dense Jacobian:

- exact transposes of the distributed PSF and the formal solution;
- pullbacks through the FFNO line opacities and Kurucz LTE lines (with local
  fallbacks for the Muspel and Wittmann pieces);
- the population-mesh transpose and the FFNO VJP from the GPU service;
- the regularization by its analytic gradient (`distributed_regularization_vjp!`, with the transpose of the halo
  exchange across MPI tiles);
- the equilibrium by its adjoint (`equilibrium_vjp!` → `HSEMHS.adjoint_embedded!`, design in HSEMHS `design/adjoint/`
  and `docs/equilibrium-adjoint/`): the cotangents of pgas, rho, ne, z and chi500 pulled back to the temperature and B
  at the last reconstruction, which the gradient records. Its cost does not depend on the number of control
  coordinates (column-hse-ltau on 252² × 96: 0.44 s, against 0.52 s for the reconstruction itself).

`HybridAdjointObjectiveGradient(equilibrium = :finite_difference)` restores the earlier route (centred differences per
control coordinate, two reconstructions each, one-sided near bounds) as a check; a backend without an adjoint (a given
atmosphere, test stand-ins) uses it automatically.

Both backends take `probe = k`: they return Jᵀz for the k-th Rademacher vector z over the weighted residuals instead of
the objective's gradient, without the regularization (the preconditioner's curvature probes; the finite-difference one is
the check).

`FiniteDifferenceObjectiveGradient` is the validation oracle;
`gradient_taylor_validation` and `dot_product_validation` check the adjoints.

### Column response functions

`scripts/column_response.jl` (Olivia: `scripts/run_olivia_column_response.sbatch`, submitted from a forward run
directory) writes R_v(λ, k; x, y) = ∂I(λ, x, y)/∂v(k, x, y) of the intrinsic intensity for every configured
wavelength and every native log τ500 point, per unit log τ500, for `temperature`, `vz`, `vlos` (n·v; equals `vz` at μ = 1), `vturb`, `ne` or `pgas`
(`--variables`, `--stride`, `--crop`). Populations and the HSE structure (pgas, rho, ne, z, chi500) are held at the
forward run's values, so each column is independent: one formal-solver adjoint sweep plus two opacity evaluations
per variable, with no FFNO or HSEMHS call. Size: 4 bytes × wavelengths × depths × columns × variables before
compression (2.7 GB for T and vz at stride 4 on 504²).

With `--population-tangents TANGENTS.h5` the temperature response also lets the FFNO populations respond.
`scripts/ffno_population_tangents.jl` (Olivia: `scripts/run_olivia_population_tangents.sbatch`, GPU) makes the file:
for every log τ500 point k0 it asks the FSDP service for one forward-mode JVP (dual tensors through the population
mesh and the FFNO, `population_jvp!`) seeded with 1 K at k0 in every column, and stores the population tangent
ṅ(k, x, y; k0) = Σ_{x',y'} ∂n(k, x, y)/∂T(k0, x', y') (Float32, 4 bytes × depths² × levels × columns per species,
55 GB for H on 504²). The seed in every column keeps the horizontal coupling of the Fourier layers in that sum without
storing the full Jacobian. `column_response.jl` then adds Σ_{k,l} G_l(k, λ) ṅ_l(k; k0) per column, with
G_l = ∂I/∂n_l from the same adjoint. pgas, rho, ne and z stay fixed. `test/ffno_jvp_cpu_check.py` checks the
distributed JVP against finite differences on CPU.

### The run log

Rank 0 writes the run log to stdout (the Slurm `.out`). It is in sections: `Iteration 0` is the first forward model and
gradient, then one section per iteration, each header at the margin and that iteration's lines under it after a tab
(illustrative numbers):

```
Iteration 3
	FORWARD stage=equilibrium done seconds=1.4 valid=true reason=converged
	...
	FORWARD stage=gradient seconds forward=14.8 observation=0.0 synthesis=3.1 ffno=9.2 regularization=0.1 equilibrium=1.6 controls=0.2 total=29.0
	LBFGS iteration=3 forward_evaluations=7 total=96.48 data=81.61 regularization=14.87 projected_gradient=0.0687 step=1.0 trials=1 seconds=44.0
	memory node=gpu-1-10 cpu_used=40.1/864.6 GB julia_ranks=2 julia_rss=12.6 GB (peak 16.9 GB) gpu_peak_allocated=[21.3, 20.9, 20.9, 21.0] GB gpu_reserved=[24.0, 24.0, 24.0, 24.0] GB of 94.5 GB each
```

The gradient line has the slowest rank's time for each part; the memory lines (one per node) have the node's memory in
use, its Julia ranks' resident and peak memory, and each GPU's peak allocated and reserved memory since the previous
iteration (the FFNO service's `MEMORY` command). A `Final evaluation (the outputs)` section ends an inversion.

The whole run is accounted for in `RUN phase=` lines, each with the slowest rank's seconds, the time Julia spent
compiling in it, and the bytes allocated and garbage-collection seconds of the rank that had most:

```
RUN phase=load seconds=1.9 (package load, rank 0)
RUN phase=read seconds=3.2 compile=3.0s alloc=0.327GiB gc=0.08s
RUN phase=distribute seconds=0.6 compile=0.6s alloc=0.048GiB gc=0.0s
RUN phase=model seconds=98.0 compile=96.8s alloc=24.8GiB gc=2.8s
RUN phase=views ...    RUN phase=problem ...    RUN phase=solve ...    RUN phase=gather ...    RUN phase=write ...
```

`model` is the factory: the equilibrium, the FFNO service and the synthesis setup; `solve` the iterations (forward
runs have `forward` instead). Every job compiles anew, so the compile time of `model` and of the first iteration recurs
per job. With `FFNO_PROFILE_DIR` set, `scripts/invert.jl` also writes a CPU profile of the whole run per rank
(`profile_rank<R>_flat.txt`, `profile_rank<R>_tree.txt`) to that directory.

### Checkpoints

Checkpoints are atomic and bound to the configuration, the baseline atmosphere
checksum, the node initialization and the correction representation. They restart
on a different MPI/thread topology. A checkpoint from an incompatible run is
refused, so start that run fresh. Without `solver.resume` a run starts from its
initial atmosphere and overwrites `checkpoint_path` after its first iteration.

## Parallel runtime

- **MPI ranks** own non-overlapping spatial tiles (x slabs with HSEMHS). Numeric
  payloads are scattered and gathered without Julia serialization. Spatial kernels
  use corner-complete halo exchange.
- **Julia threads** parallelize columns inside a rank. Set BLAS/OpenMP threads to 1.
  MPI calls stay on the initializing thread.
- **GPU control**: global rank 0 alone launches and talks to the FFNO service over a
  TCP status channel. Other ranks do not sit in an MPI collective while Slurm/NCCL
  start the GPU step. Non-root ranks have a status timeout, and one-rank failures
  abort the whole job instead of deadlocking.
- **FSDP service** ([`../ffno/service/fsdp_service.py`](../ffno/service/fsdp_service.py),
  [`../ffno/service/fsdp_runtime.py`](../ffno/service/fsdp_runtime.py), launched by
  `scripts/ffno_fsdp_service.sh`): one torchrun job holds the H and Ca models for the
  whole run. Parameters are `FULL_SHARD`-sharded, activations and FFTs are split
  into H slabs, and activation checkpointing keeps memory bounded. Only torchrun rank
  0 reads each checkpoint. The service feeds log10 T and velocities in km/s, the
  same as training. `run_inversion!` requires this backend with at least two GPU
  ranks; there is no other production FFNO route.
- **The final model** (zaug, [The final model](../README.md#the-final-model-zaug)) is the only model the services
  build, from `ffno/config.py`'s defaults, so its H and Ca checkpoints (`training_FFNO3D_zscale_expand_lognlte_z_aug/`)
  need no environment settings. Its level-fraction head (departure coefficients from MULTI3D's LTE populations, see
  [Output head](../README.md#output-head)) builds each species' LTE populations from that species' atom data, so
  when one service holds both networks, give each spec its species:
  `FSDPModelSpec(:CA, path, metadata; factory_kwargs=Dict("atoms" => ["CA"]))` (and `["H"]` for H). Without it,
  every model takes its species from `FFNOML_ACTIVE_ATOMS`, and the Ca network would be built with H's. The head
  still returns log10 populations, so synthesis, the VJP/JVP paths and everything on the Julia side are unchanged;
  the populations' derivatives include the LTE dependence on T and nₑ. Earlier models (the paper model) load only
  with FFNOML `main`.

The scheduler chooses the rank count and Julia the threads per rank. For example, a
256-core allocation can run 16 ranks × 16 threads.

**GPUs on another host.** `scripts/ffno_fsdp_service_ssh.sh` (as `FFNO_FSDP_LAUNCHER`) starts the FSDP service over ssh
on `FFNO_FSDP_SERVICE_HOST`'s GPUs (e.g. eagle7) while the MPI ranks run on CPU nodes (e.g. hyades), so the CPU work
(equilibrium, mesh, synthesis) runs on many cores and the FFNO on the GPUs. Set `FFNO_FSDP_SERVICE_PORT` to a port free on
the GPU host, `FFNO_GPU_CONTROL_HOST=127.0.0.1` for ranks on one node, and `FFNO_FSDP_REMOTE_SETUP` to what the GPU host
needs first (e.g. `source ~/loadnvidia.sh` and the model environment); `CUDA_VISIBLE_DEVICES`, `FFNO_FSDP_PYTHON`,
`FFNO_FSDP_NPROC` and `FFNO_FSDP_MASTER_PORT` are passed on. The manifest and checkpoints must be on a file system both
hosts see. A 21 × 21 crop with 7 ranks × 4 threads on one hyades node and the service on two T4s took about 18 s per
L-BFGS iteration.

<a id="batched-forward-service-small-gpus"></a>

### Memory-aware service (small and large cubes)

[`ffno/service/adaptive_backend.py`](../ffno/service/adaptive_backend.py) chooses the original complete
network when it fits on one GPU, including analytic JVP/VJP. If memory requires it,
[`ffno/service/batched_backend.py`](../ffno/service/batched_backend.py) streams the same whole-domain
operator from host RAM. The local/SSH service defaults to `FFNO_BATCHED_MODE=auto`;
`full` forbids fallback and `stream` forces the reference streaming route.

Streaming preserves complete horizontal FFT planes, the global vertical period and
whole-volume normalization. It starts with full independent-axis chunks unless explicit
limits are set, subdivides OOM batches, and learns limits per operation/device. Reverse
mode checkpoints block boundaries in RAM or optional scratch and recomputes local graphs.
Large streamed inversions still need substantial host RAM. The
[execution contract](docs/adaptive-gpu-execution.md) describes memory admission, mode logs,
floating-point tolerances and the shared-height derivative regression.

Use it by setting `FFNO_FSDP_LAUNCHER` to `scripts/ffno_batched_service_local.sh`, which the template `model_factory.jl` passes to the launch call,
with `CUDA_VISIBLE_DEVICES` choosing the GPUs, `FFNO_FSDP_PYTHON` a Python with CUDA torch. For CPU MPI workers and a remote GPU host, use
`scripts/run_hyades_batched_lm.jl` with `[parallel] enabled = true`. Step-by-step guides:
[eagle7](../examples/inversion_run/start_here_eagle7.md), [any HPC with GPUs](../examples/inversion_run/start_here_general_hpc.md) and
[a GPU host without a scheduler](../examples/inversion_run/start_here_local_cluster_gpu.md).

| Variable | Default | Effect |
| --- | --- | --- |
| `FFNO_BATCHED_MODE` | `auto` | whole graph when possible; `full` forbids fallback; `stream` forces streaming |
| `FFNO_BATCHED_CHUNK_DEPTH`, `FFNO_BATCHED_CHUNK_ROWS` | unset | optional streaming chunk caps; otherwise subdivide only on OOM |
| `FFNO_BATCHED_MEMORY_FRACTION` | 0.75 | memory-admission headroom; actual allocation failure triggers streaming |
| `FFNO_BATCHED_CPU_THREADS` | 1 | CPU pools in the GPU service, separate from Julia worker threads |
| `FFNO_BATCHED_CHECKPOINT_DIR` | host RAM | scratch directory for reverse-mode block checkpoints; intermediate block states remain in RAM |
| `FFNO_BATCHED_VJP_CACHE` | 1 | keep the forward pass of the last VJP (block boundaries and last block output, n_blocks + 1 hidden fields in host RAM, per model) for the next VJP at identical inputs: an LM iteration takes all its VJPs at one atmosphere. 0 frees it after every request; ignored with `FFNO_BATCHED_CHECKPOINT_DIR` |
| `FFNO_BATCHED_DEVICES` | the visible GPUs | comma-separated torch devices, e.g. `cpu,cpu` (one replica per distinct device; one GPU or CPU device is sufficient) |

Every GroupNorm of the final model takes whole-volume statistics in both routes (the FSDP route all-reduces them over
the GPU slabs), so neither result depends on the number of GPUs. `tests/test_height_operator.py` checks the batched
backend and the one-rank FSDP route against `FFNO3D.forward`.

Measured on H with the paper model, whose vertical branch had per-GPU-slab statistics in the FSDP routes, with
`scripts/compare_batched_with_reference.py` (4 November 2026):

| Case | Against | Largest difference |
|---|---|---|
| 256 × 256 × 350, 3 slabs | FSDP on 3 GPUs, same machine | 7.6e-6 dex (float32 rounding) |
| 504 × 504 × 467, 32 slabs | Olivia output, 8 nodes × 4 GPUs assumed | 0.0087 dex (median 0.00065) |

The 504² run took 428 s on 3 T4s, at 11 GB per GPU. `tests/test_batched_backend.py` checks equality with `FFNO3D.forward` for any batch sizes. A complete
run through this service and synthesis has been done on a 64 × 64 crop (spectra finite, line cores where expected). A complete run at 504 × 504, a comparison of the
final spectra with a reference and any comparison of the Ca predictions have not been done yet.

## Package layout

| File | Role |
| --- | --- |
| `src/Types.jl` | grids (with their `ViewGeometry`), vertical axes, atmospheres, magnetic fields, spectral and observation cubes |
| `src/ViewAngle.jl` | view geometry: line-of-sight velocity, path factor, the periodic ray offsets (`ShearPlan`) used by the inclined views, view attributes |
| `src/Parallel.jl` | MPI context, tiles, process grids, scatter/gather, halos, rank-0 GPU coordination |
| `src/Diagnostics.jl` | GPU-control diagnostics and failure records |
| `src/Nodes.jl` | node fields and their expansion onto tiles |
| `src/EOS.jl` | Wittmann EOS adapter (synthesis), ideal-gas test EOS |
| `src/ContinuumOpacity.jl` | Julia continuum opacity |
| `src/PopulationModels.jl` | population interface, six-channel FFNO request, recorded/mock models |
| `src/PopulationMesh.jl` | height mesh with its corona and deep extension, and their VJP and JVP |
| `src/GivenPopulations.jl` | `[population.given]`: populations from files, their preflight and orientation check (forward only) |
| `src/LinePhysics.jl` | FFNO transitions, Muspel line model, Kurucz LTE lines |
| `src/Synthesis.jl` | mixed-source synthesis setup, formal solver, synthesis VJP |
| `src/Observations.jl` | Gaussian PSF observation model, inversion weights |
| `src/ForwardModel.jl`, `src/Objectives.jl` | mock forward model and residual packing |
| `src/Regularization.jl` | vertical (seven-slot) and horizontal regularization |
| `src/DistributedForward.jl` | `HybridForwardModel`, `forward!`, distributed chi-square/regularization |
| `src/Equilibrium.jl` | HSEMHS equilibrium adapter |
| `src/FSDPService.jl` | client and launcher for the persistent GPU service |
| `src/Solvers.jl` | control maps, objective evaluation, pattern-search prototype |
| `src/Gradients.jl` | matrix-free linearization, finite-difference oracle, Taylor checks |
| `src/ProductionGradients.jl` | adjoint gradient of the full objective |
| `src/ScalableSolvers.jl` | bounded L-BFGS and its diagnostics |
| `src/LevenbergMarquardt.jl`, `src/AnalyticJacobian.jl` | dense analytic coupled LM, residuals, acceptance and checkpoints |
| `src/MatrixFreeLM.jl`, `src/MatrixFreeResiduals.jl`, `src/ForwardTangents.jl` | Krylov LM, coupled JVP/VJP and analytic atmospheric tangents |
| `src/IO.jl` | TOML configuration, dry-run summary |
| `src/Execution.jl` | HDF5 inputs/outputs, `run_inversion!`, `run_inversion_files!` |
| `ext/FFNOInversionMuspelExt.jl` | Muspel package extension |
| `scripts/` | `invert.jl`, `dry_run.jl`, Wittmann build, Olivia submission/preflight/runtime scripts, validation drivers |
| `configs/` | minimal example configuration for tests and dry runs |
| `benchmarks/` | mock forward benchmark |

## Tests and validation

What every test checks, how to run them, and the rule that every code change runs the full suite:
[`test/README.md`](test/README.md).

```bash
julia --project=. -e 'using Pkg; Pkg.test()'
julia --project=. benchmarks/mock_forward.jl

# 4 MPI ranks x 2 threads, hybrid runtime
julia --project=. -e 'using MPI; run(`$(MPI.mpiexec()) -n 4 $(Base.julia_cmd()) --project=. --threads=2 test/mpi_hybrid_worker.jl`)'

# one-rank versus four-rank parity, and restart across topologies
julia --project=. scripts/validate_phase4_topology.jl
julia --project=. scripts/validate_phase5_mpi.jl
julia --project=. scripts/validate_phase6_mpi.jl
```

On hyades set `CXX=g++ CC=gcc` after `loadgcc.sh` (its MPI compiler wrappers break the Wittmann library build that several
tests do). The full suite passed on hyades4 on 25 Nov 2026.

`test/runtests.jl` covers types and coordinates, nodes, the parallel runtime, I/O
and configuration, Wittmann and continuum opacity, population backends and the
population mesh, synthesis and Muspel integration, the HSEMHS equilibrium, the
Phase 5 and 6 solvers and gradients, the FSDP protocol, the correction mapping, and
the Olivia setup and preflight scripts, the solver's stops and resume (`test/soft_stop_resume.jl`), the L-BFGS history
reset and ε-active set (`test/lbfgs_history_reset.jl`), non-finite FFNO input as a rejected trial
(`test/nonfinite_trial.jl`), the patience rule (`test/lbfgs_patience.jl`), the diagonal Gauss-Newton preconditioner and its
adaptive stages (`test/lbfgs_preconditioner.jl`), the forward routes with a given density (`test/given_density.jl`), and the views (`test/view_angle.jl`: geometry, Doppler, slanted path,
configuration of the views and outputs, and the μ = 1 identity), the native column-mass axis and given atmospheres (`test/log10m_mode.jl`), and the Muspel continuum
(`test/muspel_eos_continuum.jl`). `test/mpi_camera_worker.jl` checks two views and their cameras on 1 and 2 ranks
(`mpiexec -n R julia --project test/mpi_camera_worker.jl OUT`). The `test/mpi_*_worker.jl` and
`test/olivia_*` files are driven by the validation scripts and the Olivia
regression chain (`scripts/run_olivia_runtime_tests.sbatch`), which also exercises
CUDA/NCCL probes, deliberate CPU and GPU stalls, timeouts and recovery.

Other checks: `scripts/validate_eos_consistency.jl` (HSEMHS table versus Wittmann
library), `scripts/validate_muspel_reference.jl` (synthesis against a Muspel
reference), and `../scripts/compare_service_with_ffnonet.py` (service populations
versus a direct `ffno/ffnonet.py` prediction on the same atmosphere; they should agree to
float32 round-off).

Comparison with RH on FALC (FFNOML-Paper-Scripts: `response_run/falc/build_falc_cmp.py`, `run_cmp_rh.sh`, `run_cmp_ffno.sh`,
`figures/falc/plot_falc_cmp.py`): `FALC_82.atmos` and the centre pixel of `FALC_82_5x5.hdf5`, each with its own nₑ and hydrogen populations, on the mesh,
with `line_center = "atom"` and each code's atoms. RH gives 0.04% between the two atmospheres and FFNO about 1%. Against RH, on 4 November 2026, FFNO's median difference
is about 2% at H alpha and 5% at Ca II 8542, with cores about 10% and 6% deeper. RH treats H Lyman alpha and beta and Ca II H and K in PRD.

## Design documents and reports

- `docs/adr/`: architecture decisions. ADR-001 coordinates and units, ADR-002 FFNO
  population boundary, ADR-004 PRD/Stokes boundaries, ADR-005 grids, observation and
  objective, ADR-006 two-input/two-output contract, ADR-007 vertical regularization,
  ADR-008 mixed-line synthesis, ADR-009 hybrid MPI/threads/GPU, ADR-010 prototype
  solver, ADR-011 matrix-free L-BFGS, ADR-012 HSEMHS equilibrium (supersedes the
  force-balance ADR-003), ADR-013 viewing angle (removed; superseded by the views of
  `docs/multi-view-observations`).
- [`docs/multi-view-observations/`](docs/multi-view-observations/README.md): views, camera datasets and
  several viewpoints.
- [`docs/viewing-angle/`](docs/viewing-angle/README.md): the removed single-view `[view]` route, kept as a
  record of its design, review and validation.
- [`docs/hsemhs-integration/`](docs/hsemhs-integration/README.md): the six-phase
  HSEMHS integration plan. Phases 1–3 are done; MHS modes and equilibrium-aware
  inversion examples are Phases 4–5. The equilibrium VJP is done (below).
- [`docs/equilibrium-adjoint/`](docs/equilibrium-adjoint/README.md): the equilibrium adjoint in the objective gradient
  (HSEMHS `design/adjoint/`, Phase 7).
- `docs/reports/`: validation reports for each phase, the hybrid runtime, the Olivia
  runtime-test guide and the job 2622023 crash investigation.
- [`docs/reports/falc-inversion-experiments/`](docs/reports/falc-inversion-experiments/README.md): FALC (RH Hα and
  Ca II 8542) inverted from a cool start: which lines constrain which layers, what regularization does, and the solver
  changes that mattered (node model, cubic mesh, ε-active set, non-finite trials, the stopping rule).
- ADR-014 STiC node model and ADR-015 diagonal Gauss-Newton preconditioner (`docs/adr/`).

## Known limitations

- **Region `psf_type`/`psf_file` are validated, and the preflight checks the file
  exists, but no per-region spectral PSF is applied.** The only instrumental profile
  is the global `[observation.gaussian_psf]`.
- Stokes I and non-PRD only.
- `equilibrium.model = "mhs"` is rejected until HSEMHS-integration Phase 4. A
  magnetic field is still used by `align = "ptot"` and by synthesis.
- The equilibrium adjoint of the column modes is exact for the solver with its discrete choices fixed (substep counts,
  EOS cells, branches); at an EOS-table slope break it is one-sided. The MHS modes' adjoint (HSEMHS) is exact at a
  stationary state, which their `polish` option reaches; they are not yet runnable here (Phase 4 of the integration).
- STiC Hermite node interpolation has a slope limiter. At flat node profiles its branch pullback need not equal
  derivatives along joint perturbations of the nodes; a single linear gradient cannot represent every direction
  there. `scripts/check_flat_node_derivative.jl` reproduces a 2.17% pairing mismatch in Float64 without the FFNO.
  Check derivatives per variable and across perturbation sizes before attributing slow weak-variable updates to
  conditioning alone. The default node interpolation remains unchanged.
- The adaptive population mesh is rebuilt for each atmosphere, so in an inversion the objective jumps between iterations
  and the gradient (which treats the mesh as fixed) disagrees with finite differences. Use `refinement = "fixed"` and
  `interpolation = "cubic"` for inversions.
- Hα alone does not determine the atmosphere: on FALC every Hα-only run fitted to χ² 0.13–3 with T 1–3 kK off; the joint
  Hα + Ca II 8542 fit recovered log τ −5 … 0 to within about 250 K. The forward model applied to FALC itself gives χ² ≈ 115
  (Hα) and 108 (Ca) against RH. This is model discrepancy at the true atmosphere, not a lower bound on the
  fitted residual; an inversion can compensate with a biased atmosphere.
- The diagonal Gauss-Newton preconditioner is diagonal: it does not capture the trade-off between neighbouring nodes, and on
  a Bifrost crop it has not yet beaten plain L-BFGS.
- FFNO lines are limited to H alpha and Ca II 8542, with the 6-level H and Ca II
  atoms used in training.
- bf16 service precision is inference only and not yet validated for inversions; it needs GPUs with native bfloat16.
- The FSDP service needs CUDA (NVIDIA) GPUs and at least two GPU ranks. The batched service supports forward prediction and analytic JVP/VJP on one GPU or more; its intermediate states require substantial host RAM.
- FSDP results depend on the number of GPUs, by up to about 0.3 dex at isolated points, because `out_gn` in the vertical branch is normalized per slab.
- Identical input columns do not give identical FFNO spectra: on the 5 × 5 FALC models they spread by about 4% of the maximum
  intensity. The cause has not been investigated.
- **Views:** no camera pixel may be finer than the larger grid spacing. Inclined views are sampled from the vertical columns on one
  fixed ray height mesh, with constant extension outside a column's height range. `vlos` controls are rejected with
  camera datasets.

### Camera observations and several viewpoints

The opt-in `[[lines]]`, `[[views]]`, `[[datasets]]` route fits each instrument on its own detector pixels, with inclined rays, spectral response and sky-plane PSF. Kurucz Fe I and FFNO Halpha/Ca sources retain their existing physics. See the [configuration and backend limitations](docs/multi-view-observations/README.md), [phased validation plan](docs/multi-view-observations/implementation-plan.md) and [multi-camera example](../examples/inversion_run/inversion_cameras.toml). A run without datasets fits the observation file on the normal view.
