# Inputs and outputs

A run has two scientific inputs and two outputs; the TOML file only configures them.

| | File | Key | Used in |
|---|---|---|---|
| input | the atmosphere | `[inputs] initial_atmosphere_file` | forward and inversion |
| input | the observations | `[[observations]] file` | inversion |
| output | the spectra | `[outputs] synthesis_file` | both |
| output | the atmosphere | `[outputs] atmosphere_file` | both |

Outputs are overwritten: use a new run directory per experiment. Besides these, a run reads the
[supporting files](#supporting-files): atoms, partition functions, the EOS table and library, line lists and the
networks.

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
| `ne`, `rho`, `pgas` | as temperature | m⁻³, kg m⁻³, Pa | optional, forward only; `ne` and `rho` also in inversions with `[density]` |
| `z_reference_m` | (y, x), time optional first | m | optional, `[density]` on log τ or log m: one reference height per column (the integration constant), that of the native-level anchor's level; with it the anchor defaults to `"native_level"` |
| `top_column_mass` | (y, x), time optional first | kg m⁻² | optional, `[density]` on log τ or z: m₁, the column mass above the top level along the columns, fixed for the whole run (without it: P₁/(μ g) of the initial state) |
| `z_columns_m` | as temperature | m | optional, on z: every column's own heights (given atmosphere, forward; or `[density]`) |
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

### A prescribed density (`[density]`)

With [`[density]`](configuration.md#density-electron_density-densitygeometry) the input's `rho` (and, with
`[electron_density] source = "prescribed"`, its `ne`) are kept as they are while T changes, in an inversion too; P comes
from the EOS table at (T, ρ), with `source = "eos"` nₑ too (the input then has no `ne`), χ₅₀₀ from the continuum with
that nₑ, and the coordinates the axis does not give from trapezoids in z along the columns. On log τ and log m
the absolute height of each column comes from an anchor: by default the total-pressure alignment (P + B²/(2μ₀) at a
reference P_ref at z = 0, as HSEMHS aligns its columns), or, when `z_reference_m` is given, the native level
(log τ₅₀₀ = 0, or the mean log m of the initial τ₅₀₀ = 1 surface) held at `z_reference_m` in each column. Every other
height stays dependent on the reconstructed state. `z_reference_m` is optional: without it nothing about the heights
needs to be known in advance. The atmosphere file then holds `column_mass` (kg m⁻²) and `logtau500` as the backend
reconstructed them, and root attributes `equilibrium_backend = "density"` and `density_*`: the mode, the anchor (type,
value and where it came from), the reference heights and their source, P_ref, the gauge and how many columns the
reference missed (`density_ptot_*`), the χ₅₀₀ source, the quadrature, the μ convention and where m₁ came from.
With `correction = "delta_logrho"` the input may give the start's q as `delta_logrho` (z, y, x; dex), else q starts at
0; the atmosphere output holds the inverted `delta_logrho` and the corrected `rho`. Solver checkpoints keep P_ref, the
gauge, m₁ and the reference heights, and a restart takes them from there; the output
metadata then reports the restored values, with `density_boundary_values_source` saying they came from the checkpoint.
A checkpoint belongs to one atmosphere: its reference ID covers the prescribed ρ, nₑ and per-column heights, so a run
with other densities does not restart from it. Which quantities still use the EOS's own nₑ is in
[Physics](physics.md#prescribed-density-and-electron-density-in-development).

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

## Supporting files

The files a run needs besides the atmosphere and the observations. The examples link them into the run directory
(`examples/*/README.md`); the paths below are those of the example TOML files.

| File | Example path | Given by | Needed |
|---|---|---|---|
| [atoms](#atoms) | `inputs/atoms/atom.h6_tiago2.yaml`, `atom.ca2.yaml` | `[ffno.<species>] atom` | with an `"ffno"` source (the default) |
| [partition functions](#partition-functions) | `inputs/pf_Kurucz.input` | `[synthesis_eos] partition_functions` (default WittBifrostEOS's) | always |
| [EOS library](#eos-library) | `inputs/wittmann/libwitt_ffno.so` | `[synthesis_eos] library` (default: this path when it exists, else WittBifrostEOS's build) | always; the job builds it |
| [EOS table](#eos-table) | `inputs/eos_table_fullz.h5` | `[equilibrium] eos_table_file` | with HSEMHS and for the population mesh |
| [Kurucz line list](#kurucz-line-list) | `inputs/kurucz_6302.list` | `linelist_file` of a `"kurucz_lte"` source | with such a source |
| [checkpoints](#checkpoints) | `training_FFNO3D_zscale_expand_lognlte/3D_sim_train_H.pt`, `_CA.pt` | `[ffno.<species>] checkpoint` | for each species an FFNO line needs, unless given |

Spectral response and PSF files are described with the [observations](views.md#observations), the `--prior` column of
`map_to_box.jl` with [the box on the Sun](views.md#the-box-on-the-sun), and the start checkpoint with
[`initial_controls_checkpoint`](configuration.md#top-level-and-inputs). The continuum opacities, Voigt tables and
Barklem tables (`FFNOInversion.jl/data/barklem/`) come with the packages, and the abundances are built into the EOS
library: no file is needed for them.

The paths of `[ffno.<species>]`, `[synthesis_eos]` and `eos_table_file` are relative to the TOML file; `linelist_file`
is opened as given, so relative to the directory the run starts in (the launch scripts start it in the run directory).
The submission preflight checks that each of these files the run needs exists ([The run directory](run-directory.md));
a model factory file ([Configuration](configuration.md#networks-and-the-synthesis-eos)) lists its own in
`FFNO_INVERSION_ASSETS`.

### Atoms

One YAML file per species, in Muspel's format (`Muspel.read_atom`); the repository's (`inputs/atoms/`, provenance in
`inputs/README.md`) were converted from MULTI3D's atoms with helita. The structure:

```yaml
element:
  symbol: H                                   # the species; Z from it
  abundance: 12.0                             # optional: Muspel's solar table otherwise
  atomic_mass: {value: 1.008, unit: u}        # optional
atomic_levels:                                # any ids; ordered by energy
  lev1: {energy: {value: 0.0, unit: cm^-1}, g: 2, stage: 1, label: H BF N=1}
  lev2: {energy: {value: 82257.172, unit: cm^-1}, g: 8, stage: 1, label: H BF N=2}
  # ...
  lev1_ion1: {energy: {value: 109754.578, unit: cm^-1}, g: 1, stage: 2, label: H CONT}
radiative_bound_bound:
  - transition: [lev3, lev2]
    f_value: 0.6411
    profile_type: Voigt                       # Voigt, PRD, Gaussian or Doppler
    broadening:
      - {type: Natural, value: 570100000.0, unit: s^-1}
      - {type: Stark_quadratic, c_4: {value: 0.0, unit: cm^3 / s}}
      - {type: Stark_linear_Sutton, n_upper: 3, n_lower: 2, coefficient: 1.0}
      - {type: VanderWaals_Unsold, h_coefficient: 1.0, he_coefficient: 0.0}
    wavelengths: {type: MULTI, nλ: 101, qmax: 100.0, q0: 2.0, qnorm: {value: 8.0, unit: km / s}}
radiative_bound_free: []                      # required, may be empty
```

- **Levels.** `energy` is `{value, unit}` with unit `cm^-1`, `eV` or `J`; `g` the statistical weight (J = (g − 1)/2);
  `stage` 1 for the neutral; `label` the term, from which LS coupling gives the Landé factors (`CA II 3P6 4P 2PO 3/2`)
  unless a level has `lande`. Sorted by energy, the levels are the population axis, the last one the next ion.
- **Lines.** Every bound-bound line whose centre falls in a window of an `"ffno"` source is synthesized from the
  network's populations. `broadening` takes `Natural`, `Stark_quadratic` (`c_4`, or Traving's recipe),
  `Stark_linear_Sutton`, `VanderWaals_Unsold`, `VanderWaals_ABO` (`σ`, `α`; without them from the Barklem tables, else
  Unsöld, as RH) and `VanderWaals_Deridder_Rensbergen`; unknown types are ignored with a warning. `wavelengths` (an
  RH, MULTI or explicit grid) must be present for Muspel to read the line but is not used: the windows are the run's.
- **Not read:** collisional rates (`collisional`) and the bound-free cross sections of these atoms; the continuum
  comes from Muspel's own tables.
- **Must match the network.** The atom's number of levels is the species' level count and must equal the
  checkpoint's output channels (6 for H and Ca II, the continuum included). Networks exist for H and Ca II.
  A species is predicted only when a window holds one of its lines: H populations do not enter the continuum or the
  broadening of other lines (neutral H comes from the EOS, or from a given atmosphere's own).
- **Sublevel atoms.** A file with `parent_atom: <file>` (relative to it) and a `parent: <id>` on each level splits the
  parent's levels into sublevels on the parent's populations, such as the hydrogen fine-structure atom
  ([Physics](physics.md#zeeman-patterns-and-the-hydrogen-fine-structure-atom)). The g of a parent's sublevels must add
  up to its g.

### Partition functions

`scripts/pf_Kurucz.input` is RH's `pf_Kurucz.input`, taken from RH as it is. Use the same file for the EOS table
([below](#eos-table)).

### EOS library

`libwitt_ffno.so` is WittBifrostEOS's `libwitt`: Wittmann's EOS in C++, with the entry points of the synthesis. It is
compiled for the machine that loads it, so the launch scripts build it inside the job when it is missing:

```bash
julia --project=FFNOInversion.jl FFNOInversion.jl/scripts/build_wittmann_backend.jl inputs/wittmann/libwitt_ffno.so
```

It needs a C++ compiler (`CXX`, default `g++`; [Installation](installation.md)). The abundances are built in (99
elements, log₁₀ number fractions); no abundance file is read. A library from an older FFNOInversion is refused: "… is
not WittBifrostEOS's libwitt …; rebuild it with scripts/build_wittmann_backend.jl".

### EOS table

`eos_table_file` is HSEMHS's table of ln ρ, ln nₑ and ln χ₅₀₀ on a ln T × ln P grid, as bicubic Hermite nodes (`X`, `Y`, `<field>/f`, `fX`, `fY`, `fXY`, `flags`), with its SHA-256 and the
build settings in the attributes. It is built in the HSEMHS repository with `[run] mode = "eos_table"`:

```bash
cd HSEMHS && julia --project=. scripts/run.jl config/eos_table_bifrost385_fullz.toml   # writes cache/eos_table_fullz.h5
```

The run checks that the table:

- is intact: "EOS table <p>: SHA-256 mismatch";
- was built with the synthesis's partition functions ([above](#partition-functions)) and the library's built-in
  abundances (`abundances = "wittmann_default"`, HSEMHS's default): "the HSEMHS EOS table was built with partition
  functions <sha> but synthesis uses <sha>".

A forward run of a given atmosphere (its own ne, ρ, P) needs the table only for the population mesh. `FFNOInversion.jl/scripts/validate_eos_consistency.jl LIBWITT TABLE` compares the table's ρ and nₑ with the
library's.

### Kurucz line list

The lines of a `{mode = "kurucz_lte", linelist_file = "..."}` source, in LTE, in Kurucz's K94 (gfall) fixed format as RH
reads it; `inputs/kurucz_6302.list` is an example. One line per record, at least 97 characters; blank lines and lines
starting with `#` are skipped:

| Columns | Content |
|---|---|
| 1–35 | λ (nm, air; vacuum below 200 nm), log gf, the species code Z.ss (26.00 Fe I, 20.01 Ca II), the energy of the first level (cm⁻¹; a negative, predicted, energy counts by its magnitude), as RH's `sscanf`: the fields may abut |
| 36–41, 42–51 | J and the label of the first level |
| 54–63, 64–69, 70–79 | energy (cm⁻¹), J and label of the second level |
| 80–99 | log γ_rad (s⁻¹), log γ_Stark and log γ_vdW (per perturber, s⁻¹ cm³); 0 is "not given": A_ul and no Stark broadening. A log γ_vdW ≥ 20 is ABO's σ.α (σ in a₀², α the fraction) |
| 145–149, 150–154 | optional Landé factors of the first and second level, × 1000 |

Isotope and hyperfine columns are not read. The levels are ordered by energy; g = 2J + 1. Van der Waals broadening is
ABO from the list's σ.α, else from the Barklem tables for a neutral atom (orbitals from the labels), else the list's
γ, else Unsöld. Landé factors without columns 145–154 come from LS coupling of the labels; a line with neither is not
split. The lines whose centre falls in the window are used ("no Kurucz lines overlap configured region" when none
does); a line of an FFNO transition in the same window is dropped, as the FFNO line replaces it. Records shorter than
97 characters are read as `λ[Å] species loggf Elow[eV] Eup[eV]` but carry no element and are refused by the synthesis.

### Checkpoints

One trained network per species, `MODEL_DIR/3D_sim_train_<species>.pt` of the Python pipeline
([Pipeline](pipeline.md)): a PyTorch dictionary with `model_state`, `normalization_stats` (`mean_X`, `std_X`, `mean_Y`,
`std_Y`) and `io_metadata` (`Cin`, `Cout`). The GPU service loads it; it checks that `Cin` is 6 (the inputs log₁₀ T, vx,
vy, vz, log₁₀ nₑ, log₁₀ ρ), that `Cout` equals the atom's levels ("checkpoint Cout differs from configured
level_names") and that the weights fit the architecture exactly. Two more things must match the checkpoint:

- **The species**: the network of `[ffno.CA]` is built with `atoms = ["CA"]` (`factory_kwargs` of its
  `FSDPModelSpec`), which sets the LTE tables of the output head. They are not in the checkpoint: a factory file that
  leaves it out gives a Ca II network H's tables, and wrong populations without an error.
- **The architecture**: a checkpoint trained with other `MODEL_CONFIG` values than the defaults
  ([Python configuration](python-config.md)) needs them in `[ffno.<species>] model_config` (or the same
  `FFNOML_MODEL_CONFIG` JSON in the service's environment). `FFNOML_OUTPUT_MODE`, if set, must be `"level_fraction"`.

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
