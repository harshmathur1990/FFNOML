# Configuration reference

A run is one TOML file. The example files ([`examples/forward/forward.toml`](../examples/forward/forward.toml),
[`examples/inversion/inversion.toml`](../examples/inversion/inversion.toml)) list every key with its alternatives as
comments. This page says what each key does and when to change it. Check a file without running anything:

```bash
julia --project=FFNOInversion.jl FFNOInversion.jl/scripts/dry_run.jl CONFIG.toml
```

Input and output paths are relative to the directory the run starts in (the run directory); `eos_table_file`, the
files of `[[observations]]`, `[ffno.<species>]` and `[synthesis_eos]` are relative to the TOML file. Unknown keys in
`[equilibrium]`, `[population]`, `[ffno.<species>]`, `[synthesis_eos]` and `[[observations]]` are errors; elsewhere
they are ignored, so check spelling with the dry run.

## Top level and `[inputs]`

**`mode`** (`"inversion"`): `"forward"` computes the spectra of the given atmosphere and stops; no observations,
controls or solver are read. `"inversion"` fits the atmosphere to the observations. `[solver] max_iterations = 0` in
an inversion file also runs it as a forward run, which is a quick way to see the starting atmosphere's spectra.

**`initial_atmosphere_file`**: the atmosphere ([Inputs and outputs](io.md#the-atmosphere)). In an inversion it gives
the grid, the start values of the controls, and every field that is not inverted.

**`time_index`** (1): which snapshot to read when the datasets have a leading time axis.

**`initial_controls_checkpoint`** (none, LM only): start the controls from another LM run's checkpoint instead of
sampling the atmosphere, e.g. to continue a fit with new weights or new observations. Only the accepted control values
are taken; damping and step radius start afresh. The atmosphere file must be the one that run used (same grid,
reference and control layout). A run that resumes its own checkpoint ignores it.

## `[outputs]`

**`synthesis_file`**, **`atmosphere_file`**: the two outputs; they must differ and are overwritten.

**`intensity_units`** (`"si"`): the per-frequency unit of the written spectra and of each line's `normalization`:
`"si"` J s⁻¹ m⁻² Hz⁻¹ sr⁻¹ (RH's), `"cgs"` erg s⁻¹ cm⁻² Hz⁻¹ sr⁻¹ (STiC's). Each line's `normalization` then divides
them. Observations in absolute units are converted, whichever of the two you choose.

**`wavelength_frame`** (`"air"`): the frame of the written `wavelength_m`, a label only; the wavelengths of the lines are
always given in air and synthesis always runs in vacuum.

**`views`**: views no observation has, written but not fitted: `"normal"` (from directly above, μ = 1) and tables `{name, mu,
azimuth_deg}` ([Views](views.md#views)). A run without observations writes the view from above by itself.

## `[atmosphere]`

**`vertical_coordinate`**: the axis of the input columns. `"log10tau500"` (log optical depth at 500 nm), `"log10m"`
(log column mass, kg m⁻²) or `"z"` (height, m). It decides which equilibrium mode runs, where the pressure boundary
comes from, which node key the controls use, and how the optical depth is integrated ([Inputs and
outputs](io.md#the-atmosphere)). Use the axis your atmosphere was made on; an inversion is usually on log τ.

**`storage_order`** (`"julia"`): `"python"` for files written by NumPy, h5py or C (row-major), whose dimensions are
reversed on reading; `"julia"` for files written by HDF5.jl. A wrong value shows up as a shape error or a transposed
cube.

**`vz_positive`** (`"up"`): `"down"` when the file's vz is positive downward. The input and output vz are negated;
nothing else changes (vlos, the controls' velocity, is always positive toward the observer).

**`atmos_model_format`** (`"hdf5"`), **`atmos_directory`**, **`temperature_floor_k`**: read a MULTI3D run directory
(`"multi3d"`) or IRIS/MURaM FITS cubes (`"iris"`) directly, forward only; cells colder than the floor are raised to it
(default 3250 K for iris, 0 for multi3d).

**`[atmosphere.datasets]`**: the names of the datasets in the file: the axis (`logtau500`, `log10m`, or `z_m` with
`x_m`, `y_m`), `temperature`, the velocity, and optionally `vturb` (zero without it) and the field (B = 0 without it).
The velocity is `vx`, `vy`, `vz` (the local frame: z up, x and y the box axes) or, in the observer's frame, `vlos`
(along the main view's line of sight, positive toward the observer) with `vx_sky`, `vy_sky` (along the image axes,
zero when absent). The field is `Bx`, `By`, `Bz` or, in the observer's frame, `Blos`, `Bhor` and `azi` (the transverse
strength and its azimuth on the sky from the image's +x axis, radians), all three or none. Forward runs may also map `ne`, `rho`, `pgas` and `hydrogen_populations`: then the
equilibrium is not solved and what is given is used as is ([A given atmosphere](io.md#a-given-atmosphere)).
`z_columns_m` gives every column its own heights (forward, given atmosphere, on z; or any run with `[density]` on z).
With [`[density]`](#density-electron_density-densitygeometry) an inversion too maps `rho` (required) and `ne`
(required with `[electron_density] source = "prescribed"`, refused with `"eos"`), and on
log τ or log m optionally `z_reference_m`; `top_column_mass` on log τ or z; `delta_logrho` (the start's density correction,
with `correction = "delta_logrho"`) ([Inputs and
outputs](io.md#a-prescribed-density-density)). `pgas` and `hydrogen_populations` are refused with `[density]`.

## `[equilibrium]`

HSEMHS turns T (and B) into pressure, density, electron density, the derived axis (heights, or τ₅₀₀ on z) and χ₅₀₀,
column by column, at every evaluation.

**`backend`** (`"HSEMHS"`), **`model`** (`"column_hse"`): `"column_hse"` is hydrostatic equilibrium per column; `"mhs"`
is magnetohydrostatic equilibrium, ∇P = ρg + J×B, solved by HSEMHS's Poisson modes (mhs-poisson-ltau, -logm, -z) from
the column HSE below a cut, with the column HSE above it. A field that is zero everywhere selects the column HSE.
Both have their adjoint and their tangent, so both invert with L-BFGS and matrix-free LM. MHS costs much more per
evaluation; a common recipe is to converge with `"column_hse"`, then refine with `"mhs"` from the result.

**`[equilibrium.poisson]`** (`model = "mhs"`): HSEMHS's Poisson options under their own names: on log τ
`logtau_cut` (−4; the solved region lies below it), on log m `logm_cut`, on z `z_cut_m` (1 Mm), and `max_steps`,
`cg_tol`, `cg_maxit`, `precond`, … (HSEMHS's `[poisson]` section). `polish` (3) Newton steps bring the solve to the
stationary point the derivatives differentiate; keep it ≥ 3 in inversions. `layer_scales` (`"initial"`): the solve
weights the force balance of each layer by the medians over the columns of the scale height and the layer thickness;
`"initial"` keeps those of the initial atmosphere for the whole run, so that the derivatives stay consistent as columns
reorder, `"median"` takes them anew at every solve. `warm_start` (false; log axes) starts each
solve from the last valid one instead of the column HSE: faster in an inversion, at the cost of a small dependence on
the history.

**`eos_table_file`**: the HSEMHS EOS table. It must be built with the same partition functions and abundances as the
synthesis EOS library; the run checks this. The population mesh also needs it.

**`eos_model`** (`"lte"`): `"nlte"` uses HSEMHS's non-equilibrium hydrogen EOS (the hydrogen ionisation of Bifrost runs
with it), with a table built for that model. It changes P, ρ, nₑ and χ₅₀₀, hence the network inputs and the τ scale.

**`gravity_m_s2`** (274.0): surface gravity.

**`on_nonconvergence`** (`"reject_trial"`, or `"abort"`): what an MHS solve that does not converge does: the trial is
rejected and the step shortened, or the run stops. An equilibrium that fails outright (outside the EOS table, a column
that folds) stops the run with the reason.

**`[equilibrium.column_ltau]`**, **`[equilibrium.column_logm]`** (log axes): the τ-hydrostatic top closure (log τ) or
P = g m (log m) fixes the pressure, so there is no boundary to set. `align` (`"ptot"`) shifts the columns vertically
so that one total pressure P + B²/2μ₀ lies at one height in all of them, which makes the heights (and the corona above
them) comparable between columns; `"none"` keeps each column's own zero. `align_reference` (`"initial"`) is that
pressure: fixed from the initial atmosphere's median, which an inversion needs, because the median of each new
solution moves the heights of every column at once and its derivative is not smooth; `"median"` recomputes it every
time (forward runs only), a number fixes it (ln P in Pa).

**`[equilibrium.column_z]`** (z axis): `anchor` (`"bottom"`, `"top"`, `"height"` with `z_ref_m`) and the pressure
there, `P_ref_pa` (required), from which the pressure is integrated through the column. `tau_top` (`"exp_tail"`) is the
optical depth assigned above the top level: an exponential tail, half a cell, or zero. `n_sub` (4), `adapt` (true),
`rk_tol` (1e-6), `n_sub_max` (64) and `H_max_m` (5 Mm) control HSEMHS's integrator: substeps per cell, adaptive
refinement to the tolerance, the most substeps, the largest scale height. The defaults are accurate; raise `n_sub_max`
only if HSEMHS reports unresolved cells.

## `[density]`, `[electron_density]`, `[density.geometry]`

In development ([Physics](physics.md#prescribed-density-and-electron-density-in-development)). A `[density]` section
selects the prescribed-density backend instead of HSEMHS, in forward runs and inversions: ρ is the input's (ρ_ref) and
stays fixed while T changes, or, with `correction = "delta_logrho"`, ρ = ρ_ref 10^q with q an inverted control; P = P(T, ρ) from the EOS table; nₑ the input's (fixed) or the EOS table's nₑ(T, P) at that P
(recomputed with T); χ₅₀₀ from the 500 nm continuum with that nₑ; z, τ₅₀₀ and m are integrated along the native axis
(trapezoids in z). Without `[density]` nothing changes. The table in Physics says which quantities use which nₑ.

| Key | Values (default first) | |
|---|---|---|
| `[density] reference` | `"prescribed"`, `"hse"`, `"mhs"` | `"prescribed"`: the input's `rho`. `"hse"`, `"mhs"`: ρ_ref is HSEMHS's column HSE or MHS density, recomputed from T (and B) at every evaluation with the `[equilibrium]` settings of that model (`model` may be left out; `column_*`, `poisson` as for HSEMHS). They need `correction = "delta_logrho"` and `[electron_density] source = "eos"`, take no `rho` dataset, and default `chi500` to `"eos_table"`, HSEMHS's. At q = 0 the run is the HSE (MHS) inversion, bitwise |
| `[density] correction` | `"none"`, `"delta_logrho"` | `"delta_logrho"`: ρ = ρ_ref 10^q, q = log₁₀(ρ/ρ_ref) the control `delta_logrho` (required in an inversion), applied anew from the immutable ρ_ref at every evaluation; the start's q is the `delta_logrho` dataset, else 0 |
| `[electron_density] source` | `"prescribed"`, `"eos"` | required section; `"prescribed"`: the input's `ne`, fixed; `"eos"`: the EOS table's nₑ(T, P) at P(T, ρ), with its derivatives (no `ne` dataset) |
| `[density.geometry] anchor` | `"total_pressure"`; `"native_level"` when `z_reference_m` is given; also `"tau_unity"`, `"top"` | log τ and log m only (a z axis is its own heights); a configured anchor overrides the default |
| `[density.geometry] anchor_value` | log τ: 0; log m: the mean log₁₀ m of the initial τ₅₀₀ = 1 surface | `"native_level"` only: its level, in the axis's unit; must lie inside the axis |
| `[density.geometry] reference_heights` | `"dataset"` with `z_reference_m`, else `"initial"` | `"native_level"` and `"top"` only: the height of the anchored level in each column; `"initial"`: the initial atmosphere's heights under the total-pressure alignment (an input on log τ or log m has none of its own), `"zero"`: flat (logged) |
| `[density.geometry] chi500` | `"continuum"`, `"eos_table"` | `"eos_table"`: the EOS table's χ₅₀₀(T, P); consistent with `source = "eos"`, experimental (warned) with a prescribed nₑ, whose value it does not carry |
| `[density.geometry] top_column_mass` | `"initial"` | log τ and z: m₁ is fixed once at the start (the `top_column_mass` dataset, else P₁/(μ g) of the initial state) and frozen; `"hydrostatic"` was removed |

**Anchors** (log τ and log m). The native axis fixes every column's spacing; the anchor fixes its absolute height (the
corrugation between columns), [Physics](physics.md#coordinates-on-the-native-axis-and-the-anchors):

- `"total_pressure"` (default without `z_reference_m`): HSEMHS's alignment. Each column is shifted so that
  P_tot = P + B²/(2μ₀) equals one reference P_ref at z = 0, and then all columns by one gauge that puts the initial mean
  height of τ₅₀₀ = 1 at zero. P is that of the present (T, ρ); ρ is not changed. P_ref is the median over all columns of
  the initial atmosphere's bottom P_tot (HSEMHS's `align_reference = "initial"`); P_ref and the gauge are fixed once at
  the start and never recomputed, also not on a restart, which takes them from the checkpoint. A temperature or field
  change then moves each column as a whole (on log m its spacing is ρ's alone), with exact derivatives.
- `"native_level"` (default with `z_reference_m`): the height of one native level (`anchor_value`) stays at its
  reference height in each column (`z_reference_m`, or the initial aligned heights). On log m with ρ prescribed, z then
  does not move at all.
- `"tau_unity"`: z(τ₅₀₀ = 1) = 0 in every column (its derivative kinks where τ = 1 crosses a level). `"top"`: the top level
  at the reference heights.

Precedence: a configured `anchor` is used as given; without it the `z_reference_m` dataset selects `"native_level"`,
its absence `"total_pressure"`. Contradictions are errors: `z_reference_m` or `reference_heights` with
`"total_pressure"` or `"tau_unity"`, `anchor_value` with any anchor but `"native_level"`.

**Top column mass m₁** (log τ and z). m (output and later column-mass terms) is integrated down from m₁, the mass
above the top level along the columns. It is fixed once at the start: the `top_column_mass` dataset when given, else
P₁/(μ g) of the initial state (the log says which), and kept through every iteration, rejected trial and restart (the
checkpoint holds it), so δm₁ = 0. On log m, m₁ is the axis.

Examples (only the density-specific parts; the rest as in `examples/inversion/inversion.toml`):

```toml
# log tau: total-pressure alignment (default), m1 from the initial state
[atmosphere]
vertical_coordinate = "log10tau500"
[atmosphere.datasets]
logtau500 = "logtau_500"
temperature = "temperature"
rho = "rho"                            # kg m^-3, prescribed
ne = "ne"                              # m^-3, prescribed
# Bx, By, Bz = ...                     # enter P_tot = P + B^2/(2 mu0) of the alignment
[equilibrium]
eos_table_file = "inputs/eos_table_fullz.h5"
eos_model = "nlte"                     # Kurucz LTE lines need it with [density]
gravity_m_s2 = 274.0
[density]
reference = "prescribed"
correction = "none"
[electron_density]
source = "prescribed"
# [density.geometry]                   # all defaults
# anchor = "total_pressure"
```

```toml
# log m: the initial heights of one native level kept (z_reference_m), so z does not move with T
[atmosphere]
vertical_coordinate = "log10m"
[atmosphere.datasets]
log10m = "log10m"
temperature = "temperature"
rho = "rho"
ne = "ne"
z_reference_m = "z_reference"          # (y, x) [m]: the height of the anchor level in each column
[equilibrium]
eos_table_file = "inputs/eos_table_fullz.h5"
[density]
[electron_density]
source = "prescribed"
[density.geometry]
anchor = "native_level"                # the default with z_reference_m
anchor_value = 0.5                     # log10 m [kg m^-2] of the anchored level
```

```toml
# z: the heights are the grid (no anchor); m1 from a dataset
[atmosphere]
vertical_coordinate = "z"
[atmosphere.datasets]
z_m = "z"
x_m = "x"
y_m = "y"
temperature = "temperature"
rho = "rho"
ne = "ne"
top_column_mass = "m1"                 # (y, x) [kg m^-2], optional
# z_columns_m = "z_columns"            # every column's own heights
[equilibrium]
eos_table_file = "inputs/eos_table_fullz.h5"
[density]
[electron_density]
source = "prescribed"
```

`[equilibrium]` then takes only `eos_table_file` (required), `eos_model` and `gravity_m_s2`; `model`, `backend`,
`on_nonconvergence`, `[equilibrium.column_*]` and `[equilibrium.poisson]` are errors, except with `reference = "hse"` or
`"mhs"`, where `[equilibrium]` is HSEMHS's full section for the reference. The geometry keys are in
`[density.geometry]` because the top-level `geometry` key ([[observations]] geometry) is a string.

Refused combinations: Kurucz LTE lines with `eos_model = "lte"` and a prescribed nₑ (their lower levels take Wittmann's
own nₑ; with `"nlte"` they take the prescribed one, and with `source = "eos"` the two agree); an `ne` dataset with
`source = "eos"`; any anchor key, or `z_reference_m`, on z; `anchor_value` with any anchor but
`"native_level"`; `z_reference_m` or `reference_heights` with `"total_pressure"` or `"tau_unity"`; `top_column_mass` on
log m; `top_column_mass = "hydrostatic"`; `z_reference_m` with `reference_heights` other than `"dataset"`; a snapshot
(`atmos_model_format`) input. Spherical views with columns along an inclined main view stay refused, as without `[density]`. The submission
preflight makes the same checks of these sections and of the datasets' shapes.

## `[grid]`

**`dx_m`**, **`dy_m`**: the horizontal spacing in metres; columns are periodic. With `x_m`, `y_m` datasets they may be
left out, and must agree if given. They set the network's wavenumbers, the PSF in pixels and the horizontal
regularization, so they must be the true spacing.

## `[[lines]]`

One table per spectral window, all synthesized together.

**`name`**: how the observations refer to it.

**`start_angstrom`**, **`step_angstrom`**, **`count`**: a uniform grid of air wavelengths (vacuum below 200 nm). With
observations it may be left out: it is then made finer and wider than the data ([Observations](views.md#observations)).
Line wings matter for the photosphere, so keep a few Å around the core where the data have them.

**`normalization`**: the written and observed spectra are `intensity_units` divided by it, e.g. the disk-centre
continuum, so that the data are of order 1. Overlapping lines must use the same value. With absolute data it may be left
out: it is then the observed continuum.

**`[[lines.sources]]`**, or `sources = [...]` (`[{mode = "ffno"}]`): one or more per line, sharing one formal solution so
that blends add up. `mode = "ffno"`: every bound-bound line of the atoms of [`[ffno]`](#networks-and-the-synthesis-eos)
whose centre lies in the window, from the network's NLTE populations. `mode = "kurucz_lte"` with `linelist_file`: the lines of a Kurucz list, in LTE. A window
with no line centre is an error that lists the lines available. Only Hα and Ca II 8542 have been checked against RH and
MULTI3D.

## `[population.mesh]`

The networks were trained on simulation height grids; each column is interpolated onto a height mesh, extended above
and below, and the populations are interpolated back ([Physics](physics.md#population-mesh)).

**`enabled`** (true): `false` gives the networks the input grid itself (forward only). On a log τ grid that is far
from what they were trained on; use it only for inputs already on such a height grid.

**`refinement`** (forward `"adaptive"`, inversion `"fixed"`): `"adaptive"` builds a mesh for each atmosphere with only
the levels it needs (fewer levels, less GPU memory, same accuracy); `"fixed"` uses one mesh always. An inversion must
use `"fixed"`: a mesh that changes with every trial makes the objective jump and the gradient wrong.

**`interpolation`** (`"linear"`): `"cubic"` interpolates with natural cubic splines. Linear interpolation puts a kink
in the objective wherever a column point crosses a mesh height, where solvers stall; use `"cubic"` in inversions.

**`bottom_m`**, **`top_m`** (−1 Mm, 14 Mm): the extent the networks see. It changes the lines more than the resolution
does: keep it at the training range.

**`spacing_m`**, **`uniform_top_m`**, **`stretch`**, **`max_spacing_m`** (fixed mesh: 20 km up to 4.5 Mm, then ×1.01
per level up to 100 km): the fixed mesh, 452 levels. Coarser spacing saves GPU memory; the network was trained on
12–30 km spacing. **`heights_m`**: an explicit mesh, top first, instead.

**`min_spacing_m`**, **`max_spacing_m`**, **`growth`** (adaptive: 10 km, 200 km, 1.2), **`lnT_step`**,
**`log_ne_step`**, **`log_rho_step`**, **`velocity_step_m_s`** (0.05, 0.1, 0.1, 1000 m/s): the adaptive mesh takes, in
every interval, the spacing that keeps the change per level of ln T, log₁₀ nₑ, log₁₀ ρ and each velocity below these
steps, the smallest over all columns, between the two spacings, with neighbouring steps differing by at most `growth`.
Smaller steps give more levels. **`extend`** (true): `false` keeps the mesh within the columns' own heights, without
corona or deep extension; this changes the lines by several per cent.

**`nabla`** (0.13): d ln T / d ln P of the hydrostatic extension below a column's bottom.

**`corona_temperature_k`**, **`corona_transition_m`** (1 MK, 240 km): above a column's top, T rises to this
temperature over this height, in hydrostatic equilibrium. The deep populations respond to it, because the network is
not local in height. 0 K holds the top values instead.

## `[population.given]` (forward only)

Populations read from files instead of predicted, e.g. to check the synthesis with a NLTE code's own populations.
Species not listed still come from the networks; when all are listed no service starts. A species listed must be
needed by a line of the run ("the run's lines need no H populations; remove the file"); its `[ffno.<species>]` then
needs only `atom`.

**`format`** (`"multi3d"`): MULTI3D's `out_pop`, or `"hdf5"`: `populations/<species>` of a forward run's atmosphere
file. **`[population.given.files]`**: one file per species, `H = "…"`, `CA = "…"`. **`orientation`** (`"auto"`): how
the file's columns map onto the atmosphere's; `"auto"` finds it by correlating MULTI3D's τ₅₀₀ (**`tau500`**, beside the
file by default) with the temperature and refuses below **`min_correlation`** (0.5); or name one: `identity`,
`flip_x`, `flip_y`, `rotate_180`, `transpose`, `transpose_flip_x`, `transpose_flip_y`, `transpose_rotate_180`.

## Networks and the synthesis EOS

```toml
[ffno.H]
checkpoint = "training_FFNO3D_zscale_expand_lognlte/3D_sim_train_H.pt"
atom = "inputs/atoms/atom.h6_tiago2.yaml"

[ffno.CA]
checkpoint = "training_FFNO3D_zscale_expand_lognlte/3D_sim_train_CA.pt"
atom = "inputs/atoms/atom.ca2.yaml"

[synthesis_eos]
library = "inputs/wittmann/libwitt_ffno.so"
partition_functions = "inputs/pf_Kurucz.input"
```

One `[ffno.<species>]` table per species a network may predict (the name in any case: `[ffno.ca]` is `CA`). A run
predicts only the species with a line in a window of an `"ffno"` source: without an H line no H network is loaded, and
without any FFNO line no service starts. A window whose source finds no line of these atoms is an error. The service is
the only part of a run that uses GPUs: a run of Kurucz lines, or whose every needed species is given, runs on CPUs alone
(`ffno_service_required`; [run directories](run-directory.md#gpus-only-for-the-ffno-service)).

**`atom`**: the species' atom file ([Inputs and outputs](io.md#atoms)); its lines are the FFNO lines and its levels the
populations. **`checkpoint`**: the trained network ([Checkpoints](io.md#checkpoints)); not needed for a species given in
[`[population.given]`](#populationgiven-forward-only). **`model_config`** (none): overrides of the network's
architecture, as `{width = 48}`, for a checkpoint trained with other settings than the final model
([Python configuration](python-config.md)). **`checkpoint_sha256`** (none): an identifier recorded in the
provenance; without it `FFNO_<SPECIES>_CHECKPOINT_HASH` from the environment, else "unrecorded". Nothing compares it with
the file.

**`[synthesis_eos]`** (optional): the Wittmann EOS of the synthesis ([EOS library](io.md#eos-library)). **`library`**:
by default `inputs/wittmann/libwitt_ffno.so` (`.dylib` on macOS) beside the TOML file when it exists, as the launch
scripts build it there, else WittBifrostEOS's own build. **`partition_functions`**: by default WittBifrostEOS's file.
The EOS table must have been built with the same partition functions.

**A model factory file** replaces both tables for setups they do not cover (other population models, other networks):
plain Julia defining `FFNO_INVERSION_FACTORY::InversionModelFactory`, given as the second argument of `invert.jl` or as
`FFNO_INVERSION_FACTORY` to the Slurm scripts ([The run directory](run-directory.md#the-files-of-a-run-directory)). In
Julia, `default_model_factory()` is the model the tables describe, and `load_model_factory(path)` loads a file.

## `[physics]`

**`redistribution`** (`"non_prd"`): complete redistribution, the only one. Resonance lines (Lyman, Ca II H and K) need
partial redistribution and are not reliable in their cores.

**`line_center`** (`"air"`): where FFNO line profiles are centred. `"air"`: laboratory wavelengths (Hα 6562.80 Å,
Ca II 8542.09 Å, air; `"reference"`, the former name, means the same). `"atom"`: the atom file's level energies, as RH with unmodified atoms (+0.16 Å at Hα,
−0.03 Å at Ca II 8542); use it to compare with a code that uses those atoms, or with observations calibrated that way. The
wavelength-zero check of the observations ([views](views.md)) compares their line cores with the same wavelengths.

**`ffno_population_limit`** (1.09): far outside its training data the network can predict more of a species than ρ
holds. Synthesis then scales all its levels down to this multiple of what ρ holds (MULTI3D solutions reach 1.086 for H).
0 turns it off. The atmosphere file keeps the raw populations.

**`ffno_no_inversion`** (true): caps the upper level of every FFNO line where its opacity would turn negative.

**`continuum_populations`** (`"eos"`): the continuum takes hydrogen from the EOS (or a given atmosphere's own), never
from the network; the only choice. The FFNO lines take neutral H for their broadening from the same source, so no line
needs the H populations but the H lines themselves.

**`stokes`** (`["I"]`): the Stokes components a run without observations synthesizes, in I, Q, U, V order: any of them, e.g.
`["I", "Q", "U", "V"]` or `["I", "V"]`; the field is in tesla. With observations their own `stokes` say it.

**`formal_solver`**: `"scalar"` (Stokes I, without polarization), `"delo-linear"` (the 4 × 4 polarized solver, the
scalar one's scheme) or `"delo-bezier"` (cubic DELO-Bezier, as RH and STiC: more accurate on a given grid, without
sub-steps; [Physics](physics.md#zeeman-patterns-and-the-hydrogen-fine-structure-atom)). By default `"delo-linear"` when
`stokes` asks for Q, U or V, `"scalar"` for Stokes I alone, so a run without them gives the same Stokes I as before. A
Stokes solver with Stokes I alone gives the Zeeman-split Stokes I of the atmosphere's field (to fit B from Stokes I).
`"scalar"` with Q, U or V is refused. With a Stokes solver the lines are split by their Zeeman patterns (Landé factors
from the atom file or the Kurucz list); a line without Landé factors is unpolarized, with a warning naming it.

## `[[observations]]`, `[frame]`, `geometry`, `[camera_rays]`, `[spherical]`

The data, or the instruments to synthesize, and where they look from: [Views, cameras and spherical
geometry](views.md).

## `[regularization]`

The objective is χ² (per data point) plus, per term, `regularize` × weight × the mean square of the penalised quantity
over the whole cube. Each field is first divided by its `[regularization.scales]` entry, so a penalty of 1 means a
change of one scale unit. The log reports the total as `regularization`.

**`[regularization.vertical]`**: seven slots, STiC's: temperature, vlos (along the main view's line of sight; vz at
μ = 1), vturb, B, inclination (to the line of sight), azimuth (on the sky), pgas_boundary. The sky components have no
slot.

Differences of the azimuth, in height and horizontally, take the shortest way round: +179° and −179° are 2° apart.

| Key | Default | Meaning |
|---|---|---|
| `types` | `[4, 1, 3, 0, 0, 0, 1]` | per slot: 0 none; 1 first derivative in depth (penalises gradients: smooth profiles); 2 deviation from the column's mean; 3 deviation from zero (pulls the field to 0, e.g. vturb); 4 second derivative (penalises curvature, allows gradients). Temperature ignores 2 and 3. On `pgas_boundary`, type 1 penalises (P_top / scale − 1)², the gas pressure of the top level against its scale |
| `regularize` | 0.1 | overall strength. Raise it when the fit is noisy or oscillates in depth, lower it when it cannot follow the data; 0 turns vertical regularization off |
| `weights` | `[1, 1, 1, 0.1, 0.1, 0.1, 1]` | relative weight per slot |
| `length_scale_dex` | 1 | on log axes, derivatives are per this many dex |
| `length_scale_m` | 100 km | on z, per this many metres |

**`[regularization.horizontal]`**: per variable (`temperature`, `vlos`, `vx_sky`, `vy_sky`, `Blos`, `Bhor`, `vturb`, the
local `vx`, `vy`, `vz`, …), the strength of a
penalty on the difference between neighbouring columns divided by dx, dy **in metres** (first differences, or second
with `horizontal_order = 2`). Because of the metres, a step of one scale unit between columns 100 km apart contributes
10⁻¹⁰ × the strength: strengths of order dx² (10¹⁰ at 100 km) are needed to matter. It is the only smoothness on vx and
vy. Control maps coarser than the grid smooth horizontally too.

**`[regularization.delta_logrho]`** (with `[density] correction = "delta_logrho"`): the density correction's own block,
F = χ² + λ_ρ ‖q‖² + λ_v ‖D_s² q‖² + λ_h ‖∇_h q‖²: `zero` (λ_ρ, its departure from zero, vertical type 3), `vertical` (λ_v,
its second derivative along the native coordinate, type 4, per `length_scale_dex` or `length_scale_m`) and `horizontal`
(λ_h, as a `[regularization.horizontal]` entry, which may give it instead but not as well). All three act on the native
coordinate surfaces (constant log τ, log m or z), not at common geometrical heights; on log τ and log m axes these differ,
since the surfaces move with the reconstructed heights. The seven vertical slots are unchanged. Defaults 0; q is in dex,
so its scale is 1.

**`[regularization.scales]`**: the unit of each field in the penalties, per variable: `temperature`, `vlos`,
`vx_sky`, `vy_sky`, `vx`, `vy`, `vz`, `vturb`, `B`, `Blos`, `Bhor`, `inc`, `azi`, `pgas_boundary`. A missing scale is 1 (in SI units, so give them all); the
examples use 1000 K, 1000 m/s, 0.1 T, 1 rad and 0.1 Pa.

## `[inversion]` and `[[inversion.controls]]`

**`node_model`** (`"value"`): STiC's model: the node values are the atmosphere, interpolated in depth; the start
atmosphere only gives their initial values, so the first synthesis is of the node-sampled start. `"correction"` keeps
the start atmosphere and lets the nodes carry corrections to it (linear in depth), to refine an atmosphere that is
already close.

**`node_interpolation`** (`"hermite"` with value nodes, `"linear"` with corrections): `"hermite"` is STiC's monotone
cubic Hermite, constant beyond the end nodes, with no overshoot between nodes; `"linear"` is piecewise linear.

One **`[[inversion.controls]]`** table per inverted variable:

| Key | Meaning |
|---|---|
| `variable` | `temperature`, `vturb`, `delta_logrho` (with `[density] correction = "delta_logrho"`: q = log₁₀(ρ/ρ_ref), dex; bounds any sign, e.g. −2 to 2, scale 0.3), and in the observer's frame (the main view's): `vlos` (along the line of sight, positive toward the observer), `vx_sky`, `vy_sky` (along the image axes), `Blos`, `Bhor` (the transverse strength, ≥ 0) and `azi` (its azimuth on the sky from the image's +x axis, radians). Each sets its own component and keeps the others; at μ = 1 they are vz, vx, vy, Bz, the horizontal field and its azimuth from +x. The local vx, vy, vz, Bx, By, Bz are not controls. Variables without a table keep the start atmosphere's values |
| `log_tau_nodes`, `log_m_nodes`, `z_nodes_m` | node positions on the input's axis. More nodes resolve more structure but are harder to constrain; 10 per variable from log τ −8 to 1.5 fitted FAL-C. The top node sets where the transition region starts, since the corona is added above the column |
| `control_nx`, `control_ny` (1) | the control map size. Equal to the grid: one set of nodes per pixel. Smaller: the nodes are interpolated horizontally, which smooths and reduces the number of controls |
| `lower`, `upper` | physical bounds of the field; points carried past them are held at them. Make the temperature bound high enough for a transition region (150 kK) |
| `scale` | the control unit: steps, step limits and tolerances are in multiples of it, so it balances variables against each other (1000 K and 1000 m/s by default in the examples) |
| `fixed_nodes` (none) | nodes (among the node positions) held at their start: no step moves them. With `delta_logrho` at the deepest node, q stays 0 in the deep photosphere (with linear interpolation, below it too) |

## `[solver]`

**`method`**: `"lm"` (Levenberg–Marquardt with the analytic Jacobian, dense or matrix-free), `"lbfgs"` (the default;
bounded L-BFGS with adjoint gradients), or `"prototype_pattern_search"` (a derivative-free test solver). Every key of
each, with what it does and when to change it, is in [Solvers](solvers.md): [dense or Krylov](solvers.md#dense-or-krylov),
[damping and step length](solvers.md#damping-and-step-length), [the block
preconditioner](solvers.md#spatial-block-preconditioning), [L-BFGS](solvers.md#l-bfgs) and [stopping and
checkpoints](solvers.md#outer-stopping-and-checkpoints).

## `[parallel]`

**`enabled`** (false): run as MPI ranks (start with `mpiexec` or `srun`); `false`: one process. See [Starting a
run](runtime.md#starting-a-run).

**`decomposition`** (`"cartesian_2d"`): with MPI it must be `"x_slabs"`, since HSEMHS solves on x slabs.

**`min_columns_per_rank`** (2): the narrowest slab, which limits the number of ranks to nx / 2.

**`threads_per_rank`** (Julia's thread count): threads each rank uses for its columns; `FFNO_THREADS_PER_RANK`
overrides it. Leave it out and set `julia --threads`.

**`gpu_launcher_rank`** (0): the rank that starts the population service and talks to it.

**`gpu_connect_timeout_seconds`** (30; the example factory waits at least 180): how long rank 0 waits for the service
to start. Raise it when the service loads slowly (large checkpoints, slow file systems).

**`gpu_status_timeout_seconds`** (0, no limit): how long the other ranks wait for rank 0 to report on a service call
before they abort; set it above the longest call, so that a hung service ends the job instead of holding it. When any
rank stops waiting, the call fails on every rank: rank 0 lets the ranks continue only after each has acknowledged its
report (within `gpu_connect_timeout_seconds`), and cancels the call on every rank otherwise, so that no rank is left
waiting for the others. A rank that has acknowledged waits for that decision at most twice `gpu_connect_timeout_seconds`
(twice `gpu_status_timeout_seconds` when the connect timeout is 0; without limit when both are 0). A connection lost
after the acknowledgement, or no decision in that time, when some ranks may already be waiting, aborts the job.

**`gpu_diagnostic_interval_seconds`** (30), **`gpu_diagnostics_directory`** (`""`): periodic waiting diagnostics.
