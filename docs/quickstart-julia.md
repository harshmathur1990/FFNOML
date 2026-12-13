# Quick start: synthesis and inversion

`FFNOInversion.jl` turns an atmosphere into spectra, and observed spectra into an atmosphere. Both use one entry point,
`FFNOInversion.jl/scripts/invert.jl`, and one TOML file; `mode = "forward"` or `"inversion"` selects which.

## What one evaluation does

```text
control maps (inversion only)   node values in depth, cubic Hermite (STiC's node model)
   ▼
equilibrium                     P, ρ, nₑ, heights and χ₅₀₀ from HSEMHS column HSE (or given, forward only)
   ▼
population mesh                 columns mapped onto a training-like height mesh, extended above and below
   ▼
FFNO3D populations              persistent multi-GPU service, one network per species
   ▼
synthesis                       FFNO NLTE lines + Kurucz LTE lines + continuum, per spectral region
   ▼
views and observation model     inclined views along slanted rays; Gaussian PSF or camera datasets
   ▼
objective (inversion only)      weighted χ² + vertical and horizontal regularization
```

The whole cube is one problem: columns are coupled through the FFNO, the spatial PSF and the horizontal regularization.

## A run: two inputs, two outputs

| | File | TOML key | Used in |
|---|---|---|---|
| input | initial atmosphere (HDF5) | `[inputs] initial_atmosphere_file` | forward and inversion |
| input | observations (HDF5) | `[inputs] observation_file` | inversion only |
| output | synthesis | `[outputs] synthesis_file` | both |
| output | atmosphere | `[outputs] atmosphere_file` | both |

Besides these, a **model factory** (`model_factory.jl`) names the checkpoints and atom files. Outputs are overwritten:
use a new run directory per experiment. File layouts: [Run contract](inversion-reference.md#run-contract-two-inputs-two-outputs).

## The atmosphere

Vertical columns on one of three native axes, chosen by `[atmosphere] vertical_coordinate`:

| Axis | Template | Vertical dataset | Equilibrium (HSEMHS mode) |
|---|---|---|---|
| `"log10tau500"` | `forward.toml`, `inversion.toml` | `logtau_500` | `column-hse-ltau` |
| `"log10m"` | `forward_logm.toml` | `log10m` (kg m⁻²) | `column-hse-logm` |
| `"z"` | `forward_z.toml`, `inversion_z.toml` | `z_m`, `x_m`, `y_m` | `column-hse-z` |

| Dataset | Shape | Units | |
|---|---|---|---|
| `temperature` | `(time, z, y, x)` or `(z, y, x)` | K | required |
| `vx`, `vy`, `vz` | as temperature | m s⁻¹ | required |
| `vturb` | as temperature | m s⁻¹ | optional |
| `Bx`, `By`, `Bz` | as temperature | T | optional, all three or none |
| `ne`, `rho`, `pgas`, `hydrogen_populations` | as temperature | m⁻³, kg m⁻³, Pa, m⁻³ | optional, forward only; given, they replace HSEMHS |

Names are mapped in `[atmosphere.datasets]`; set `[atmosphere] storage_order = "python"` for files written by NumPy/h5py.
A MULTI3D snapshot (`atmos_model_format = "multi3d"`) or a MURaM FITS snapshot (`"iris"`) can be read directly in a
forward run. `scripts/build_input_ltau.py` and `build_input_logm.py` build inputs from a Bifrost snapshot.

## Forward synthesis

1. Copy the templates into a run directory: `cp -R examples/inversion_run/. "$run/"`.
2. Link the atmosphere, the HSEMHS EOS table, the atom files, the partition functions and the two checkpoints into
   `$run/inputs/` and `$run/training_FFNO3D_zscale_expand_lognlte/`.
3. Edit `forward.toml`: dataset names, `[grid] dx_m, dy_m`, the spectral `[[regions]]` (air wavelengths in Å), the PSF.
4. Submit. On Olivia the helper checks everything on the login node first:

```bash
FFNOML_RUN_DIR="$run" FFNO_INVERSION_CONFIG="$run/forward.toml" \
  bash "$repo/FFNOInversion.jl/scripts/submit_olivia_inversion.sh" --time=04:00:00
```

The run writes `outputs/synthesis.h5` (`intensity` with axes `(time, Stokes, wavelength, y, x)`, `wavelength_m`) and
`outputs/forward_atmosphere.h5` (`pgas`, `rho`, `ne`, `z`, `populations/H`, `populations/CA`, …). The complete
walk-through, with every link and setting, is the [Olivia starter guide](olivia.md); other machines (hyades CPUs with GPUs
on eagle7, any HPC, a GPU host without a scheduler) have their own guides in `examples/inversion_run/`.

Spectral regions list wavelengths only; an FFNO source synthesizes every line of the H and Ca II atoms centred in the
region, and a `kurucz_lte` source adds LTE lines from a Kurucz list in the same formal solution:

```toml
[[regions]]
start_angstrom = 6560.0
step_angstrom = 0.05
count = 121
normalization = 1.0
psf_type = "none"
  [[regions.sources]]
  mode = "ffno"
```

## Inversion

Add `inputs/observations.h5` (`intensity` and positive `sigma` with axes `(time, Stokes, wavelength, y, x)` on the same
grid as the synthesis, `wavelength_weights`, `spatial_weights`), start from `inversion.toml`, and submit it the same way.
Two solvers:

| `[solver] method` | What it is | Template |
|---|---|---|
| `"lbfgs"` | bounded L-BFGS with matrix-free adjoint gradients, including the adjoint of the HSEMHS equilibrium | `inversion.toml` |
| `"lm"` | globally coupled Levenberg–Marquardt with an analytic Jacobian, matrix-free Krylov for full maps | `inversion_lm.toml` |

See [Solvers, checkpoints and run logs](solvers.md) for the LM options and defaults, spatial block preconditioning,
fixed/adaptive/line-search steps, and starting from an existing inversion with new spectral weights. The same guide
explains how to distinguish a normal checkpoint resume from a fresh segment inside an Olivia allocation.

What worked on FALC: the fixed population mesh with cubic interpolation, ten nodes per variable from log τ = −8 to 1.5,
Hα and Ca II 8542 together, a relative `objective_tolerance` of 10⁻⁵. Runs stop cleanly before the time limit, write their
outputs, and resume from their checkpoint on a different layout. Every key: [Configuration reference](inversion-reference.md#configuration-reference).
