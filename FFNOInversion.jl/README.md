# FFNOInversion.jl

The Julia half of FFNOML: from a 3D solar atmosphere to spectra, and from observed spectra back to an atmosphere.

Each evaluation solves the hydrostatic equilibrium of every column (HSEMHS), predicts the H and Ca II NLTE populations
with the trained networks through a population service (Python, GPUs or CPU), synthesizes the lines (FFNO NLTE lines,
Kurucz LTE lines, continuum) and applies the observation model. An inversion fits the whole cube at once with
Levenberg–Marquardt (analytic Jacobian, matrix-free) or bounded L-BFGS; columns are coupled through the networks, the
PSF and the regularization.

## Install

Julia 1.12, a C++ compiler, and the Python environment of the repository (`pip install -e ..`) for the service:

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. -e 'using Pkg; Pkg.test()'
```

`Project.toml` pins HSEMHS, WittBifrostEOS and Muspel. For MPI runs, point MPI.jl at the machine's MPI with
`MPIPreferences.use_system_binary()`.

## Run

```bash
julia --project=. --threads=8 scripts/invert.jl CONFIG.toml MODEL_FACTORY.jl     # forward or inversion
julia --project=. scripts/dry_run.jl CONFIG.toml                                 # check a configuration
```

Ready-made run directories, with a TOML file listing every key, are in [`../examples`](../examples/README.md).

## Layout

| Path | |
|---|---|
| `src/` | the package: configuration (`IO.jl`), equilibrium, population mesh and service client, synthesis, observation model, solvers, parallel runtime |
| `ext/` | the Muspel extension: line and continuum physics and their derivatives |
| `scripts/` | `invert.jl`, `dry_run.jl`, the Wittmann EOS build, service launchers, validation drivers |
| `tools/` | spherical-geometry planning: `plan_spherical_box.jl`, `map_to_box.jl`, `observer.py` |
| `test/` | the test suite (`test/README.md`); `test/configs/` holds the configurations it reads |

## Documentation

The user manual in [`../docs`](../docs/index.md) (also on Read the Docs): how a run works, the configuration
reference, inputs and outputs, the physics, the solvers, views and cameras, and the known limitations.
