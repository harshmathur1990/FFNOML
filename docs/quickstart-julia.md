# Quick start: synthesis and inversion

`FFNOInversion.jl` turns an atmosphere into spectra, and observed spectra into an atmosphere. One entry point,
`FFNOInversion.jl/scripts/invert.jl CONFIG.toml MODEL_FACTORY.jl`, does both; `mode = "forward"` or `"inversion"` in the
TOML file selects which. The fastest start is one of the four run directories in `examples/`:

| Folder | What | Where |
|---|---|---|
| `examples/forward_local` | Hα and Ca II 8542 of a 21 × 21 FAL-C atmosphere | one machine, GPUs or CPU |
| `examples/inversion_local` | LM inversion of a 21 × 21 crop of MULTI3D spectra, from FAL-C | one machine, GPUs or CPU |
| `examples/forward` | the same synthesis | a Slurm cluster with GPUs |
| `examples/inversion` | the same inversion | a Slurm cluster with GPUs |

Each holds its TOML file (every key, with the alternatives as comments, the networks included), a launch script and its
inputs; its README lists the files to link (the atoms, the partition functions, the HSEMHS EOS table and your trained
checkpoints).

## Forward synthesis on one machine

```bash
run=/path/to/runs/forward_001
cp -R $REPO/examples/forward_local "$run" && cd "$run"
ln -s $REPO/inputs/atoms/atom.h6_tiago2.yaml $REPO/inputs/atoms/atom.ca2.yaml inputs/atoms/
ln -s $REPO/scripts/pf_Kurucz.input inputs/
ln -s /path/to/eos_table_fullz.h5 inputs/
ln -s /path/to/3D_sim_train_H.pt /path/to/3D_sim_train_CA.pt training_FFNO3D_zscale_expand_lognlte/
# edit REPO, JULIA and the Python at the top of run_local.sh
bash run_local.sh > run.log 2>&1
```

It writes `outputs/synthesis.h5` (`intensity` with axes (time, Stokes, wavelength, y, x), `wavelength_m`) and
`outputs/forward_atmosphere.h5` (`pgas`, `rho`, `ne`, `z`, `populations/H`, `populations/CA`, …).

## Your own atmosphere

Replace `inputs/falc_21x21.h5` and edit the TOML file:

- `[inputs] initial_atmosphere_file`, `[atmosphere.datasets]` (the names in your file) and `storage_order`;
- `[atmosphere] vertical_coordinate`: `"log10tau500"`, `"log10m"` or `"z"`, with the matching dataset and, on z,
  `[equilibrium.column_z]`;
- `[grid] dx_m, dy_m`;
- `[[lines]]`: spectral windows, air wavelengths in Å. An `"ffno"` source synthesizes every H and Ca II line in the window, a
  `"kurucz_lte"` source the lines of a Kurucz list;
- `[[observations]]` without a file, for the images of an instrument (its pixels, PSF and spectral response) instead of the
  spectra of every column.

A simulation's own nₑ, ρ and pressure can be given instead of the equilibrium, and MULTI3D or MURaM snapshots read
directly ([Inputs and outputs](io.md)).

## Inversion

Describe the data in `[[observations]]`: the file, its line, the noise, the spectral response and the PSF. For real data
`tools/map_to_box.jl` then plans the box on the Sun and writes the start atmosphere in it ([The box on the
Sun](views.md#the-box-on-the-sun)); start from an atmosphere with a transition region. Then set the control nodes and bounds, and choose the solver: `"lm"` (Levenberg–Marquardt with the
analytic Jacobian, matrix-free for full maps) or `"lbfgs"`. The inversion example is a working setup; the
[solver page](solvers.md) explains the options, checkpoints and the log.

## Where next

- [How a run works](runtime.md): the Julia program, the Python service (FSDP or batched, NCCL or gloo), launchers and
  environment variables.
- [Configuration reference](configuration.md): every key.
- [What a run computes](physics.md): equilibrium, population mesh, synthesis, inversion.
