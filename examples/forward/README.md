# Forward synthesis on a Slurm cluster

Synthesizes H-alpha and Ca II 8542 from a 21 × 21 atmosphere (`inputs/falc_21x21.h5`, FAL-C on every column): the
HSEMHS equilibrium gives pressure, density, electron density and heights, the networks predict the H and Ca II NLTE
populations, and the lines are synthesized in every column.

| File | |
|---|---|
| `forward.toml` | the run; every key, with the alternatives as comments |
| `model_factory.jl` | loads the H and Ca II networks, the EOS and the equilibrium |
| `run_slurm.sbatch` | Julia MPI ranks on the CPUs, the FFNO service on the GPUs |
| `inputs/` | the atmosphere |

## 1. Install once

[Installation](https://ffnoml.readthedocs.io/en/latest/installation/): the Julia package, a Python environment with
CUDA PyTorch, and MPI.jl on the cluster's MPI:

```bash
julia --project=$REPO/FFNOInversion.jl -e 'using Pkg; Pkg.instantiate()'
julia --project=$REPO/FFNOInversion.jl -e 'using MPIPreferences; MPIPreferences.use_system_binary()'
```

## 2. Make a run directory

```bash
run=/path/to/runs/forward_001
cp -R $REPO/examples/forward "$run" && cd "$run"
ln -s $REPO/inputs/atoms/atom.h6_tiago2.yaml $REPO/inputs/atoms/atom.ca2.yaml inputs/atoms/
ln -s $REPO/scripts/pf_Kurucz.input inputs/
ln -s /path/to/eos_table_fullz.h5 inputs/                  # the HSEMHS EOS table
ln -s /path/to/3D_sim_train_H.pt /path/to/3D_sim_train_CA.pt training_FFNO3D_zscale_expand_lognlte/
```

## 3. Submit

Edit the top of `run_slurm.sbatch` (account, partition, modules, `REPO`, the Python) and submit from the run directory:

```bash
sbatch run_slurm.sbatch
```

For production runs, `FFNOInversion.jl/scripts/submit_slurm.sh` does the same with a login-node check of the whole run
before it submits, a stop before the time limit and restarts in the allocation; it takes the cluster's settings from a
site file ([How a run works](https://ffnoml.readthedocs.io/en/latest/runtime/#submitting-with-a-preflight-submit_slurmsh)).

## 4. Outputs

- `outputs/synthesis.h5`: `intensity` (time, Stokes, wavelength, y, x), in `intensity_units` divided by each region's
  `normalization`, and `wavelength_m`.
- `outputs/forward_atmosphere.h5`: the atmosphere with `pgas`, `rho`, `ne`, `z`, `chi500` and the populations
  `populations/H`, `populations/CA` (level, z, y, x) in m⁻³.

For your own atmosphere, replace `inputs/falc_21x21.h5` and edit `[inputs]`, `[atmosphere.datasets]` and `[grid]`;
a simulation's own electron density, density and pressure can be given instead of the equilibrium, and MULTI3D or
MURaM snapshots can be read directly (see the comments in `forward.toml`). Larger cubes need more ranks and GPUs in
`run_slurm.sbatch`. Everything else: [the documentation](https://ffnoml.readthedocs.io/). For one machine without
Slurm, use `../forward_local`.
