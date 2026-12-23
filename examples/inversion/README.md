# Inversion on a Slurm cluster

Inverts H-alpha and Ca II 8542 on a 21 × 21 pixel crop with Levenberg–Marquardt, starting from FAL-C. The
observations (`inputs/observations_21x21.h5`) are MULTI3D 3D NLTE syntheses of a Bifrost snapshot; the start
(`inputs/falc_21x21.h5`) is FAL-C on every column with vturb = 1 km/s. Temperature, vx, vy, vz and vturb are inverted
at ten log τ500 nodes in every pixel: 22,050 controls.

| File | |
|---|---|
| `inversion.toml` | the run; every key, with the alternatives as comments |
| `model_factory.jl` | loads the H and Ca II networks, the EOS and the equilibrium |
| `run_slurm.sbatch` | Julia MPI ranks on the CPUs, the FFNO service on the GPUs |
| `inputs/` | the start atmosphere and the observations; `camera_mu05.h5` and `falc_252x252.h5` for the camera fit below |

## 1. Install once

[Installation](https://ffnoml.readthedocs.io/en/latest/installation/): the Julia package, a Python environment with
CUDA PyTorch, and MPI.jl on the cluster's MPI:

```bash
julia --project=$REPO/FFNOInversion.jl -e 'using Pkg; Pkg.instantiate()'
julia --project=$REPO/FFNOInversion.jl -e 'using MPIPreferences; MPIPreferences.use_system_binary()'
```

## 2. Make a run directory

Copy this folder and link what it does not contain: the atoms and partition functions from the repository, the HSEMHS
EOS table (`cache/eos_table_fullz.h5`, built by HSEMHS) and your trained H and Ca II checkpoints.

```bash
run=/path/to/runs/inversion_001
cp -R $REPO/examples/inversion "$run" && cd "$run"
ln -s $REPO/inputs/atoms/atom.h6_tiago2.yaml $REPO/inputs/atoms/atom.ca2.yaml inputs/atoms/
ln -s $REPO/scripts/pf_Kurucz.input inputs/
ln -s /path/to/eos_table_fullz.h5 inputs/
ln -s /path/to/3D_sim_train_H.pt /path/to/3D_sim_train_CA.pt training_FFNO3D_zscale_expand_lognlte/
```

Check the configuration without running anything:

```bash
julia --project=$REPO/FFNOInversion.jl $REPO/FFNOInversion.jl/scripts/dry_run.jl inversion.toml
```

## 3. Submit

Edit the top of `run_slurm.sbatch` (account, partition, modules, `REPO`, the Python) and submit from the run directory:

```bash
sbatch run_slurm.sbatch
```

The layout in its header is one node, two Julia ranks of 16 threads and two GPUs. Ranks own x slabs of at least two
columns, so 21 columns allow at most 10 ranks; the service needs at least two GPUs. The EOS library
(`inputs/wittmann/libwitt_ffno.so`) is built in the job, on the compute node, the first time.

For production runs, `FFNOInversion.jl/scripts/submit_slurm.sh` does the same with a login-node check of the whole run
before it submits, a stop before the time limit and restarts in the allocation; it takes the cluster's settings from a
site file ([How a run works](https://ffnoml.readthedocs.io/en/latest/runtime/#submitting-with-a-preflight-submit_slurmsh)).

## 4. Follow and finish

- `slurm-JOBID.out` has one section per iteration (`LM iteration=... total=... data=... regularization=...`); the
  service writes `diagnostics/slurm-JOBID/ffno-fsdp-service-*.log`.
- The run writes `outputs/synthesis.h5` (the fitted spectra) and `outputs/inverted_atmosphere.h5` (the atmosphere,
  with pressure, density, electron density, heights and the FFNO populations).
- `touch outputs/STOP` stops after the current iteration with the outputs written. A job that reaches its time limit
  does the same. Submit again to continue from `outputs/inversion.checkpoint` (`resume = "if_present"`).

To fit your own data, describe them in `[[observations]]`, replace the start atmosphere and edit the control maps; for real
data `tools/map_to_box.jl` plans the box and writes the start in it. What each key does and how the run works:
[the documentation](https://ffnoml.readthedocs.io/). For one machine without Slurm, use `../inversion_local`.

## Camera images

`inputs/camera_mu05.h5` holds Hα and Ca II 8542 images at μ = 0.5 on 0.059″ detector pixels (observer at 1 AU): a
32 × 32 pixel window over a 252 × 252 box, with `inputs/falc_252x252.h5` as its FAL-C start. The comment below the
observations in `inversion.toml` lists the changes that fit them on the detector's own pixels.
That box has 252² columns, so it needs far more memory and time than the 21 × 21 crop.
