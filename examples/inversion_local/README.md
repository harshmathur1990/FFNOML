# Inversion on one machine

The inversion of [`../inversion`](../inversion/README.md) (H-alpha and Ca II 8542, 21 × 21 pixels, LM from FAL-C) in
one Julia process, with the batched FFNO service on the machine's GPUs, or on its CPU when it has none. No scheduler
and no MPI installation are needed.

| File | |
|---|---|
| `inversion.toml` | the run; every key, with the alternatives as comments (`[parallel] enabled = false`) |
| `model_factory.jl` | loads the H and Ca II networks, the EOS and the equilibrium |
| `run_local.sh` | starts the run and the FFNO service |
| `inputs/` | the start atmosphere and the observations; `camera_mu05.h5` and `falc_252x252.h5` for the camera fit below |

## 1. Install once

[Installation](https://ffnoml.readthedocs.io/en/latest/installation/): the Julia package and a Python environment
with PyTorch (CUDA for GPUs).

```bash
julia --project=$REPO/FFNOInversion.jl -e 'using Pkg; Pkg.instantiate()'
```

## 2. Make a run directory

Copy this folder and link the atoms and partition functions from the repository, the HSEMHS EOS table
(`cache/eos_table_fullz.h5`, built by HSEMHS) and your trained H and Ca II checkpoints.

```bash
run=/path/to/runs/inversion_001
cp -R $REPO/examples/inversion_local "$run" && cd "$run"
ln -s $REPO/inputs/atoms/atom.h6_tiago2.yaml $REPO/inputs/atoms/atom.ca2.yaml inputs/atoms/
ln -s $REPO/scripts/pf_Kurucz.input inputs/
ln -s /path/to/eos_table_fullz.h5 inputs/
ln -s /path/to/3D_sim_train_H.pt /path/to/3D_sim_train_CA.pt training_FFNO3D_zscale_expand_lognlte/
```

## 3. Run

Edit the top of `run_local.sh` (`REPO`, Julia, the Python, the threads, which GPUs), then

```bash
nohup bash run_local.sh > run.log 2>&1 &
```

The EOS library (`inputs/wittmann/libwitt_ffno.so`) is built the first time. `run.log` has one section per iteration;
the service writes `diagnostics/ffno-fsdp-service-*.log`. Outputs, stopping and resuming are as in
[`../inversion`](../inversion/README.md#4-follow-and-finish).

A cube larger than the GPU memory still runs: the service then keeps the network's hidden states in host memory and
passes them through the GPUs in batches; derivatives (the JVP and VJP an inversion needs) take more host memory than a
forward run. On a CPU it is much slower. Its settings (`FFNO_SERVICE_MODE`, `FFNO_BATCHED_*`) are in the
documentation ("How a run works").

## Camera images

`inputs/camera_mu05.h5` holds Hα and Ca II 8542 images at μ = 0.5 on 0.059″ detector pixels (observer at 1 AU): a
32 × 32 pixel window over a 252 × 252 box, with `inputs/falc_252x252.h5` as its FAL-C start. The commented camera
block in `inversion.toml` fits them on the detector's own pixels; the comment above it lists the three changes to make.
That box has 252² columns, so it needs far more memory and time than the 21 × 21 crop.
