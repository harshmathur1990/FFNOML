# Forward synthesis on one machine

The synthesis of [`../forward`](../forward/README.md) (H-alpha and Ca II 8542 from a 21 × 21 FAL-C atmosphere) in one
Julia process, with the batched FFNO service on the machine's GPUs, or on its CPU when it has none. No scheduler and
no MPI installation are needed.

## 1. Install once

[Installation](https://ffnoml.readthedocs.io/en/latest/installation/): the Julia package and a Python environment
with PyTorch (CUDA for GPUs).

```bash
julia --project=$REPO/FFNOInversion.jl -e 'using Pkg; Pkg.instantiate()'
```

## 2. Make a run directory

```bash
run=/path/to/runs/forward_001
cp -R $REPO/examples/forward_local "$run" && cd "$run"
ln -s $REPO/inputs/atoms/atom.h6_tiago2.yaml $REPO/inputs/atoms/atom.ca2.yaml inputs/atoms/
ln -s $REPO/scripts/pf_Kurucz.input inputs/
ln -s /path/to/eos_table_fullz.h5 inputs/                  # the HSEMHS EOS table
ln -s /path/to/3D_sim_train_H.pt /path/to/3D_sim_train_CA.pt training_FFNO3D_zscale_expand_lognlte/
```

## 3. Run

Edit the top of `run_local.sh` (`REPO`, Julia, the Python, the threads, which GPUs), then

```bash
bash run_local.sh > run.log 2>&1
```

The outputs are those of [`../forward`](../forward/README.md#4-outputs). The batched service keeps the network's
hidden states in host memory and passes them through the GPUs in batches, so a cube larger than the GPU memory still
runs, more slowly.
