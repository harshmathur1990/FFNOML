# Quick start: train and predict

Everything on the Python side goes through one command, `python -m ffno.pipeline`, with exactly one mode flag. All
settings (simulations, splits, atoms, paths, model size) are in [`ffno/config.py`](python-config.md), with a few
environment variables for scripted runs.

## Set up a run directory

Keep the repository and the run files apart. `FFNOML_RUN_DIR` holds `IO/` (datasets) and
`training_FFNO3D_zscale_expand_lognlte/` (checkpoints and predictions); `DATA_DIR` in `ffno/config.py` (or
`FFNOML_DATA_DIR`) points at the MULTI3D/Bifrost source data, `DATA_DIR/bifrost_data/<simulation>/<snapshot>/`.

```bash
repo=/path/to/FFNOML
run=/path/to/scratch/ffnoml_run1
mkdir -p "$run/IO" "$run/training_FFNO3D_zscale_expand_lognlte"
export FFNOML_RUN_DIR="$run"
export FFNOML_ACTIVE_ATOMS=H          # or CA
cd "$repo"
```

## Predict with a trained model

Put the checkpoint at `$run/training_FFNO3D_zscale_expand_lognlte/3D_sim_train_H.pt` (`MODEL_FILE`). For every
atmosphere in `MULTI3D_PRED_DATA`, or for one named `<simulation>_<snapshot>`:

```bash
python -m ffno.pipeline --buildforpredict --predname en024048_hion_386     # inputs from atm3d and mesh
torchrun --nproc_per_node=4 -m ffno.pipeline --fsdppredict --predname en024048_hion_386
```

The first step reads `DATA_DIR/bifrost_data/en024048_hion/386/{atm3d,mesh}` and writes the solving set
`3D_sim_predict_en024048_hion_386.hdf5`; the second writes

```text
$run/training_FFNO3D_zscale_expand_lognlte/output_3D_sim_s5_en024048_hion_386_FFNO3D_H.hdf5
    nlte_populations   [nx, ny, D, levels]   m^-3
    z_scale            [D, nx, ny]           m
```

`--fsdppredict` splits the cube over the GPUs in slabs along x; `--predict` runs on one GPU, whole or tiled
(`TILED`, `PATCH`, `STRIDE`). Neither overwrites an existing prediction. For a MURaM snapshot in FITS, make the solving
set with `scripts/convert_iris_sim_fits_to_ffno_hdf5.py` instead ([Python data formats](python-data.md#muram-fits-atmospheres)).

To synthesize spectra from the prediction, run `julia Forward.jl --predname en024048_hion_386` ([Forward.jl](forward-jl.md)).

## Train

```bash
python -m ffno.pipeline --build                          # TRAIN_FILE and TEST_FILE from TRAIN_SPLIT, VAL_SPLIT
torchrun --nproc_per_node=4 -m ffno.pipeline --train     # MODEL_FILE (best) and MODEL_FILE.resume
torchrun --nproc_per_node=4 -m ffno.pipeline --test      # validation diagnostics and branch ablations (JSON)
```

`--build` reads each snapshot's MULTI3D populations for the active atoms, builds the six input channels and the
log₁₀ population targets, normalises them with statistics of the training set, and cuts multiscale patches
(`PATCH`, `STRIDE`, `SCALES`). Training uses AdamW with a cosine schedule, early stopping (`PATIENCE`, `MIN_DELTA`) and
gradient clipping, in float32.

| Continue | Command |
|---|---|
| an interrupted run | `--train --resume` (from `MODEL_FILE.resume`) |
| from the best checkpoint, with a new schedule | `--train --resume --bestpath` (starts at `RESUME_LAST_LEARNING_RATE`) |
| a larger model from a smaller one | `--train --expand` (from `EXPAND_FROM_CHECKPOINT`; point `MODEL_FILE` at a new path) |

`--train` refuses to overwrite an existing `MODEL_FILE` unless resuming.

## On a Slurm cluster

```bash
cd "$run"
FFNOML_REPO_DIR="$repo" sbatch --nodes=2 --gpus-per-node=4 "$repo/scripts/run_pipeline.sbatch" --train
FFNOML_REPO_DIR="$repo" sbatch "$repo/scripts/run_pipeline.sbatch" --fsdppredict --predname en024048_hion_386
```

The script starts one `torchrun` per node, one rank per GPU, with the pipeline's arguments; `FFNOML_RUN_DIR` is the
submission directory, and the log goes to `output-<job>.txt` there. Cluster settings (account, modules, the Python with
CUDA torch as `FFNO_FSDP_PYTHON`, NCCL) come from sbatch options and a site file named by `FFNO_SITE_ENV`
([How a run works](runtime.md#a-slurm-job-with-gpus-nccl)).

## All modes

Each mode in detail: [The pipeline: every command](pipeline.md).


| Flag | Does | Needs |
|---|---|---|
| `--build` | training and validation patch datasets | MULTI3D runs of the split |
| `--train` | trains; `--resume`, `--bestpath`, `--expand` modify it | `TRAIN_FILE`, `TEST_FILE` |
| `--val` | one validation pass; prints the loss terms | `TEST_FILE`, `MODEL_FILE` |
| `--test` | validation diagnostics and branch ablations, as JSON in `MODEL_DIR` | `TEST_FILE`, `MODEL_FILE` |
| `--buildforpredict` | prediction solving sets (`--predname` for one atmosphere) | `atm3d`, `mesh` |
| `--predict` | populations, full cube or tiled, one process | solving set, `MODEL_FILE` |
| `--fsdppredict` | the same, distributed over GPUs with `torchrun` | solving set, `MODEL_FILE` |
| `--inspectfreqgate` | prints and saves the frequency-gate diagnostics | `MODEL_FILE` |
