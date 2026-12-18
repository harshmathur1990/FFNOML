# The Python pipeline: every command

`python -m ffno.pipeline` takes exactly one mode flag; the settings come from `ffno/config.py`
([Python configuration](python-config.md)) and the `FFNOML_*` environment variables listed there. Run it from the
repository root (or with the root on `PYTHONPATH`). Modes that use several GPUs run under `torchrun`.

| Mode | Reads | Writes | Launch |
|---|---|---|---|
| `--build` | the MULTI3D runs of `TRAIN_SPLIT`, `VAL_SPLIT` | `TRAIN_FILE`, `TEST_FILE` | `python` |
| `--train` | `TRAIN_FILE`, `TEST_FILE` | `MODEL_FILE`, `MODEL_FILE.resume` | `torchrun` (`MULTI_GPU`) |
| `--val` | `TEST_FILE`, `MODEL_FILE` | the loss terms, printed | `torchrun` |
| `--test` | `TEST_FILE`, `MODEL_FILE` | `MODEL_DIR/val_diagnostics_FFNO3D_<atoms>.json` | `torchrun` |
| `--buildforpredict` | `atm3d`, `mesh` of `MULTI3D_PRED_DATA` | `MODEL_DIR/3D_sim_predict_<name>.hdf5` | `python` |
| `--predict` | solving set, `MODEL_FILE` | `MODEL_DIR/output_3D_sim_s5_<name>_FFNO3D_<atoms>.hdf5` | `python` (one GPU) |
| `--fsdppredict` | solving set, `MODEL_FILE` | the same output | `torchrun` (one rank per GPU) |
| `--inspectfreqgate` | `MODEL_FILE` | `MODEL_DIR/freq_gate_FFNO3D_H<H>_W<W>.npz` | `python` |

No mode overwrites an existing output: delete a file to rebuild it. `<atoms>` is the species of `ACTIVE_ATOMS`
(`FFNOML_ACTIVE_ATOMS`), one network per species: run each mode once per species.

## `--build`: training and validation sets

```bash
FFNOML_ACTIVE_ATOMS=H python -m ffno.pipeline --build
```

For each snapshot of `TRAIN_SPLIT` (training) and `VAL_SPLIT` (validation) it reads the atmosphere (`atm3d`, `mesh`)
and the MULTI3D populations of the active atoms, builds the six input channels (log₁₀ T, vx, vy, vz in km s⁻¹,
log₁₀ nₑ, log₁₀ ρ) on the snapshot's own height grid, the log₁₀ population targets, and the normalisation statistics
of the training set, and cuts patches of `PATCH` × `PATCH` columns every `STRIDE`, at the horizontal scales `SCALES`.
`PACKED_DATA` reads a packed file instead of `DATA_DIR/bifrost_data`. An existing `TRAIN_FILE` or `TEST_FILE` is kept.

## `--train`: training

```bash
torchrun --nproc_per_node=4 -m ffno.pipeline --train
torchrun --nproc_per_node=4 -m ffno.pipeline --train --resume
torchrun --nproc_per_node=4 -m ffno.pipeline --train --resume --bestpath
torchrun --nproc_per_node=4 -m ffno.pipeline --train --expand
```

AdamW (`LEARNING_RATE`, `WEIGHT_DECAY`) with cosine annealing to `MIN_LEARNING_RATE` over `NUM_EPOCHS`, gradient
clipping at `GRAD_CLIP`, early stopping after `PATIENCE` epochs without a validation improvement of `MIN_DELTA`. The
loss is the population error plus `LAM_TOTAL` × the species-total term (and `LAM_RATIO`, `LAM_ION` when set). With
`MULTI_GPU` the model is sharded with FSDP over the `torchrun` ranks (NCCL); on one GPU use `--nproc_per_node=1`.

| Option | Effect |
|---|---|
| (none) | a new run; refuses to overwrite an existing `MODEL_FILE` |
| `--resume` | continue an interrupted run from `MODEL_FILE.resume` (model, optimiser, schedule, epoch) |
| `--resume --bestpath` | restart from the best checkpoint `MODEL_FILE` with a new schedule from `RESUME_LAST_LEARNING_RATE`, counting epochs from `RESUME_LAST_EPOCH`; `LOAD_EARLIER_VAL` keeps the earlier best validation loss for early stopping |
| `--expand` | a larger model (`MODEL_CONFIG`) initialised from the smaller checkpoint `EXPAND_FROM_CHECKPOINT`; new residual tensors start at zero (`ZERO_INIT_NEW_BLOCKS`) and the expanded model is validated before its first epoch. Point `MODEL_FILE` at a new path |

`--resume`, `--bestpath` and `--expand` only go with `--train`; `--expand` not with the other two. Training-time options
that change the data, not the model: `CROP` (random crops for small GPUs), `AUGMENT_Z` and `AUGMENT_Z_MIN_DEPTH` (height
augmentation), `TRAINSELECT` (a fraction of the patches per epoch). The released model was trained in two stages: 6 + 6
snapshots without height augmentation, then continued from the best checkpoint with `FFNOML_AUGMENT_Z=1` for 400
epochs ([The model](model.md)).

## `--val` and `--test`: validation

`--val` runs one validation pass with the training loop's own code and prints the loss terms. `--test` writes
validation diagnostics as JSON: per-level errors and branch ablations (the model with one branch switched off), to see
what each part contributes.

## `--buildforpredict`, `--predict`, `--fsdppredict`: populations of a new atmosphere

```bash
python -m ffno.pipeline --buildforpredict --predname en024048_hion_386
python -m ffno.pipeline --predict --predname en024048_hion_386                           # one GPU or the CPU
torchrun --nproc_per_node=4 -m ffno.pipeline --fsdppredict --predname en024048_hion_386  # several GPUs
```

`--buildforpredict` writes the solving set (the six input channels on the atmosphere's own heights, and its dx, dy; no
targets) of every atmosphere in `MULTI3D_PRED_DATA`, or of one with `--predname NAME`. A `NAME` that is not configured is read as
`<simulation>_<snapshot>` under `DATA_DIR/bifrost_data`. MURaM FITS atmospheres go through
`scripts/convert_iris_sim_fits_to_ffno_hdf5.py` instead ([Python data formats](python-data.md)).

`--predict` runs on one device: the whole cube, or tiles of `PATCH` with `STRIDE` overlap when `TILED`. `--fsdppredict`
runs the whole cube at once, split in slabs along x over the `torchrun` ranks, with distributed FFTs; the result does
not depend on the number of GPUs. For prediction `--predname` may also name an already built solving set. The output
holds `nlte_populations` [nx, ny, D, levels] in m⁻³ and `z_scale` [D, nx, ny] in m; `Forward.jl` synthesizes spectra
from it ([Forward.jl](forward-jl.md)).

## `--inspectfreqgate`: frequency gates

```bash
python -m ffno.pipeline --inspectfreqgate --inspect-h 64 --inspect-w 64 --inspect-dx 48000 --inspect-dy 48000
```

Evaluates, for every horizontal spectral branch, the learned frequency gate g(k) in its spectral weight
W(i, o) g(k) on the Fourier grid of an H × W map with spacing dx, dy (metres): how strongly each wavenumber passes. No
atmosphere goes through the network. `--inspect-h`, `--inspect-w` default to `PATCH`; `--inspect-dx`,
`--inspect-dy` to the spacing of the first `MULTI3D_PRED_DATA` mesh; `--inspect-out` sets the output file.

## Devices

`DEVICE = "cuda"` needs a visible GPU and stops otherwise; set `DEVICE = "cpu"` (and `MULTI_GPU = False`) to run on the
CPU. Training and prediction run in float32. Under `torchrun`, every rank takes the GPU `LOCAL_RANK`; restrict them with
`CUDA_VISIBLE_DEVICES`.
