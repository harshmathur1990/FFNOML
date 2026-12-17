# Python configuration

All settings of the Python pipeline are module variables in `ffno/config.py`; edit that file, or use the environment
variables listed below for scripted runs. The defaults are those of the released model.

## Paths

| Name | Default | Description |
|---|---|---|
| `DATA_DIR` | `EAGLE7_DIR` (env `FFNOML_DATA_DIR`) | root of the source data: `DATA_DIR/bifrost_data/<simulation>/<snapshot>/{atm3d, mesh, H/, CA/}` |
| `OLIVIA_DIR`, `EAGLE7_DIR` | site paths | the two data roots in use; `DATA_DIR` picks one |
| `PRED_DIR` | `DATA_DIR` | old name of `DATA_DIR`, used by `--predname` and `Forward.jl` |
| `PACKED_DATA` | `None` (env `FFNOML_PACKED_DATA`) | a packed-data file (`ffno/packed_data.py`) read instead of `DATA_DIR/bifrost_data` |
| `PROJECT_DIR` | the repository | |
| `RUN_DIR` | `PROJECT_DIR` (env `FFNOML_RUN_DIR`) | root of the run's datasets and checkpoints |
| `IODIR` | `RUN_DIR/IO/` | training and validation datasets |
| `MODEL_DIR` | `RUN_DIR/training_FFNO3D_zscale_expand_lognlte/` | checkpoints, solving sets, predictions, diagnostics |
| `MODEL_FILE` | `MODEL_DIR/3D_sim_train_<atoms>.pt` | the best checkpoint; the resume checkpoint is `…_<atoms>.resume.pt` |
| `TRAIN_FILE`, `TEST_FILE` | `IODIR/3D_sim_{train,test}_<split>_atoms<atoms>_target-lognlte_patch<PATCH>_stride<STRIDE>.hdf5` | patch datasets, named from the split and patch settings |

## Data

| Name | Default | Description |
|---|---|---|
| `SIMULATIONS` | eight Bifrost runs | simulation name → `base_path` and the snapshots available |
| `TRAIN_SPLIT` | one snapshot of each of six runs (env `FFNOML_TRAIN_SPLIT`, JSON) | snapshots used for training, `{"simulation": ["snapshot", …]}` |
| `VAL_SPLIT` | another snapshot of each (env `FFNOML_VAL_SPLIT`, JSON) | snapshots used for validation |
| `ATOM_CONFIG` | H, CA | per species: MULTI3D subdirectory, lines, levels, particle mass and MULTI3D's LTE atom data (for the output head) |
| `ACTIVE_ATOMS` | `["H"]` (env `FFNOML_ACTIVE_ATOMS`, comma-separated) | species of the run; one network per species |
| `MULTI3D_TRAIN_DATA`, `MULTI3D_VAL_DATA` | built from the splits | the file paths of each snapshot |
| `MULTI3D_PRED_DATA` | ten atmospheres | atmospheres for `--buildforpredict`, `--predict`, `--fsdppredict`: `MULTI3D_ATMOS`, `MESH`, `NAME` (`<simulation>_<snapshot>`) |

## Patches

| Name | Default | Description |
|---|---|---|
| `PATCH` | `40` | horizontal size of a training patch (pixels); also the tile size of `--predict`. Larger patches show the network more horizontal coupling but cost GPU memory per sample |
| `STRIDE` | `20` | step between patches and tiles. Smaller strides give more, overlapping patches (a larger dataset); in tiled prediction, more overlap between tiles |
| `SCALES` | `(1, 2, …, 8)` | horizontal subsampling factors of the multiscale patches: a patch is also cut from the cube taken every 2nd, 3rd, … column, so the network sees the same structures at other pixel sizes and generalises across grid spacings |
| `CROP` | `0` (env `FFNOML_CROP`) | > 0: train on a random CROP × CROP window of each patch, redrawn every epoch: for GPUs too small for whole patches |
| `AUGMENT_Z` | `False` (env `FFNOML_AUGMENT_Z=1`) | height augmentation: every patch also appears cut to a random window of its levels and to a random uneven selection of them, redrawn every epoch. It teaches the network columns that start and end at other heights and have uneven spacing, as inversion inputs do; the released model was trained with it in its second stage |
| `AUGMENT_Z_MIN_DEPTH` | `16` (env `FFNOML_AUGMENT_Z_MIN_DEPTH`) | fewest levels an augmented copy keeps |
| `DATASET_TYPE` | `"patch"` | `patch` or `cube` |
| `TRAINSELECT` | `1` (env `FFNOML_TRAINSELECT`) | < 1: train each epoch on this fraction of the patches, redrawn every epoch, weight classes kept: shorter epochs on a large dataset |
| `TRAINSELECT_SEED` | `12345` | seed of that selection (`+ epoch`) |

## Model

| Name | Default | Description |
|---|---|---|
| `MODEL` | `"FFNO3D"` | the architecture |
| `MODEL_CONFIG` | the zaug settings (env `FFNOML_MODEL_CONFIG`, JSON, merged) | `width` 96, `n_layers` 4, dropouts 0.08, `hidden_spectral`/`hidden_vertical` 128, `freq_mix_rank` 8, `z_reference_length` 40, `z_min_wavelength` 0.04, `z_feature_wavelength` 0.3, `checkpoint_blocks` |
| `EXPAND_FROM_CHECKPOINT` | `training_FFNO3D_zscale_lognlte/3D_sim_train_<atoms>.pt` | source of `--train --expand` |
| `ZERO_INIT_NEW_BLOCKS` | `True` | zero the new residual tensors when expanding |
| `FORCE_EXPAND_VALIDATION_BASELINE` | `True` | validate the expanded model before its first epoch |

## Loss

| Name | Default | Description |
|---|---|---|
| `LAM_TOTAL` | `0.3` (env `FFNOML_LAM_TOTAL`) | weight of the species-total term, \|log₁₀ Σ levels, predicted − true\|: keeps the total number of atoms (and so the ionisation) right, not only each level |
| `LAM_RATIO` | `0` (env `FFNOML_LAM_RATIO`) | weight of \|log₁₀ n_u/n_l\| errors over the atom's lines: the ratio sets a line's source function, so this weights what the emergent line core depends on |
| `LAM_ION` | `0` (env `FFNOML_LAM_ION`) | weight of errors of adjacent ionisation-stage ratios |
| `DEBUG_LOSS` | `False` | print the loss terms |

## Training

| Name | Default | Description |
|---|---|---|
| `NUM_EPOCHS` | `400` (env `FFNOML_NUM_EPOCHS`) | |
| `BATCH_SIZE` | `1` | must be 1 for the grouped native-depth datasets |
| `LEARNING_RATE`, `MIN_LEARNING_RATE` | `1e-3`, `1e-8` | AdamW, cosine schedule between them |
| `USE_COSINE` | `True` | cosine annealing |
| `WEIGHT_DECAY` | `3e-4` | |
| `GRAD_CLIP` | `1.0` | gradient-norm clipping: limits single bad batches; lower it if the loss spikes |
| `PATIENCE`, `MIN_DELTA` | `50` (env `FFNOML_PATIENCE`), `5e-5` | early stopping: training ends after `PATIENCE` epochs without a validation improvement of at least `MIN_DELTA`; the best checkpoint is kept |
| `RESUME_LAST_EPOCH` | `0` | epoch a `--resume --bestpath` restart counts from |
| `RESUME_LAST_LEARNING_RATE` | `5e-5` (env `FFNOML_RESUME_LR`) | learning rate a `--resume --bestpath` restart starts from |
| `LOAD_EARLIER_VAL` | `True` | on resume, early stopping continues from the earlier best validation loss |
| `NUM_WORKERS`, `PIN_MEMORY` | `8`, `True` | data loading |

## Runtime

| Name | Default | Description |
|---|---|---|
| `MULTI_GPU` | `True` | FSDP training and distributed validation; launch with `torchrun` |
| `DEVICE` | `"cuda"` | `cuda` or `cpu` |
| `CUDA` | `DEVICE == "cuda"` | |
| `TILED` | `True` | `--predict` in tiles of `PATCH` with `STRIDE`, for cubes too large for one GPU; tiles lose the coupling across tile edges, which `--fsdppredict` keeps |
| `DEBUG_DIST_INFERENCE` | `False` | checks of the distributed inference |
| `TENSOR_SCALE` | `1.0` | not used |
