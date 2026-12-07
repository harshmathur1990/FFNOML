# FFNOML

FFNOML predicts NLTE level populations in 3D solar atmospheres with Fourier Neural
Operators, and uses those predictions to synthesize and invert chromospheric spectra.

The repository has two halves:

1. **Python: learning NLTE populations.** `ffno/pipeline.py` builds training sets from
   MULTI3D/Bifrost simulations, trains the FFNO3D network, validates it, and predicts
   populations for new atmospheres (single GPU, tiled, or distributed over many GPUs).
2. **Julia: forward synthesis and 3D inversion.**
   [`FFNOInversion.jl`](FFNOInversion.jl/README.md) takes an atmosphere, reconstructs
   its hydrostatic structure with HSEMHS unless a forward run supplies its thermodynamics, gets populations from the trained networks
   through a persistent multi-GPU service, synthesizes spectra (H alpha, Ca II 8542 and
   Kurucz LTE lines), and fits the whole 3D volume to observations with bounded L-BFGS or globally coupled analytic LM.
   The networks predict on a height mesh spanning the training range (adaptive by default: as fine as the atmosphere's
   features need): above a column's top the atmosphere is extended
   with a hydrostatic corona, below its bottom hydrostatically with a fixed gradient, and the
   continuum is Muspel's with its hydrogen from the EOS. A forward run may supply any of the electron density, density,
   pressure and hydrogen populations, in which case HSEMHS is not used and the EOS fills the rest; inversions always use HSEMHS.
   [Details](FFNOInversion.jl/README.md#population-mesh).

```text
MULTI3D / Bifrost ──► ffno/pipeline.py --build ──► --train ──► checkpoint (.pt)
                                                             │
          atmosphere ──► --buildforpredict ──► --predict / --fsdppredict ──► populations (HDF5) ──► Forward.jl
                                                             │
log τ/log m/z atmosphere ─► FFNOInversion.jl ── HSEMHS ── FFNO service ── synthesis ──► spectra, atmosphere
   (any viewing angle μ)
                                  ▲                                             │
                            observations ◄──────── L-BFGS / LM (inversion) ◄────┘
```

## Contents

- [Repository layout](#repository-layout)
- [Quick start](#quick-start)
- [What the model learns](#what-the-model-learns)
- [Data and configuration](#data-and-configuration)
- [Installation](#installation)
- [Pipeline modes](#pipeline-modes)
- [Forward synthesis with Forward.jl](#forward-synthesis-with-forwardjl)
- [Persistent FFNO service](#persistent-ffno-service)
- [3D forward synthesis and inversion](#3d-forward-synthesis-and-inversion)
- [Preparing inversion inputs](#preparing-inversion-inputs)
- [Other scripts](#other-scripts)
- [Tests](#tests)
- [Documentation](#documentation)
- [Caveats](#caveats)

## Repository layout

| Path | Role |
| --- | --- |
| `ffno/pipeline.py` | CLI entry point for dataset building, training, validation, prediction |
| `ffno/config.py` | dataset splits, active atoms, model hyperparameters, paths, runtime flags |
| `ffno/ffnonet.py` | dataset builders, HDF5 writers, training loop, validation diagnostics, inference |
| `ffno/models/ffno_model.py` | the FFNO3D architecture |
| `ffno/model_builder.py`, `ffno/model_factory.py` | model/loss/optimizer construction, FSDP wrapping, factory for the service |
| `ffno/data_builder.py`, `ffno/data/dataset.py` | patch or cube datasets and dataloaders (lazy HDF5) |
| `ffno/loss/` | composite NLTE loss, weighted MSE, gradient loss |
| `ffno/train_utils.py`, `ffno/normalize_utils.py` | checkpoints, resume, model expansion, normalization |
| `ffno/distributed_inference.py` | H-slab distributed FFTs and collectives for full-volume inference |
| `ffno/service/fsdp_service.py`, `ffno/service/fsdp_runtime.py`, `ffno/service/fsdp_diagnostics.py` | persistent multi-GPU prediction/VJP service used by the inversion |
| `ffno/service/batched_service.py`, `ffno/service/adaptive_backend.py`, `ffno/service/batched_backend.py` | memory-aware whole-network prediction/JVP/VJP; stream the same operator only when GPU memory requires it |
| `Forward.jl` | standalone Julia synthesis from predicted (or MULTI3D) populations |
| `FFNOInversion.jl/` | Julia forward-synthesis and inversion package ([README](FFNOInversion.jl/README.md)) |
| `examples/` | run-directory templates for Python jobs, inversions and Olivia runtime tests |
| `scripts/` | input builders, converters, EOS sources, comparisons, Slurm helpers |
| `train_gpu.sh`, `predict_gpu.sh` | Olivia Slurm scripts for training and prediction |
| `tests/` | Python unit tests |
| `inputs/` | static inputs: Muspel atoms of the FFNO lines, Kurucz line lists |
| `docs/` | physics and technical reference, architecture diagrams |

The studies, paper figures and analyses made with this code are in [FFNOML-Paper-Scripts](https://github.com/harshmathur1990/FFNOML-Paper-Scripts).

## Quick start

Train and predict (Python):

```bash
python -m ffno.pipeline --build
python -m ffno.pipeline --train
python -m ffno.pipeline --test
python -m ffno.pipeline --buildforpredict
python -m ffno.pipeline --predict
```

Synthesize spectra from a 3D atmosphere on Olivia (Julia), after preparing a run
directory as described in the
[starter guide](examples/inversion_run/START_HERE.md):

```bash
FFNOML_RUN_DIR="$run" FFNO_INVERSION_CONFIG="$run/forward.toml" \
  bash "$repo/FFNOInversion.jl/scripts/submit_olivia_inversion.sh"
```

Switch to `inversion.toml` and add `inputs/observations.h5` to invert.

## What The Model Learns

The pipeline works on the native simulation height scale (`z_scale`), not on column
mass. The model maps atmospheric state variables to NLTE populations:

`[B, Cin, D, H, W] -> [B, Cout, D, H, W]`

Input channels are constructed in `ffno/ffnonet.py` from:

- `log10(temp)`
- `vx`
- `vy`
- `vz`
- `log10(ne)`
- `log10(rho)`

Targets are:

- `log10(n_NLTE [m^-3])`, MULTI3D's populations, one channel per level of each active atom

Prediction outputs are written back in linear space as:

- `nlte_populations = n_NLTE [m^-3]`

### Output head

The last layer does not predict the populations themselves: per atom it gives one departure value δᵢ per level and
one total correction u, and the head builds the populations from them:

```text
n_i = n_total × share_i
n_total = ρ / m × 10^s,                s = 6 tanh(u / 6)                (m: mass per atom of the species)
share_i = f*_i b_i / Σ_j f*_j b_j  =  softmax(ln f*_i + δ_i),  δ_i = ln b_i up to a constant common to the atom's levels
```

f*ᵢ(T, nₑ) is MULTI3D's own LTE level fraction, computed in the head from the input T and nₑ exactly as MULTI3D's
`calc_lte_populations` computes it (Saha–Boltzmann with its Debye lowering and constants, and the atom data from
MULTI3D's output, `ATOM_CONFIG[atom]["multi3d_lte"]`); Muspel's LTE is not used. bᵢ = nᵢ / nᵢ(LTE) is the
departure coefficient, so δ = 0 gives MULTI3D's LTE populations, and the network only learns the departures from LTE
and a small correction to the total (−0.02 dex in the `_hion` simulations, the H₂ deficit below log T = 3.7). With
δ = 0 the head reproduces MULTI3D's stored LTE populations to 1.3×10⁻⁵ dex, the float32 precision of the normalised
log T input; given MULTI3D's own float32 T and nₑ, the formula matches to 7×10⁻⁸ dex. The species totals have their
own loss term, weighted by `FFNOML_LAM_TOTAL` (`ffno/loss/nlte_composite_loss.py`).

The head adds no parameters or inputs: the network reads the 6 input channels, and the model's output is still the
normalised log10 populations, one channel per level, so the loss, the predictions and the services are unchanged.

This branch builds only this model. The original paper model (log10 populations predicted directly, an index-based
vertical branch, `FFNOMLTrainingWeights/paper`) and the other earlier architectures load only with FFNOML `main`.
`FFNOML_MODEL_CONFIG` (JSON) can still change the final model's sizes, for example `{"width": 64}`; the switches of
the earlier architectures (`vertical_operator`, `open_side_paths`, `z_column_cutoff`, `z_spectral_modes`,
`FFNOML_OUTPUT_MODE`) are accepted only with the final model's values, as in the runs' `experiment.env` files.

### The final model (zaug)

The final model, for H I and Ca II alike, is **zaug**, and `ffno/config.py`'s defaults are its configuration:

Each block has a horizontal spectral branch (2D FFT on each height plane, weights a learned function of the physical
wavenumber) and a vertical one, `HeightSpectralConv`: a spectral convolution along height on each column's own
heights, in which each column keeps only the wavenumbers its own level spacing resolves. The branches are fused
pointwise, two pointwise side paths start at weight 0.5, and every GroupNorm weights levels by the height they stand
for, so nothing counts grid points in any direction. The head is the level-fraction head ([Output head](#output-head)).

| Setting | Value | What it does |
| --- | --- | --- |
| `width`, `n_layers` | 96, 4 | hidden channels, blocks |
| `z_reference_length`, `z_min_wavelength` | 40 Mm, 0.04 Mm | the height operator's period and its shortest wavelength (1001 modes) |
| `z_feature_wavelength` | 0.3 Mm | the frequency MLPs see the vertical wavenumber on this fixed physical scale |
| `freq_mix_rank` | 8 | low-rank per-wavenumber channel mixing, in the horizontal and the height operator |
| `LAM_TOTAL` | 0.3 | loss = data loss + 0.3 × the species-total term |

3.18 M parameters. It was trained in two stages on the 6 + 6 split (`TRAIN_SPLIT`, `VAL_SPLIT`, with cbh24 s0910 /
s0928): first without height augmentation (`l004p`), then continued from that model's best checkpoint
(`--resume --bestpath`) for 400 epochs, cosine from lr 1e-3, with **height augmentation** (`FFNOML_AUGMENT_Z=1`,
`FFNOML_AUGMENT_Z_MIN_DEPTH=16`): every patch also appears cut to a random window of its levels and to a random uneven
selection of them, redrawn every epoch (`ffno/data/dataset.py`, `ZAugmentDataset`). The sections are
`final66_fno_l004{,_ca}_zaug` of `scripts/learning_curve.ini` in FFNOML-Paper-Scripts.

| Atom | Training job | Best epoch (of 400) | Val data loss |
| --- | --- | --- | --- |
| H | 3087598 | 174 | 4.243e-3 |
| Ca II | 3087628 | 240 | 1.060e-2 |

The checkpoints, the Olivia predictions (jobs 3111416, 3111417) and the H-alpha and Ca II 8542 syntheses from them
are in `training_FFNO3D_zscale_expand_lognlte_z_aug/` (see its `README.txt`); the checkpoints with their resume files
and training logs are also in `FFNOMLTrainingWeights/zaug`. The models are evaluated in FNOML-Paper, branch `zaug`.

## Data And Configuration

All project-specific configuration lives in `ffno/config.py`.

Important sections:

- `SIMULATIONS`: available simulation roots and snapshots
- `TRAIN_SPLIT` / `VAL_SPLIT`: snapshots used for dataset building
- `ACTIVE_ATOMS`: atoms to concatenate into one target tensor
- `MULTI3D_PRED_DATA`: atmospheres used by `--predict` and `--fsdppredict`
- `MODEL`, `MODEL_CONFIG`: architecture choice and hyperparameters
- `PATCH`, `STRIDE`, `SCALES`: patch extraction and multiscale dataset settings
- `TRAIN_FILE`, `TEST_FILE`: HDF5 dataset paths derived from the active split and patch config
- `MODEL_DIR`, `MODEL_FILE`: checkpoint and diagnostics output location
- `MULTI_GPU`, `DEVICE`, `CUDA`, `TILED`: runtime behavior
- `EXPAND_FROM_CHECKPOINT`, `ZERO_INIT_NEW_BLOCKS`: model expansion settings for `--train --expand`

### Separate run directory (Olivia)

The repository and run files do not need to live in the same directory. `DATA_DIR`
continues to locate permanent Bifrost/MULTI3D source data, while the environment
variable `FFNOML_RUN_DIR` anchors both:

- `IO/` for generated or symlinked input datasets
- `training_FFNO3D_zscale_expand_lognlte/` for checkpoints and other model outputs

The Slurm scripts set `FFNOML_RUN_DIR` to the submission directory by default and
locate the Python code from the batch script itself. For example:

```bash
repo=/path/to/project/FFNOML
run=/path/to/hot/ffnoml_run1

mkdir -p "$run/IO" "$run/training_FFNO3D_zscale_expand_lognlte"
# Add the required symlinks under "$run/IO" here.
cd "$run"
sbatch "$repo/train_gpu.sh"
```

This places Slurm logs, the combined `output-<job-id>.txt` log, and model outputs
under the disposable run directory. To submit from elsewhere, pass an explicit
run root, for example `sbatch --export=ALL,FFNOML_RUN_DIR="$run" "$repo/train_gpu.sh"`.
Without `FFNOML_RUN_DIR`, non-Slurm Python runs retain the old behavior and use
the repository directory.

Ready-to-copy layouts for Python runs, production Julia inversions, and Olivia
runtime tests are available under [`examples/`](examples/README.md).

The currently implemented model names are:

- `FFNO3D`

`FFNO3D` uses a cheap coordinate-conditioned vertical branch: it keeps absolute
`z_scale` as an input feature and also derives local normalized depth,
local `dz`, and total z-span before the vertical projection. This is lighter
than the deleted z-operator variant, but gives the model more information about
nonuniform z grids than depth-index convolutions alone.

## Installation

At minimum you need:

- Python 3.10+
- PyTorch
- NumPy
- SciPy
- h5py
- matplotlib
- `helita`

The Python code is the package `ffno` (`pyproject.toml`). Install it into an environment that already has a CUDA
PyTorch, from the repository root:

```bash
pip install -e .
```

or, without installing, run from the repository root (or put it on `PYTHONPATH`): the commands are
`python -m ffno.pipeline ...`. The service launchers in `FFNOInversion.jl/scripts` set `PYTHONPATH` themselves.

If you use multi-GPU training, your PyTorch install must support distributed CUDA/FSDP execution. Trained checkpoints
are not part of the repository.

## Input Data Assumptions

The Python pipeline expects MULTI3D/Bifrost-style files:

- atmosphere file: `atm3d`
- mesh file: `mesh`
- one MULTI3D output directory per active atom

For training/build mode, each dataset entry must provide:

- `MULTI3D_ATMOS`
- `MESH`
- `MULTI3D_PATHS`

For prediction mode, each entry in `MULTI3D_PRED_DATA` must provide:

- `MULTI3D_ATMOS`
- `MESH`
- `NAME`

Unit conversions currently applied by the pipeline:

- `rho`: `g/cm^3 -> kg/m^3`
- `ne`: `cm^-3 -> m^-3`
- `z` from mesh or geometry: `cm -> m`

`dx` and `dy` are computed from the mesh and converted to meters.

## Pipeline Modes

`ffno/pipeline.py` takes exactly one mode flag:

| Flag | Does |
| --- | --- |
| `--build` | build the HDF5 training and validation datasets from MULTI3D outputs |
| `--train` | train a checkpoint (`--resume`, `--bestpath`, `--expand` modify it) |
| `--val` | run one validation pass, print the loss terms, exit |
| `--test` | validation diagnostics and branch ablations, written as JSON |
| `--buildforpredict` | build the prediction solving sets (`--predname` for one atmosphere) |
| `--predict` | predict NLTE populations, full cube or tiled |
| `--fsdppredict` | the same through `torchrun`, distributed over GPUs by H slabs |
| `--inspectfreqgate` | print and save the FFNO frequency-gate diagnostics (`--inspect-h`, `--inspect-w`, `--inspect-dx`, `--inspect-dy`, `--inspect-out`) |

## Dataset Build Mode

Run:

```bash
python -m ffno.pipeline --build
```

What it does:

1. Reads all configured training snapshots from `MULTI3D_TRAIN_DATA`
2. Reads all configured validation snapshots from `MULTI3D_VAL_DATA`
3. Loads LTE and NLTE populations from each atom directory
4. Concatenates active atoms along the output-channel dimension
5. Builds input features and `log10(n_NLTE)` targets
6. Normalizes channels using global statistics from the training set
7. Extracts multiscale XY patches using `PATCH`, `STRIDE`, and `SCALES`
8. Writes grouped HDF5 patch datasets to `TRAIN_FILE` and `TEST_FILE`

Important behavior:

- The train file computes normalization statistics itself
- The validation file reuses normalization statistics from `TRAIN_FILE`
- Existing output files are not overwritten
- Grouped patch datasets preserve native depth per simulation

### Training/Validation HDF5 Layout

Patch datasets are stored as grouped HDF5 files. Each group contains:

- `inputs`: `[N, Cin, D, P, P]`
- `targets`: `[N, Cout, D, P, P]`
- `z_scale`: `[N, D, P, P]`
- `dx`: `[N]`
- `dy`: `[N]`
- `scale`: `[N]`
- `weights`: `[N]`

Root-level metadata includes:

- `mean_X`, `std_X`
- `mean_Y`, `std_Y`
- `patch_dataset_names`
- attributes such as `Cin`, `Cout`, `N`, `n_patch_datasets`, `normalized`

## Train Mode

Run:

```bash
python -m ffno.pipeline --train
```

Train mode requires that `TRAIN_FILE` and `TEST_FILE` already exist. If they do not, run `--build` first.

What it does:

1. Loads input/output channel counts from `TRAIN_FILE`
2. Loads normalization stats from `TRAIN_FILE`
3. Builds the configured model from `MODEL` and `MODEL_CONFIG`
4. Builds patch or cube dataloaders according to `DATASET_TYPE`
5. Trains with the composite NLTE loss
6. Saves the best checkpoint to `MODEL_FILE`
7. Saves a resumable checkpoint to `MODEL_FILE` with `.resume` inserted before the extension

Current training details from the code:

- optimizer: `AdamW`
- optional scheduler: cosine annealing when `USE_COSINE=True`
- early stopping controlled by `PATIENCE` and `MIN_DELTA`
- gradient clipping controlled by `GRAD_CLIP`
- grouped native-depth datasets require `BATCH_SIZE = 1`
- float32 only: training refuses a model with bfloat16 (or other reduced-precision) parameters. bf16 is for inference
  with trained weights ([Persistent FFNO Service](#persistent-ffno-service))

### Resume Options

`ffno/pipeline.py` supports these train-only flags:

- `--resume`: resume from the `.resume` checkpoint
- `--bestpath`: when used with `--resume`, load the best checkpoint at `MODEL_FILE` instead of the `.resume` file
- `--expand`: initialize a larger model from `EXPAND_FROM_CHECKPOINT`

Rules enforced by the CLI:

- `--resume` only works with `--train`
- `--bestpath` only works with `--train`
- `--expand` only works with `--train`
- `--expand` cannot be combined with `--resume` or `--bestpath`
- `EXPAND_FROM_CHECKPOINT` must be set in `ffno/config.py` before using `--expand`

Behavior notes:

- `--train` refuses to overwrite an existing `MODEL_FILE` unless `--resume` is used
- `--train --expand` should point `MODEL_FILE` at a new output checkpoint path
- `ZERO_INIT_NEW_BLOCKS` controls whether newly added residual tensors are zero-initialized during expansion

## Test Mode

Run:

```bash
python -m ffno.pipeline --test
```

With `MULTI_GPU=True`, run test mode through `torchrun` so validation uses the
same distributed full H-slab inference strategy as `--fsdppredict`:

```bash
torchrun --nproc_per_node=4 -m ffno.pipeline --test
```

Test mode requires:

- `TEST_FILE`
- `MODEL_FILE`

What it does:

1. Builds the validation dataset loader from `TEST_FILE`
2. Restores channel metadata and normalization stats directly from `MODEL_FILE`
3. Loads the trained checkpoint from `MODEL_FILE`
4. Evaluates validation loss/components with distributed full H-slab inference
5. Runs branch ablations for spectral, vertical, pointwise, and MLP branches
6. Writes a JSON diagnostic summary

Current output path:

- `MODEL_DIR + "val_diagnostics_<MODEL>_<ACTIVE_ATOMS>.json"`

The JSON summary includes:

- baseline loss
- baseline component breakdown
- baseline model statistics
- validation coverage metadata, including inference strategy, visited dataset items, and columns
- ablation results
- branch importance scores

## Predict Mode

Build the solving set for every entry in `MULTI3D_PRED_DATA`:

```bash
python -m ffno.pipeline --buildforpredict
```

To build one atmosphere/snapshot without declaring it in `MULTI3D_PRED_DATA`,
pass a name in `<atmosphere>_<snap>` form:

```bash
python -m ffno.pipeline --buildforpredict --predname en024048_hion_386
```

This reads `PRED_DIR/bifrost_data/en024048_hion/386/atm3d` and `mesh`, and
writes `MODEL_DIR/3D_sim_predict_en024048_hion_386.hdf5`. Missing source files
are reported before loading begins.

Run:

```bash
python -m ffno.pipeline --predict
```

Predict mode uses `MULTI3D_PRED_DATA` from `ffno/config.py`.

What it does for each configured atmosphere:

1. Loads `atm3d` and `mesh`
2. Computes `dx`, `dy`, and `z_scale`
3. Requires the solving-set HDF5 from `--buildforpredict` (it stops with a message if the file is missing)
4. Loads normalization stats and channel metadata from `MODEL_FILE`
5. Runs full-cube or tiled inference
6. Writes predicted NLTE populations in linear space

Important current behavior:

- `--predict` does not require `TRAIN_FILE` or `TEST_FILE`
- it does require a trained checkpoint at `MODEL_FILE`
- it skips rebuilding outputs if the final prediction file already exists
- tiling is controlled by `TILED`, `PATCH`, and `STRIDE`

## Distributed Full Prediction Mode

Run with `torchrun`:

```bash
torchrun --nproc_per_node=4 -m ffno.pipeline --fsdppredict
```

For multi-node jobs, pass the usual `torchrun` rendezvous arguments, for example:

```bash
torchrun \
  --nnodes=2 \
  --nproc_per_node=4 \
  --node_rank=<rank> \
  --rdzv_id=<job_id> \
  --rdzv_backend=c10d \
  --rdzv_endpoint=<master_addr>:<master_port> \
  -m ffno.pipeline --fsdppredict
```

`--fsdppredict` uses the same configured atmospheres, checkpoint, solving-set path, and final HDF5 output path as `--predict`. The difference is the inference path:

- it initializes `torch.distributed` with NCCL
- each rank owns a slab along the `nx`/H dimension
- the spectral branch uses distributed inference helpers instead of local full-cube FFTs
- rank 0 gathers the slabs and writes the final prediction HDF5

Use this mode when the full prediction volume is too large for the single-process or tiled `--predict` path. Existing final prediction files are still not overwritten.

### Solving-Set HDF5 Layout

The intermediate solving input written by `build_solving_set_ffno` contains:

- `inputs`: `[1, Cin, D, nx, ny]`
- `z_scale`: `[1, D, nx, ny]`
- `dx`: `[1]`
- `dy`: `[1]`

### MURaM FITS Prediction Inputs

For MURaM atmospheres stored as FITS cubes, generate the same solving-set HDF5
directly with:

```bash
cp scripts/convert_iris_sim_fits_to_ffno_hdf5.example.toml muram-convert.toml
# Edit muram-convert.toml, then run:
python scripts/convert_iris_sim_fits_to_ffno_hdf5.py muram-convert.toml
```

Every converter setting is read from the TOML file: inputs, x/y/z crop,
height range, grid spacing, Witt EOS options, outputs, compression,
overwrite behavior, upsampling, interpolation, and validation. Relative paths
are resolved from the directory containing the TOML file. The complete,
commented schema is in
`scripts/convert_iris_sim_fits_to_ffno_hdf5.example.toml`.

The converter reads `lgtg`, `lgr`, `ux`, `uy`, and `uz` FITS files, rotates each
horizontal plane with `[::-1, :].T`, reverses the selected height range so the
first depth index is the top of the atmosphere, and writes `inputs`, `z_scale`,
`dx`, and `dy` in the layout used by
`--fsdppredict`. Electron density is selected automatically in priority order:
`lgne` is read directly, otherwise `lgp` is passed with temperature to the Witt
EOS, otherwise the Witt EOS derives it from `lgr`. Conversion fails if none of
these three FITS files exists. The EOS is WittBifrostEOS's, found as `WittBifrostEOS.jl`
next to this repository or through `WITTBIFROSTEOS_DIR`: its C++ shim, or with `backend = "python"`
its `python/witt_bifrost.py` (witt.py with the same patches, so both backends agree to the solver
tolerance); set `witt_path` in `[eos]` only to patch another `witt.py` and `pf_Kurucz.input`. By
default, this uses the C++ full-atmosphere EOS backend and all visible CPU
threads; `show_progress = true` prints a C++-side progress line without Python
callbacks. Use `backend = "python"` only for debugging or if no C++ compiler
is available. Spatial resampling is also compiled at first use and requires a
C++17 compiler plus Boost headers (set `BOOST_INCLUDEDIR` when they are not in
a standard include location). The optional `multi3d_atmos` and `multi3d_mesh` outputs write a
Multi3D atmosphere for reference calculations. If the complete `lgn1` through
`lgn6` FITS set is present, the converter also reads and writes all six hydrogen
populations; incomplete sets are ignored. The output contains no magnetic
field.

Each source spatial axis can be cropped or subsampled in `[selection]` with a
slice string or `start`/`stop`/`step` table. The x/y strides are included in the
output spacing, and the z selection is applied before the height filter. After
coordinate rotation, every final axis can be upsampled to a requested physical
spacing in metres with `[resampling.target_spacing_m]`; its x/y values become
the written `dx`/`dy`, and z becomes the absolute increment in `z_scale`.
Factors and target grid sizes remain available as alternatives. Before
resampling starts, the converter prints the complete source selection, source
and final grids, fields, methods, units, derived quantities, and output shapes.
During resampling it prints both per-field and whole-job completion estimates
with an ETA. Interpolation runs across all CPUs available to the process by
default (respecting Linux/Slurm CPU affinity); set `[resampling].workers` to a
positive integer to override it. The native C++ backend supports
`nearest`, `linear`, and Boost.Math shape-preserving `cubic` (PCHIP) methods
independently per x/y/z direction, with per-channel overrides
for temperature, density, velocity components, electron density, and hydrogen
populations. Positive channels are interpolated in log space.

After interpolation, temperatures below `temperature_floor_k` (3250 K by
default) are raised to that floor. When electron density is derived from `lgp`
or `lgr`, the Witt EOS runs only after this step, using the interpolated gas
pressure or density together with the floored interpolated temperature. A
direct `lgne` electron-density cube is interpolated as its own channel.

Before writing, all channels are checked for finite values; temperature,
`rho`, and `ne` must be positive. Adjacent-cell continuity checks for `rho` and
`ne` default to a maximum 3-dex jump in each direction and can be tightened or
disabled in `[validation.continuity_max_log10_step]`.

To run distributed prediction on only this generated file:

```bash
torchrun --nproc_per_node=4 -m ffno.pipeline --fsdppredict --predname ar098192_270000
```

The prediction path will look for
`MODEL_DIR + "3D_sim_predict_ar098192_270000.hdf5"`.

### Prediction Output Layout

Prediction outputs are written to:

- `MODEL_DIR + "output_3D_sim_s5_<NAME>_<MODEL>_<ACTIVE_ATOMS>.hdf5"`

The file contains:

- `nlte_populations`: `[nx, ny, D, Cout]`
- `z_scale`: `[D, nx, ny]`

Current attributes include:

- `nlte_populations.attrs["depth_scale_type"] = "z"`
- file attribute `epoch`
- file attribute `val_loss` when available in the checkpoint

Prediction also writes a diagnostics path per atmosphere:

- `MODEL_DIR + "diagnostics_3D_sim_s5_<NAME>_<MODEL>_<ACTIVE_ATOMS>.npz"`

Note: the diagnostics path is passed into inference, but the current `ffno_predict_populations()` implementation only writes the HDF5 prediction output.

## Runtime Device Behavior

Before `--train`, `--test`, `--predict`, or `--fsdppredict`, `ffno/pipeline.py` calls `validate_runtime_device()`.

If `DEVICE` or `CUDA` requests GPU execution:

- PyTorch CUDA availability is checked
- visible GPU names are printed

If CUDA is requested but unavailable, the script raises an error and suggests setting `DEVICE="cpu"`.

## Multi-GPU Training

The code supports FSDP-wrapped multi-GPU training when `MULTI_GPU=True`.

Implementation notes:

- distributed initialization is done in `ModelBuilder._init_distributed()`
- it uses `torch.distributed.init_process_group("nccl")`
- FSDP auto-wrap targets the FFNO block class
- dataloaders switch to `DistributedSampler` automatically when distributed is initialized

In practice, multi-GPU training should be launched with `torchrun`, for example:

```bash
torchrun --nproc_per_node=4 -m ffno.pipeline --train
```

Single-GPU or CPU execution can still use plain `python`.

## Checkpoints

Best-checkpoint save path:

- `MODEL_FILE`

Resume-checkpoint save path:

- same path as `MODEL_FILE`, but with `.resume` inserted before the file extension

Checkpoints may store:

- `model_state`
- `opt_state`
- `scheduler_state`
- `epoch`
- `completed_epochs`
- `current_lr`
- `train_loss`, `val_loss`
- train/validation loss components
- `normalization_stats`
- `io_metadata`

Inference and test mode both rely on checkpoint-carried normalization and I/O metadata.

## Dataset Types

`DATASET_TYPE` in `ffno/config.py` can be:

- `patch`
- `cube`

The current build pipeline writes grouped patch datasets, and the default config uses:

- `DATASET_TYPE = "patch"`

For grouped native-depth patch datasets, `batch_size` must remain `1`.

`TRAINSELECT` can be set below `1.0` to randomly thin each grouped training
dataset at load time without rebuilding HDF5 files. Selection is done
independently within each stored weight value in each `train_*` group, and the
remaining sample weights are rescaled so every weight class keeps the same total
weight. Single-sample weight classes are kept unchanged. The selected rows are
resampled every epoch using `TRAINSELECT_SEED + epoch`, so the run is
reproducible while each epoch can see a different subset.

## Current End-To-End Workflow

Typical usage is:

```bash
python -m ffno.pipeline --build
python -m ffno.pipeline --train
python -m ffno.pipeline --test
python -m ffno.pipeline --buildforpredict
python -m ffno.pipeline --predict
```

For distributed full-volume prediction, replace the last command with:

```bash
torchrun --nproc_per_node=4 -m ffno.pipeline --fsdppredict
```

For continuing an interrupted run:

```bash
python -m ffno.pipeline --train --resume
```

For resuming from the best checkpoint while resetting optimizer/scheduler state using the configured fallback epoch/LR:

```bash
python -m ffno.pipeline --train --resume --bestpath
```

For initializing a larger model from an earlier checkpoint:

```bash
python -m ffno.pipeline --train --expand
```

## Plotting And Analysis

Population scores, error envelopes and paper figures (`errorplots.py`, `make_paper_plots.py`,
`compare_population_models.py`) are in [FFNOML-Paper-Scripts](https://github.com/harshmathur1990/FFNOML-Paper-Scripts).

## Forward Synthesis With Forward.jl

`Forward.jl` is the Julia-side consumer for predicted NLTE populations and related atmospheric inputs. Use it for downstream synthesis after Python-side prediction has produced the HDF5 outputs.

For ML mode, `Forward.jl` reads `output_3D_sim_s5_<NAME>_<MODEL>_<FORWARD_ATOMS>.hdf5` and writes intensity files with the same Forward atom tag.

`Forward.jl` reads the atoms in `inputs/atoms` (H with linear Stark broadening), as FFNOInversion does;
`FFNOInversion.jl/scripts/validate_muspel_reference.jl` checks that both synthesize the same spectra from the same populations.

Set `FORWARD_ATOMS` near the top of `Forward.jl` to choose which atoms to synthesize, for example `["H"]`, `["CA"]`, or `["H", "CA"]`. The generated intensity filename uses that selection as its atom tag.

`Forward.jl` skips atom outputs already present in the intensity HDF5. In Bifrost mode, if a required active-atom population folder or `out_pop` file is missing, it skips that atmosphere and prints the dataset/snapshot that could not run.

Run the synthesis directly with `julia Forward.jl`. To process only one
atmosphere and snapshot, including one not declared in `MULTI3D_PRED_DATA`, use:

```bash
julia Forward.jl --predname en024048_hion_386
```

An undeclared name is interpreted as `<atmosphere>_<snap>` and uses the same
`PRED_DIR/bifrost_data/<atmosphere>/<snap>` layout as `ffno/pipeline.py`. Before
synthesis, `Forward.jl` checks the selected `mesh`, `atm3d`, and ML prediction
files and reports any that are missing.

When no Julia thread count is configured, the script restarts itself with
`--threads=auto` and preserves `--predname`. To choose a specific count, use
`julia --threads=N Forward.jl --predname en024048_hion_386` or set
`JULIA_NUM_THREADS=N` before starting Julia. The `Threads` line printed at
startup is the number of CPU threads the synthesis can use.

## Persistent FFNO Service

The inversion does not call `ffno/pipeline.py`. It uses a persistent prediction service
that keeps the trained models on the GPUs for the whole run:

- `ffno/service/fsdp_service.py`: a socket service (protocol version 2) that answers
  prediction and VJP requests for one or more species (H and Ca together in the
  example) until it is told to shut down.
- `ffno/service/fsdp_runtime.py`: FSDP `FULL_SHARD` parameters plus H-slab-distributed
  activations and FFTs, with eval-mode activation checkpointing. FSDP alone would
  replicate the full-volume activations. Only torchrun rank 0 reads each checkpoint.
- `ffno/service/fsdp_diagnostics.py`: opt-in per-rank logs (`FFNO_FSDP_DIAGNOSTICS=1` or `2`)
  and core dumps (`FFNO_FSDP_CORE_DUMPS=1`) for debugging native crashes.
- **Precision, inference only:** `FFNO_FSDP_PRECISION` (FSDP service) and `FFNO_BATCHED_PRECISION` (batched service) are
  `float32` (default) or `bf16`. With `bf16` the FSDP service runs bfloat16 weights and activations, keeping the FFTs,
  normalisation statistics, heights and quadrature, frequency MLPs and the last head layer in float32; the batched
  service runs under autocast. Inputs and outputs stay float32. bf16 is refused on GPUs without native bfloat16 (a T4,
  for example); the MI100 and H200 have it. On en024048_385 it changes populations by 0.005–0.01 dex (median) and
  line-core scores negligibly, saves about a third to a half of the GPU memory, and gives derivatives about 10 %
  (relative L2) from float32, which has not yet been validated in inversions. In float32 the code is bit-for-bit
  identical to the float32-only code (report: `docs/bf16-inference-model-identity.md` in FFNOML-Paper-Scripts).
- `ffno/model_factory.py`: builds FFNO3D from `MODEL_CONFIG` for the service; the defaults load the final model
  ([The final model](#the-final-model-zaug)). `create_ffno3d(atoms=[...])` sets a level-fraction head's species per
  model, so one service can hold the H and the Ca II network (FFNOInversion passes it as the spec's
  `factory_kwargs`); without it, every model takes its species from `FFNOML_ACTIVE_ATOMS`.

Julia MPI rank 0 launches it with `FFNOInversion.jl/scripts/ffno_fsdp_service.sh`
(one `srun --overlap` torchrun job across all nodes of the allocation). The service
feeds log10 T and velocities in km/s, the same as training.
`scripts/compare_service_with_ffnonet.py` (with
`scripts/run_olivia_service_vs_ffnonet.sbatch`) checks that the service and a direct
`ffno/ffnonet.py` prediction agree to float32 round-off on the same atmosphere.

The memory-aware `ffno/service/batched_service.py` defaults to automatic execution: use the original
whole FFNO graph when it fits on a GPU, otherwise stream the same globally coupled operator
through the available GPUs. Prediction, JVP and VJP are checked separately. Explicit `full`
and `stream` modes support reproducible comparisons. GPU-service CPU pools default to one
thread, independently of Julia's inversion workers. See the
[execution policy and numerical tests](FFNOInversion.jl/docs/adaptive-gpu-execution.md).

## 3D Forward Synthesis And Inversion

[`FFNOInversion.jl`](FFNOInversion.jl/README.md) is the Julia package for
atmosphere-to-spectrum synthesis and for fitting 3D atmospheres to observations.
In brief:

- **Inputs and outputs.** One atmosphere HDF5 (plus one observation HDF5 when
  inverting) in, one synthesis HDF5 and one atmosphere HDF5 out. A TOML file
  configures the run, and a model-factory Julia file names the checkpoints and atom
  data.
- **Vertical grids.** Native log10 tau500 (`forward.toml`, `inversion.toml`), native
  log10 column mass (`forward_logm.toml`) or native height z (`forward_z.toml`, `inversion_z.toml`).
- **Equilibrium.** HSEMHS column hydrostatic equilibrium reconstructs gas pressure,
  density, electron density, heights (or log tau) and the 500 nm opacity. It sets the
  pressure boundary. A forward run given any of nₑ, ρ, P and hydrogen populations does not use it, and builds the geometry as RH does.
- **Populations.** FFNO3D through the persistent service above. Each column is first mapped onto a training-like height
  mesh (`[population.mesh]`), because the networks were trained on simulation height grids. The mesh is adaptive by default
  (204 levels for FALC instead of 452, same spectra); its extent, not its resolution, decides the lines
  ([details](FFNOInversion.jl/README.md#the-adaptive-mesh)).
- **Synthesis.** Any number of spectral regions, each combining FFNO lines (H alpha,
  Ca II 8542 through Muspel) and Kurucz LTE lines in one formal solution. On log-tau
  and log-m grids the optical depth is integrated on the native grid, with sub-stepping
  across opacity jumps. It runs on vacuum wavelengths: `[outputs] wavelength_frame` chooses
  the written axis (air by default), and `[physics] line_center` whether FFNO lines sit at
  their reference wavelengths (the default) or the atom file's.
- **Views.** The normal view (μ = 1) is always computed on the vertical input columns.
  Off-disk-centre views are listed in `[[views]]` (name, μ, azimuth) and sampled along slanted
  rays from the same vertical columns, in all vertical coordinates, forward and inversion; each is
  written to `views/<name>/` of the output files. Camera datasets may fit any view. See
  [`FFNOInversion.jl/docs/multi-view-observations/`](FFNOInversion.jl/docs/multi-view-observations/README.md).
- **Inversion.** Temperature, velocity, microturbulence and magnetic field on coarse node maps, with STiC's node
  model by default (the node values are the atmosphere, cubic Hermite in depth; `node_model = "correction"` for
  corrections to the start), weighted chi-square plus vertical and horizontal regularization (default: all vertical
  terms at strength 0.1), and bounded L-BFGS with matrix-free adjoint gradients, including the adjoint of the HSEMHS
  equilibrium (its cost does not depend on the number of controls). The solver holds parameters at their bounds with
  an ε-active set, retries a failed line search along the gradient, rejects trials whose FFNO input is not finite,
  stops after `objective_patience` slow iterations, and can rescale its steps with a diagonal Gauss-Newton
  preconditioner, fixed or switched on when it stalls (`preconditioner = "adaptive"`). Soft stops before the time
  limit write the outputs; checkpoints resume on a different MPI/thread layout. Inversions use the fixed population
  mesh with cubic interpolation. The [FALC report](FFNOInversion.jl/docs/reports/falc-inversion-experiments/README.md)
  shows what Hα, Ca II 8542 and both together recover.
  `method = "lm"`, `jacobian = "analytic"`, `linear_solver = "krylov"` selects full-map LM without
  storing a dense Jacobian. Krylov defaults to a compact block-diagonal preconditioner grouping parameter nodes
  in neighbouring x/y/depth control-grid tiles; whole-column blocks and scalar Jacobi remain selectable. See the
  [LM implementation and validation](FFNOInversion.jl/docs/matrix-free-lm.md).
- **Runtime.** Hybrid MPI ranks × Julia threads on CPU, with rank 0 controlling the
  multi-GPU FFNO service, on the same nodes or, with `scripts/ffno_fsdp_service_ssh.sh`, on another host's GPUs (MPI
  ranks on hyades, the service on eagle7). The batched AD service also supports analytic LM and L-BFGS:
  [Hyades/Eagle7 launch instructions](FFNOInversion.jl/docs/hyades-batched-lm.md) and a
  [portable LM TOML](examples/inversion_run/inversion_lm.toml) are provided. The GPU service remains on one host;
  CPU MPI can span hosts. Reverse-mode host memory exceeds forward prediction memory, so size a crop first.
  Olivia runs use
  `FFNOInversion.jl/scripts/submit_olivia_inversion.sh`, which runs a login-node
  preflight before `sbatch`.

- **Response functions.** `FFNOInversion.jl/scripts/column_response.jl` writes per-column
  ∂I/∂v of a forward run; `ffno_population_tangents.jl` adds the response of the FFNO
  populations to temperature through forward-mode (dual-tensor) JVPs on the GPU service.

Start with [`examples/inversion_run/START_HERE.md`](examples/inversion_run/START_HERE.md).
Run-directory templates are in [`examples/`](examples/README.md).

## Preparing Inversion Inputs

`scripts/build_input_ltau.py` builds a native log-tau input atmosphere from a Bifrost
snapshot:

```bash
python scripts/build_input_ltau.py ATMOSPHERE.nc SUPPLEMENTARY.nc OUTPUT.nc
```

Each column's temperature, velocities and B (Bifrost height indices 0–466) are
interpolated linearly in log tau500 onto the 95-point grid log tau500 = −8.0 … 1.4
(step 0.1). The MULTI3D supplementary file stores `ltau500` with x and y swapped
relative to the Bifrost netCDF, and the script corrects that. `--as-stored`
reproduces the older, misregistered `input-mhs-ltau.nc` exactly. The output holds
`log10tau500`, `temperature`, `velocity_{x,y,z}` and `B_{x,y,z}` in NumPy order.
Map those names in the run's `[atmosphere.datasets]` with
`storage_order = "python"`, and check the units the inversion reader expects
(K, m/s, T).

`scripts/build_input_logm.py ATMOSPHERE.nc OUTPUT.nc` does the same for a native
log10 column-mass input, with `log10m` [m in kg m⁻²] in place of `log10tau500`.

Native-z inputs need `z_m`, `x_m` and `y_m` axes in metres in addition to the fields.

Inputs are always vertical columns, also for off-disk-centre (μ < 1) runs: list the view in
`[[views]]` and the run samples it along rays from those columns. A file tagged with `view_mu` ≠ 1
(a line-of-sight input built for the removed `[view]` route) is rejected.

## Other Scripts

| Script | Purpose |
| --- | --- |
| `scripts/convert_iris_sim_fits_to_ffno_hdf5.py` | MURaM FITS to prediction solving set (see above) |
| `scripts/pf_Kurucz.input` | Partition functions. The Wittmann EOS, C++ and Python, is WittBifrostEOS's (`deps/witt/witt_shim.cpp`, found as `WittBifrostEOS.jl` next to this repository or through `WITTBIFROSTEOS_DIR`): the converter compiles it, and it is the inversion's `libwitt_ffno` |
| `inputs/atoms/atom.h6_tiago2.yaml`, `inputs/atoms/atom.ca2.yaml` | Muspel atoms of the FFNO lines (H, Ca II), see `inputs/README.md` |
| `inputs/kurucz_6302.list` | Kurucz line list of the LTE Fe I 6301/6302 region |
| `scripts/atmosphere_resampler.cpp` | C++/Boost spatial resampler used by the MURaM converter |
| `scripts/export_multi3d_depcoeff.py` | write MULTI3D departure coefficients in the FFNONet prediction layout |
| `run_script_regression.sh` | example invocation of the Olivia runtime-test bootstrap |

## Tests

The complete regression is one command: `./run_regression.sh OUTPUT_DIR`. It runs every kind of test in parallel,
each on a machine that can run it: the Julia suite and the multi-rank MPI checks on a CPU host, the Python suite and
the cluster runtime tests (MPI ranks with GPU steps, FSDP service, phase 1-6 parity,
`FFNOInversion.jl/scripts/run_runtime_tests.sh`) on an NVIDIA GPU host, and the bf16 tests on a GPU with native bf16.
Its header lists the parts, the hosts and how to change them. Run it before every commit, push, pull request or
cluster submission.

Python alone (the tests are unittest; pytest also collects them):

```bash
PYTHONPATH=. python -m unittest discover -s tests
```

The tests cover the composite NLTE loss, spacing-grouped batches, checkpoint
consistency, the FSDP service launcher, the Olivia case outcomes, the C++ Witt
EOS, the level-fraction head and its departure coefficients against a transcription of MULTI3D's
`calc_lte_populations` (`tests/test_level_fraction_head.py`, `tests/test_departure_coefficients.py`), the height
operator on different vertical grids, the batched and FSDP routes and the loading of the final checkpoints
(`tests/test_height_operator.py`), height augmentation (`tests/test_z_augment.py`), and bf16 inference: the bfloat16
model plain and with the distributed modules, float32 unchanged by the casts and training refused in bf16
(`tests/test_bf16_model.py`), bf16 opt-in and its refusal on GPUs without native support
(`tests/test_batched_backend.py`).

Julia (from `FFNOInversion.jl/`):

```bash
julia --project=. -e 'using Pkg; Pkg.test()'
```

On hyades set `CXX=g++ CC=gcc` after `loadgcc.sh`. The MPI parity checks and the Olivia regression chain are described
in the [package README](FFNOInversion.jl/README.md#tests-and-validation).

## Documentation

- [`docs/physics/ffno-physics.pdf`](docs/physics/ffno-physics.pdf) and
  [`docs/technical/ffno-technical.pdf`](docs/technical/ffno-technical.pdf) (TeX sources beside them): the physics from
  atmosphere to spectra and inversion, and the implementation reference (updated 25 Nov 2026).
- `docs/ffno_model_flowchart.md` and the `docs/ffno_*.svg` diagrams: FFNO3D
  architecture (full forward pass, balanced block, spectral convolution, vertical
  stack).
- `FFNOInversion.jl/docs/`: architecture decisions, the HSEMHS integration plan, the equilibrium adjoint
  (`docs/equilibrium-adjoint/`), the viewing-angle design (`docs/viewing-angle/`) and validation reports.

## Caveats

- The code does not overwrite existing dataset, solving-set, prediction, or checkpoint outputs by default
- `--predict` and `--fsdppredict` assume `MODEL_FILE` already contains normalization and I/O metadata
- `--train`, `--predict` and `--fsdppredict` run in float32; bf16 exists only in the inversion services, for inference
- grouped patch datasets can have variable native depth across samples
- some configured output names still contain historical strings such as `s5`; these are just file naming conventions
- config values are the source of truth for splits, active atoms, paths, and model dimensions
- `FFNOInversion.jl` overwrites its configured output files; use a new run directory per experiment
- the inversion supports Stokes I, non-PRD synthesis and column HSE only; see the [package limitations](FFNOInversion.jl/README.md#known-limitations)
- off-disk-centre log-tau and log-m inputs must already be lines of sight at the configured μ; a vertical-τ file run at μ < 1 is rejected

## License, Usage And Citation

MIT License (`LICENSE`). Questions about using the code: please contact the author.

Please cite:

- H. Mathur and T. Pereira 2026, in preparation

## Author

Harsh Mathur
