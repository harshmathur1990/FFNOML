# Python data formats

## Source data

For each snapshot `DATA_DIR/bifrost_data/<simulation>/<snapshot>/`:

| File | Contents |
|---|---|
| `atm3d` | MULTI3D atmosphere: nₑ [cm⁻³], T [K], vx, vy, vz [km s⁻¹], ρ [g cm⁻³] |
| `mesh` | MULTI3D mesh: x, y, z [cm] |
| `H/`, `CA/` | one MULTI3D output directory per species (training only): NLTE and LTE populations |

The pipeline converts ρ to kg m⁻³, nₑ to m⁻³ and heights to m.

## Training and validation datasets

`--build` writes `TRAIN_FILE` and `TEST_FILE`: one group per snapshot and scale, each holding patches at the snapshot's
native depth.

| Dataset (per group) | Shape | Description |
|---|---|---|
| `inputs` | `[N, Cin, D, P, P]` | normalised input channels |
| `targets` | `[N, Cout, D, P, P]` | normalised log₁₀ populations |
| `z_scale` | `[N, D, P, P]` | heights [m] |
| `dx`, `dy` | `[N]` | horizontal spacing [m] |
| `scale` | `[N]` | subsampling factor of the patch |
| `weights` | `[N]` | sample weights |

At the root: `mean_X`, `std_X`, `mean_Y`, `std_Y`, `patch_dataset_names`, and the attributes `Cin`, `Cout`, `N`,
`n_patch_datasets`, `normalized`. The validation file uses the training file's normalisation. Existing files are not
overwritten.

## Solving sets

`--buildforpredict` writes `MODEL_DIR/3D_sim_predict_<NAME>.hdf5`, the input of a prediction:

| Dataset | Shape | Description |
|---|---|---|
| `inputs` | `[1, Cin, D, nx, ny]` | input channels, not normalised |
| `z_scale` | `[1, D, nx, ny]` | heights [m], top first |
| `dx`, `dy` | `[1]` | horizontal spacing [m] |

### MURaM FITS atmospheres

```bash
cp scripts/convert_iris_sim_fits_to_ffno_hdf5.example.toml muram-convert.toml   # edit it
python scripts/convert_iris_sim_fits_to_ffno_hdf5.py muram-convert.toml
torchrun --nproc_per_node=4 -m ffno.pipeline --fsdppredict --predname ar098192_270000
```

The converter reads the `lgtg`, `lgr`, `ux`, `uy`, `uz` cubes (and `lgne` or `lgp` if present), can crop, subsample and
resample to a target spacing, derives nₑ with the Wittmann EOS when it is not given, raises temperatures below
`temperature_floor_k` (3250 K), checks every channel, and writes the solving set above. Every setting is in the TOML; the
commented example lists them all.

## Predictions

`--predict` and `--fsdppredict` write `MODEL_DIR/output_3D_sim_s5_<NAME>_<MODEL>_<atoms>.hdf5`:

| Dataset | Shape | Units |
|---|---|---|
| `nlte_populations` | `[nx, ny, D, Cout]` | m⁻³; attribute `depth_scale_type = "z"` |
| `z_scale` | `[D, nx, ny]` | m |

File attributes: `epoch`, and `val_loss` when the checkpoint has it. Existing predictions are not overwritten.

```python
import h5py
with h5py.File("output_3D_sim_s5_en024048_hion_386_FFNO3D_H.hdf5") as f:
    n = f["nlte_populations"][:]          # (nx, ny, D, 6): levels 1-5 of H I and the protons
    z = f["z_scale"][:]                   # (D, nx, ny)
```

## Checkpoints

`MODEL_FILE` (best) and `MODEL_FILE` with `.resume` before the extension (latest) are PyTorch files holding
`model_state`, `opt_state`, `scheduler_state`, `epoch`, `completed_epochs`, `current_lr`, `train_loss`, `val_loss` and
their components, `normalization_stats` and `io_metadata`. Prediction and test mode take the normalisation and channel
metadata from the checkpoint, so a checkpoint is self-contained.
