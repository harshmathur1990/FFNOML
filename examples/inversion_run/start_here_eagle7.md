# Quick start on eagle7: forward synthesis and inversions with the batched service

This guide runs `FFNOInversion.jl/scripts/invert.jl` on **eagle7** (6 × Tesla T4, 16 GB each, 64 cores, about 500 GB RAM, no Slurm). The batched service predicts a whole cube on GPUs too small to hold it: the hidden states stay in host RAM and the GPUs process batches. This is not tiling. See the [package README](../../FFNOInversion.jl/README.md#batched-forward-service-small-gpus) for how it works.

**Forward synthesis and inversions are supported.** The current service advertises `BATCHED_AD` and supplies analytic JVP/VJP for LM and population VJP for L-BFGS. The recipes below begin with a single-host forward run; see [switch to inversion](#switch-to-inversion) for fitting. The GPU service runs on one host, while CPU MPI workers can run on other hosts via the [Hyades/Eagle7 launcher](../../FFNOInversion.jl/docs/hyades-batched-lm.md).

The service now defaults to [automatic full-graph execution](../../FFNOInversion.jl/docs/adaptive-gpu-execution.md):
a small cube stays on the GPU as the original unbatched network; streaming is used only
when memory requires it. `FFNO_BATCHED_MODE=full` explicitly forbids batching and
`stream` forces it for comparisons. Historical timing/RAM tables below describe streaming.
The GPU service defaults to one CPU thread; this does not limit Julia's inversion threads.

## 1. Make a run folder

Use a new folder for each experiment, because output files with the same names are overwritten. Run this on eagle7, in bash:

```bash
repo=/mn/stornext/d9/data/harshm/FFNOML
run=/mn/stornext/d9/data/harshm/ffnoml_data/archive/ffnoml_runs/forward_001
mkdir -p "$run"
cp -R "$repo/examples/inversion_run/." "$run/"
```

## 2. Link the files

Replace `/path/to/initial_atmosphere.h5` with your atmosphere. An IRIS/MURaM FITS or MULTI3D atmosphere needs no file here (step 3).

```bash
data=/mn/stornext/d9/data/harshm
zaug=$data/ffnoml_data/models/zaug                                   # the model: zaug H and Ca II
atoms=$zaug/ffnoinversion/en024048_hion_385_inv_halpha/inputs/atoms
ln -s /path/to/initial_atmosphere.h5 "$run/inputs/initial_atmosphere.h5"
ln -s $data/ffnoml_data/reference/ffnoinversion_shared/inputs/kurucz_6302.list "$run/inputs/kurucz_6302.list"
ln -s "$atoms/atom.h6_tiago2.yaml" "$run/inputs/atoms/atom.h6_tiago2.yaml"
ln -s "$atoms/atom.ca2.yaml" "$run/inputs/atoms/atom.ca2.yaml"
ln -s "$repo/scripts/pf_Kurucz.input" "$run/inputs/pf_Kurucz.input"
ln -s $data/hsemhs_data/cache/eos_table_fullz.h5 "$run/inputs/eos_table_fullz.h5"
ln -s "$zaug/H/3D_sim_train_H.pt" "$run/training_FFNO3D_zscale_expand_lognlte/3D_sim_train_H.pt"
ln -s "$zaug/CA/3D_sim_train_CA.pt" "$run/training_FFNO3D_zscale_expand_lognlte/3D_sim_train_CA.pt"
```

The factory needs both checkpoints and both atoms, even for a spectrum with only one of the species. The template `model_factory.jl` passes each species to its network (`factory_kwargs`, `atoms`); a factory copied from an older run folder may not, and then builds the Ca II network with H's level data without any error.

Build the Wittmann EOS library once for the run:

```bash
source ~/loadnvidia.sh >/dev/null 2>&1
export PATH=/tmp/julia-1.12.3/bin:$PATH
CXX=g++ julia --startup-file=no "$repo/FFNOInversion.jl/scripts/build_wittmann_backend.jl" "$run/inputs/wittmann/libwitt_ffno.so"
```

## 3. Edit the configuration

Start from `forward.toml` (log tau), `forward_logm.toml` (log column mass) or `forward_z.toml` (height). The dataset table and every setting are described in [START_HERE.md, section 3](START_HERE.md#3-check-the-atmosphere-and-edit-forwardtoml).

This direct single-process recipe uses `[parallel] enabled = false`. The GPU service being one process does not prevent a separate CPU MPI inversion:

```bash
sed -i '/^\[parallel\]/,/^\[/ s/^enabled = true/enabled = false/' "$run/forward.toml"
```

Then check these settings:

- **`storage_order`:** use `"python"` for files written by NumPy or h5py, and `"julia"` for files written by HDF5.jl.
- **`[atmosphere.datasets]`:** add `ne`, `rho`, `pgas` or `hydrogen_populations` if you have them. HSEMHS is then not used. For a simulation, `ne`, `rho` and `pgas` together are the most faithful.
- **IRIS/MURaM FITS:** set `atmos_model_format = "iris"` and `atmos_directory` under `[atmosphere]`. Temperatures below `temperature_floor_k` (3250 K by default) are raised to it, and `storage_order` is ignored.
- **MULTI3D:** set `atmos_model_format = "multi3d"` and `atmos_directory` (the snapshot directory with `mesh` and `atm3d`) under `[atmosphere]`. nₑ, ρ and any hydrogen populations come from `atm3d`, the file's temperatures are kept, and `storage_order` is ignored.
- **`eos_table_file`:** the template's `inputs/eos_table_fullz.h5` is the link made above. The population mesh is always on and needs it.

To check that the configuration loads and to see what it selected:

```bash
julia --startup-file=no --project="$repo/FFNOInversion.jl" "$repo/FFNOInversion.jl/scripts/dry_run.jl" "$run/forward.toml"
```

## 4. Choose the GPUs and check the memory

eagle7 is shared, so see what is free first:

```bash
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
free -g
```

Use `CUDA_VISIBLE_DEVICES` in step 5 to list only free GPUs. Prediction and VJP can use multiple GPU workers; JVP GPU sections are serialized. A batch that runs out of GPU memory is split and retried while preserving whole horizontal FFT planes.

Measured on 3 T4s, for the H model:

| Cube | Prediction time per species | Peak per GPU |
| --- | --- | --- |
| 64 × 64 × 452 | 16–22 s | not recorded |
| 252 × 252 × 467 | 123 s | 2.8 GB |
| 504 × 504 × 467 | 428 s | 11 GB |

The hidden states took about 90 GB of host RAM at 504 × 504 × 467, which is roughly 760 bytes per cell. The depth is the population mesh's: adaptive by default, so it depends on the atmosphere (204 levels for FALC; a column that reaches the mesh top on a fine grid needs more), or 452 levels with `[population.mesh] refinement = "fixed"`; the measurements above were made with the fixed 452/467-level meshes. Julia's own memory comes on top of this and hasn't been measured for a large cube.

## 5. Run

Write the run script:

```bash
cat > "$run/run_eagle7.sh" <<EOF
#!/bin/bash
source ~/loadnvidia.sh >/dev/null 2>&1
export PATH=/tmp/julia-1.12.3/bin:\$PATH
export FFNOML_RUN_DIR=$run
export FFNO_FSDP_LAUNCHER=$repo/FFNOInversion.jl/scripts/ffno_batched_service_local.sh
export FFNO_FSDP_PYTHON=\$HOME/nvidiaenv/bin/python
export FFNO_GPU_CONTROL_HOST=127.0.0.1
export CUDA_VISIBLE_DEVICES=3,4,5           # the free GPUs from step 4
export OMP_NUM_THREADS=1
export FFNO_THREADS_PER_RANK=64             # the same as --threads below
cd $run
julia --startup-file=no --project=$repo/FFNOInversion.jl --threads=64 \\
  $repo/FFNOInversion.jl/scripts/invert.jl $run/forward.toml $run/model_factory.jl
EOF
```

Edit the GPU list if needed, and lower the threads if others are using the CPUs, then start it. `nohup` keeps it running after you log out:

```bash
nohup bash "$run/run_eagle7.sh" > "$run/run.log" 2>&1 &
```

`FFNO_BATCHED_CHUNK_DEPTH` and `FFNO_BATCHED_CHUNK_ROWS` set the batch sizes. They change memory use and speed but not the result, which, as an FSDP run's, does not depend on the number of GPUs.

## 6. Check the result

Follow the run in `run.log`. The service writes its own log, with one `BATCHED` line per stage:

```bash
tail -f "$run"/diagnostics/ffno-fsdp-service-*.log
```

A successful run writes:

- **`outputs/synthesis.h5`:** `intensity`, `wavelength_m` and `normalization`.
- **`outputs/forward_atmosphere.h5`:** the atmosphere, with `populations/H` and `populations/CA`.

[START_HERE.md, section 5](START_HERE.md#5-check-the-result-later-switch-to-inversion) describes both files.

## Switch to inversion

1. Supply `inputs/observations.h5` with spectra, uncertainties and weights matching the selected regions, units and normalizations. Use a fresh output/checkpoint location.
2. For analytic LM, use the copied **`inversion_lm.toml`**: LTE column HSE on log tau, a fixed cubic population mesh, Hα/Ca II regions and ten nodes each in T, vx, vy, vz and vturb. Edit the data paths, region sampling, grid spacing, bounds and control-map sizes for your data. The default 8 × 8 maps have 3,200 controls; 252 × 252 maps have 3,175,200.
3. Replace `forward.toml` by `inversion_lm.toml` in the run command above; retain `[parallel] enabled = false` for a direct single-process launch. The same model factory and batched launcher support derivatives. Use `method = "lbfgs"` for L-BFGS; its line-search and preconditioner options are separate from LM's CG and damping options.
4. Confirm the EOS table metadata is LTE, load the compiler environment, and set `CXX=g++` for the native derivative library built on the executing CPU. Analytic LM currently excludes production Kurucz LTE opacity kernels and adaptive meshes. Krylov additionally excludes native-z and MHS equilibrium tangents; do not switch `inversion_z.toml` to Krylov LM.

For CPU MPI on **Hyades2–21** and the batched GPU service on **Eagle7**, enable `[parallel]` and follow [start_here_hyades_eagle.md](start_here_hyades_eagle.md) (step by step, forward and inversion) and the [complete launch guide](../../FFNOInversion.jl/docs/hyades-batched-lm.md). It explains SSH/shared paths, ranks, threads, the service port and scratch checkpoints. The same remote service can support other allocated CPU hosts through `ffno_batched_service_ssh.sh`; the convenience Julia launcher itself validates Hyades/Eagle7 host names. Follow your site's allocation rules.

LM applies the full spatially coupled Jacobian through `Jv` and `Jᵀw`, without finite differences or independent column fits. Dense LM is for tiny validation problems. Inspect `LM ... data=... regularization=... total=...`, `accepted`, damping and inner CG residuals, plus the timing and memory lines already printed in the run/service logs. Reaching a CG or outer iteration limit is not convergence. Checkpoints can resume with the same solver/backend using `resume = "if_present"` and can be finalized with `invert.jl CONFIG FACTORY --finish`; switching solvers requires a fresh checkpoint.

**Inversion memory differs from prediction memory.** The forward timing/RAM measurements above do not cover JVP/VJP. Reverse mode needs checkpoints, recomputation states and cotangents in host RAM. At width 96, depth 452 and 252² pixels one hidden field alone is about 10.27 GiB; derivatives can require hundreds of GiB. Start with a small crop. `FFNO_BATCHED_CHECKPOINT_DIR` can offload block boundaries to sufficiently large scratch on the GPU host, but live block states still need RAM. It is not a remedy for arbitrary map sizes.

A real 21 × 21 joint H/Ca run with 8 CPU MPI ranks × 16 threads and two Eagle7 GPUs accepted one global step, total objective 369.1795 → 254.9400 (data 254.3733, regularization 0.5667). This was a one-iteration integration check, not a converged inversion or evidence that the full 252² physical problem has converged. See the [validation report](../../FFNOInversion.jl/docs/reports/matrix-free-lm-validation-2026-11-30.md).

## If something goes wrong

| Symptom | Cause and fix |
| --- | --- |
| `libpython3.12.so.1.0: cannot open shared object file` | `~/nvidiaenv/bin/python` was started without `source ~/loadnvidia.sh`. |
| `failed to map segment` from Julia | Julia was started from stornext. Put `/tmp/julia-1.12.3/bin` first on `PATH`, as above. |
| `FSDP launcher exited before the service became ready` | Read `diagnostics/ffno-fsdp-service-*.log`. |
| The service refuses VJP or JVP | An older service may advertise `BATCHED_FORWARD`. Restart using the current checkout and verify `BATCHED_AD` in the service handshake/log. |
| GPUs stay busy after you killed a run | Check `nvidia-smi` and stop your own leftover process: `pkill -u $USER -f ffno_batched_service.py`. |

`diagnostics/ffno-fsdp-service-*.toml` contains the service's auth token. Don't commit it.

## What has been validated

| Check | Result |
| --- | --- |
| H prediction, 256 × 256 × 350, against FSDP on the same machine with 3 slabs | at most 7.6e-6 dex (float32 rounding) |
| H prediction, 504 × 504 × 467, against the Olivia output with 32 slabs | at most 0.0087 dex, median 0.00065 |
| Complete run following this guide, 64 × 64 crop with given `ne`, `rho`, `pgas`, H and Ca, on 3 T4s | completed; spectra finite, H alpha and Ca II 8542 cores at the expected wavelengths |

Not yet done: a complete run on a 504 × 504 cube, a comparison of the final spectra with a reference, and any comparison of the Ca predictions.
