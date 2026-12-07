# Quick start on any HPC with GPUs: forward synthesis and inversions with the batched service

This guide runs `FFNOInversion.jl/scripts/invert.jl` as a batch job on one GPU node of any HPC system. The batched service predicts a whole cube on GPUs too small to hold it: the hidden states stay in host RAM and the GPUs process batches. This is not tiling. See the [package README](../../FFNOInversion.jl/README.md#batched-forward-service-small-gpus) for how it works.

**Forward synthesis and inversions are supported.** The current service advertises `BATCHED_AD` and supplies analytic JVP/VJP for LM and population VJP for L-BFGS. The recipes below begin with a single-host forward run; see [switch to inversion](#switch-to-inversion) for fitting. The GPU service runs on one host, while CPU MPI workers can run on other hosts via the [Hyades/Eagle7 launcher](../../FFNOInversion.jl/docs/hyades-batched-lm.md).

Other guides: [eagle7](start_here_eagle7.md), and [a GPU host without a scheduler](start_here_local_cluster_gpu.md).

This route has been run on eagle7, which has no scheduler. **The Slurm script below hasn't been run on any system**, so try it on a small cube first.

The service now defaults to [automatic full-graph execution](../../FFNOInversion.jl/docs/adaptive-gpu-execution.md):
a small cube stays on the GPU as the original unbatched network; streaming is used only
when memory requires it. `FFNO_BATCHED_MODE=full` explicitly forbids batching and
`stream` forces it for comparisons. Historical timing/RAM tables below describe streaming.
The GPU service defaults to one CPU thread; this does not limit Julia's inversion threads.
The GPU service runs float32. `FFNO_BATCHED_PRECISION=bf16` (MI100, H200; refused on a T4) lowers its GPU memory for
forward runs, but its derivatives are not yet validated for inversions
([GPU-service precision](../../FFNOInversion.jl/README.md#gpu-service-precision-inference-only)).

## 1. What the system needs

| Need | Notes |
| --- | --- |
| A GPU node | NVIDIA with CUDA. T4s (16 GB) have run 504 × 504 × 467. |
| Host RAM | About 760 bytes per cell for the hidden states: about 90 GB at 504 × 504 × 467. Julia's own memory comes on top and hasn't been measured for a large cube, so request well above this. |
| Julia 1.12 | MPI is off in this route, so no system MPI is needed. |
| Python 3.11 or newer | With CUDA `torch` and `numpy`. |
| A C++ compiler | For the Wittmann EOS library. |

Depth is the population mesh's 452 levels by default, whatever the input grid.

## 2. Install, once

Run this on a node of the same CPU type as the GPU nodes. Login nodes can have a different architecture (Olivia's do), and then the Julia depot and the Wittmann library must be built on the GPU nodes.

```bash
repo=/path/to/FFNOML
git clone https://github.com/harshmathur1990/FFNOML.git "$repo"   # or your own checkout
export JULIA_DEPOT_PATH=/path/with/storage/julia-depot            # if the home directory has little storage
export JULIA_PKG_USE_CLI_GIT=true                                 # avoids LibGit2 errors on some systems
julia --project="$repo/FFNOInversion.jl" -e 'using Pkg; Pkg.instantiate(); Pkg.precompile()'
```

Check that Python finds the GPUs and the service's modules. Run this on a GPU node:

```bash
cd "$repo" && /path/to/python -c "import torch, ffno_batched_service; print(torch.cuda.device_count(), 'GPUs')"
```

## 3. Make a run folder and supply the files

Use a new folder for each experiment on a file system the GPU node can read, because output files with the same names are overwritten.

```bash
run=/path/to/scratch/ffnoml_forward_001
mkdir -p "$run"
cp -R "$repo/examples/inversion_run/." "$run/"
ln -s /path/to/initial_atmosphere.h5 "$run/inputs/initial_atmosphere.h5"
ln -s "$repo/inputs/kurucz_6302.list" "$run/inputs/kurucz_6302.list"
ln -s "$repo/inputs/atoms/atom.h6_tiago2.yaml" "$run/inputs/atoms/atom.h6_tiago2.yaml"
ln -s "$repo/inputs/atoms/atom.ca2.yaml" "$run/inputs/atoms/atom.ca2.yaml"
ln -s "$repo/scripts/pf_Kurucz.input" "$run/inputs/pf_Kurucz.input"
ln -s /path/to/eos_table_fullz.h5 "$run/inputs/eos_table_fullz.h5"
ln -s /path/to/3D_sim_train_H.pt "$run/training_FFNO3D_zscale_expand_lognlte/3D_sim_train_H.pt"
ln -s /path/to/3D_sim_train_CA.pt "$run/training_FFNO3D_zscale_expand_lognlte/3D_sim_train_CA.pt"
```

The factory needs both checkpoints and both atoms, even for a spectrum with only one of the species. `eos_table_fullz.h5` is the HSEMHS EOS table, `HSEMHS/cache/eos_table_fullz.h5` in the HSEMHS checkout. The population mesh is always on and needs it.

## 4. Edit the configuration

Start from `forward.toml` (log tau), `forward_logm.toml` (log column mass) or `forward_z.toml` (height). The dataset table and every setting are described in [START_HERE.md, section 3](START_HERE.md#3-check-the-atmosphere-and-edit-forwardtoml).

For this direct single-process recipe, disable MPI. CPU MPI inversion uses a separate launcher, described below:

```bash
sed -i '/^\[parallel\]/,/^\[/ s/^enabled = true/enabled = false/' "$run/forward.toml"
```

Then check these settings:

- **`storage_order`:** use `"python"` for files written by NumPy or h5py, and `"julia"` for files written by HDF5.jl.
- **`[atmosphere.datasets]`:** add `ne`, `rho`, `pgas` or `hydrogen_populations` if you have them. HSEMHS is then not used. For a simulation, `ne`, `rho` and `pgas` together are the most faithful.
- **IRIS/MURaM FITS:** set `atmos_model_format = "iris"` and `atmos_directory` under `[atmosphere]`. Temperatures below `temperature_floor_k` (3250 K by default) are raised to it, and `storage_order` is ignored.
- **MULTI3D:** set `atmos_model_format = "multi3d"` and `atmos_directory` (the snapshot directory with `mesh` and `atm3d`) under `[atmosphere]`. nₑ, ρ and any hydrogen populations come from `atm3d`, the file's temperatures are kept, and `storage_order` is ignored.

To check that the configuration loads and to see what it selected:

```bash
julia --startup-file=no --project="$repo/FFNOInversion.jl" "$repo/FFNOInversion.jl/scripts/dry_run.jl" "$run/forward.toml"
```

## 5. Submit

For Slurm, save this as `$run/run_batched.sbatch` and replace the placeholders. Keep `--nodes=1`, and use your site's own way of loading modules and requesting GPUs. On another scheduler, keep everything from `export` onward and translate the header.

```bash
#!/bin/bash
#SBATCH --job-name=ffno-forward
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=YOUR_GPU_PARTITION
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=04:00:00
#SBATCH --output=slurm-%j.out

set -euo pipefail
repo=/path/to/FFNOML
run=/path/to/scratch/ffnoml_forward_001
# load your site's Julia, Python and compiler modules here
# export JULIA_DEPOT_PATH=/path/with/storage/julia-depot

export FFNOML_RUN_DIR=$run
export FFNO_FSDP_LAUNCHER=$repo/FFNOInversion.jl/scripts/ffno_batched_service_local.sh
export FFNO_FSDP_PYTHON=/path/to/python     # with CUDA torch
export FFNO_GPU_CONTROL_HOST=127.0.0.1
export OMP_NUM_THREADS=1
export FFNO_THREADS_PER_RANK=$SLURM_CPUS_PER_TASK

cd "$run"
# built on the GPU node, because the login node's CPU may differ
[ -f inputs/wittmann/libwitt_ffno.so ] || CXX=${CXX:-g++} julia --startup-file=no \
  "$repo/FFNOInversion.jl/scripts/build_wittmann_backend.jl" "$run/inputs/wittmann/libwitt_ffno.so"
julia --startup-file=no --project="$repo/FFNOInversion.jl" --threads="$SLURM_CPUS_PER_TASK" \
  "$repo/FFNOInversion.jl/scripts/invert.jl" "$run/forward.toml" "$run/model_factory.jl"
```

```bash
cd "$run" && sbatch run_batched.sbatch
```

Julia and the service run on the same node and talk over `127.0.0.1`. Without `CUDA_VISIBLE_DEVICES`, the service uses every GPU it can see, and schedulers normally expose only the allocated ones.

`FFNO_BATCHED_CHUNK_DEPTH` and `FFNO_BATCHED_CHUNK_ROWS` (optional streaming caps) set the batch sizes. They change memory use and speed but not the result, which, as an FSDP run's, does not depend on the number of GPUs. A batch that runs out of GPU memory is split and retried, Prediction and VJP can use multiple GPU workers; JVP GPU sections are serialized, so more GPUs need not speed up an LM iteration.

Measured on 3 T4s, for the H model:

| Cube | Prediction time per species | Peak per GPU |
| --- | --- | --- |
| 64 × 64 × 452 | 16–22 s | not recorded |
| 252 × 252 × 467 | 123 s | 2.8 GB |
| 504 × 504 × 467 | 428 s | 11 GB |

## 6. Check the result

The service log, with one `BATCHED` line per stage, is `diagnostics/ffno-fsdp-service-*.log`. A successful run writes:

- **`outputs/synthesis.h5`:** `intensity`, `wavelength_m` and `normalization`.
- **`outputs/forward_atmosphere.h5`:** the atmosphere, with `populations/H` and `populations/CA`.

[START_HERE.md, section 5](START_HERE.md#5-check-the-result-later-switch-to-inversion) describes both files.

## Switch to inversion

1. Supply `inputs/observations.h5` with spectra, uncertainties and weights matching the selected regions, units and normalizations. Use a fresh output/checkpoint location.
2. For analytic LM, use the copied **`inversion_lm.toml`**: LTE column HSE on log tau, a fixed cubic population mesh, Hα/Ca II regions and ten nodes each in T, vx, vy, vz and vturb. Edit the data paths, region sampling, grid spacing, bounds and control-map sizes for your data. The default 8 × 8 maps have 3,200 controls; 252 × 252 maps have 3,175,200.
3. Replace `forward.toml` by `inversion_lm.toml` in the run command above; retain `[parallel] enabled = false` for a direct single-process launch. The same model factory and batched launcher support derivatives. Use `method = "lbfgs"` for L-BFGS; its line-search and preconditioner options are separate from LM's CG and damping options.
4. Confirm the EOS table metadata is LTE, load the compiler environment, and set `CXX=g++` for the native derivative library built on the executing CPU. Analytic LM currently excludes production Kurucz LTE opacity kernels and adaptive meshes. Krylov additionally excludes native-z and MHS equilibrium tangents; do not switch `inversion_z.toml` to Krylov LM.

For CPU MPI on **Hyades2–21** and the batched GPU service on **Eagle7**, enable `[parallel]` and follow the [complete launch guide](../../FFNOInversion.jl/docs/hyades-batched-lm.md). It explains SSH/shared paths, ranks, threads, the service port and scratch checkpoints. The same remote service can support other allocated CPU hosts through `ffno_batched_service_ssh.sh`; the convenience Julia launcher itself validates Hyades/Eagle7 host names. Follow your site's allocation rules.

LM applies the full spatially coupled Jacobian through `Jv` and `Jᵀw`, without finite differences or independent column fits. Dense LM is for tiny validation problems. Inspect `LM ... data=... regularization=... total=...`, `accepted`, damping and inner CG residuals, plus the timing and memory lines already printed in the run/service logs. Reaching a CG or outer iteration limit is not convergence. Checkpoints can resume with the same solver/backend using `resume = "if_present"` and can be finalized with `invert.jl CONFIG FACTORY --finish`; switching solvers requires a fresh checkpoint.

**Inversion memory differs from prediction memory.** The forward timing/RAM measurements above do not cover JVP/VJP. Reverse mode needs checkpoints, recomputation states and cotangents in host RAM. At width 96, depth 452 and 252² pixels one hidden field alone is about 10.27 GiB; derivatives can require hundreds of GiB. Start with a small crop. `FFNO_BATCHED_CHECKPOINT_DIR` can offload block boundaries to sufficiently large scratch on the GPU host, but live block states still need RAM. It is not a remedy for arbitrary map sizes.

A real 21 × 21 joint H/Ca run with 8 CPU MPI ranks × 16 threads and two Eagle7 GPUs accepted one global step, total objective 369.1795 → 254.9400 (data 254.3733, regularization 0.5667). This was a one-iteration integration check, not a converged inversion or evidence that the full 252² physical problem has converged. See the [validation report](../../FFNOInversion.jl/docs/reports/matrix-free-lm-validation-2026-11-30.md).

## If something goes wrong

| Symptom | Cause and fix |
| --- | --- |
| `FSDP launcher exited before the service became ready` | Read `diagnostics/ffno-fsdp-service-*.log`. A missing library usually means the Python environment's modules weren't loaded in the job. |
| `failed to map segment` from Julia | Julia on a network file system can fail this way. Copy it to node-local storage, such as `/tmp`, at the start of the job. |
| `Illegal instruction`, or the Wittmann library doesn't load | The library or depot was built on a different CPU. Delete `inputs/wittmann/libwitt_ffno.so` and let the job rebuild it. |
| The service refuses VJP or JVP | An older service may advertise `BATCHED_FORWARD`. Restart using the current checkout and verify `BATCHED_AD` in the service handshake/log. |

`diagnostics/ffno-fsdp-service-*.toml` contains the service's auth token. Don't commit it.

## What has been validated

| Check | Result |
| --- | --- |
| H prediction, 256 × 256 × 350, against FSDP on the same machine with 3 slabs | at most 7.6e-6 dex (float32 rounding) |
| H prediction, 504 × 504 × 467, against the Olivia output with 32 slabs | at most 0.0087 dex, median 0.00065 |
| Complete run on eagle7, 64 × 64 crop with given `ne`, `rho`, `pgas`, H and Ca, on 3 T4s | completed; spectra finite, H alpha and Ca II 8542 cores at the expected wavelengths |

Not yet done: any run under a scheduler, a complete run on a 504 × 504 cube, a comparison of the final spectra with a reference, and any comparison of the Ca predictions.
