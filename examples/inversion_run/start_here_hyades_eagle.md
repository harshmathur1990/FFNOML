# Quick start on hyades + eagle: CPU ranks on hyades nodes, the FFNO service on an eagle GPU host or on hyades

This guide runs a forward synthesis (and, at the end, an inversion) with the Julia MPI ranks on several **hyades** CPU
nodes and the batched FFNO service on one **eagle** GPU host (eagle7 or eagle8: NVIDIA T4s; eagle9: AMD MI100s). No
Slurm and no Olivia are needed. When the cube's hidden fields do not fit in the eagle host's RAM, or no GPUs are free,
the FFNO service can run on the CPUs of other hyades nodes instead ([section 7](#7-the-ffno-service-on-hyades-cpu-nodes)).

- **hyades** (hyades2–21, CPU only, InfiniBand): the atmosphere, the equilibrium, the synthesis and, in an inversion,
  the residuals and solver, split over MPI ranks.
- **eagle** (GPUs): the FFNO populations of the whole cube, predicted by the batched service. Its hidden states stay in
  the host's RAM and the GPUs process batches, so a cube larger than the GPUs fits; it is not tiled.
- MPI rank 0 starts the service on the eagle host over ssh and talks to it through one socket.

Use the same paths everywhere: the checkout, the run folder and the data must be on stornext, which every node sees.

## 1. Before the first run

| Needed | Check |
| --- | --- |
| Password-less ssh from hyades to the other hyades nodes and to the eagle host | `ssh -o BatchMode=yes eagle7 true` from a hyades node |
| `~/loadgcc.sh` (hyades) and `~/loadnvidia.sh` (eagle7/8) or `~/loadamd.sh` (eagle9) | the launcher sources them |
| Julia 1.12.3 at `/tmp/julia-1.12.3` on **every** node used (node-local: Julia from stornext fails with `failed to map segment`) | `ssh hyadesN ls /tmp/julia-1.12.3/bin/julia` |
| `~/nvidiaenv` (eagle7/8) or `~/amdenv` (eagle9): Python with torch | `source ~/loadnvidia.sh; ~/nvidiaenv/bin/python -c "import torch; print(torch.cuda.device_count())"` |
| An FFNOML checkout on stornext with the Julia packages instantiated | below |

```bash
repo=/mn/stornext/d9/data/harshm/FFNOML        # or your own checkout of main
source ~/loadgcc.sh
export PATH=/tmp/julia-1.12.3/bin:$PATH JULIA_PKG_USE_CLI_GIT=true
julia --project="$repo/FFNOInversion.jl" -e 'using Pkg; Pkg.instantiate(); Pkg.precompile()'
```

## 2. Make a run folder and link the files

Use a new folder for each experiment: outputs with the same names are overwritten.

```bash
data=/mn/stornext/d9/data/harshm
run=$data/ffnoml_data/runtime/forward_<name>
mkdir -p "$run"
cp -R "$repo/examples/inversion_run/." "$run/"

zaug=$data/ffnoml_data/models/zaug                                   # the model: zaug H and Ca II
atoms=$zaug/ffnoinversion/en024048_hion_385_inv_halpha/inputs/atoms
ln -s "$atoms/atom.h6_tiago2.yaml" "$run/inputs/atoms/atom.h6_tiago2.yaml"
ln -s "$atoms/atom.ca2.yaml" "$run/inputs/atoms/atom.ca2.yaml"
ln -s "$repo/scripts/pf_Kurucz.input" "$run/inputs/pf_Kurucz.input"
ln -s $data/hsemhs_data/cache/eos_table_fullz.h5 "$run/inputs/eos_table_fullz.h5"
ln -s "$zaug/H/3D_sim_train_H.pt" "$run/training_FFNO3D_zscale_expand_lognlte/3D_sim_train_H.pt"
ln -s "$zaug/CA/3D_sim_train_CA.pt" "$run/training_FFNO3D_zscale_expand_lognlte/3D_sim_train_CA.pt"
# an HDF5 atmosphere (not needed for a MULTI3D or IRIS/MURaM snapshot, section 3):
ln -s /path/to/initial_atmosphere.h5 "$run/inputs/initial_atmosphere.h5"
# only for the LTE Fe 6302 region of the templates:
ln -s $data/ffnoml_data/reference/ffnoinversion_shared/inputs/kurucz_6302.list "$run/inputs/kurucz_6302.list"
```

The factory needs both checkpoints and both atoms, even for a spectrum with one of the species. The template
`model_factory.jl` passes each species to its network (`factory_kwargs=Dict("atoms" => [String(species)])`); a factory
copied from an older run folder may not, and then builds the Ca II network with H's level data without any error.

## 3. Edit the configuration

Start from `forward_z.toml` (height), `forward.toml` (log τ) or `forward_logm.toml` (log column mass). Every setting is
described in [START_HERE.md, section 3](START_HERE.md#3-check-the-atmosphere-and-edit-forwardtoml). For this route:

- **`[parallel]`:** `enabled = true` and `decomposition = "x_slabs"`. Leave `threads_per_rank` out (or equal to
  `FFNO_CPU_THREADS`, section 5). Each rank needs at least two x columns.
- **`gpu_status_timeout_seconds`:** how long the other ranks wait while rank 0 waits for the service. A large cube
  predicts for most of an hour per species on T4s; set it well above that, e.g. `7200.0`.
- **A MULTI3D snapshot** (a directory with `mesh` and `atm3d`): under `[atmosphere]` set `atmos_model_format =
  "multi3d"`, `atmos_directory = "/path/to/snapshot"` and `vertical_coordinate = "z"`, and remove `[inputs]
  initial_atmosphere_file` and `[atmosphere.datasets]`. nₑ and ρ come from `atm3d`, so HSEMHS is not used: the run log
  says `backend=given`. `[grid]` comes from the mesh. IRIS/MURaM FITS: `atmos_model_format = "iris"`.
- **`[population.mesh]`:** on by default (the FFNO sees its training heights, −1 to 14 Mm). `enabled = false` gives the
  FFNO the atmosphere's own heights: for a snapshot with a corona that can be twice the depth, and memory and time grow
  with it (section 4).
- **`[[regions]]`:** for example dense and wide, ±4 Å around each line at 5 mÅ:

```toml
[[regions]]
start_angstrom = 6558.8
step_angstrom = 0.005
count = 1601        # 6558.8-6566.8 A
normalization = 4.323060e-05
psf_type = "none"

[[regions.sources]]
mode = "ffno"

[[regions]]
start_angstrom = 8538.1085
step_angstrom = 0.005
count = 1601        # 8538.11-8546.11 A
normalization = 4.227725e-05
psf_type = "none"

[[regions.sources]]
mode = "ffno"
```

  A region must contain the centre of an FFNO line, or the run stops with "no line of the atoms has its centre there".
- **`[observation.gaussian_psf]`:** remove the section (or set both FWHMs to 0) for unblurred spectra.

## 4. Choose the nodes, the GPUs and check the memory

hyades nodes are shared. See which are free and have the InfiniBand interface `ibp65s0` (hyades4 has none):

```bash
for h in 2 3 5 7 8 9 10 11 12 13 14 15 16; do
  ssh -o BatchMode=yes hyades$h 'echo "$(hostname -s) cores=$(nproc) load=$(cut -d" " -f1 /proc/loadavg) \
avail=$(free -g | awk "/Mem/{print \$7}")G ib=$(ip -br a show ibp65s0 2>/dev/null | awk "{print \$2}")"' &
done; wait
```

- Use idle nodes, and on a half-used node only the free cores. Prefer one CPU type (Zen 3: hyades5, 7–16; Zen 2:
  hyades2–4): with mixed types the package images compile once per type at startup, which delays it by minutes.
- Rank 0 runs on the first host listed. It reads the whole atmosphere and gathers the populations and spectra, so give
  it the most RAM: hyades2 has 1 TB (it held 190 GB for a 480 × 480 × 1116 cube with 3202 wavelengths).

On the eagle host, see which GPUs are free and how much RAM is available:

```bash
ssh eagle7 'nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader; free -g'
```

The service keeps whole-cube hidden fields in host RAM. One field is `96 × depth × nx × ny × 4` bytes (width 96,
float32), and a prediction holds about four at its peak. Measured on eagle7 with 4 T4s, 480 × 480 × 1116 (mesh off):
one field 99 GB, service peak 390 GB of eagle7's 502 GB, 46 min (Ca) and 41 min (H). A cube whose peak exceeds the
host's available RAM cannot run there: run the service on hyades nodes ([section 7](#7-the-ffno-service-on-hyades-cpu-nodes)),
or reduce the cube (a crop, a stride, or the population mesh on). bf16 needs native
bfloat16 GPUs (`FFNO_BATCHED_PRECISION=bf16` on eagle9's MI100s; refused on T4s).

## 5. Write the run script and start it

```bash
cat > "$run/run.sh" <<EOF
#!/bin/bash
set -eo pipefail
source ~/loadgcc.sh >/dev/null 2>&1
export CXX=g++ CC=gcc OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export JULIA_PROJECT=$repo/FFNOInversion.jl
export FFNOML_RUN_DIR=$run
export FFNO_JULIA=/tmp/julia-1.12.3/bin/julia
# MPI ranks: host:ranks (the first host holds rank 0); ranks x threads = the free cores of each host
export FFNO_CPU_HOSTS=hyades2:16,hyades3:16,hyades5:16 FFNO_CPU_THREADS=8
# the service: host, a free port, its GPUs
export FFNO_FSDP_SERVICE_HOST=eagle7 FFNO_FSDP_SERVICE_PORT=29995
export CUDA_VISIBLE_DEVICES=0,1,4,5
export FFNO_FSDP_REMOTE_SETUP='source ~/loadnvidia.sh >/dev/null 2>&1; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1'
export FFNO_FSDP_PYTHON=\$HOME/nvidiaenv/bin/python
export FFNO_BATCHED_MODE=auto FFNO_BATCHED_CPU_THREADS=1
cd "\$JULIA_PROJECT"
date -Is > "\$FFNOML_RUN_DIR/started_at"
set +e
"\$FFNO_JULIA" --startup-file=no --project=. --threads=8 scripts/build_wittmann_backend.jl \\
    "\$FFNOML_RUN_DIR/inputs/wittmann/libwitt_ffno.so" > "\$FFNOML_RUN_DIR/native_build.log" 2>&1
result=\$?
if [ "\$result" -eq 0 ]; then
  "\$FFNO_JULIA" --startup-file=no --project=. scripts/dry_run.jl "\$FFNOML_RUN_DIR/forward_z.toml" > "\$FFNOML_RUN_DIR/dry_run.log" 2>&1
  result=\$?
fi
if [ "\$result" -eq 0 ]; then
  "\$FFNO_JULIA" --startup-file=no --project=. --threads=8 scripts/run_hyades_batched_lm.jl \\
      "\$FFNOML_RUN_DIR/forward_z.toml" "\$FFNOML_RUN_DIR/model_factory.jl"
  result=\$?
fi
date -Is > "\$FFNOML_RUN_DIR/finished_at"
echo "\$result" > "\$FFNOML_RUN_DIR/exit_code"
exit "\$result"
EOF
chmod +x "$run/run.sh"
```

Edit the hosts, ranks, threads, port and GPUs to what section 4 found free. On eagle9 use
`FFNO_FSDP_SERVICE_HOST=eagle9`; the launcher then takes `~/loadamd.sh` and `~/amdenv`, and `CUDA_VISIBLE_DEVICES`
lists its MI100s. Start it from the first hyades host; `nohup` keeps it running after you log out:

```bash
ssh hyades2 "nohup bash -l $run/run.sh > $run/run.log 2>&1 < /dev/null &"
```

Start a run folder's `run.sh` only once: a second start overwrites its markers and rebuilds the EOS library under a
running job.

`run_hyades_batched_lm.jl` checks the host names (hyades2–21; eagle7, 8 or 9), starts the MPI ranks with MPI pinned to
`ibp65s0`, and each rank loads `~/loadgcc.sh` on its node (`scripts/run_hyades_inversion_rank.sh`).

## 6. Follow it and check the result

```bash
tail -f "$run/run.log"                                   # ranks, equilibrium, synthesis progress, memory per node
tail -f "$run"/diagnostics/ffno-fsdp-service-*.log       # the service: one BATCHED line per block, per species
cat "$run/exit_code"                                     # 0 when done
```

A successful run writes `outputs/synthesis*.h5` (`intensity`, `wavelength_m`, `normalization`) and
`outputs/forward_atmosphere*.h5` (the atmosphere with `populations/H` and `populations/CA`), the names given in
`[outputs]`. [START_HERE.md, section 5](START_HERE.md#5-check-the-result-later-switch-to-inversion) describes both files.

## 7. The FFNO service on hyades CPU nodes

With `FFNO_FSDP_CPU_HOSTS` set, `run_hyades_batched_lm.jl` runs the FFNO service (prediction, JVP and VJP) on the CPUs of
those hyades nodes instead of an eagle host. The cube is split into x slabs over the service ranks, so the hidden
fields are spread over the RAM of all of them; the exchanges between ranks go over InfiniBand (gloo on `ibp65s0`). Its
populations agree with the eagle GPU service to 9e-7 dex (median) and 2.7e-4 dex (maximum).

- **Hosts:** at least two, from hyades2–21, all with `ibp65s0`, and not the ones in `FFNO_CPU_HOSTS` (the Julia ranks).
  Service rank 0 runs on the first; Julia rank 0 connects to it.
- **Ranks:** `FFNO_FSDP_NPROC_PER_NODE` per host (default 8, one per NUMA domain: `numactl --hardware` shows the count).
  Each is bound to its domain and takes its physical cores as threads (`FFNO_FSDP_CPU_THREADS` overrides).
- **Python:** `~/nvidiaenv/bin/python` (torch with gloo) with `LD_LIBRARY_PATH=$HOME/packages/usr/lib64`, the defaults;
  `FFNO_FSDP_PYTHON` and `FFNO_FSDP_REMOTE_SETUP` override them. No GPU is used.
- **Memory:** the service holds about twelve hidden fields (section 4) in all, spread over its hosts. 480 × 480 × 1116
  (99 GB per field) took 1.2 TB: 280–330 GB on each of four nodes. Choose hosts whose available RAM together is well
  above `12 × field`; a host that runs out kills the run. `FFNO_FSDP_CPU_MEMORY_GB` (smaller passes) does not lower this.

In `run.sh` (section 5) replace the four service lines (`FFNO_FSDP_SERVICE_HOST` through `FFNO_BATCHED_MODE`) by:

```bash
# the service: the hyades hosts that hold it (not those of FFNO_CPU_HOSTS), and a free port
export FFNO_FSDP_CPU_HOSTS=hyades3,hyades5,hyades13,hyades14 FFNO_FSDP_NPROC_PER_NODE=8
export FFNO_FSDP_SERVICE_PORT=29998
```

and use more Julia ranks per host, since the service hosts are separate: the run below had
`FFNO_CPU_HOSTS=hyades2:16`. The service log is `diagnostics/ffno-fsdp-service-*.log` as before, with one line per
host from `torchrun`. If the run is killed, check that no ranks are left on the service hosts:
`ssh hyades3 'pgrep -u $USER -af ffno_fsdp_service'`.

## Switch to inversion

Use `inversion_lm.toml` (analytic LM) or `inversion.toml` (L-BFGS) instead of `forward_z.toml`, with
`inputs/observations.h5`, `[parallel] enabled = true` and fresh output and checkpoint paths, and the same `run.sh`.
`[solver] resume = "if_present"` continues from the checkpoint when the script is started again; to write the outputs
of a checkpoint without iterating, append `--finish` to the `run_hyades_batched_lm.jl` command. Reverse mode needs
much more host RAM than prediction on the service host; see the
[Hyades/Eagle LM guide](../../FFNOInversion.jl/docs/hyades-batched-lm.md) for memory, the batch caps and the solver
settings.

## If something goes wrong

| Symptom | Cause and fix |
| --- | --- |
| The ranks hang in `MPI_Init` | MPI must use one interface across hosts; the launcher pins `ibp65s0` for more than one host. A host without it (hyades4) cannot be used with others. |
| Startup takes many minutes | Mixed CPU types compile package images once per type; use one type. |
| `no line of the atoms has its centre there` | A `[[regions]]` window misses the line centre; widen it. |
| A rank fails waiting for the service | `gpu_status_timeout_seconds` is shorter than a prediction; raise it. |
| `FSDP launcher exited before the service became ready` | Read `diagnostics/ffno-fsdp-service-*.log`; a port in use: pick another `FFNO_FSDP_SERVICE_PORT`. |
| The service is killed (out of memory) | The cube's hidden fields exceed the eagle host's RAM (section 4). |
| `libpython3.12.so.1.0: cannot open shared object file` | The Python env was started without `~/loadnvidia.sh` (`FFNO_FSDP_REMOTE_SETUP`). |
| GPUs stay busy after a killed run | `ssh eagle7 'pgrep -u $USER -af ffno_batched_service'` and stop that PID. |
| `no ibp65s0 address on hyadesN` | The first host of `FFNO_FSDP_CPU_HOSTS` has no InfiniBand (hyades4); put another first. |
| `the CPU service needs at least two hosts` | `FFNO_FSDP_CPU_HOSTS` lists one host; list two or more. |
| A service rank is killed (out of memory) | The hidden fields exceed the service hosts' RAM (section 7); add hosts. |

## What has been run this way

| Run | Layout | Result |
| --- | --- | --- |
| Bifrost sw072050/70 at stride 3 (MULTI3D input, 480 × 480 × 1116, mesh off), Hα and Ca II 8542 at 2 × 1601 wavelengths, 4 December 2026 | 68 ranks × 8 threads on hyades2, 3, 5 (16 each) and hyades7, 10, 11, 14, 15 (4 each); eagle7, 4 T4s | prediction 46 min (Ca) + 41 min (H), synthesis 10 min; spectra finite, populations finite and positive |
| The same cube and wavelengths, the FFNO service on hyades CPUs, 5 December 2026 | 16 ranks × 8 threads on hyades2; service: 4 × 8 ranks on hyades3, 5, 13, 14 | prediction 14 min (Ca) + 11 min (H), synthesis 24 min; service 1.2 TB in all; populations as the eagle7 run's |
| Joint H/Ca LM, 21 × 21 crop | 8 ranks × 16 threads on hyades21; 2 T4s | one accepted step ([report](../../FFNOInversion.jl/docs/reports/matrix-free-lm-validation-2026-11-30.md)) |
