# How a run works

A synthesis or inversion is two programs that talk over a socket:

- **the Julia program** (`FFNOInversion.jl/scripts/invert.jl`): reads the atmosphere, solves the hydrostatic
  equilibrium (HSEMHS), maps the columns onto the population mesh, synthesizes the spectra, applies the observation
  model, and runs the solver. It runs as MPI ranks, each with Julia threads, or as one process.
- **the Python service** (`ffno/service/`): holds the trained networks for the whole run and answers three requests,
  `PREDICT` (populations), `JVP` and `VJP` (their derivatives, for inversions).

```text
            Julia: MPI ranks × threads                                   Python: the population service
 ┌──────────────────────────────────────────────┐                 ┌──────────────────────────────────────┐
 │ rank 0 ─ rank 1 ─ … ─ rank N-1  (x slabs)     │   TCP socket    │ FFNO service: one process with the   │
 │ equilibrium, mesh, synthesis, PSF, objective  │ ◄─────────────► │   machine's GPUs (or CPU), or        │
 │ rank 0 gathers mesh features, talks to the    │  PREDICT/JVP/VJP│   torchrun ranks, NCCL (GPUs) or     │
 │ service, scatters the populations back        │                 │   gloo (CPUs)                        │
 └──────────────────────────────────────────────┘                 └──────────────────────────────────────┘
```

Rank 0 (`[parallel] gpu_launcher_rank`) starts the service with a launcher script, writes a small manifest (models,
host, port, a token) to the diagnostics directory, and connects. Every rank prepares the mesh features of its own
columns; rank 0 gathers them, sends one request per species, and scatters the result. The service log is
`diagnostics/ffno-fsdp-service-*.log`.

## The Julia side

| `[parallel] enabled` | How to start it | Work split |
|---|---|---|
| `false` | `julia --threads=N invert.jl CONFIG MODEL_FACTORY` | one process, columns over the threads |
| `true` | `mpiexec -n R julia --threads=N …` or `srun …` | each rank owns an x slab of columns (`decomposition = "x_slabs"`, which HSEMHS requires), threads within it |

A slab has at least `min_columns_per_rank` columns, so a map with nx columns takes at most nx / 2 ranks. Set
`OMP_NUM_THREADS=1` for the Julia ranks; their threads come from `--threads` (or `FFNO_THREADS_PER_RANK`). With MPI,
point MPI.jl at the machine's MPI once: `julia --project=FFNOInversion.jl -e 'using MPIPreferences;
MPIPreferences.use_system_binary()'`.

The model factory (`model_factory.jl` in each example) chooses the networks, the atom files and the EOS library, and
starts the service; it is the place to change any of them.

## The Python side: one service

The service (`ffno/service/fsdp_service.py`) runs the network as passes, one per stretch of layers between two
normalizations (`ffno/service/ffno_passes.py`). It starts as one of:

| | one process (`FFNO_FSDP_NPROC=1`) | torchrun ranks |
|---|---|---|
| devices | every visible GPU of the machine, or the CPU | one GPU (or NUMA domain of a CPU host) per rank, on one or several nodes |
| how the map is split | not split | x-slabs, one per rank; the normalization sums and the 2D FFTs' transposes go between the ranks (NCCL, or gloo on CPUs) |
| use it for | one machine | a GPU cluster, or the CPUs of several machines |

Each request runs on every rank's slab (one process: the whole map) in one of two ways, chosen per request
(`FFNO_SERVICE_MODE=auto`, the default):

- **resident**: the whole slab in device memory, with autograd and forward-mode AD through the network; the fastest,
  taken when its estimated working set fits in every rank's free device memory.
- **streamed**: the slab's hidden fields in host memory, through the GPUs in batches (one process: through all of the
  machine's GPUs at once); any size host memory holds. A one-process service also streams when a resident request
  runs out of GPU memory.

The JVPs and VJPs of one linearisation take one way, since the two agree only to float32 and the solver pairs them: a
JVP is judged by the VJP's working set, and the way chosen for the first derivative at the inputs the service holds is
kept for every later one at those inputs, whatever the free memory does meanwhile.

The resident way also keeps the linearisation itself. The first JVP or VJP at an atmosphere keeps the outputs of each
block's two non-local operators (the 2D spectral and the vertical operator, before their pointwise output layers).
A forward pass never keeps them. Every later product at the same inputs takes the primal values from there:
- a JVP applies those operators to the tangent alone, with no FFT or all-to-all of the primal;
- a VJP skips their primal work and applies their adjoints in the backward pass.

The products are the same as without it: bit for bit on CPUs, and to float32 rounding on GPUs, where the VJP's adjoint
kernels differ. Every rank decides together whether to reuse it. A product at other inputs releases it, and a forward
pass at a trial atmosphere leaves it in place, so the original atmosphere re-sent after a rejected step finds it again.
It costs two hidden fields of the slab per block and model in device memory, and is kept only when they fit next to
a VJP's working set. A VJP that differentiates the heights does not use it. `FFNO_LINEARISATION=0` turns it off.
Each model logs its linearisation's events on rank 0, one line each with the memory it retains (`retained_gib`):
`FFNO_LINEARISATION_BUILD` (`seconds`: the product that kept it), `_HIT` (a product used it), `_EVICT` (`reason`:
inputs changed here or on another rank, out of memory, turned off) and `_SKIP` (too little memory: `need_gib`,
`usable_gib`). `FFNO_LINEARISATION_LOG=all` logs on every rank, `none` on none.
The streamed way does not keep the linearisation: its passes are bound by host-device transfers, so kept fields would
add transfers without saving time.

`FFNO_SERVICE_MODE=resident` or `stream` forces one. Both compute in float32 (`FFNO_FSDP_PRECISION=bf16` on GPUs with
bfloat16) and normalise over the whole volume, so the populations do not depend on the number of ranks, the mode or
the batch sizes. The inputs are the training inputs: log₁₀ T, velocities in km s⁻¹ and heights in Mm, converted
inside the service, so the derivatives Julia receives are with respect to the SI quantities it sent. Streaming options:
`FFNO_BATCHED_CHUNK_DEPTH` and `FFNO_BATCHED_CHUNK_ROWS` (the batches: levels for depth passes, default 16, and rows
for the height operator, default 4), `FFNO_BATCHED_STREAMS` (threads per GPU, default 2), `FFNO_BATCHED_DEVICES` (one
process: the GPUs, default all visible), `FFNO_BATCHED_CPU_THREADS` (torch's CPU threads next to GPUs, default 1).

## Launchers

`FFNO_FSDP_LAUNCHER` names the script rank 0 runs to start the service; unset, it is the Slurm launcher. The examples
set it: `run_slurm.sbatch` leaves it unset, `run_local.sh` sets the local one.

| Launcher (`FFNOInversion.jl/scripts/`) | Where it runs |
|---|---|
| `ffno_fsdp_service.sh` (default) | inside a Slurm job: one `torchrun` per node, one rank per GPU (`srun --overlap`), next to the Julia ranks |
| `ffno_fsdp_service_local.sh` | this machine: one process with its GPUs (or `FFNO_FSDP_DEVICE=cpu`), or `FFNO_FSDP_NPROC` ranks |
| `ffno_fsdp_service_ssh.sh` | another machine, as `ffno_fsdp_service_local.sh` there, started over ssh (`FFNO_FSDP_SERVICE_HOST`) |
| `ffno_fsdp_service_cpu_hosts.sh` | the CPUs of several machines, started over ssh (`FFNO_FSDP_CPU_HOSTS`) |
| `ffno_batched_service_local.sh`, `ffno_batched_service_ssh.sh` | the local and ssh launchers as one process, reading the earlier batched service's `FFNO_BATCHED_MODE` (`full` is resident) and `FFNO_BATCHED_DEVICES=cpu` |

With a service on another machine, the manifest and the checkpoints must be on a file system both machines see, and
`FFNO_FSDP_SERVICE_PORT` must be free there.

## Starting a run

You start the Julia side; it starts the Python service. Choose the Julia layout with `[parallel] enabled` and how you
launch `julia`, and the service with `FFNO_FSDP_LAUNCHER` and its variables. In every recipe `$REPO` is the
checkout, `$pkg` is `$REPO/FFNOInversion.jl`, and the run directory holds the TOML file, `model_factory.jl` and the
inputs (as the folders in `examples/`). Build the EOS library once on the machine type that runs it:
`julia --project=$pkg $pkg/scripts/build_wittmann_backend.jl inputs/wittmann/libwitt_ffno.so`.

### One Julia process, the service on this machine (GPUs or CPU)

`[parallel] enabled = false`. This is `examples/*_local/run_local.sh`.

```bash
export FFNOML_RUN_DIR=$PWD FFNO_GPU_CONTROL_HOST=127.0.0.1 OMP_NUM_THREADS=1
export FFNO_FSDP_LAUNCHER=$pkg/scripts/ffno_fsdp_service_local.sh
export FFNO_FSDP_PYTHON=/path/to/python            # with torch
export CUDA_VISIBLE_DEVICES=0,1                    # the GPUs; or, for the CPU:
# export FFNO_FSDP_DEVICE=cpu OMP_NUM_THREADS=32
julia --project=$pkg --threads=16 $pkg/scripts/invert.jl inversion.toml model_factory.jl
```

With `FFNO_FSDP_NPROC=N` (and optionally `FFNO_FSDP_MASTER_PORT`) the same launcher starts N torchrun ranks, one GPU
each. A map that fits in the GPUs together runs resident and faster that way; for a map that must stream, one process
is faster (its threads share the host memory; ranks exchange the FFTs' transposes).

### MPI ranks on one or more machines

`[parallel] enabled = true`, `decomposition = "x_slabs"`. Point MPI.jl at the system MPI once
(`MPIPreferences.use_system_binary()`), then start the ranks with that MPI's launcher:

```bash
export FFNOML_RUN_DIR=$PWD OMP_NUM_THREADS=1 FFNO_THREADS_PER_RANK=16
export FFNO_FSDP_LAUNCHER=...                      # any launcher above
mpiexec -n 8 julia --project=$pkg --threads=16 $pkg/scripts/invert.jl inversion.toml model_factory.jl
```

Rank 0 starts the service and every rank must reach rank 0: set `FFNO_GPU_CONTROL_HOST` to an address of rank 0's
machine that the others can reach (or `127.0.0.1` when all ranks are on one machine). On a machine without GPUs,
start the service elsewhere: `ffno_fsdp_service_ssh.sh` with
`FFNO_FSDP_SERVICE_HOST=gpuhost`, `FFNO_FSDP_SERVICE_PORT=29971` (free on that host), `FFNO_FSDP_REMOTE_SETUP` (e.g.
`"module load cuda"`) and `FFNO_FSDP_PYTHON` as a path valid there; `CUDA_VISIBLE_DEVICES`, `FFNO_FSDP_NPROC`,
`FFNO_SERVICE_MODE` and the `FFNO_BATCHED_*` variables are passed on.

### The service on the CPUs of several machines (gloo)

For a cube too large for the GPUs at hand, the service can run on the CPUs of several machines, the slabs in their RAM:

```bash
export FFNO_FSDP_LAUNCHER=$pkg/scripts/ffno_fsdp_service_cpu_hosts.sh
export FFNO_FSDP_CPU_HOSTS=node1,node2,node3,node4  # reached by ssh; node1 holds service rank 0
export FFNO_FSDP_NPROC_PER_NODE=8                   # ranks per host, e.g. one per NUMA domain
export FFNO_FSDP_IFACE=ib0                          # the network interface for gloo
export FFNO_FSDP_SERVICE_HOST=node1 FFNO_FSDP_SERVICE_PORT=29971
```

Each rank is bound to a NUMA domain with `FFNO_FSDP_CPU_THREADS` threads (default: the domain's cores);
`FFNO_FSDP_CPU_MEMORY_GB` caps the working memory a rank plans for.

### A Slurm job with GPUs (NCCL)

`examples/inversion/run_slurm.sbatch`: `srun` starts the Julia ranks with `--gres=none` and `CUDA_VISIBLE_DEVICES=-1`
(they need no GPU), and with `FFNO_FSDP_LAUNCHER` unset rank 0 runs `ffno_fsdp_service.sh`, a second `srun --overlap`
step with one `torchrun` per node on `--gpus-per-node` GPUs. Set `FFNO_FSDP_PYTHON`, and `FFNO_FSDP_SRUN_ARGS` for any
extra option that step needs on your network.

### Submitting with a preflight: `submit_slurm.sh`

For production runs, `FFNOInversion.jl/scripts/submit_slurm.sh` checks the run on the login node before it asks for an
allocation, then submits `run_slurm_inversion.sbatch`:

```bash
FFNO_SITE_ENV=/path/to/site.sh FFNOML_RUN_DIR="$run" FFNO_INVERSION_CONFIG="$run/inversion.toml" \
  bash $pkg/scripts/submit_slurm.sh --nodes=8 --ntasks=16 --ntasks-per-node=2 --gpus-per-node=4 --cpus-per-task=64
```

- **The preflight** prints the run (mode, files, spectral windows and their lines, outputs, layout) and checks the datasets and
  their shapes, line lists, factory assets and the layout: x slabs for the ranks, an FSDP world no wider than nx and
  ny/2 + 1, CPUs per node (`FFNO_CPUS_PER_NODE`). `sbatch` is called only after `Sanity check OK`; the report is kept in
  `preflight/` of the run directory.
- **The job** prepares a disposable Julia project from the checkout (MPI preferences, `FFNO_MUSPEL_DIR`), builds the EOS
  library on the compute node, and starts the ranks. It passes the job's end time to the solver, so the run stops in time
  with its outputs written; `FFNO_INVERSION_FINISH=1` writes the outputs of the checkpoint without iterating; touching
  `outputs/RESTART` restarts the run from its checkpoint with the code now checked out, in the same allocation.
- **The site file** (`FFNO_SITE_ENV`; template `FFNOInversion.jl/scripts/site_environment.example.sh`) holds everything
  specific to a cluster. It is sourced on the login node with `FFNO_SITE_CONTEXT=login` and in the job with
  `FFNO_SITE_CONTEXT=job`:

| Setting | Context | Effect |
|---|---|---|
| `FFNO_SBATCH_ARGS` | both | sbatch options put before the command line's (account, partition, a default layout) |
| `FFNO_CPUS_PER_NODE` | both | CPUs of a node, for the preflight's layout check |
| `FFNO_PREFLIGHT_JULIA`, `FFNO_PREFLIGHT_JULIA_DEPOT` | login | the login node's Julia and depot (when login and compute nodes differ) |
| `FFNO_JULIA`, `FFNO_JULIA_DEPOT` | job | the compute nodes' Julia and depot |
| `FFNO_FSDP_PYTHON` | job | the Python with CUDA torch for the service |
| `FFNO_CXX` | job | the C++ compiler of the EOS library (not an MPI wrapper) |
| `FFNO_MUSPEL_DIR` | job | a local Muspel checkout at the pinned revision, for nodes without access to GitHub |
| `FFNO_SRUN_ARGS`, `FFNO_MPI_ABI` | job | srun options of the Julia ranks (e.g. `--mpi=pmix`) and the MPI ABI for MPI.jl |
| `FFNO_FSDP_SRUN_ARGS` | job | srun options of the service step |
| module loads, `NCCL_*`, `FI_*` | either | whatever the cluster needs |

## Environment variables

Set them where the run starts; the launchers pass on what the service needs.

| Variable | Default | Effect |
|---|---|---|
| `FFNOML_RUN_DIR` | the factory's directory | the run directory the factory's relative paths start from |
| `FFNO_FSDP_LAUNCHER` | Slurm FSDP launcher | the launcher script, above |
| `FFNO_FSDP_PYTHON` | `python3` | the Python that runs the service (with torch) |
| `FFNO_GPU_CONTROL_HOST` | this host's address | the address rank 0 listens on; `127.0.0.1` when everything is on one machine |
| `FFNO_GPU_DIAGNOSTICS_DIR` | `diagnostics/` | manifest and service log |
| `FFNO_THREADS_PER_RANK` | Julia's threads | threads per rank, overriding `[parallel] threads_per_rank` |
| `FFNO_POPULATION_MODEL_ORDER` | alphabetical | order of the species requests, e.g. `H,CA` |
| `FFNO_JOB_END_EPOCH` | none | Unix time the job ends; the solver then stops in time to write its outputs (`deadline`) |
| `FFNO_INITIAL_CONTROLS_CHECKPOINT` | none | as `[inputs] initial_controls_checkpoint` |
| `FFNO_PROFILE_DIR` | none | writes a CPU profile per rank there |
| `FFNO_FSDP_NPROC` | 1 | service ranks of the local/ssh launchers: 1 is one process with every visible GPU, N is torchrun with N GPU ranks |
| `FFNO_FSDP_GPUS_PER_NODE` | `--gpus-per-node` | service ranks per node of the Slurm launcher |
| `FFNO_FSDP_CPUS_PER_NODE` | 8 | CPUs of the Slurm launcher's service step per node |
| `FFNO_FSDP_SRUN_ARGS` | none | extra options of the service's `srun` step, e.g. `--network=no_vni` on HPE Slingshot |
| `FFNO_FSDP_MASTER_PORT` | derived | the `torchrun` rendezvous port of the local launcher |
| `FFNO_FSDP_SERVICE_HOST`, `FFNO_FSDP_SERVICE_PORT` | none | where an ssh-started service runs and listens |
| `FFNO_FSDP_REMOTE_SETUP` | none | a command the ssh launchers run first on the other machine (e.g. loading modules) |
| `FFNO_FSDP_DEVICE` | `cuda` | `cpu`: the service on the CPU, its ranks over gloo (set by `ffno_fsdp_service_cpu_hosts.sh`) |
| `FFNO_SERVICE_MODE` | `auto` | `resident` or `stream`: run every request that way (see "The Python side") |
| `FFNO_FSDP_CPU_HOSTS`, `FFNO_FSDP_NPROC_PER_NODE`, `FFNO_FSDP_IFACE` | | the CPU-hosts launcher: hosts, ranks per host (8), network interface |
| `FFNO_FSDP_CPU_THREADS`, `FFNO_FSDP_CPU_MEMORY_GB` | the domain's cores, none | threads and working memory of each CPU rank |
| `FFNO_FSDP_PRECISION` | `float32` | `bf16`: about a third less GPU memory, populations within about 0.01 dex; forward runs only (derivatives not validated), GPUs with native bfloat16 |
| `FFNO_FSDP_RELEASE_CACHE` | 0 | 1: give the GPU allocator's cache back after every large step of a layer, as the prediction route does on a 16 GB GPU. Only for a GPU too small to keep it: on a GH200 it took about half of each service call (`cudaMalloc`/`cudaFree`) |
| `FFNO_FSDP_UNCHECKPOINTED_BLOCKS` | 1 | the last n FFNO blocks skip activation checkpointing: a VJP holds their activations instead of recomputing them. The last block costs almost no memory (+3%, its backward comes first) and saves about 20% of a VJP; each further block adds about a fully checkpointed VJP's peak (all 4: 3.8×, about 40% faster than 0). `0` checkpoints every block |
| `FFNO_BATCHED_DEVICES` | the visible GPUs | a one-process service: the GPUs it streams through, comma-separated torch devices, e.g. `cuda:0,cuda:1` |
| `FFNO_BATCHED_CHUNK_DEPTH`, `FFNO_BATCHED_CHUNK_ROWS` | 16, 4 | streamed batches: levels of a depth pass, rows of the height operator's; a batch that runs out of memory is split |
| `FFNO_BATCHED_STREAMS` | 2 | streaming threads (CUDA streams) per GPU |
| `FFNO_BATCHED_CPU_THREADS` | 1 next to GPUs | torch's CPU threads; on the CPU (`FFNO_FSDP_DEVICE=cpu`) the network's, default `OMP_NUM_THREADS` |
| `FFNO_BATCHED_CHECKPOINT_DIR` | host memory | scratch directory for the derivative checkpoints |
| `FFNO_BATCHED_VJP_CACHE` | 1 | keep the forward pass of the last VJP for the next one at the same inputs; 0 frees it |
| `FFNO_LINEARISATION` | 1 | resident: keep the non-local operators' outputs of the first product at an atmosphere for the next ones there (when they fit); 0 frees them |
| `FFNO_LINEARISATION_LOG` | rank0 | the ranks that log the linearisation's builds, hits, evictions and skips: rank0, all or none |
| `FFNO_FSDP_DIAGNOSTICS` | 0 | 1 or 2: per-rank logs of inputs, memory and progress through every block (slow) |
| `FFNO_FSDP_CORE_DUMPS` | 0 | 1: core files, one directory per rank |
| `FFNO_FSDP_COMMAND_TIMEOUT_SECONDS` | 7 days | how long service ranks wait for the next request |
| `FFNO_FSDP_SHUTDOWN_TIMEOUT` | 60 | seconds rank 0 waits for the service to exit |

## Reading the timings

Rank 0 logs one line per service request:

```text
FFNO call=JVP model=CA features=0.0 send=0.08 service=2.64 receive=0.16 inputs=held
```

All times are seconds: `features` preparing the request, `send` and `receive` the transfers, `service` the wait for
the reply (the service's own scatter, compute and gather). `inputs=held` means the service kept the features of the
previous request (same atmosphere, another derivative) and only the direction was sent. `FORWARD stage=populations
rank-mesh seconds features=… gather=… predict=… scatter=… columns=…` splits the population step of an evaluation.

One LM conjugate-gradient step applies a JVP and a VJP per species; curvature probes add VJPs, and every trial step a
`PREDICT`. The solver log is explained in [Solvers, checkpoints and run logs](solvers.md#read-an-lm-log).

## Memory

- **FSDP:** GPU memory per rank falls with the number of ranks; the population mesh depth matters (452 levels on the
  fixed mesh). A cube's width per rank is limited: at most nx ranks and ny/2 + 1.
- **Batched:** about 760 bytes of host memory per mesh cell for a forward run (about 90 GB at 504 × 504 × 467). An
  inversion needs much more: the VJP keeps the block boundaries of the forward pass, one hidden field alone is about
  10 GiB at 252² × 452. Start with a small crop.
- **Julia:** buffers are allocated once per run and reported in the log (`DERIVATIVE buffers (allocated once): …`).
