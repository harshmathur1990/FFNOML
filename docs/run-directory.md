# Run directories and Slurm submission

A synthesis or an inversion lives in one directory: its configuration, its inputs, and everything the run writes. This
page lists the files of a run directory, and follows a production submission with `submit_slurm.sh` from the login node
to the running job: which scripts it calls, what each one checks, and what it expects to find. How the Julia ranks and
the population service work together is in [How a run works](runtime.md).

There are three ways to submit a Slurm job:

- `sbatch run_slurm.sbatch` from a copy of `examples/inversion` (or `examples/forward`): a short, self-contained batch
  script that you edit for your cluster. It is the quickest start.
- **With the preflight**, `FFNOInversion.jl/scripts/submit_slurm.sh`: a check of the whole run on the login node before
  anything is queued, then the package's batch script `run_slurm_inversion.sbatch`, which takes the cluster's settings
  from a site file, rebuilds the job's Julia environment from the checkout, stops before the time limit and restarts
  with new code in the same allocation. The recommended route: [Submitting with the preflight](#submitting-with-the-preflight-submit_slurmsh).
- **Directly**, `sbatch run_slurm_inversion.sbatch` with the variables `submit_slurm.sh` would pass: the same job,
  without the login-node check. For experts who know the run is consistent:
  [Submitting directly](#submitting-directly-without-the-preflight).

A worked site file of a real cluster, with every variable explained, is at the end:
[Example: Olivia (Sigma2)](#example-olivia-sigma2).

## The files of a run directory

### What you provide

| File | Read by | Purpose |
|---|---|---|
| `inversion.toml` (any name) | preflight, every rank | the run ([Configuration reference](configuration.md)). Relative paths in it start from the run directory |
| `model_factory.jl` (optional) | preflight, every rank | replaces the networks and EOS of the configuration (below); not needed otherwise |
| `inputs/` | the run | the initial atmosphere, the observations, the atoms (`inputs/atoms/`), the partition functions (`pf_Kurucz.input`), the HSEMHS EOS table, Kurucz line lists. Links into the repository and to shared files are fine |
| `training_*/` | the run | the trained network checkpoints (`3D_sim_train_H.pt`, `3D_sim_train_CA.pt`) that `[ffno.<species>] checkpoint` names |
| a site file (optional) | `submit_slurm.sh`, the preflight, the job | the cluster's settings ([below](#the-site-file)); it may live outside the run directory, or as a copy inside it |
| `run_slurm.sbatch` | `sbatch` | only for the plain route above; `submit_slurm.sh` uses the package's own batch script |

The networks, atoms and EOS library are named in the configuration
([`[ffno.<species>]`, `[synthesis_eos]`](configuration.md#networks-and-the-synthesis-eos)); a run loads only the networks
its lines need. `FFNO_<SPECIES>_CHECKPOINT_HASH` (environment, e.g. `FFNO_H_CHECKPOINT_HASH`) is recorded as each
checkpoint's identifier when `checkpoint_sha256` is not set: a label, not a check.

**`model_factory.jl`**, for setups the tables do not cover, is plain Julia, included by the preflight and by every rank
with the run directory as the working directory and `FFNOML_RUN_DIR` set (pass it as `FFNO_INVERSION_FACTORY`, or as
the second argument of `invert.jl`). It must define `FFNO_INVERSION_FACTORY::InversionModelFactory`, and end with the
named tuple `(; factory = FFNO_INVERSION_FACTORY, assets = FFNO_INVERSION_ASSETS, generated_assets =
FFNO_INVERSION_GENERATED_ASSETS)`:

- `FFNO_INVERSION_ASSETS`: a dictionary of description ⇒ path of every file the factory needs (checkpoints, atoms,
  partition functions). The preflight refuses the submission when one is missing.
- `FFNO_INVERSION_GENERATED_ASSETS`: files the job makes itself, listed but not required at submission (the EOS
  library, `inputs/wittmann/libwitt_ffno.so`).
- `ATOM_FILES` (species ⇒ atom file): the atoms whose lines the preflight looks for in the FFNO windows.

`build_default_model` (`FFNOInversion.jl/src/DefaultModelFactory.jl`), the model the tables describe, is the template.

### What the submission and the job create

| Path | Made by | Contents |
|---|---|---|
| `preflight/preflight-<date>.log` | `submit_slurm.sh` | the preflight report of each attempt, kept also when it fails |
| `preflight/preflight-<jobid>.log` | `submit_slurm.sh` | the same report, renamed once `sbatch` returned the job id |
| `julia-environment/` | the job (`prepare_environment.jl`) | the job's own Julia project, made again at every job start and every restart segment: `Project.toml` and `Manifest.toml` copied from the checkout, `LocalPreferences.toml` (MPIPreferences: the system MPI), and **`src`, `ext`, `scripts` as links into the checkout** |
| `inputs/wittmann/libwitt_ffno.so` | the job (`build_wittmann_backend.jl`) | the EOS library, built on the compute node that loads it, every job |
| `slurm-<jobid>.out`, `.err` | Slurm | the run log: environment, layout, one section per iteration, timings |
| `outputs/` | the run | `synthesis.h5`, the atmosphere file, the solver checkpoint (`checkpoint_path`), the debug dump if set |
| `outputs/STOP` | you | stop after the current iteration, with the checkpoint and the outputs written |
| `outputs/RESTART` | you | restart in the same allocation with the code now checked out ([below](#restarts-inside-the-allocation)) |
| `restart/` | the job | the checkpoint each restart segment starts from |
| `diagnostics/slurm-<jobid>/` | the job, the service | the service manifest and log, a `segment<N>/` per restart, per-rank logs with `FFNO_FSDP_DIAGNOSTICS` |
| `tmp/slurm-<jobid>/` | the job | the job's `TMPDIR` (`FFNO_INVERSION_TMPDIR` moves it) |

!!! warning "The run directory runs the checkout's code"
    `julia-environment/src`, `ext` and `scripts` are links into the checkout that submitted the job, and the GPU service
    script is read from there too. A queued job loads whatever is checked out when it starts, and a restart segment
    whatever is checked out then. Do not switch branches or pull in that checkout while one of its jobs is queued or
    running, unless the job should run the new code. Use a separate checkout for work that must not reach a production
    run.

## The site file

Everything specific to a cluster is in one shell file named by `FFNO_SITE_ENV`; the scripts themselves are the same
everywhere. The template is `FFNOInversion.jl/scripts/site_environment.example.sh`. Every setting is optional.

The file is **sourced** (not executed) in two places, and `FFNO_SITE_CONTEXT` says which:

- `FFNO_SITE_CONTEXT=login`: by `submit_slurm.sh` (only for `FFNO_SBATCH_ARGS`) and by the preflight, on the login node;
- `FFNO_SITE_CONTEXT=job`: by `run_slurm_inversion.sbatch` on the first compute node, before anything else.

Branch on it when login and compute nodes differ, as they do on clusters whose login nodes have another CPU
architecture: a different Julia, depot and modules for each.

| Setting | Context | Effect |
|---|---|---|
| `FFNO_SBATCH_ARGS` | both | sbatch options put before the command line's: the account, the partition, a default layout. Write them as `--key=value` (the preflight reads only that form) |
| `FFNO_CPUS_PER_NODE` | both | CPUs of a compute node; the preflight refuses more ranks × cpus-per-task per node |
| `FFNO_PREFLIGHT_JULIA` | login | the login node's Julia (default `julia`) |
| `FFNO_PREFLIGHT_JULIA_DEPOT` | login | one absolute directory: the login node's depot, kept apart from the compute nodes' |
| `FFNO_PREFLIGHT_JULIA_PROJECT` | login | the project the preflight runs in (default the package, `FFNOInversion.jl`) |
| `FFNO_JULIA` | job | the compute nodes' Julia |
| `FFNO_JULIA_DEPOT` | job | the compute nodes' depot (`JULIA_DEPOT_PATH` of the job) |
| `FFNO_JULIA_PROJECT` | job | the job's project directory (default `<run>/julia-environment`) |
| `FFNO_FSDP_PYTHON` | job | the Python with CUDA torch that runs the population service (not used by a run that needs no service) |
| `FFNO_CXX` | job | the C++ compiler of the EOS library (not an MPI wrapper; default `c++`) |
| `FFNO_MUSPEL_DIR` | job | a local Muspel checkout at the pinned revision, for compute nodes without access to GitHub |
| `FFNO_SRUN_ARGS` | job | extra `srun` options of the Julia ranks, e.g. `--mpi=pmix` |
| `FFNO_MPI_ABI` | job | the MPI ABI for MPIPreferences when it cannot tell (`OpenMPI`, `MPICH`, `MPItrampoline`) |
| `FFNO_FSDP_SRUN_ARGS` | job | extra `srun` options of the service step and of the runtime probes' GPU steps, e.g. `--network=no_vni` on HPE Slingshot |
| modules, `NCCL_*`, `FI_*`, any other variable | either | whatever the cluster needs; the job's environment is passed on to the ranks and the service |

A run may keep its **own copy** of the site file in its directory: the cluster's file, unchanged, followed by settings of
that run only (the checkpoint hashes, `FFNO_FSDP_DIAGNOSTICS=1`, a different layout). The copy then records exactly what
the run was submitted with, and later edits of the cluster's file do not reach it:

```bash
#!/bin/bash
# the cluster's site file (copied unchanged), then this run's settings
FFNO_SBATCH_ARGS="--account=ACCOUNT --partition=GPU_PARTITION --nodes=8 --ntasks=16 --ntasks-per-node=2 \
--gpus-per-node=4 --cpus-per-task=128 --time=1-00:00:00"
export FFNO_CPUS_PER_NODE=288

if [[ "${FFNO_SITE_CONTEXT:-job}" == login ]]; then
    module load julia
    export FFNO_PREFLIGHT_JULIA_DEPOT=/path/to/julia-depot-login
else
    module load openmpi cuda gcc
    export FFNO_JULIA=/path/to/compute/julia FFNO_JULIA_DEPOT=/path/to/julia-depot
    export FFNO_FSDP_PYTHON=/path/to/env/bin/python3 FFNO_CXX=c++
    export FFNO_SRUN_ARGS="--mpi=pmix" FFNO_MPI_ABI=OpenMPI
fi

# this run only
if [[ "${FFNO_SITE_CONTEXT:-job}" != login ]]; then
    export FFNO_H_CHECKPOINT_HASH=<md5 of 3D_sim_train_H.pt> FFNO_CA_CHECKPOINT_HASH=<md5 of 3D_sim_train_CA.pt>
    export FFNO_FSDP_DIAGNOSTICS=1
fi
```

## Submitting with the preflight: `submit_slurm.sh`

Run it on a Slurm login node:

```bash
run=/path/to/run
FFNO_SITE_ENV=$run/site.sh FFNOML_RUN_DIR=$run FFNO_INVERSION_CONFIG=$run/inversion.toml \
  bash $REPO/FFNOInversion.jl/scripts/submit_slurm.sh [SBATCH OPTIONS...] > $run/submit.log 2>&1
```

| Input | Default | |
|---|---|---|
| `FFNOML_RUN_DIR` | the current directory | the run directory (made if missing) |
| `FFNO_INVERSION_CONFIG` | `<run>/inversion.toml` | the configuration; a relative path starts from the run directory |
| `FFNO_INVERSION_FACTORY` | none | a model factory file in place of the configuration's networks; a relative path starts from the run directory |
| `FFNO_SITE_ENV` | none | the site file |
| arguments | none | sbatch options, after the site file's `FFNO_SBATCH_ARGS`, so they win; use `--key=value` |

The checkout that holds this `submit_slurm.sh` is the code the job runs. The call chain:

```mermaid
flowchart TD
    A["submit_slurm.sh<br/>(login node)"] --> B["site file<br/>FFNO_SITE_CONTEXT=login:<br/>FFNO_SBATCH_ARGS"]
    A --> C["run_login_preflight.sh"]
    C --> C1["site file (login)"]
    C --> C2["Pkg.instantiate<br/>(login depot)"]
    C --> D["preflight_inversion.jl"]
    D --> D1["load_config, networks,<br/>inputs, layout"]
    D --> D2["scripts/ffno_fsdp_service.sh --check"]
    A --> E["sbatch run_slurm_inversion.sbatch"]
    E --> F["site file<br/>FFNO_SITE_CONTEXT=job"]
    E --> G["initialize_environment.sh"]
    G --> G1["prepare_environment.jl<br/>julia-environment/"]
    G --> G2["Pkg.instantiate, MPIPreferences,<br/>precompile (job depot)"]
    G --> G3["build_wittmann_backend.jl<br/>libwitt_ffno.so"]
    E --> H["srun: invert.jl on every rank"]
    H --> I["rank 0: ffno_fsdp_service.sh"]
    I --> J["srun --overlap: torchrun per node<br/>ffno/service/fsdp_service.py"]
```

What `submit_slurm.sh` does, in order:

1. **Checks its own files**: `sbatch` is on the path; `run_slurm_inversion.sbatch`, `preflight_inversion.jl`,
   `run_login_preflight.sh`, `initialize_environment.sh`, `build_wittmann_backend.jl` and `prepare_environment.jl` are
   beside it; the configuration (and the factory file, if given) is readable.
2. **Reads the site file's `FFNO_SBATCH_ARGS`**, sourcing it in a subshell with `FFNO_SITE_CONTEXT=login`, and puts
   them before the command line's options.
3. **Runs the preflight** (`run_login_preflight.sh`, next section). Its output goes to the terminal and to
   `preflight/preflight-<date>.log`. If it fails, the script stops and nothing is queued.
4. **Submits** the package's batch script:

    ```bash
    sbatch --chdir=$run --output=$run/slurm-%j.out --error=$run/slurm-%j.err \
      --export=ALL,FFNO_SUBMITTED_REPO_DIR=<package>,FFNOML_RUN_DIR=$run,FFNO_SITE_ENV=<site file>,FFNO_INVERSION_CONFIG=<config>,FFNO_INVERSION_FACTORY=<factory or empty> \
      <FFNO_SBATCH_ARGS> <your options> $REPO/FFNOInversion.jl/scripts/run_slurm_inversion.sbatch
    ```

    and copies the report to `preflight/preflight-<jobid>.log`. It adds `FFNO_SERVICE_REQUIRED=1` or `0` to the
    exported variables: the preflight's answer to whether the run predicts populations (below).

## GPUs: only for the FFNO service

The GPUs of a job serve one thing, the FFNO service that predicts NLTE populations. Whether a run needs it follows from
its configuration (`ffno_service_required`): it does when an FFNO line needs a species that `[population.given]` does
not supply. A run of Kurucz LTE lines only, or whose every needed species is given (MULTI3D populations, for example),
runs on CPUs alone: no GPU, Python, torch, CUDA or NCCL. A model factory file counts as needing the service unless it
defines `FFNO_SERVICE_REQUIRED = false`.

The batch script has no GPU default: a run that predicts populations is submitted with `--gpus-per-node` (on the command
line or in the site file's `FFNO_SBATCH_ARGS`), and the preflight refuses it without; a CPU-only run takes any layout,
with or without GPUs, and the job skips the service's setup. A CPU-only submission on a CPU partition:

```bash
run=/path/to/run    # e.g. a synthesis of MULTI3D populations ([population.given]) or of Kurucz lines
FFNO_SITE_ENV=$run/site_cpu.sh FFNOML_RUN_DIR=$run FFNO_INVERSION_CONFIG=$run/forward.toml \
  bash $REPO/FFNOInversion.jl/scripts/submit_slurm.sh --partition=CPU_PARTITION --nodes=1 --ntasks=4 \
    --ntasks-per-node=4 --cpus-per-task=32 --time=02:00:00
```

The preflight report says `FFNO service required: no (CPUs only)`; the job log says `no FFNO service (CPUs only)`. A site
file for CPU runs is a copy of the GPU one without `--gpus-per-node` (and the GPU partition) in `FFNO_SBATCH_ARGS`; its
CUDA module and `FFNO_FSDP_PYTHON` are not used.

## The preflight

The preflight checks on the login node everything that can be checked without an allocation, so that a job does not
fail after hours in the queue for a missing file or an impossible layout.

**`run_login_preflight.sh`** sets up a clean login-node Julia:

- unsets `JULIA_PROJECT`, `JULIA_LOAD_PATH`, `FFNO_JULIA`, `FFNO_FSDP_PYTHON`, `FFNO_JULIA_DEPOT` and
  `FFNO_JULIA_PROJECT`, so nothing of the compute environment leaks in from the login shell;
- sources the site file with `FFNO_SITE_CONTEXT=login`;
- uses `FFNO_PREFLIGHT_JULIA_DEPOT` as the only depot (when set), and the package as the project;
- runs `Pkg.instantiate(; allow_build=false)` there, which installs the versions pinned in the package's `Manifest.toml`
  (HSEMHS, WittBifrostEOS, Muspel) in the login depot. A new pin is fetched here first; nothing native is built;
- starts `preflight_inversion.jl CONFIG FACTORY RUN_DIR BATCH_SCRIPT` (`FACTORY` empty without a factory file).

**`preflight_inversion.jl`** then, in the run directory:

| Check | Fails when |
|---|---|
| the configuration | `load_config` refuses it: the same validation as the run (unknown or removed keys, missing required keys, inconsistent sections) |
| the HDF5 inputs | the initial atmosphere or an observation file is missing, or a dataset is absent or of the wrong shape |
| line lists, PSF files, the initial-controls checkpoint | a file the configuration names does not exist |
| the networks | a species an FFNO line needs has no `[ffno.<species>]`, its checkpoint or atom is missing (a given species needs no checkpoint), a given species is needed by no line, or the partition functions are missing; with a factory file: it does not load, has the wrong type, or an `FFNO_INVERSION_ASSETS` file is missing |
| the FFNO lines | the atoms do not give a line in a window with an FFNO source |
| the layout | the batch script's `#SBATCH` defaults, replaced by the `--key=value` options: nodes × ntasks-per-node ≠ ntasks; x slabs too thin for the ranks (`min_columns_per_rank`); ranks × cpus-per-task above `FFNO_CPUS_PER_NODE`; and, only when the run needs the FFNO service, no `--gpus-per-node`, or an FSDP world (nodes × GPUs per node) wider than nx or than ny/2 + 1 |
| the service launcher | only when the run needs the FFNO service: `scripts/ffno_fsdp_service.sh --check`, reached through a `scripts` link as in the job, does not find `ffno/service/fsdp_service.py` |

The report then lists the code (the checkout's commit and branch, the HSEMHS and WittBifrostEOS pins), the run
directory, configuration and factory (or "none: the networks of the configuration's [ffno] tables"), the species
predicted and given, the assets, whether the FFNO service is required (`FFNO service required: yes (GPUs)` or
`no (CPUs only)`), the service script, the mode, the atmosphere and its shape, the
observations, the spectral windows and their lines, the start controls, the outputs, the Slurm layout, every section of
the configuration as the run will use it, and the TOML file verbatim. It ends with `Sanity check OK`, or with
`Sanity check FAILED: <reason>` and a non-zero exit.

Not checked at submission: what only the compute nodes have. The GPUs and NCCL, MPI, the compute nodes' Julia and depot,
and the EOS library build are first tried in the job.

**The preflight alone**, without submitting (to check a run while you prepare it):

```bash
FFNO_SITE_ENV=$run/site.sh FFNOML_RUN_DIR=$run \
FFNO_SBATCH_ARGUMENTS="--nodes=8 --ntasks=16 --ntasks-per-node=2 --gpus-per-node=4 --cpus-per-task=128" \
  bash $REPO/FFNOInversion.jl/scripts/run_login_preflight.sh \
    $run/inversion.toml "" $run $REPO/FFNOInversion.jl/scripts/run_slurm_inversion.sbatch
```

`FFNO_SBATCH_ARGUMENTS` is the layout the check assumes (`submit_slurm.sh` sets it from `FFNO_SBATCH_ARGS` and the
command line); without it the batch script's `#SBATCH` defaults are checked.

## Submitting directly, without the preflight

`run_slurm_inversion.sbatch` can be submitted with `sbatch` itself. The job is the same; what is skipped is the
login-node check, so a missing file, a configuration error or an impossible layout shows only when the job starts, after
its time in the queue. Use it when the run was checked before (a resubmission with the same configuration, or the
preflight alone, above), or when the login node cannot run the preflight.

```bash
repo=/path/to/FFNOML; run=/path/to/run
sbatch --chdir=$run --output=$run/slurm-%j.out --error=$run/slurm-%j.err \
  --export=ALL,FFNO_SUBMITTED_REPO_DIR=$repo/FFNOInversion.jl,FFNOML_RUN_DIR=$run,FFNO_SITE_ENV=$run/site.sh,FFNO_INVERSION_CONFIG=$run/inversion.toml \
  --account=ACCOUNT --partition=GPU_PARTITION --nodes=8 --ntasks=16 --ntasks-per-node=2 --gpus-per-node=4 \
  --cpus-per-task=128 --time=1-00:00:00 \
  $repo/FFNOInversion.jl/scripts/run_slurm_inversion.sbatch
```

What you take over from `submit_slurm.sh`:

- **`FFNO_SUBMITTED_REPO_DIR` is required**: the package directory (`<checkout>/FFNOInversion.jl`) whose code the job
  runs. The batch script stops without it.
- **The sbatch options are yours**: `FFNO_SBATCH_ARGS` of the site file is read only by `submit_slurm.sh`. Give the
  account, partition, layout and time on the command line (or edit the `#SBATCH` lines of a copy of the batch script),
  and `--gpus-per-node` when the run predicts populations (no GPUs otherwise). The site file is still sourced in the job
  for everything else.
- **Whether the run needs the FFNO service** is asked of its configuration in the job
  (`scripts/ffno_service_required.jl`, after the environment is prepared), as the preflight would; a run that needs it
  stops there when the job has no GPUs.
- `--chdir`, `--output` and `--error` put the job and its logs in the run directory, as `submit_slurm.sh` does.
- Nothing is written to `preflight/`, and the code's commit is not recorded before the job starts (the job log names it:
  `Segment 0: code <commit>`).

The same variables let you run the batch script's steps by hand inside an interactive allocation (`salloc`), for
example to debug the environment: `bash $repo/FFNOInversion.jl/scripts/run_slurm_inversion.sbatch` there runs the job
in the allocation you hold.

## In the job: `run_slurm_inversion.sbatch`

The batch script runs on the first node of the allocation:

1. Takes the run directory and `FFNO_SUBMITTED_REPO_DIR`, the checkout that submitted it; that checkout, not a path from
   the site file or the login shell, is the code.
2. Sources the site file with `FFNO_SITE_CONTEXT=job`.
3. Runs **`initialize_environment.sh`**:
    - `prepare_environment.jl` makes `julia-environment/` from the checkout (copies `Project.toml` and `Manifest.toml`,
      links `src`, `ext`, `scripts`; with `FFNO_MUSPEL_DIR` it points Muspel at that local checkout, which must be at
      the pinned revision);
    - `Pkg.instantiate` in the job depot (`FFNO_JULIA_DEPOT`), so packages of a new pin are installed here, on the
      compute nodes' architecture;
    - `MPIPreferences.use_system_binary` with `srun` as the launcher (`FFNO_SRUN_ARGS`, `FFNO_MPI_ABI`), then
      instantiate and precompile again in a fresh process (`FFNO_JULIA_ENVIRONMENT_READY` in the log);
    - `build_wittmann_backend.jl` builds the EOS library with `FFNO_CXX` to a temporary file, checks that this node can
      load it, and only then replaces `inputs/wittmann/libwitt_ffno.so`.
4. Makes `outputs/`, `diagnostics/slurm-<jobid>/` and `tmp/slurm-<jobid>/`, and finds the job's end time
   (`FFNO_JOB_END_EPOCH`, from `squeue`), so the solver stops in time with its outputs written
   (`walltime_margin`, `walltime_reserve_seconds`).
5. Takes whether the run needs the FFNO service (`FFNO_SERVICE_REQUIRED` from `submit_slurm.sh`, else
   `scripts/ffno_service_required.jl`). Only then does it resolve `FFNO_FSDP_PYTHON` and the GPUs per node, and stop
   when the job has no GPUs; a CPU-only run skips both.
6. Starts the ranks: `srun --gres=none` with `CUDA_VISIBLE_DEVICES=-1` (the Julia ranks need no GPU),
   `--cpu-bind=cores`, `FFNO_THREADS_PER_RANK` = `--cpus-per-task`, and `FFNO_SRUN_ARGS`, running
   `scripts/invert.jl CONFIG FACTORY` on every rank (`--finish` with `FFNO_INVERSION_FINISH=1`).
7. When a species is predicted, rank 0 starts the population service: `scripts/ffno_fsdp_service.sh` (unless `FFNO_FSDP_LAUNCHER` names another
   launcher), a second `srun --overlap` step with one `torchrun` per node on `--gpus-per-node` GPUs, NCCL between them,
   `FFNO_FSDP_PYTHON` running `ffno/service/fsdp_service.py`. The launcher finds that script from its physical location
   (`cd -P`), so the `scripts` link of `julia-environment/` leads back to the checkout.

### Restarts inside the allocation

`touch outputs/RESTART` while an LM inversion runs: the solver stops after the current iteration's checkpoint, the batch
script copies the checkpoint to `restart/inversion_<jobid>_segment<N>.checkpoint`, runs `initialize_environment.sh`
again (the checked-out code may have changed its `Manifest.toml`), and starts a new segment from those controls
(`FFNO_INITIAL_CONTROLS_CHECKPOINT`; damping, step radius and iteration count start afresh). The log names each
segment's commit (`Segment N: code <commit>`). This is how a fix reaches a long run without queueing again; it also
means that a change in the checkout reaches a running job at its next restart.

### Stopping and continuing

`touch outputs/STOP` stops after the current iteration, with the checkpoint and the outputs written; so does a job that
reaches its time limit. A new submission continues from the checkpoint when `[solver] resume` allows it
(`"if_present"`), or starts fresh from its controls with `[inputs] initial_controls_checkpoint`.

## Example: Olivia (Sigma2)

A site file used in production on Olivia, the Sigma2 GPU cluster: accelerator nodes with four NVIDIA GH200 superchips
each (ARM Grace CPUs, `neoverse_v2`, 288 cores), HPE Slingshot between nodes, and x86-64 login nodes. Login and compute
nodes therefore need different Julia builds, depots and Python environments, which is what the two branches of the file
are for. Replace `nnXXXXk` with your project; the home directory has almost no space, so depots and environments live
under the project.

```bash
#!/bin/bash
# Olivia (Sigma2): FFNOML's submit_slurm.sh and run_slurm_inversion.sbatch
P=/cluster/projects/nnXXXXk/$USER

FFNO_SBATCH_ARGS="--account=nnXXXXk --partition=accel --network=job_vni --mem-per-gpu=40G --nodes=8 --ntasks=16 \
--ntasks-per-node=2 --gpus-per-node=4 --cpus-per-task=128 --time=1-00:00:00"
export FFNO_CPUS_PER_NODE=288

if [[ "${FFNO_SITE_CONTEXT:-job}" == login ]]; then
    module --quiet reset
    module load NRIS/Login
    module load Julia/1.12.2
    export FFNO_PREFLIGHT_JULIA_DEPOT=$P/julia-depot-login
else
    module --quiet reset
    source $HOME/loadnvidiampi.sh                   # your module loads for the accelerator nodes
    export FFNO_JULIA=/cluster/software/NRIS/neoverse_v2/software/Julia/1.12.2/bin/julia
    export FFNO_FSDP_PYTHON=$P/nvidiaenv/bin/python3
    export FFNO_CXX=c++
    export FFNO_JULIA_DEPOT=$P/julia-depot-prod
    export FFNO_MUSPEL_DIR=$P/julia-sources/Muspel.jl

    # MPI and NCCL over Slingshot (libfabric's cxi provider)
    export FFNO_SRUN_ARGS="--mpi=pmix"
    export FFNO_MPI_ABI=OpenMPI
    export FFNO_FSDP_SRUN_ARGS="--network=no_vni"
    export FI_PROVIDER=${FI_PROVIDER:-cxi}
    export FI_MR_CACHE_MONITOR=${FI_MR_CACHE_MONITOR:-userfaultfd}
    export FI_CXI_DISABLE_HOST_REGISTER=${FI_CXI_DISABLE_HOST_REGISTER:-1}
    export FI_CXI_DEFAULT_CQ_SIZE=${FI_CXI_DEFAULT_CQ_SIZE:-131072}
    export FI_CXI_DEFAULT_TX_SIZE=${FI_CXI_DEFAULT_TX_SIZE:-2048}
    export FI_CXI_RDZV_PROTO=${FI_CXI_RDZV_PROTO:-alt_read}
    export FI_CXI_RDZV_EAGER_SIZE=${FI_CXI_RDZV_EAGER_SIZE:-0}
    export FI_CXI_RDZV_THRESHOLD=${FI_CXI_RDZV_THRESHOLD:-0}
    export FI_CXI_RDZV_GET_MIN=${FI_CXI_RDZV_GET_MIN:-0}
    export FI_CXI_RX_MATCH_MODE=${FI_CXI_RX_MATCH_MODE:-hybrid}
    export NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME:-hsn0,hsn1,hsn2,hsn3}
    export NCCL_CROSS_NIC=${NCCL_CROSS_NIC:-1}
    export NCCL_NET_GDR_LEVEL=${NCCL_NET_GDR_LEVEL:-PHB}
    export NCCL_PROTO=${NCCL_PROTO:-^LL128}
    export OMPI_MCA_pml=${OMPI_MCA_pml:-cm}
    export OMPI_MCA_mtl=${OMPI_MCA_mtl:-ofi}
    export OMPI_MCA_mtl_ofi_av=${OMPI_MCA_mtl_ofi_av:-table}
fi

# settings of one run (in a run's own copy of this file)
if [[ "${FFNO_SITE_CONTEXT:-job}" != login ]]; then
    export FFNO_H_CHECKPOINT_HASH=<md5 of 3D_sim_train_H.pt>
    export FFNO_CA_CHECKPOINT_HASH=<md5 of 3D_sim_train_CA.pt>
    export FFNO_FSDP_DIAGNOSTICS=1
fi
```

The `${VAR:-value}` form keeps a value already set in the environment, so one transport setting can be changed for a
single submission without editing the file.

**The job's layout** (`FFNO_SBATCH_ARGS`)

| Option | Why |
|---|---|
| `--account=nnXXXXk`, `--partition=accel` | the project, and the GPU partition |
| `--network=job_vni` | a Slingshot virtual network for the job, so the MPI ranks on different nodes can talk over `cxi` |
| `--mem-per-gpu=40G` | host memory reserved per allocated GPU, 160 GB per node for the Julia ranks and the service |
| `--nodes=8 --gpus-per-node=4` | the FFNO service runs one `torchrun` per node on 4 GPUs: an FSDP world of 32 GPUs (at most nx and ny/2 + 1 of the atmosphere) |
| `--ntasks=16 --ntasks-per-node=2 --cpus-per-task=128` | two Julia ranks of 128 threads per node: 256 of the 288 cores, the rest for the service's processes (the ranks wait while the service computes) |
| `--time=1-00:00:00` | 24 h; the solver stops in time to write its outputs |
| `FFNO_CPUS_PER_NODE=288` | four Grace CPUs of 72 cores: the preflight refuses ranks × cpus-per-task above it |

**Login node** (`FFNO_SITE_CONTEXT=login`, the preflight)

| Setting | Why |
|---|---|
| `module --quiet reset`, `module load NRIS/Login`, `module load Julia/1.12.2` | the x86-64 software stack of the login nodes and its Julia build; the compute nodes' ARM build does not run here |
| `FFNO_PREFLIGHT_JULIA_DEPOT` | a depot only for the login nodes: packages and precompiled caches of x86-64 must not mix with the ARM depot of the job. Set it after `module load`: the Julia module sets `JULIA_DEPOT_PATH` to the home directory's default, which has no space |

**Compute nodes** (`FFNO_SITE_CONTEXT=job`)

| Setting | Why |
|---|---|
| `source $HOME/loadnvidiampi.sh` | a script of your own that loads the accelerator nodes' modules: the `neoverse_v2` stack, CUDA, and the OpenMPI built for Slingshot. Whatever it sets that the scripts also set (Julia, a depot) is overridden by the lines after it |
| `FFNO_JULIA` | the absolute path of the ARM Julia build, independent of what the modules put first on `PATH` |
| `FFNO_FSDP_PYTHON` | a Python environment with CUDA PyTorch built for ARM (aarch64), on the project disk; it cannot be tested on the login node |
| `FFNO_CXX=c++` | the plain compiler of the module stack for the EOS library: not the MPI or Cray wrappers, which add libraries the library must not link |
| `FFNO_JULIA_DEPOT` | the job's depot (ARM), apart from the login depot. Packages of a new pin are installed into it by the job itself (`initialize_environment.sh`) |
| `FFNO_MUSPEL_DIR` | a local Muspel checkout at the revision the Manifest pins, cloned once from the login node: the job then needs no GitHub access for it |
| `FFNO_SRUN_ARGS="--mpi=pmix"` | Slurm starts the OpenMPI ranks through PMIx |
| `FFNO_MPI_ABI=OpenMPI` | tells MPIPreferences the ABI of the system MPI when it binds MPI.jl to it |
| `FFNO_FSDP_SRUN_ARGS="--network=no_vni"` | the service's `srun --overlap` step (and those of the runtime probes, `nested_gpu_step.sh` and `run_gloo_control.sh`) runs inside the job's virtual network and must not ask for one of its own; without it the step fails to start |
| `FI_PROVIDER=cxi` | libfabric's Slingshot provider, for MPI and for NCCL's network plugin |
| `FI_MR_CACHE_MONITOR=userfaultfd` | how libfabric notices freed memory in its registration cache; `userfaultfd` works with CUDA and NCCL, where the default memory hooks can conflict |
| `FI_CXI_DISABLE_HOST_REGISTER=1` | libfabric does not register host buffers with CUDA itself, which can deadlock with NCCL |
| `FI_CXI_DEFAULT_CQ_SIZE=131072`, `FI_CXI_DEFAULT_TX_SIZE=2048` | larger completion and transmit queues, so the many small messages of the collectives do not overflow them |
| `FI_CXI_RDZV_PROTO=alt_read`, `FI_CXI_RDZV_EAGER_SIZE=0`, `FI_CXI_RDZV_THRESHOLD=0`, `FI_CXI_RDZV_GET_MIN=0` | every message goes by the alternative read rendezvous protocol, without eager data: HPE's setting for NCCL on Slingshot |
| `FI_CXI_RX_MATCH_MODE=hybrid` | message matching in the NIC, falling back to software when the NIC's matching resources run out, instead of failing |
| `NCCL_SOCKET_IFNAME=hsn0,hsn1,hsn2,hsn3` | NCCL's bootstrap over the four Slingshot interfaces of a node, not the management network |
| `NCCL_CROSS_NIC=1` | NCCL's rings and trees may use different NICs on different nodes |
| `NCCL_NET_GDR_LEVEL=PHB` | GPUDirect RDMA between a GPU and a NIC on the same PCI host bridge, so transfers bypass host memory |
| `NCCL_PROTO=^LL128` | NCCL's LL128 protocol off, as HPE advises on Slingshot |
| `OMPI_MCA_pml=cm`, `OMPI_MCA_mtl=ofi`, `OMPI_MCA_mtl_ofi_av=table` | OpenMPI's messages through libfabric (the `ofi` MTL, hence `cxi`) rather than UCX, with a table address vector |
| `FFNO_H_CHECKPOINT_HASH`, `FFNO_CA_CHECKPOINT_HASH` | identifiers of the run's network checkpoints, recorded with the run when `[ffno.<species>] checkpoint_sha256` is not set |
| `FFNO_FSDP_DIAGNOSTICS=1` | per-rank service logs of inputs, memory and progress (`diagnostics/slurm-<jobid>/torchrun-*`) |

**Submitting on Olivia**, with the preflight:

```bash
repo=/cluster/projects/nnXXXXk/$USER/FFNOML
run=/cluster/work/projects/nnXXXXk/$USER/runs/my_inversion
FFNO_SITE_ENV=$run/olivia_site.sh FFNOML_RUN_DIR=$run FFNO_INVERSION_CONFIG=$run/inversion.toml \
  bash $repo/FFNOInversion.jl/scripts/submit_slurm.sh > $run/submit.log 2>&1
```

or directly, without it:

```bash
sbatch --chdir=$run --output=$run/slurm-%j.out --error=$run/slurm-%j.err \
  --export=ALL,FFNO_SUBMITTED_REPO_DIR=$repo/FFNOInversion.jl,FFNOML_RUN_DIR=$run,FFNO_SITE_ENV=$run/olivia_site.sh,FFNO_INVERSION_CONFIG=$run/inversion.toml \
  --account=nnXXXXk --partition=accel --network=job_vni --mem-per-gpu=40G --nodes=8 --ntasks=16 --ntasks-per-node=2 \
  --gpus-per-node=4 --cpus-per-task=128 --time=1-00:00:00 \
  $repo/FFNOInversion.jl/scripts/run_slurm_inversion.sbatch
```

Keep run directories on the work disk (`/cluster/work/projects/...`), and the checkout, depots and Python environment on
the project disk.
