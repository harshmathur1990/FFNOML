#!/bin/bash
# A synthesis or inversion as one Slurm job: Julia MPI ranks on the CPUs and, when the run predicts populations, the FFNO
# service (FSDP, NCCL) on the GPUs of the same allocation. Submit it with submit_slurm.sh, which checks the run on the
# login node first. Everything specific to a cluster (modules, the Julia and Python to use, the depot, MPI and network
# settings, srun options) is in the site file FFNO_SITE_ENV (FFNOInversion.jl/scripts/site_environment.example.sh),
# sourced here with FFNO_SITE_CONTEXT=job.
# The #SBATCH lines are the default layout; sbatch options given to submit_slurm.sh (and FFNO_SBATCH_ARGS) replace them.
# GPUs are never a default: a run that predicts populations is submitted with --gpus-per-node; a run of Kurucz lines or
# given populations only (ffno_service_required) runs on CPUs alone, with no GPU, Python or torch.
#SBATCH --job-name=ffno-inversion
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=16
#SBATCH --time=04:00:00
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err

set -o errexit
set -o nounset
set -o pipefail

: "${SLURM_JOB_ID:?submit this file with sbatch}"

FFNOML_RUN_DIR=${FFNOML_RUN_DIR:-${SLURM_SUBMIT_DIR}}
mkdir -p "${FFNOML_RUN_DIR}"
FFNOML_RUN_DIR=$(cd -- "${FFNOML_RUN_DIR}" && pwd)
export FFNOML_RUN_DIR

: "${FFNO_SUBMITTED_REPO_DIR:?submission helper did not export the repository path}"
submitted_repository=$(cd -- "${FFNO_SUBMITTED_REPO_DIR}" && pwd) || {
  echo "Cannot enter submitted FFNOInversion repository: ${FFNO_SUBMITTED_REPO_DIR}" >&2
  exit 2
}

# The submitted checkout is authoritative, not a path inherited from the login shell or set in the site file.
site_environment=${FFNO_SITE_ENV:-}
if [[ -n "${site_environment}" ]]; then
  [[ -r "${site_environment}" ]] || { echo "Cannot read the site environment: ${site_environment}" >&2; exit 2; }
  export FFNO_SITE_CONTEXT=job
  source "${site_environment}"
fi
export FFNO_PACKAGE_DIR=${submitted_repository}
echo "Submitted repository: ${FFNO_PACKAGE_DIR}"

# Prepare the Julia project and the EOS library on the compute node before any rank starts; the login-node preflight
# has checked the run.
julia_candidate=${FFNO_JULIA:-julia}
FFNO_JULIA=$(command -v "${julia_candidate}") || {
  echo "Cannot resolve Julia executable: ${julia_candidate}" >&2
  exit 2
}
export FFNO_JULIA
export JULIA_PROJECT=${FFNO_JULIA_PROJECT:-${FFNOML_RUN_DIR}/julia-environment}
[[ -n "${FFNO_JULIA_DEPOT:-}" ]] && export JULIA_DEPOT_PATH=${FFNO_JULIA_DEPOT}

initializer=${FFNO_PACKAGE_DIR}/scripts/initialize_environment.sh
[[ -x "${initializer}" ]] || {
  echo "Cannot execute the environment initializer: ${initializer}" >&2
  exit 2
}
"${initializer}"

mkdir -p "${FFNOML_RUN_DIR}/outputs" "${FFNOML_RUN_DIR}/diagnostics"
export FFNO_GPU_DIAGNOSTICS_DIR=${FFNO_GPU_DIAGNOSTICS_DIR:-${FFNOML_RUN_DIR}/diagnostics/slurm-${SLURM_JOB_ID}}
export TMPDIR=${FFNO_INVERSION_TMPDIR:-${FFNOML_RUN_DIR}/tmp/slurm-${SLURM_JOB_ID}}
mkdir -p "${FFNO_GPU_DIAGNOSTICS_DIR}" "${TMPDIR}"

config_file=${FFNO_INVERSION_CONFIG:-${FFNOML_RUN_DIR}/inversion.toml}
factory_file=${FFNO_INVERSION_FACTORY:-}           # empty: the networks of the configuration's [ffno] tables
[[ -r "${config_file}" ]] || { echo "Missing inversion config: ${config_file}" >&2; exit 2; }
[[ -z "${factory_file}" || -r "${factory_file}" ]] || { echo "Missing model factory: ${factory_file}" >&2; exit 2; }
factory_arguments=()
[[ -n "${factory_file}" ]] && factory_arguments=("${factory_file}")

# The solver stops cleanly before the time limit (solver.walltime_margin, walltime_reserve_seconds) when it knows the
# job's end; touch the configured solver.stop_file to stop it at the next iteration.
if [[ -z "${FFNO_JOB_END_EPOCH:-}" ]]; then
  job_end=$(squeue --noheader --jobs="${SLURM_JOB_ID}" --format=%e 2>/dev/null || true)
  FFNO_JOB_END_EPOCH=$(date --date="${job_end}" +%s 2>/dev/null || true)
fi
if [[ -n "${FFNO_JOB_END_EPOCH:-}" ]]; then
  export FFNO_JOB_END_EPOCH
  echo "Job end: $(date --date="@${FFNO_JOB_END_EPOCH}") (FFNO_JOB_END_EPOCH=${FFNO_JOB_END_EPOCH})"
else
  echo "Job end unknown: no walltime stop" >&2
fi
# Touch FFNO_RESTART_FILE (default <run>/outputs/RESTART) to restart in this allocation with the code now checked out in the
# submitted repository: the solver stops after the current iteration's checkpoint (LM solver.restart_file), and the loop
# at the end starts a fresh run from a copy of that checkpoint (FFNO_INITIAL_CONTROLS_CHECKPOINT; damping, step radius
# and iteration count start afresh).
export FFNO_RESTART_FILE=${FFNO_RESTART_FILE:-${FFNOML_RUN_DIR}/outputs/RESTART}
if [[ -f "${FFNO_RESTART_FILE}" ]]; then
  echo "Removing a restart file older than this job: ${FFNO_RESTART_FILE}"
  rm -f -- "${FFNO_RESTART_FILE}"
fi
# FFNO_INVERSION_FINISH=1: no iterations, only the outputs of the L-BFGS checkpoint's parameters
invert_arguments=()
if [[ "${FFNO_INVERSION_FINISH:-0}" == 1 ]]; then
  invert_arguments+=(--finish)
  echo "Finishing from the checkpoint (--finish)"
fi

# Whether the run predicts populations with the FFNO service: from submit_slurm.sh's preflight, else (sbatch directly)
# asked of the run's configuration here (scripts/ffno_service_required.jl)
if [[ -z "${FFNO_SERVICE_REQUIRED:-}" ]]; then
  service=$(cd "${FFNOML_RUN_DIR}" && "${FFNO_JULIA}" --project="${JULIA_PROJECT}" --startup-file=no \
    "${FFNO_PACKAGE_DIR}/scripts/ffno_service_required.jl" "${config_file}" ${factory_arguments[@]+"${factory_arguments[@]}"} | tail -n 1)
  case "${service}" in
    required) FFNO_SERVICE_REQUIRED=1 ;;
    "not required") FFNO_SERVICE_REQUIRED=0 ;;
    *) echo "Cannot tell whether the run needs the FFNO service: '${service}'" >&2; exit 2 ;;
  esac
fi
export FFNO_SERVICE_REQUIRED
if [[ "${FFNO_SERVICE_REQUIRED}" == 1 ]]; then
  python_candidate=${FFNO_FSDP_PYTHON:-python3}
  FFNO_FSDP_PYTHON=$(command -v "${python_candidate}") || {
    echo "Cannot resolve Python executable: ${python_candidate}" >&2
    exit 2
  }
  export FFNO_FSDP_PYTHON
  export CUDA_DEVICE_ORDER=${CUDA_DEVICE_ORDER:-PCI_BUS_ID}
fi
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}

# extra options of the Julia ranks' srun (e.g. --mpi=pmix), from the site file
read -r -a srun_options <<< "${FFNO_SRUN_ARGS:-}"

cd "${FFNOML_RUN_DIR}"
echo "Repository dir: ${FFNO_PACKAGE_DIR}"
echo "Run dir: ${FFNOML_RUN_DIR}"
echo "Config: ${config_file}"
echo "Factory: ${factory_file:-none, the networks of the configuration}"

# The Julia ranks and the GPU service (when the run has one) both follow the allocation: ntasks-per-node ranks of
# cpus-per-task threads, and one torchrun per node on gpus-per-node GPUs. While the service computes, the Julia ranks
# wait, so the service's CPU threads do not compete with them.
tasks_per_node=$((SLURM_NTASKS / SLURM_NNODES))
((tasks_per_node * SLURM_NNODES == SLURM_NTASKS)) || {
  echo "ntasks=${SLURM_NTASKS} is not a multiple of nodes=${SLURM_NNODES}" >&2
  exit 2
}
if [[ "${FFNO_SERVICE_REQUIRED}" == 1 ]]; then
  allocated_gpus=${SLURM_GPUS_PER_NODE:-}
  export FFNO_FSDP_GPUS_PER_NODE=${FFNO_FSDP_GPUS_PER_NODE:-${allocated_gpus##*:}}
  [[ "${FFNO_FSDP_GPUS_PER_NODE}" =~ ^[1-9][0-9]*$ ]] || {
    echo "The run predicts populations with the FFNO service, which runs on GPUs, but the job has none" \
      "(SLURM_GPUS_PER_NODE='${SLURM_GPUS_PER_NODE:-}'): submit it with --gpus-per-node" >&2
    exit 2
  }
  echo "Layout: nodes=${SLURM_NNODES} Julia ranks/node=${tasks_per_node} threads/rank=${SLURM_CPUS_PER_TASK} GPUs/node=${FFNO_FSDP_GPUS_PER_NODE}"
else
  echo "Layout: nodes=${SLURM_NNODES} Julia ranks/node=${tasks_per_node} threads/rank=${SLURM_CPUS_PER_TASK}; no FFNO service (CPUs only)"
fi
segment=0
while true; do
  echo "Segment ${segment}: code $(git -C "${FFNO_PACKAGE_DIR}" rev-parse HEAD 2>/dev/null || echo unknown)"
  srun --kill-on-bad-exit=1 ${srun_options[@]+"${srun_options[@]}"} --gres=none \
    --nodes="${SLURM_NNODES}" --ntasks="${SLURM_NTASKS}" \
    --ntasks-per-node="${tasks_per_node}" \
    --cpu-bind=cores --cpus-per-task="${SLURM_CPUS_PER_TASK}" \
    env CUDA_VISIBLE_DEVICES=-1 FFNO_THREADS_PER_RANK="${SLURM_CPUS_PER_TASK}" \
    "${FFNO_JULIA}" --project="${JULIA_PROJECT}" --startup-file=no \
      --threads="${SLURM_CPUS_PER_TASK}" \
      "${FFNO_PACKAGE_DIR}/scripts/invert.jl" "${invert_arguments[@]}" "${config_file}" ${factory_arguments[@]+"${factory_arguments[@]}"}
  [[ -f "${FFNO_RESTART_FILE}" ]] || break
  rm -f -- "${FFNO_RESTART_FILE}"
  segment=$((segment + 1))
  checkpoint=$("${FFNO_JULIA}" --startup-file=no -e 'import TOML
  print(get(get(TOML.parsefile(ARGS[1]),"solver",Dict()),"checkpoint_path",""))' "${config_file}")
  [[ -r "${checkpoint}" ]] || { echo "Restart requested but the solver checkpoint is missing: '${checkpoint}'" >&2; exit 2; }
  mkdir -p "${FFNOML_RUN_DIR}/restart"
  export FFNO_INITIAL_CONTROLS_CHECKPOINT=${FFNOML_RUN_DIR}/restart/inversion_${SLURM_JOB_ID}_segment${segment}.checkpoint
  cp -p -- "${checkpoint}" "${FFNO_INITIAL_CONTROLS_CHECKPOINT}"
  echo "Restart requested: segment ${segment} starts from ${FFNO_INITIAL_CONTROLS_CHECKPOINT}"
  export FFNO_GPU_DIAGNOSTICS_DIR=${FFNO_GPU_DIAGNOSTICS_DIR%/segment*}/segment${segment}
  mkdir -p "${FFNO_GPU_DIAGNOSTICS_DIR}"
  # the checked-out code may change the project and its Manifest: prepare and precompile it again before the ranks start
  "${initializer}"
done
