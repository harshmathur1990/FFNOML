#!/bin/bash
#SBATCH --job-name=ffno-invert
#SBATCH --partition=accel
#SBATCH --account=nn2834k
#SBATCH --nodes=8
#SBATCH --ntasks=16
#SBATCH --ntasks-per-node=2
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=128
#SBATCH --mem-per-gpu=40G
#SBATCH --network=job_vni
#SBATCH --time=1-00:00:00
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

runtime_environment=${FFNO_RUNTIME_ENV_FILE:-${FFNOML_RUN_DIR}/olivia_runtime_environment.sh}
[[ -r "${runtime_environment}" ]] || {
  echo "Cannot read accelerator runtime environment: ${runtime_environment}" >&2
  exit 2
}
source "${runtime_environment}"
# The submitted checkout is authoritative. Never trust a stale OLIVIA_REPO_DIR
# inherited from the login shell or hard-coded in a copied runtime file.
export OLIVIA_REPO_DIR=${submitted_repository}
echo "Submitted repository: ${OLIVIA_REPO_DIR}"

module --quiet reset
environment_script=${OLIVIA_ENV_SCRIPT:-/cluster/home/harshm/loadnvidiampi.sh}
[[ -r "${environment_script}" ]] || {
  echo "Cannot read Olivia GPU environment script: ${environment_script}" >&2
  exit 2
}
source "${environment_script}"

# Initialize the accelerator-native Julia runtime before creating outputs or
# starting any application work. Login-node validation has already completed.
julia_candidate=${OLIVIA_JULIA:-julia}
OLIVIA_JULIA=$(command -v "${julia_candidate}") || {
  echo "Cannot resolve Julia executable: ${julia_candidate}" >&2
  exit 2
}
export OLIVIA_JULIA
export JULIA_PROJECT=${OLIVIA_JULIA_PROJECT:-${FFNOML_RUN_DIR}/julia-environment}
export JULIA_DEPOT_PATH=${OLIVIA_JULIA_DEPOT:-${JULIA_DEPOT_PATH:-/cluster/projects/nn2834k/harshm/julia-depot-prod}}

initializer=${OLIVIA_REPO_DIR}/scripts/initialize_olivia_environment.sh
[[ -x "${initializer}" ]] || {
  echo "Cannot execute accelerator runtime initializer: ${initializer}" >&2
  exit 2
}
"${initializer}"

mkdir -p "${FFNOML_RUN_DIR}/outputs" "${FFNOML_RUN_DIR}/diagnostics"
export FFNO_GPU_DIAGNOSTICS_DIR=${FFNO_GPU_DIAGNOSTICS_DIR:-${FFNOML_RUN_DIR}/diagnostics/slurm-${SLURM_JOB_ID}}
export TMPDIR=${FFNO_INVERSION_TMPDIR:-${FFNOML_RUN_DIR}/tmp/slurm-${SLURM_JOB_ID}}
mkdir -p "${FFNO_GPU_DIAGNOSTICS_DIR}" "${TMPDIR}"

config_file=${FFNO_INVERSION_CONFIG:-${FFNOML_RUN_DIR}/inversion.toml}
factory_file=${FFNO_INVERSION_FACTORY:-${FFNOML_RUN_DIR}/model_factory.jl}
[[ -r "${config_file}" ]] || { echo "Missing inversion config: ${config_file}" >&2; exit 2; }
[[ -r "${factory_file}" ]] || { echo "Missing model factory: ${factory_file}" >&2; exit 2; }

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

python_candidate=${OLIVIA_PYTHON:-python3}
OLIVIA_PYTHON=$(command -v "${python_candidate}") || {
  echo "Cannot resolve Python executable: ${python_candidate}" >&2
  exit 2
}
export OLIVIA_PYTHON
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
export CUDA_DEVICE_ORDER=${CUDA_DEVICE_ORDER:-PCI_BUS_ID}

# Olivia/Slingshot settings used by the validated MPI plus nested-NCCL path.
export HSA_FORCE_FINE_GRAIN_PCIE=${HSA_FORCE_FINE_GRAIN_PCIE:-1}
export FI_MR_CACHE_MONITOR=${FI_MR_CACHE_MONITOR:-userfaultfd}
export FI_CXI_DISABLE_HOST_REGISTER=${FI_CXI_DISABLE_HOST_REGISTER:-1}
export FI_CXI_DEFAULT_CQ_SIZE=${FI_CXI_DEFAULT_CQ_SIZE:-131072}
export FI_CXI_RDZV_PROTO=${FI_CXI_RDZV_PROTO:-alt_read}
export FI_CXI_RDZV_EAGER_SIZE=${FI_CXI_RDZV_EAGER_SIZE:-0}
export FI_CXI_RDZV_THRESHOLD=${FI_CXI_RDZV_THRESHOLD:-0}
export FI_CXI_RDZV_GET_MIN=${FI_CXI_RDZV_GET_MIN:-0}
export FI_CXI_DEFAULT_TX_SIZE=${FI_CXI_DEFAULT_TX_SIZE:-2048}
export NCCL_CROSS_NIC=${NCCL_CROSS_NIC:-1}
export FFNO_FSDP_SRUN_ARGS=${FFNO_FSDP_SRUN_ARGS:---network=no_vni}   # the FSDP service step on Slingshot
export NCCL_NET_GDR_LEVEL=${NCCL_NET_GDR_LEVEL:-PHB}
export NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME:-hsn0,hsn1,hsn2,hsn3}
export FI_CXI_RX_MATCH_MODE=${FI_CXI_RX_MATCH_MODE:-hybrid}
export NCCL_PROTO=${NCCL_PROTO:-^LL128}
export FI_PROVIDER=${FI_PROVIDER:-cxi}
export OMPI_MCA_pml=${OMPI_MCA_pml:-cm}
export OMPI_MCA_mtl=${OMPI_MCA_mtl:-ofi}
export OMPI_MCA_mtl_ofi_av=${OMPI_MCA_mtl_ofi_av:-table}

cd "${FFNOML_RUN_DIR}"
echo "Repository dir: ${OLIVIA_REPO_DIR}"
echo "Run dir: ${FFNOML_RUN_DIR}"
echo "Config: ${config_file}"
echo "Factory: ${factory_file}"

# The #SBATCH lines above are the default layout (8 nodes x 4 GPUs, two Julia
# ranks x 128 threads per node); sbatch options given to submit_olivia_inversion.sh
# replace them, e.g. --nodes=32 --ntasks=32 --ntasks-per-node=1 --gpus-per-node=1
# --cpus-per-task=64. The Julia ranks and the GPU service both follow the
# allocation. Julia runs force balance and synthesis on its threads; during
# FSDP calls it waits, so the overlapping GPU service uses host CPUs without
# competing with an active Julia kernel.
tasks_per_node=$((SLURM_NTASKS / SLURM_NNODES))
((tasks_per_node * SLURM_NNODES == SLURM_NTASKS)) || {
  echo "ntasks=${SLURM_NTASKS} is not a multiple of nodes=${SLURM_NNODES}" >&2
  exit 2
}
allocated_gpus=${SLURM_GPUS_PER_NODE:-}
export FFNO_FSDP_GPUS_PER_NODE=${FFNO_FSDP_GPUS_PER_NODE:-${allocated_gpus##*:}}
[[ "${FFNO_FSDP_GPUS_PER_NODE}" =~ ^[1-9][0-9]*$ ]] || {
  echo "GPUs per node unknown (SLURM_GPUS_PER_NODE='${SLURM_GPUS_PER_NODE:-}'); submit with --gpus-per-node" >&2
  exit 2
}
echo "Layout: nodes=${SLURM_NNODES} Julia ranks/node=${tasks_per_node} threads/rank=${SLURM_CPUS_PER_TASK} GPUs/node=${FFNO_FSDP_GPUS_PER_NODE}"
segment=0
while true; do
  echo "Segment ${segment}: code $(git -C "${OLIVIA_REPO_DIR}" rev-parse HEAD 2>/dev/null || echo unknown)"
  srun --kill-on-bad-exit=1 --mpi=pmix --gres=none \
    --nodes="${SLURM_NNODES}" --ntasks="${SLURM_NTASKS}" \
    --ntasks-per-node="${tasks_per_node}" \
    --cpu-bind=cores --cpus-per-task="${SLURM_CPUS_PER_TASK}" \
    env CUDA_VISIBLE_DEVICES=-1 FFNO_THREADS_PER_RANK="${SLURM_CPUS_PER_TASK}" \
    "${OLIVIA_JULIA}" --project="${JULIA_PROJECT}" --startup-file=no \
      --threads="${SLURM_CPUS_PER_TASK}" \
      "${OLIVIA_REPO_DIR}/scripts/invert.jl" "${invert_arguments[@]}" "${config_file}" "${factory_file}"
  [[ -f "${FFNO_RESTART_FILE}" ]] || break
  rm -f -- "${FFNO_RESTART_FILE}"
  segment=$((segment + 1))
  checkpoint=$("${OLIVIA_JULIA}" --startup-file=no -e 'import TOML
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
