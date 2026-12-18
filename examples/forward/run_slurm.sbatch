#!/bin/bash
# Forward synthesis on a Slurm cluster with NVIDIA GPUs: Julia MPI ranks on the CPUs, the FFNO population service (FSDP over
# NCCL) on the GPUs of the same allocation. Submit from the run directory: sbatch run_slurm.sbatch
#SBATCH --job-name=ffno-forward
#SBATCH --nodes=1
#SBATCH --ntasks=2                 # Julia MPI ranks: x slabs of at least 2 columns, so at most 10 on 21 columns
#SBATCH --ntasks-per-node=2
#SBATCH --cpus-per-task=16         # Julia threads per rank
#SBATCH --gpus-per-node=2          # FSDP service GPUs, at least 2 in all
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err
##SBATCH --account=YOUR_ACCOUNT
##SBATCH --partition=YOUR_GPU_PARTITION

# ---- edit for your cluster ----------------------------------------------------------------------------------------
# module load ...                                  # MPI, CUDA, a C++ compiler
REPO=/path/to/FFNOML                                # the checkout
JULIA=julia
export FFNO_FSDP_PYTHON=python3                     # a Python with CUDA torch
CONFIG=forward.toml
# export FFNO_FSDP_SRUN_ARGS="--network=no_vni"     # extra options of the service's srun step (e.g. HPE Slingshot)
# export FFNO_FSDP_PRECISION=bf16                   # forward runs only, GPUs with native bfloat16
# --------------------------------------------------------------------------------------------------------------------

set -o errexit -o nounset -o pipefail
export FFNOML_RUN_DIR=${SLURM_SUBMIT_DIR}
cd "${FFNOML_RUN_DIR}"
mkdir -p outputs diagnostics
export FFNO_GPU_DIAGNOSTICS_DIR=${FFNOML_RUN_DIR}/diagnostics/slurm-${SLURM_JOB_ID}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
package=${REPO}/FFNOInversion.jl

# The EOS library, built on the node type that loads it
library=inputs/wittmann/libwitt_ffno.so
[[ -f "${library}" ]] || "${JULIA}" --project="${package}" --startup-file=no \
    "${package}/scripts/build_wittmann_backend.jl" "${library}"

# Stop before the time limit with the checkpoint and outputs written; resubmit to continue (resume = "if_present")
end=$(squeue --noheader --jobs="${SLURM_JOB_ID}" --format=%e 2>/dev/null || true)
FFNO_JOB_END_EPOCH=$(date --date="${end}" +%s 2>/dev/null || true)
[[ -n "${FFNO_JOB_END_EPOCH}" ]] && export FFNO_JOB_END_EPOCH

# The Julia ranks see no GPU; rank 0 starts the service on every node's GPUs (FFNOInversion.jl/scripts/ffno_fsdp_service.sh).
# Add --mpi=pmix (or what your cluster uses) if srun needs it for MPI.
srun --kill-on-bad-exit=1 --gres=none --cpus-per-task="${SLURM_CPUS_PER_TASK}" \
    env CUDA_VISIBLE_DEVICES=-1 FFNO_THREADS_PER_RANK="${SLURM_CPUS_PER_TASK}" \
    "${JULIA}" --project="${package}" --startup-file=no --threads="${SLURM_CPUS_PER_TASK}" \
    "${package}/scripts/invert.jl" "${CONFIG}" model_factory.jl
