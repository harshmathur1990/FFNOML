#!/bin/bash
# The Python pipeline on the GPUs of a Slurm job: one torchrun per node, one rank per GPU (FSDP over NCCL).
# Submit from the run directory, with the pipeline's arguments:
#   sbatch [OPTIONS] $REPO/scripts/run_pipeline.sbatch --train
#   sbatch [OPTIONS] $REPO/scripts/run_pipeline.sbatch --fsdppredict --predname NAME
# FFNOML_RUN_DIR defaults to the submission directory. FFNO_SITE_ENV names a site file
# (FFNOInversion.jl/scripts/site_environment.example.sh), sourced with FFNO_SITE_CONTEXT=job: modules, FFNO_FSDP_PYTHON
# (a Python with CUDA torch), NCCL settings.
#SBATCH --job-name=ffno-pipeline
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --time=1-00:00:00
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err

set -o errexit
set -o nounset
set -o pipefail

(($#)) || { echo "usage: sbatch run_pipeline.sbatch PIPELINE_ARGUMENTS (e.g. --train)" >&2; exit 2; }
if [[ -n "${FFNO_SITE_ENV:-}" ]]; then
  export FFNO_SITE_CONTEXT=job
  source "${FFNO_SITE_ENV}"
fi
repository=${FFNOML_REPO_DIR:-$(cd -- "${SLURM_SUBMIT_DIR}" && git rev-parse --show-toplevel 2>/dev/null || true)}
[[ -n "${repository}" && -f "${repository}/ffno/pipeline.py" ]] || {
  echo "Set FFNOML_REPO_DIR to the FFNOML checkout" >&2
  exit 2
}
export FFNOML_RUN_DIR=${FFNOML_RUN_DIR:-${SLURM_SUBMIT_DIR}}
mkdir -p "${FFNOML_RUN_DIR}/IO" "${FFNOML_RUN_DIR}/training_FFNO3D_zscale_expand_lognlte"
export PYTHONPATH="${repository}${PYTHONPATH:+:${PYTHONPATH}}"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
python=${FFNO_FSDP_PYTHON:-python3}
gpus=${SLURM_GPUS_ON_NODE:-${SLURM_GPUS_PER_NODE##*:}}
master=$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | head -n 1)
port=$((29500 + SLURM_JOB_ID % 1000))

echo "Repository: ${repository}"
echo "Run dir: ${FFNOML_RUN_DIR}"
echo "Nodes: ${SLURM_NNODES} (${SLURM_JOB_NODELIST}), GPUs per node: ${gpus}, rendezvous ${master}:${port}"
echo "Pipeline: $*"
cd "${repository}"
# torchrun's c10d rendezvous assigns the node ranks
srun --ntasks="${SLURM_NNODES}" --ntasks-per-node=1 \
  "${python}" -m torch.distributed.run \
    --nnodes="${SLURM_NNODES}" --nproc_per_node="${gpus}" \
    --rdzv_id="${SLURM_JOB_ID}" --rdzv_backend=c10d --rdzv_endpoint="${master}:${port}" \
    -m ffno.pipeline "$@" \
  2>&1 | tee "${FFNOML_RUN_DIR}/output-${SLURM_JOB_ID}.txt"
