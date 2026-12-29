#!/bin/bash
set -o errexit
set -o nounset
set -o pipefail

mode=${1:?usage: nested_gpu_step.sh success|failure|stall|vjp|ffno_vjp}
case "${mode}" in
    success) port_offset=1 ;;
    failure) port_offset=2 ;;
    stall) port_offset=3 ;;
    vjp) port_offset=4 ;;
    ffno_vjp) port_offset=5 ;;
    *) echo "unknown GPU probe mode: ${mode}" >&2; exit 2 ;;
esac

: "${SLURM_JOB_ID:?must run inside a Slurm allocation}"
: "${SLURM_NNODES:?SLURM_NNODES is not set}"
: "${FFNO_PACKAGE_DIR:?FFNO_PACKAGE_DIR is not set}"
: "${FFNO_RUNTIME_CASE_DIR:?FFNO_RUNTIME_CASE_DIR is not set}"

allocated_gpus=${SLURM_GPUS_PER_NODE:-}
gpus_per_node=${FFNO_FSDP_GPUS_PER_NODE:-${allocated_gpus##*:}}
[[ "${gpus_per_node}" =~ ^[1-9][0-9]*$ ]] || {
    echo "GPUs per node unknown: set FFNO_FSDP_GPUS_PER_NODE or submit with --gpus-per-node (got '${gpus_per_node}')" >&2
    exit 2
}
gpu_cpus_per_node=${FFNO_FSDP_CPUS_PER_NODE:-8}
python_executable=${FFNO_FSDP_PYTHON:-python3}
master_addr=$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | head -n 1)
master_port=$((22000 + SLURM_JOB_ID % 20000 + port_offset))
probe=${FFNO_PACKAGE_DIR}/test/runtime_gpu_collective_probe.py
read -r -a srun_extra <<< "${FFNO_FSDP_SRUN_ARGS:-}"      # as the service step (ffno_fsdp_service.sh)

export MASTER_ADDR=${master_addr}
export MASTER_PORT=${master_port}
export FFNO_GPU_PROBE_MODE=${mode}
export FFNO_GPU_PROBE_PATH=${probe}
export FFNO_FSDP_PYTHON=${python_executable}
export FFNO_FSDP_GPUS_PER_NODE=${gpus_per_node}
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_DEBUG=${NCCL_DEBUG:-INFO}

echo "nested_gpu_step mode=${mode} nodes=${SLURM_NNODES} gpus_per_node=${gpus_per_node} master=${MASTER_ADDR}:${MASTER_PORT}"

srun --overlap --exact --kill-on-bad-exit=1 --mpi=none ${srun_extra[@]+"${srun_extra[@]}"} --cpu-bind=none \
    --nodes="${SLURM_NNODES}" \
    --ntasks="${SLURM_NNODES}" \
    --ntasks-per-node=1 \
    --gpus-per-node="${gpus_per_node}" \
    --cpus-per-task="${gpu_cpus_per_node}" \
    bash -c '
        if [[ -z "${CUDA_VISIBLE_DEVICES:-}" || "${CUDA_VISIBLE_DEVICES}" == "-1" ]]; then
            echo "nested GPU step did not receive a Slurm GPU visibility mapping on $(hostname)" >&2
            exit 2
        fi
        echo "torchrun node worker: host=$(hostname) node_rank=${SLURM_PROCID} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
        exec "${FFNO_FSDP_PYTHON}" -m torch.distributed.run \
        --nnodes="${SLURM_NNODES}" \
        --nproc_per_node="${FFNO_FSDP_GPUS_PER_NODE}" \
        --node_rank="${SLURM_PROCID}" \
        --rdzv_id="${SLURM_JOB_ID}-${FFNO_GPU_PROBE_MODE}" \
        --rdzv_backend=c10d \
        --rdzv_endpoint="${MASTER_ADDR}:${MASTER_PORT}" \
        "${FFNO_GPU_PROBE_PATH}" "${FFNO_GPU_PROBE_MODE}"'
