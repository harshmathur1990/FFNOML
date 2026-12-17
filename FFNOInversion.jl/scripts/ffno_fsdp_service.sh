#!/bin/bash
# Persistent multi-node torchrun/FSDP service launched only by Julia MPI rank 0, inside a Slurm allocation: one
# torchrun per node on --gpus-per-node GPUs, NCCL between them. FFNO_FSDP_PYTHON is a Python with CUDA torch,
# FFNO_FSDP_SRUN_ARGS extra options for the service's srun step (e.g. --network=no_vni on HPE Slingshot).

set -o errexit
set -o nounset
set -o pipefail

# -P: the physical directory. Julia reaches this script through a run's julia-environment/scripts link, and a logical
# ../.. there is the run directory (job 3399338)
repository=$(cd -P -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)        # FFNOML: the ffno package
service_script="${repository}/ffno/service/fsdp_service.py"
if [[ "${1:-}" == --check ]]; then        # the submission preflight: the service script this launcher would run
    [[ -f "${service_script}" ]] || { echo "FFNO service script not found: ${service_script}" >&2; exit 2; }
    echo "${service_script}"
    exit 0
fi

manifest=${1:?usage: ffno_fsdp_service.sh MANIFEST.toml | --check}
: "${SLURM_JOB_ID:?must run inside a Slurm allocation}"
: "${SLURM_NNODES:?SLURM_NNODES is not set}"
: "${SLURM_JOB_NODELIST:?SLURM_JOB_NODELIST is not set}"

# GPUs per node: explicit setting, else the allocation's --gpus-per-node (Slurm may write it as type:count)
allocated_gpus=${SLURM_GPUS_PER_NODE:-}
gpus_per_node=${FFNO_FSDP_GPUS_PER_NODE:-${FFNO_FSDP_GPUS_PER_NODE:-${allocated_gpus##*:}}}
[[ "${gpus_per_node}" =~ ^[1-9][0-9]*$ ]] || {
    echo "GPUs per node unknown: set FFNO_FSDP_GPUS_PER_NODE or submit with --gpus-per-node (got '${gpus_per_node}')" >&2
    exit 2
}
cpus_per_node=${FFNO_FSDP_CPUS_PER_NODE:-${FFNO_FSDP_CPUS_PER_NODE:-8}}
python_executable=${FFNO_FSDP_PYTHON:-${FFNO_FSDP_PYTHON:-python3}}
master_addr=$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | head -n 1)
master_port=$((26000 + SLURM_JOB_ID % 20000))
rendezvous_id="${SLURM_JOB_ID}-ffno-fsdp-service"
read -r -a srun_extra <<< "${FFNO_FSDP_SRUN_ARGS:-}"
manifest=$(realpath "${manifest}")

echo "Launching persistent FFNO FSDP service nodes=${SLURM_NNODES} gpus_per_node=${gpus_per_node}"
exec srun --overlap --exact --kill-on-bad-exit=1 --mpi=none ${srun_extra[@]+"${srun_extra[@]}"} --cpu-bind=none \
    --nodes="${SLURM_NNODES}" --ntasks="${SLURM_NNODES}" --ntasks-per-node=1 \
    --gpus-per-node="${gpus_per_node}" --cpus-per-task="${cpus_per_node}" \
    env FFNO_FSDP_SERVICE_SCRIPT="${service_script}" \
        PYTHONPATH="${repository}${PYTHONPATH:+:${PYTHONPATH}}" \
        FFNO_FSDP_SERVICE_MANIFEST="${manifest}" \
        FFNO_FSDP_MASTER_ADDR="${master_addr}" \
        FFNO_FSDP_MASTER_PORT="${master_port}" \
        FFNO_FSDP_RENDEZVOUS_ID="${rendezvous_id}" \
        FFNO_FSDP_NPROC_PER_NODE="${gpus_per_node}" \
        FFNO_FSDP_SERVICE_PYTHON="${python_executable}" \
    bash -c '
        # A nested overlapping srun is not guaranteed to assign SLURM_PROCID=0
        # to the first host in SLURM_JOB_NODELIST.  The Julia client advertises
        # that first host, so derive torchrun node_rank from the hostname order
        # instead of the nested step task order. Static rendezvous below is
        # essential: c10d rendezvous ignores --node_rank and can place the TCP
        # listener on a different host from the one advertised to Julia.
        current_host=$(hostname -s)
        node_rank=""
        index=0
        while IFS= read -r candidate; do
            if [[ "${candidate}" == "${current_host}" ]]; then
                node_rank=${index}
                break
            fi
            index=$((index + 1))
        done < <(scontrol show hostnames "${SLURM_JOB_NODELIST}")
        if [[ -z "${node_rank}" ]]; then
            echo "could not map host ${current_host} into ${SLURM_JOB_NODELIST}" >&2
            exit 2
        fi
        echo "FSDP service torchrun worker: host=${current_host} node_rank=${node_rank} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
        # FFNO_FSDP_DIAGNOSTICS>0 also gives every rank its own stdout/stderr
        # files (tee keeps the merged service log), next to the manifest.
        rank_logs=()
        if [[ "${FFNO_FSDP_DIAGNOSTICS:-0}" != "0" ]]; then
            rank_log_dir="$(dirname "${FFNO_FSDP_SERVICE_MANIFEST}")/torchrun-${SLURM_JOB_ID}/node${node_rank}"
            mkdir -p "${rank_log_dir}"
            rank_logs=(--log-dir "${rank_log_dir}" --redirects 3 --tee 3)
        fi
        # FFNO_NSYS=1: Nsight Systems (nsys on PATH, or FFNO_NSYS_BIN) around node 0 torchrun and its GPU ranks,
        # recording only between the cudaProfilerStart and Stop of ffno/service/fsdp_profile.py. The report is
        # written when the service ends, next to the manifest.
        profiler=()
        if [[ "${FFNO_NSYS:-0}" != "0" && "${node_rank}" == 0 ]]; then
            nsys_dir="$(dirname "${FFNO_FSDP_SERVICE_MANIFEST}")/nsys-${SLURM_JOB_ID}"
            mkdir -p "${nsys_dir}"
            profiler=("${FFNO_NSYS_BIN:-nsys}" profile --trace=cuda,nvtx --sample=none --cpuctxsw=none
                --capture-range=cudaProfilerApi --capture-range-end=stop --force-overwrite=true
                --output="${nsys_dir}/node0")
        fi
        exec ${profiler[@]+"${profiler[@]}"} "${FFNO_FSDP_SERVICE_PYTHON}" -m torch.distributed.run \
        ${rank_logs[@]+"${rank_logs[@]}"} \
        --nnodes="${SLURM_NNODES}" \
        --nproc_per_node="${FFNO_FSDP_NPROC_PER_NODE}" \
        --node_rank="${node_rank}" \
        --rdzv_id="${FFNO_FSDP_RENDEZVOUS_ID}" \
        --rdzv_backend=static \
        --rdzv_endpoint="${FFNO_FSDP_MASTER_ADDR}:${FFNO_FSDP_MASTER_PORT}" \
        "${FFNO_FSDP_SERVICE_SCRIPT}" "${FFNO_FSDP_SERVICE_MANIFEST}"'
