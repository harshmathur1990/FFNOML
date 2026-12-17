#!/bin/bash
# One CPU rank of the FFNO service (started by torchrun from ffno_fsdp_service_cpu_hosts.sh): on a host with as many NUMA
# domains as ranks, bound to domain LOCAL_RANK, its memory preferably there, with one thread per physical core of it.
set -o errexit
set -o nounset
set -o pipefail

domains=$(numactl --hardware | awk '/^available:/ {print $2}')
cores=$(lscpu -p=core,socket | grep -v '^#' | sort -u | wc -l)
if [[ "${LOCAL_WORLD_SIZE}" == "${domains}" ]]; then
    export OMP_NUM_THREADS=${FFNO_FSDP_CPU_THREADS:-$((cores / domains))}
    exec numactl --cpunodebind="${LOCAL_RANK}" --preferred="${LOCAL_RANK}" "$@"
fi
export OMP_NUM_THREADS=${FFNO_FSDP_CPU_THREADS:-$((cores / LOCAL_WORLD_SIZE))}
exec "$@"
