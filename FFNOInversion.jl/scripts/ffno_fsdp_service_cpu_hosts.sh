#!/bin/bash
# FFNO service (forward, JVP and VJP) on the CPUs of several hosts, FSDP over gloo (FFNO_FSDP_DEVICE=cpu): their RAM holds
# the x slabs of a cube too large for the GPUs at hand. Pass it as FFNO_FSDP_LAUNCHER. torchrun runs on every host of
# FFNO_FSDP_CPU_HOSTS (comma-separated, reached by ssh; the first holds service rank 0, which Julia rank 0 connects to),
# FFNO_FSDP_NPROC_PER_NODE ranks each (default 8, one per NUMA domain; ffno_fsdp_cpu_rank.sh binds them). Collectives use
# the network interface FFNO_FSDP_IFACE (required, e.g. an InfiniBand interface). FFNO_FSDP_PYTHON, FFNO_FSDP_PRECISION,
# FFNO_FSDP_CPU_THREADS, FFNO_FSDP_CPU_MEMORY_GB (the working memory a rank may size its passes by), FFNO_FSDP_RELEASE_CACHE,
# FFNO_FSDP_UNCHECKPOINTED_BLOCKS, FFNO_FSDP_PASS_COPIES, the FFNO_FSDP_* diagnostics, timeout and core-dump settings,
# FFNO_SERVICE_MODE, FFNO_SERVICE_P2P_BATCH, FFNO_SERVICE_COPY_THREADS, FFNO_LINEARISATION(_LOG), FFNO_BATCHED_* and
# FFNO_FSDP_REMOTE_SETUP (run first on every host) are passed on. The manifest and
# checkpoints must be on a file system every host sees.
set -o errexit
set -o nounset
set -o pipefail

manifest=$(realpath "${1:?usage: ffno_fsdp_service_cpu_hosts.sh MANIFEST.toml}")
IFS=, read -r -a hosts <<< "${FFNO_FSDP_CPU_HOSTS:?set FFNO_FSDP_CPU_HOSTS to the service hosts}"
here=$(cd -P -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repository=$(cd -- "${here}/../.." && pwd)        # FFNOML: the ffno package
python=${FFNO_FSDP_PYTHON:-python3}
setup=${FFNO_FSDP_REMOTE_SETUP:-true}
nproc=${FFNO_FSDP_NPROC_PER_NODE:-8}
iface=${FFNO_FSDP_IFACE:?set FFNO_FSDP_IFACE to the network interface the hosts share}
port=${FFNO_FSDP_MASTER_PORT:-$((29500 + $$ % 1000))}
master=$(ssh -o BatchMode=yes "${hosts[0]}" "ip -4 -br addr show ${iface}" | awk '{print $3}' | cut -d/ -f1)
[[ -n "${master}" ]] || { echo "no ${iface} address on ${hosts[0]}" >&2; exit 2; }
exports="export FFNO_FSDP_DEVICE=cpu GLOO_SOCKET_IFNAME=$(printf %q "${iface}") PYTHONPATH=$(printf %q "${repository}"); "
for name in FFNO_FSDP_PRECISION FFNO_FSDP_CPU_THREADS FFNO_FSDP_CPU_MEMORY_GB FFNO_FSDP_DIAGNOSTICS \
        FFNO_FSDP_RELEASE_CACHE FFNO_FSDP_PASS_COPIES FFNO_FSDP_RANK_DIAGNOSTICS_DIR FFNO_FSDP_TRACEBACK_INTERVAL \
        FFNO_FSDP_CORE_DUMPS FFNO_FSDP_COMMAND_TIMEOUT_SECONDS FFNO_SERVICE_COPY_THREADS \
        FFNO_FSDP_UNCHECKPOINTED_BLOCKS FFNO_SERVICE_MODE FFNO_SERVICE_P2P_BATCH FFNO_LINEARISATION FFNO_LINEARISATION_LOG $(compgen -e | grep '^FFNO_BATCHED_' || true); do
    [ -n "${!name+x}" ] && exports+="export ${name}=$(printf %q "${!name}"); "
done
echo "Launching the CPU FFNO service: ${#hosts[@]} hosts (${FFNO_FSDP_CPU_HOSTS}) x ${nproc} ranks, gloo over ${iface}, rank 0 on ${hosts[0]}"
pids=()
trap 'kill "${pids[@]}" 2>/dev/null || true' EXIT
for node_rank in "${!hosts[@]}"; do
    command="${setup}; ${exports}cd $(printf %q "${repository}"); exec $(printf %q "${python}") -m torch.distributed.run \
--nnodes=${#hosts[@]} --nproc_per_node=${nproc} --node_rank=${node_rank} --rdzv_backend=static \
--rdzv_endpoint=${master}:${port} --no-python bash $(printf %q "${here}/ffno_fsdp_cpu_rank.sh") \
$(printf %q "${python}") $(printf %q "${repository}/ffno/service/fsdp_service.py") $(printf %q "${manifest}")"
    # -tt: when this ssh is killed (the client gave up), the remote ranks get SIGHUP instead of being left running.
    ssh -tt -o BatchMode=yes "${hosts[node_rank]}" "bash -lc $(printf %q "${command}")" &
    pids+=($!)
done
# the service ends when any host's torchrun does; the trap stops the others
set +o errexit
wait -n "${pids[@]}"
status=$?
exit "${status}"
