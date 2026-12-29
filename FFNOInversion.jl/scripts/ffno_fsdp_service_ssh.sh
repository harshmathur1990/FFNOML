#!/bin/bash
# FFNO FSDP service (forward, JVP and VJP) on the GPUs of another host, started over ssh: MPI ranks on CPU nodes,
# GPUs on FFNO_FSDP_SERVICE_HOST, which rank 0 also connects to. Pass it as FFNO_FSDP_LAUNCHER; the service binds a free
# port there and reports it (or FFNO_FSDP_SERVICE_PORT, free on that host). The manifest (in the diagnostics directory) and
# the checkpoints must be on a file system both hosts see. CUDA_VISIBLE_DEVICES, FFNO_FSDP_PYTHON, FFNO_FSDP_NPROC,
# FFNO_FSDP_MASTER_PORT, FFNO_FSDP_DEVICE and the service's settings (FFNO_FSDP_PRECISION, FFNO_FSDP_RELEASE_CACHE,
# FFNO_FSDP_UNCHECKPOINTED_BLOCKS, FFNO_FSDP_CPU_MEMORY_GB, FFNO_FSDP_PASS_COPIES, the FFNO_FSDP_* diagnostics, timeout and
# core-dump settings, FFNO_SERVICE_MODE, FFNO_SERVICE_P2P_BATCH, FFNO_SERVICE_COPY_THREADS, FFNO_LINEARISATION(_LOG) and
# FFNO_BATCHED_*) are passed on; FFNO_FSDP_REMOTE_SETUP is run there first (e.g. "module load cuda").
set -o errexit
set -o nounset
set -o pipefail

manifest=$(realpath "${1:?usage: ffno_fsdp_service_ssh.sh MANIFEST.toml}")
host=${FFNO_FSDP_SERVICE_HOST:?set FFNO_FSDP_SERVICE_HOST to the GPU host}
here=$(cd -P -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exports=""
for name in CUDA_VISIBLE_DEVICES FFNO_FSDP_PYTHON FFNO_FSDP_NPROC FFNO_FSDP_MASTER_PORT FFNO_FSDP_PRECISION \
        FFNO_FSDP_RELEASE_CACHE FFNO_FSDP_UNCHECKPOINTED_BLOCKS FFNO_FSDP_DEVICE FFNO_FSDP_CPU_MEMORY_GB FFNO_FSDP_PASS_COPIES \
        FFNO_FSDP_DIAGNOSTICS FFNO_FSDP_RANK_DIAGNOSTICS_DIR FFNO_FSDP_TRACEBACK_INTERVAL FFNO_FSDP_CORE_DUMPS \
        FFNO_FSDP_COMMAND_TIMEOUT_SECONDS FFNO_SERVICE_MODE FFNO_SERVICE_P2P_BATCH FFNO_SERVICE_COPY_THREADS \
        FFNO_LINEARISATION FFNO_LINEARISATION_LOG $(compgen -e | grep '^FFNO_BATCHED_' || true); do
    [ -n "${!name+x}" ] && exports+="export ${name}=$(printf %q "${!name}"); "
done
command="${FFNO_FSDP_REMOTE_SETUP:-true}; ${exports}exec $(printf %q "${here}/ffno_fsdp_service_local.sh") $(printf %q "${manifest}")"
echo "Starting the FFNO FSDP service on ${host} over ssh"
# -tt: when this ssh is killed (the client gave up), the remote service gets SIGHUP instead of being left running.
exec ssh -tt -o BatchMode=yes "${host}" "bash -lc $(printf %q "${command}")"
