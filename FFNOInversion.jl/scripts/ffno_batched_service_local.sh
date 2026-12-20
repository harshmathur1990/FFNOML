#!/bin/bash
# The FFNO service on this host as one process with every visible GPU (ffno_fsdp_service_local.sh, FFNO_FSDP_NPROC=1),
# under the settings of the former batched service: FFNO_BATCHED_MODE (auto, full = resident, stream) and
# FFNO_BATCHED_DEVICES=cpu for the CPU.

set -o errexit
set -o nounset
set -o pipefail

case "${FFNO_BATCHED_MODE:-}" in
    full) export FFNO_SERVICE_MODE=resident ;;
    auto|stream) export FFNO_SERVICE_MODE=${FFNO_BATCHED_MODE} ;;
esac
[[ "${FFNO_BATCHED_DEVICES:-}" == cpu ]] && export FFNO_FSDP_DEVICE=cpu
export FFNO_FSDP_NPROC=1
exec "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/ffno_fsdp_service_local.sh" "$@"
