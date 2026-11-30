#!/bin/bash
# Every MPI rank loads the CPU environment on its own worker.
set -eo pipefail
julia=$1
project=$2
threads=$3
config=$4
factory=$5
shift 5
source "${FFNO_CPU_SETUP:-${HOME}/loadgcc.sh}" >/dev/null 2>&1
set -u
export CXX=g++ OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cd "${project}"
printf 'Inversion worker: host=%s rank=%s threads=%s\n' "$(hostname)" "${PMI_RANK:-unknown}" "${threads}"
exec "${julia}" --project="${project}" --threads="${threads}" "${project}/scripts/invert.jl" "$@" "${config}" "${factory}"
