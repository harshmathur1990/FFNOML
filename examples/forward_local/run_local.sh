#!/bin/bash
# Forward synthesis on one machine: one Julia process and the batched FFNO service, on the GPUs if there are any, else on the
# CPU. Run it from anywhere: bash run_local.sh   (or nohup bash run_local.sh > run.log 2>&1 &)

# ---- edit for your machine ----------------------------------------------------------------------------------------
REPO=/path/to/FFNOML                                # the checkout
JULIA=julia
export FFNO_FSDP_PYTHON=python3                     # a Python with torch (CUDA torch for GPUs)
CONFIG=forward.toml
THREADS=${THREADS:-8}                               # Julia threads
# export CUDA_VISIBLE_DEVICES=0,1                   # the GPUs to use
# export FFNO_BATCHED_DEVICES=cpu                   # force the CPU
# --------------------------------------------------------------------------------------------------------------------

set -o errexit -o nounset -o pipefail
export FFNOML_RUN_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "${FFNOML_RUN_DIR}"
mkdir -p outputs diagnostics
package=${REPO}/FFNOInversion.jl

export FFNO_FSDP_LAUNCHER=${package}/scripts/ffno_batched_service_local.sh
export FFNO_GPU_CONTROL_HOST=127.0.0.1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export FFNO_THREADS_PER_RANK=${THREADS}
# No GPU: the service runs on the CPU, with as many threads as Julia
if [[ -z "${FFNO_BATCHED_DEVICES:-}" ]] && ! "${FFNO_FSDP_PYTHON}" -c 'import sys, torch; sys.exit(not torch.cuda.is_available())'; then
    export FFNO_BATCHED_DEVICES=cpu
fi
[[ "${FFNO_BATCHED_DEVICES:-}" == cpu ]] && export FFNO_BATCHED_CPU_THREADS=${FFNO_BATCHED_CPU_THREADS:-${THREADS}}

library=inputs/wittmann/libwitt_ffno.so
[[ -f "${library}" ]] || "${JULIA}" --project="${package}" --startup-file=no \
    "${package}/scripts/build_wittmann_backend.jl" "${library}"

exec "${JULIA}" --project="${package}" --startup-file=no --threads="${THREADS}" \
    "${package}/scripts/invert.jl" "${CONFIG}" model_factory.jl
