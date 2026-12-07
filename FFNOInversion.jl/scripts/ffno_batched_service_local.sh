#!/bin/bash
# Batched FFNO forward/JVP/VJP service on this host, without Slurm: pass it as FFNO_FSDP_LAUNCHER.
# One process and no torchrun. CUDA_VISIBLE_DEVICES picks the GPUs and FFNO_FSDP_PYTHON a Python with CUDA torch; see
# ../../ffno/service/batched_service.py for the options.
set -o errexit
set -o nounset
set -o pipefail

manifest=$(realpath "${1:?usage: ffno_batched_service_local.sh MANIFEST.toml}")
repository=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
python=${FFNO_FSDP_PYTHON:-python3}
echo "Launching batched FFNO service on $(hostname), CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-all}"
# GPU-service CPU pools are independent of the Julia worker threads.
export OMP_NUM_THREADS="${FFNO_BATCHED_CPU_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${FFNO_BATCHED_CPU_THREADS:-1}"
export MKL_NUM_THREADS="${FFNO_BATCHED_CPU_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${FFNO_BATCHED_CPU_THREADS:-1}"
cd "${repository}"
export PYTHONPATH="${repository}${PYTHONPATH:+:${PYTHONPATH}}"        # the ffno package
exec "${python}" "${repository}/ffno/service/batched_service.py" "${manifest}"
