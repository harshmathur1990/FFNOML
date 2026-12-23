#!/bin/bash
# Persistent FFNO service on this host, without Slurm. Pass it to launch_fsdp_service as `launcher`; the Julia client sets
# FFNO_FSDP_LAUNCHER for ffno_population_tangents.jl. Set FFNO_FSDP_PYTHON to a Python with torch.
#
# FFNO_FSDP_NPROC=1 (the default): one process with every visible GPU (CUDA_VISIBLE_DEVICES picks them), which runs a
# request resident on one GPU when it fits and otherwise streams it from host RAM through all of them. FFNO_FSDP_NPROC=N:
# torchrun with N ranks, one GPU each, holding x-slabs of the map. FFNO_FSDP_DEVICE=cpu runs on the CPU. See
# ../../ffno/service/service_model.py for FFNO_SERVICE_MODE and the FFNO_BATCHED_* streaming options.

set -o errexit
set -o nounset
set -o pipefail

manifest=$(realpath "${1:?usage: ffno_fsdp_service_local.sh MANIFEST.toml}")
repository=$(cd -P -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)        # FFNOML: the ffno package
python=${FFNO_FSDP_PYTHON:-python3}
nproc=${FFNO_FSDP_NPROC:-1}
port=${FFNO_FSDP_MASTER_PORT:-$((29500 + $$ % 1000))}
cd "${repository}"
export PYTHONPATH="${repository}${PYTHONPATH:+:${PYTHONPATH}}"
if [[ "${nproc}" == 1 ]]; then
    echo "Launching the FFNO service on $(hostname): one process, CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-all}"
    exec "${python}" "${repository}/ffno/service/fsdp_service.py" "${manifest}"
fi
echo "Launching the FFNO service on $(hostname): ${nproc} ranks"
exec "${python}" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node="${nproc}" \
    --master_port="${port}" "${repository}/ffno/service/fsdp_service.py" "${manifest}"
