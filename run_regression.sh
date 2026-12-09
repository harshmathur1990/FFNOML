#!/bin/bash
# The complete regression of this repository: every kind of test, each on a machine that can run it, in parallel.
# Run it before every commit, push, pull request or cluster submission. A change is tested only when every part passes.
#
#   part     what                                                                          where
#   julia    FFNOInversion.jl: Pkg.test(), the full Julia suite                            CPU host
#   mpi      FFNOInversion.jl/test/mpi_*_worker.jl on 1-4 ranks, compared across rank      CPU host
#            counts (camera views, HSEMHS columns, rank meshes, coordinates, spherical
#            views on 1-3 ranks and 1-8 threads, spherical inversions, analytic LM, GPU-control timeout)
#   python   the ffno package's tests (tests/, unittest): FSDP service, batched backend,   NVIDIA GPU host
#            derivatives, losses, EOS, bf16 on a GPU without native bf16
#   bf16     tests/test_bf16_model.py and tests/test_batched_backend.py on GPUs with       bf16 GPU host
#            native bf16 (ROCm)
#   runtime  FFNOInversion.jl/scripts/run_runtime_tests.sh: the cluster runtime tests      NVIDIA GPU host
#            (MPI ranks with GPU steps, gloo/NCCL control, FSDP service, phase 1-6
#            parity, memory layout, injected stalls and failures)
# The HSEMHS and WittBifrostEOS repositories have their own suites; run those when they change.
#
# usage: ./run_regression.sh OUTPUT_DIR [PART...]        (no PART: every part)
# Each part writes OUTPUT_DIR/<part>.log; the summary at the end lists PASS/FAIL per part, and the exit status is 0
# only when every requested part passed. The hosts and environments below are the defaults at ITA (UiO); override
# them with these variables:
#   REGRESSION_CPU_HOST   (hyades14)  REGRESSION_JULIA      (/tmp/julia-1.12.3/bin/julia)
#   REGRESSION_GPU_HOST   (eagle7)    REGRESSION_GPU_SETUP  (source ~/loadnvidia.sh)  REGRESSION_GPU_PYTHON (~/nvidiaenv/bin/python)
#   REGRESSION_PYTHON_GPUS (0,1)      REGRESSION_RUNTIME_GPUS (2,3)
#   REGRESSION_BF16_HOST  (eagle9)    REGRESSION_BF16_SETUP (source ~/loadamd.sh)     REGRESSION_BF16_PYTHON (~/amdenv/bin/python3.12)
#   REGRESSION_MODEL_RUN_DIR (a run directory whose training_FFNO3D_zscale_expand_lognlte/ holds the zaug H and Ca
#                             checkpoints)  REGRESSION_MODEL_ENV (the zaug experiment.env)
#   REGRESSION_REFERENCE_ATMOSPHERE (the Bifrost en024048_hion 385 snapshot: mesh, atm3d; the Muspel reference check)
#   REGRESSION_REFERENCE_PREDICTIONS (the model's predictions and syntheses of that snapshot)
set -o nounset -o pipefail

output=${1:?usage: run_regression.sh OUTPUT_DIR [PART...]}; shift
parts=("$@"); [[ ${#parts[@]} -eq 0 ]] && parts=(julia mpi python bf16 runtime)
repository=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
package=${repository}/FFNOInversion.jl
mkdir -p "${output}"; output=$(cd "${output}" && pwd)

cpu_host=${REGRESSION_CPU_HOST:-hyades14}; julia=${REGRESSION_JULIA:-/tmp/julia-1.12.3/bin/julia}
gpu_host=${REGRESSION_GPU_HOST:-eagle7}; gpu_setup=${REGRESSION_GPU_SETUP:-'source $HOME/loadnvidia.sh >/dev/null 2>&1'}
gpu_python=${REGRESSION_GPU_PYTHON:-'$HOME/nvidiaenv/bin/python'}
python_gpus=${REGRESSION_PYTHON_GPUS:-0,1}; runtime_gpus=${REGRESSION_RUNTIME_GPUS:-2,3}
bf16_host=${REGRESSION_BF16_HOST:-eagle9}; bf16_setup=${REGRESSION_BF16_SETUP:-'source $HOME/loadamd.sh >/dev/null 2>&1'}
bf16_python=${REGRESSION_BF16_PYTHON:-'$HOME/amdenv/bin/python3.12'}
models=/mn/stornext/d9/data/harshm/data/ffnoml/models/zaug
model_run=${REGRESSION_MODEL_RUN_DIR:-${models}/ffnoinversion/en024048_hion_385_inv_halpha}
model_env=${REGRESSION_MODEL_ENV:-${models}/H/experiment.env}
reference=${REGRESSION_REFERENCE_ATMOSPHERE:-/mn/stornext/d9/data/harshm/data/bifrost_data/en024048_hion/385}
predictions=${REGRESSION_REFERENCE_PREDICTIONS:-${models}/pipeline_predictions}

# run HOST COMMAND: the command in a login shell on HOST (the repository is on the shared file system); $HOME in
# the defaults above is the remote user's
run() { ssh -o BatchMode=yes "$1" "bash -lc $(printf %q "$2")"; }

part_julia() {
    run "${cpu_host}" "cd ${package} && JULIA_PKG_USE_CLI_GIT=true ${julia} --project=. --threads=8 -e 'using Pkg; Pkg.test()'"
}

part_mpi() {
    local m="${julia} --project=. --startup-file=no --threads=2" o=${output}/mpi
    run "${cpu_host}" "set -e; mkdir -p ${o}; cd ${package}
        mpiexec=\$(${julia} --project=. -e 'using MPI; print(MPI.mpiexec().exec[1])')
        for r in 1 2; do \$mpiexec -n \$r ${m} test/mpi_camera_worker.jl ${o}/camera_\$r.jls; done
        ${m} test/mpi_camera_compare.jl ${o}/camera_1.jls ${o}/camera_2.jls
        for r in 1 2 3; do \$mpiexec -n \$r ${m} test/mpi_equilibrium_worker.jl ${o}/equilibrium; done
        ${m} test/mpi_equilibrium_compare.jl ${o}/equilibrium
        for r in 1 2 3; do \$mpiexec -n \$r ${m} test/mpi_rank_mesh_worker.jl ${o}/rank_mesh; done
        ${m} test/mpi_rank_mesh_compare.jl ${o}/rank_mesh
        for r in 1 2 3; do \$mpiexec -n \$r ${m} test/mpi_coordinates_worker.jl; done
        for r in 1 2 3; do \$mpiexec -n \$r ${m} test/mpi_spherical_worker.jl ${o}/spherical; done
        for t in 1 8; do \$mpiexec -n 1 ${julia} --project=. --startup-file=no --threads=\$t test/mpi_spherical_worker.jl ${o}/spherical; done
        ${m} test/mpi_spherical_compare.jl ${o}/spherical
        for r in 1 2 3; do \$mpiexec -n \$r ${m} test/mpi_spherical_inversion_worker.jl ${o}/spherical_inversion; done
        \$mpiexec -n 1 ${julia} --project=. --startup-file=no --threads=8 test/mpi_spherical_inversion_worker.jl ${o}/spherical_inversion
        ${m} test/mpi_spherical_inversion_compare.jl ${o}/spherical_inversion
        \$mpiexec -n 4 ${m} test/mpi_hybrid_worker.jl
        ${m} scripts/validate_analytic_lm_mpi.jl
        LM_VALIDATION_LINEAR_SOLVER=krylov ${m} scripts/validate_analytic_lm_mpi.jl
        ${m} scripts/validate_gpu_control_timeout.jl
        echo MPI_PART_OK"
}

part_python() {
    run "${gpu_host}" "${gpu_setup}; cd ${repository} && CUDA_VISIBLE_DEVICES=${python_gpus} PYTHONPATH=${repository} \
        ${gpu_python} -m unittest discover -s tests"
}

part_bf16() {
    run "${bf16_host}" "${bf16_setup}; cd ${repository} && NCCL_P2P_DISABLE=1 PYTHONPATH=${repository} \
        ${bf16_python} -c 'import torch, sys; sys.exit(0 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else 3)' &&
        NCCL_P2P_DISABLE=1 PYTHONPATH=${repository} ${bf16_python} -m unittest tests.test_bf16_model tests.test_batched_backend"
}

part_runtime() {
    run "${gpu_host}" "${gpu_setup}; set -a; source <(grep -E '^FFNOML_(ACTIVE_ATOMS|OUTPUT_MODE|LAM_TOTAL|MODEL_CONFIG)=' ${model_env}); set +a
        RUNTIME_TESTS_JULIA=${julia} RUNTIME_TESTS_PYTHON=${gpu_python} RUNTIME_TESTS_GPU_SETUP=$(printf %q "${gpu_setup}") \
        FFNOML_RUN_DIR=${model_run} FFNO_REFERENCE_ATMOSPHERE_DIR=${reference} FFNO_REFERENCE_MODEL_DIR=${predictions} \
        ${package}/scripts/run_runtime_tests.sh ${output}/runtime ${runtime_gpus}"
}

pids=()        # indexed like parts (bash 3 has no associative arrays)
for part in "${parts[@]}"; do
    declare -F "part_${part}" >/dev/null || { echo "unknown part ${part} (julia mpi python bf16 runtime)" >&2; exit 2; }
    echo "starting ${part} -> ${output}/${part}.log"
    "part_${part}" > "${output}/${part}.log" 2>&1 &
    pids+=($!)
done
failed=0; : > "${output}/summary.txt"
for i in "${!parts[@]}"; do
    part=${parts[$i]}
    if wait "${pids[$i]}"; then result=PASS; else result=FAIL; failed=$((failed+1)); fi
    printf '%-8s %s  %s\n' "${part}" "${result}" "${output}/${part}.log" | tee -a "${output}/summary.txt"
done
[[ ${failed} -eq 0 ]] && echo "REGRESSION_OK" || echo "REGRESSION_FAILED parts=${failed}"
exit $(( failed > 0 ))
