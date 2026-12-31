#!/bin/bash
# The complete regression of this repository: every kind of test, each on a machine that can run it, in parallel.
# Run it before every commit, push, pull request or cluster submission. A change is tested only when every part passes.
#
#   part     what                                                                          where
#   julia    FFNOInversion.jl: Pkg.test(), the full Julia suite                            CPU host
#   mpi      FFNOInversion.jl/test/mpi_*_worker.jl on 1-4 ranks, compared across rank      CPU host
#            counts (camera views, also on columns along an inclined main view, HSEMHS
#            columns, rank meshes, coordinates, the prescribed-density backend and its inversions,
#            spherical views on 1-3 ranks and 1-8 threads,
#            spherical inversions, analytic LM, GPU-control failure and timeout); every check
#            runs, and the log lists each that failed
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
# only when every requested part passed. A part still running after its time limit is stopped (GNU timeout on its host,
# TERM to the part's processes, KILL to those left REGRESSION_KILL_AFTER (60) s later) and fails as timed out. Settings come from the environment, or from a file named by REGRESSION_ENV
# (sourced first). A part runs on this machine unless its host is given; other hosts are reached by ssh and must see
# the repository at the same path.
#   REGRESSION_CPU_HOST, REGRESSION_GPU_HOST, REGRESSION_BF16_HOST   hosts of the CPU, NVIDIA GPU and bf16 GPU parts
#   REGRESSION_JULIA (julia)    REGRESSION_GPU_PYTHON, REGRESSION_BF16_PYTHON (python3): the interpreters there
#   REGRESSION_GPU_SETUP, REGRESSION_BF16_SETUP (true): shell commands run first on those hosts (e.g. module load cuda)
#   REGRESSION_PYTHON_GPUS (0,1), REGRESSION_RUNTIME_GPUS (2,3): CUDA devices of the python and runtime parts
#   REGRESSION_TIMEOUT_JULIA, _MPI, _PYTHON, _BF16, _RUNTIME (10800, 10800, 7200, 7200, 14400): time limit of each part
#                             in seconds, several times what it takes at ITA (about 45, 50, 10, 1 and 55 minutes);
#                             REGRESSION_KILL_AFTER (60, at least 8): seconds from TERM to KILL for a part's processes
#                             past the limit (the runtime part 2 (K + 35) + 60 s more, K = min(15, this / 4), for its
#                             GPU steps' cleanup on the nodes)
#   HSEMHS_EOS_TABLE (required), HSEMHS_NLTE_EOS_TABLE: the HSEMHS EOS tables (FFNOInversion.jl/test/README.md)
#   FFNO_STIC_ORACLE_ROOT     a STiC checkout for the continuum-opacity oracle test (test/continuum_opacity.jl; skipped without)
#   FFNOML_TEST_H_CHECKPOINT, FFNOML_TEST_MODEL_DIR: a trained H checkpoint and the model directory (H/, CA/) for the
#                             Python tests that need them (skipped without)
#   REGRESSION_MODEL_RUN_DIR  runtime part: a run directory whose training_FFNO3D_zscale_expand_lognlte/ holds the H and
#                             Ca checkpoints; REGRESSION_MODEL_ENV: an experiment.env with the model's FFNOML_* settings
#   REGRESSION_REFERENCE_ATMOSPHERE, REGRESSION_REFERENCE_PREDICTIONS  runtime part: a MULTI3D snapshot (mesh, atm3d) and
#                             the model's predictions and syntheses of it, for the Muspel reference check
set -o nounset -o pipefail

output=${1:?usage: run_regression.sh OUTPUT_DIR [PART...]}; shift
parts=("$@"); [[ ${#parts[@]} -eq 0 ]] && parts=(julia mpi python bf16 runtime)
[[ -n "${REGRESSION_ENV:-}" ]] && source "${REGRESSION_ENV}"
repository=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
package=${repository}/FFNOInversion.jl
mkdir -p -- "${output}" && output=$(cd -- "${output}" && pwd) && [[ -n "${output}" ]] ||
    { echo "cannot use ${output} as the output directory" >&2; exit 2; }

cpu_host=${REGRESSION_CPU_HOST:-}; julia=${REGRESSION_JULIA:-julia}
gpu_host=${REGRESSION_GPU_HOST:-}; gpu_setup=${REGRESSION_GPU_SETUP:-true}; gpu_python=${REGRESSION_GPU_PYTHON:-python3}
python_gpus=${REGRESSION_PYTHON_GPUS:-0,1}; runtime_gpus=${REGRESSION_RUNTIME_GPUS:-2,3}
bf16_host=${REGRESSION_BF16_HOST:-}; bf16_setup=${REGRESSION_BF16_SETUP:-true}; bf16_python=${REGRESSION_BF16_PYTHON:-python3}
model_run=${REGRESSION_MODEL_RUN_DIR:-}; model_env=${REGRESSION_MODEL_ENV:-/dev/null}
reference=${REGRESSION_REFERENCE_ATMOSPHERE:-}; predictions=${REGRESSION_REFERENCE_PREDICTIONS:-}
kill_after=${REGRESSION_KILL_AFTER:-60}
[[ "${kill_after}" =~ ^[0-9]+$ ]] && (( kill_after >= 8 )) ||
    { echo "REGRESSION_KILL_AFTER must be at least 8 s (the runtime driver stops its case in a quarter of it)" >&2; exit 2; }
[[ -n "${HSEMHS_EOS_TABLE:-}" ]] || { echo "set HSEMHS_EOS_TABLE (the HSEMHS EOS table) or REGRESSION_ENV" >&2; exit 2; }
# the test data, passed to every host
data=""
for name in HSEMHS_EOS_TABLE HSEMHS_NLTE_EOS_TABLE FFNOML_TEST_H_CHECKPOINT FFNOML_TEST_MODEL_DIR FFNOML_DATA_DIR FFNO_STIC_ORACLE_ROOT; do
    [[ -n "${!name:-}" ]] && data+="export ${name}=$(printf %q "${!name}"); "
done

# part_timeout PART: the part's time limit in seconds
part_timeout() {
    local name seconds
    name=REGRESSION_TIMEOUT_$(tr '[:lower:]' '[:upper:]' <<< "$1")
    case $1 in julia|mpi) seconds=10800 ;; python|bf16) seconds=7200 ;; *) seconds=14400 ;; esac
    echo "${!name:-${seconds}}"
}

# run HOST COMMAND: the command in a login shell on HOST, or here when HOST is empty. After part_seconds (the running
# part's limit) timeout sends TERM to its process group; timeout returns when the shell ends, so the guard then sends KILL
# to what is left of the group after kill_after seconds. ssh gives up on a host it cannot reach in 60 s or that stops
# answering for 10 minutes.
run() {
    local grace=${part_kill_after:-${kill_after}}
    local guard="timeout --kill-after=${grace} ${part_seconds} bash -lc $(printf %q "${data}$2") & t=\$!; wait \$t; s=\$?
        if [ \$s -eq 124 ] || [ \$s -eq 137 ]; then
            for i in \$(seq ${grace}); do kill -0 -- -\$t 2>/dev/null || break; sleep 1; done
            kill -KILL -- -\$t 2>/dev/null
        fi
        exit \$s"
    if [[ -z "$1" ]]; then bash -c "${guard}"
    else ssh -o BatchMode=yes -o ConnectTimeout=60 -o ServerAliveInterval=60 -o ServerAliveCountMax=10 "$1" \
        "bash -c $(printf %q "${guard}")"; fi
}

part_julia() {
    run "${cpu_host}" "cd ${package} && JULIA_PKG_USE_CLI_GIT=true ${julia} --project=. --threads=8 -e 'using Pkg; Pkg.test()'"
}

part_mpi() {
    local m="${julia} --project=. --startup-file=no --threads=2" o=${output}/mpi
    run "${cpu_host}" "mkdir -p ${o} && cd ${package} || exit 1
        mpiexec=\$(${julia} --project=. -e 'using MPI; print(MPI.mpiexec().exec[1])') || exit 1
        # check COMMAND...: one check; a failure is listed and the next check runs
        failed=()
        check() { echo \"=== \$*\"; \"\$@\" || { echo \"MPI_CHECK_FAILED exit=\$? \$*\"; failed+=(\"\$*\"); }; }
        # expect MARKER COMMAND...: the command exits 0 and prints MARKER
        expect() {
            local marker=\$1; shift
            \"\$@\" 2>&1 | tee ${o}/expect.log; [[ \${PIPESTATUS[0]} -eq 0 ]] && grep -qF \"\$marker\" ${o}/expect.log
        }
        for r in 1 2 3; do check \$mpiexec -n \$r ${m} test/mpi_camera_stokes_worker.jl; done
        for r in 1 2; do check \$mpiexec -n \$r ${m} test/mpi_camera_worker.jl ${o}/camera_\$r.jls; done
        check ${m} test/mpi_camera_compare.jl ${o}/camera_1.jls ${o}/camera_2.jls
        for r in 1 2; do check env FFNO_CAMERA_TEST_MAIN_VIEW=1 \$mpiexec -n \$r ${m} test/mpi_camera_worker.jl ${o}/camera_main_\$r.jls; done
        check ${m} test/mpi_camera_compare.jl ${o}/camera_main_1.jls ${o}/camera_main_2.jls
        for r in 1 2 3; do check \$mpiexec -n \$r ${m} test/mpi_equilibrium_worker.jl ${o}/equilibrium; done
        check ${m} test/mpi_equilibrium_compare.jl ${o}/equilibrium
        for r in 1 2 3; do check \$mpiexec -n \$r ${m} test/mpi_rank_mesh_worker.jl ${o}/rank_mesh; done
        check ${m} test/mpi_rank_mesh_compare.jl ${o}/rank_mesh
        for r in 1 2 3; do check \$mpiexec -n \$r ${m} test/mpi_coordinates_worker.jl; done
        for r in 1 2 3; do check \$mpiexec -n \$r ${m} test/mpi_density_backend_worker.jl; done
        for r in 1 2 3; do check \$mpiexec -n \$r ${m} test/mpi_density_inversion_worker.jl; done
        for r in 1 2 3; do check \$mpiexec -n \$r ${m} test/mpi_spherical_worker.jl ${o}/spherical; done
        for t in 1 8; do check \$mpiexec -n 1 ${julia} --project=. --startup-file=no --threads=\$t test/mpi_spherical_worker.jl ${o}/spherical; done
        check ${m} test/mpi_spherical_compare.jl ${o}/spherical
        for r in 1 2 3; do check \$mpiexec -n \$r ${m} test/mpi_spherical_inversion_worker.jl ${o}/spherical_inversion; done
        check \$mpiexec -n 1 ${julia} --project=. --startup-file=no --threads=8 test/mpi_spherical_inversion_worker.jl ${o}/spherical_inversion
        check ${m} test/mpi_spherical_inversion_compare.jl ${o}/spherical_inversion
        check \$mpiexec -n 4 ${m} test/mpi_hybrid_worker.jl
        # an injected launcher error reaches every rank, and the next launch succeeds
        for r in 1 2 4; do check expect \"MPI_PHASE4_FAILURE_RECOVERY_OK ranks=\$r\" \$mpiexec -n \$r ${m} test/mpi_phase4_failure_worker.jl; done
        check ${m} scripts/validate_analytic_lm_mpi.jl
        check env LM_VALIDATION_LINEAR_SOLVER=krylov ${m} scripts/validate_analytic_lm_mpi.jl
        check ${m} scripts/validate_gpu_control_timeout.jl
        if [[ \${#failed[@]} -gt 0 ]]; then
            echo \"MPI_PART_FAILED \${#failed[@]} checks:\"; printf '  %s\\n' \"\${failed[@]}\"; exit 1
        fi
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
    # the runtime driver stops its running case (its own process group, out of reach of this part's KILL) and the case's
    # GPU steps on the nodes, within 2 (K + 35) + 40 s for its grace K (a quarter of this part's TERM-to-KILL time, at most
    # its default 15 s): this part waits that long, and 20 s more, before KILL
    local case_kill_after=$(( kill_after / 4 > 15 ? 15 : kill_after / 4 ))
    local part_kill_after=$(( kill_after + 2 * (case_kill_after + 35) + 60 ))
    run "${gpu_host}" "${gpu_setup}; set -a; source <(grep -E '^FFNOML_(ACTIVE_ATOMS|OUTPUT_MODE|LAM_TOTAL|MODEL_CONFIG)=' ${model_env}); set +a
        RUNTIME_TESTS_KILL_AFTER=${case_kill_after} RUNTIME_TESTS_JULIA=${julia} RUNTIME_TESTS_PYTHON=${gpu_python} RUNTIME_TESTS_GPU_SETUP=$(printf %q "${gpu_setup}") \
        FFNOML_RUN_DIR=${model_run} FFNO_REFERENCE_ATMOSPHERE_DIR=${reference} FFNO_REFERENCE_MODEL_DIR=${predictions} \
        ${package}/scripts/run_runtime_tests.sh ${output}/runtime ${runtime_gpus}"
}

for part in "${parts[@]}"; do
    declare -F "part_${part}" >/dev/null || { echo "unknown part ${part} (julia mpi python bf16 runtime)" >&2; exit 2; }
    [[ "$(part_timeout "${part}")" =~ ^[1-9][0-9]*$ ]] || { echo "the time limit of ${part} is not a number of seconds" >&2; exit 2; }
done
pids=()        # indexed like parts (bash 3 has no associative arrays)
for part in "${parts[@]}"; do
    echo "starting ${part} -> ${output}/${part}.log"
    rm -f "${output}/${part}.timeout"
    (
        part_seconds=$(part_timeout "${part}"); start=${SECONDS}
        "part_${part}"; status=$?
        # timeout's 124 (TERM) or 137 (KILL) once the limit has passed, not a part's own exit status
        if [[ ${status} -eq 124 || ${status} -eq 137 ]] && (( SECONDS - start >= part_seconds )); then
            echo "REGRESSION_PART_TIMEOUT ${part}: stopped after its limit of ${part_seconds} s"
            echo "${part_seconds}" > "${output}/${part}.timeout"
        fi
        exit "${status}"
    ) > "${output}/${part}.log" 2>&1 &
    pids+=($!)
done
failed=0; : > "${output}/summary.txt"
for i in "${!parts[@]}"; do
    part=${parts[$i]}
    if wait "${pids[$i]}"; then result=PASS; else result=FAIL; failed=$((failed+1)); fi
    [[ -f "${output}/${part}.timeout" ]] && result="FAIL (timed out after $(cat "${output}/${part}.timeout") s)"
    printf '%-8s %s  %s\n' "${part}" "${result}" "${output}/${part}.log" | tee -a "${output}/summary.txt"
done
[[ ${failed} -eq 0 ]] && echo "REGRESSION_OK" || echo "REGRESSION_FAILED parts=${failed}"
exit $(( failed > 0 ))
