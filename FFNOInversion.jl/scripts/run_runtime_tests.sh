#!/bin/bash
# The runtime tests on one GPU machine without Slurm: MPI ranks with GPU steps, gloo/NCCL control, the FSDP service,
# injected stalls and failures. The Julia MPI ranks start with MPI.jl's mpiexec on this host, and the GPU steps the probes start with srun go
# through the stand-ins in scripts/runtime_tests (this host is the one node). Every case must pass, as on the cluster.
#
# usage, on the GPU host:  run_runtime_tests.sh OUTPUT_DIR [GPUS]
#   GPUS: the CUDA devices of the GPU steps (default 0,1)
# environment:
#   RUNTIME_TESTS_JULIA     Julia (default: julia on PATH)
#   RUNTIME_TESTS_PYTHON    Python with torch (default: python3 on PATH)
#   RUNTIME_TESTS_GPU_SETUP shell lines run before every GPU step (e.g. "module load cuda")
#   RUNTIME_TESTS_RANKS     Julia MPI ranks (default 2)
#   FFNOML_RUN_DIR          a run directory whose training_FFNO3D_zscale_expand_lognlte/ holds the H and Ca checkpoints
#                           (the FSDP probes and the Muspel reference); FFNOML_* model variables as for a run
#   FFNO_REFERENCE_ATMOSPHERE_DIR  the Bifrost en024048_hion 385 snapshot (mesh, atm3d) of the Muspel reference
#   FFNO_REFERENCE_MODEL_DIR       the model's predictions and syntheses of that snapshot (output_3D_sim_s5_*.hdf5,
#                                  intensity_ml_*.h5), for the Muspel reference
#   RUNTIME_TESTS_SUITE_SECONDS    time limit of the case that runs the whole Julia suite (default 3600)
#   RUNTIME_TESTS_KILL_AFTER       seconds from TERM to KILL for a stopped case's processes on a node (default 15; torchrun
#                                  is given 35 s more); a stopped case ends once they are gone, within 2 (K + 35) + 40 s
set -o nounset -o pipefail

output=${1:?usage: run_runtime_tests.sh OUTPUT_DIR [GPUS]}; gpus=${2:-0,1}
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repository=$(dirname "${script_dir}")
julia=$(command -v "${RUNTIME_TESTS_JULIA:-julia}") || { echo "Julia not found" >&2; exit 2; }
python=$(command -v "${RUNTIME_TESTS_PYTHON:-python3}") || { echo "Python not found" >&2; exit 2; }
ranks=${RUNTIME_TESTS_RANKS:-2}; ngpus=$(tr ',' '\n' <<< "${gpus}" | wc -l)
mkdir -p "${output}"; output=$(cd "${output}" && pwd)

# one "node": this host, with the cluster script's environment
export PATH=${script_dir}/runtime_tests:${PATH}
export SLURM_JOB_ID=${SLURM_JOB_ID:-$((900000 + $$ % 90000))} SLURM_NNODES=1 SLURM_PROCID=0
export SLURM_JOB_NODELIST=$(hostname -s) SLURM_GPUS_PER_NODE=${ngpus} SLURM_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:-8}
export RUNTIME_TESTS_NODE_SETUP="${RUNTIME_TESTS_GPU_SETUP:-true}; export CUDA_VISIBLE_DEVICES=${gpus}"
export FFNO_PACKAGE_DIR=${repository} FFNO_FSDP_PYTHON=${python} FFNO_JULIA=${julia}
export FFNO_FSDP_GPUS_PER_NODE=${ngpus} FFNO_FSDP_CPUS_PER_NODE=${SLURM_CPUS_PER_TASK} FFNO_GLOO_GPUS_PER_NODE=1
export FFNO_RUNTIME_TEST_DIR=${output} FFNOML_RUN_DIR=${FFNOML_RUN_DIR:-${output}}
export PYTHONPATH=$(dirname "${repository}")${PYTHONPATH:+:${PYTHONPATH}}
export JULIA_PROJECT=${repository} TMPDIR=${output}/tmp; mkdir -p "${TMPDIR}"
export FFNO_GPU_CONTROL_HOST=127.0.0.1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONFAULTHANDLER=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1 FFNO_GPU_CONNECT_TIMEOUT=${FFNO_GPU_CONNECT_TIMEOUT:-60}
export FFNO_GPU_STATUS_TIMEOUT=${FFNO_GPU_STATUS_TIMEOUT:-180} FFNO_GPU_DIAGNOSTIC_INTERVAL=${FFNO_GPU_DIAGNOSTIC_INTERVAL:-5}
export PHASE6_MEMORY_NX=${PHASE6_MEMORY_NX:-800} PHASE6_MEMORY_NY=${PHASE6_MEMORY_NY:-800} PHASE6_MEMORY_NZ=${PHASE6_MEMORY_NZ:-64}
export PHASE6_MEMORY_NLAMBDA=${PHASE6_MEMORY_NLAMBDA:-134} PHASE6_MEMORY_LEVELS=${PHASE6_MEMORY_LEVELS:-10}
export PHASE6_MEMORY_LIMIT_GIB=${PHASE6_MEMORY_LIMIT_GIB:-24}

mpiexec=$("${julia}" --startup-file=no --project="${repository}" -e 'using MPI; print(MPI.mpiexec().exec[1])') || exit 2
threads=${RUNTIME_TESTS_THREADS:-4}
julia_command=(env CUDA_VISIBLE_DEVICES=-1 "${julia}" --project="${repository}" --startup-file=no --threads="${threads}")
mpi_command=("${mpiexec}" -n "${ranks}" "${julia_command[@]}")

summary=${output}/summary.tsv
printf 'test\texpectation\tresult\texit_code\ttimeout_seconds\trequired_marker\n' > "${summary}"
failures=0
kill_after=${RUNTIME_TESTS_KILL_AFTER:-15}
[[ "${kill_after}" =~ ^[1-9][0-9]*$ ]] || { echo "RUNTIME_TESTS_KILL_AFTER is not a number of seconds" >&2; exit 2; }
export RUNTIME_TESTS_KILL_AFTER=${kill_after}        # also for the GPU steps' processes on the node (runtime_tests/srun)
# A stopped GPU step's srun stand-in ends only once its processes on the nodes are gone, or after the longest their
# cleanup can take: at most 2 (kill_after + 35) + 30 s (its time budget). A stopped case is given 10 s more before KILL,
# so that it cannot end, and the next case start, while a process of it still holds a GPU.
step_after=$(( 2 * (kill_after + 35) + 40 ))
# stop_case PGID: TERM to a case's process group (its timeout's own: timeout makes itself the leader), then KILL to what
# is left of it step_after seconds later. timeout alone loses its KILL once the case's own shell has ended on TERM, and a
# process that ignores TERM would keep its GPU.
stop_case() {
    kill -TERM -- "-$1" 2>/dev/null || return 0
    local i
    for ((i = 0; i < 10 * step_after; i++)); do kill -0 -- "-$1" 2>/dev/null || return 0; sleep 0.1; done
    kill -KILL -- "-$1" 2>/dev/null; return 0
}
# when this script is stopped (run_regression.sh's time limit), stop the running case and its stragglers with it
case_pid="" case_dir=""
trap '[[ -n "${case_pid}" ]] && { stop_case "${case_pid}"; wait "${case_pid}"; }
    [[ -n "${case_dir}" ]] && pkill -TERM -f "${case_dir}"; exit 143' TERM INT HUP

# run_case LABEL success|timeout SECONDS MARKER COMMAND...: PASS when a success case exits 0, or a timeout case is
# stopped by the watchdog, and the case's output holds MARKER.
run_case() {
    local label=$1 expectation=$2 seconds=$3 marker=$4; shift 4
    case_dir=${output}/${label}; mkdir -p "${case_dir}"
    export FFNO_RUNTIME_CASE_DIR=${case_dir} FFNO_GPU_DIAGNOSTICS_DIR=${case_dir}/gpu-control
    printf '%q ' "$@" > "${case_dir}/command.txt"
    echo "===== ${label}: expectation=${expectation} timeout=${seconds}s ====="
    LC_ALL=C timeout --verbose --signal=TERM --kill-after="${step_after}s" "${seconds}s" "$@" \
        > "${case_dir}/stdout.log" 2> "${case_dir}/stderr.log" < /dev/null &
    case_pid=$!; wait "${case_pid}"
    local status=$? result=FAIL
    stop_case "${case_pid}"; case_pid=""                    # what of its process group outlived the case
    pkill -TERM -f "${case_dir}" 2>/dev/null || true          # stragglers of a stopped case
    if [[ "${expectation}" == success && ${status} -eq 0 ]] ||
            [[ "${expectation}" == timeout && ( ${status} -eq 124 || ${status} -eq 137 ) ]]; then
        grep --recursive --quiet --fixed-strings "${marker}" "${case_dir}" && result=PASS ||
            echo "missing marker ${marker}" > "${case_dir}/validation-error.txt"
    fi
    printf '%s\t%s\t%s\t%s\t%s\t%s\n' "${label}" "${expectation}" "${result}" "${status}" "${seconds}" "${marker}" >> "${summary}"
    echo "${label}: ${result} (exit=${status})"
    if [[ ${result} != PASS ]]; then
        echo "----- ${label} stdout tail -----"; tail -n 40 "${case_dir}/stdout.log"
        echo "----- ${label} stderr tail -----"; tail -n 60 "${case_dir}/stderr.log"
        failures=$((failures+1))
    fi
}

run_case gloo_control_plane success 120 RUNTIME_GLOO_CONTROL_OK \
    "${repository}/scripts/run_gloo_control.sh"
run_case phase1_to_phase6_julia_tests success "${RUNTIME_TESTS_SUITE_SECONDS:-3600}" RUNTIME_PHASE1_TO_PHASE6_JULIA_TESTS_OK \
    "${julia_command[@]}" "${repository}/test/runtime_phase1_to_phase6_regression.jl"
run_case phase3_muspel_reference success 1200 PHASE3_MUSPEL_REFERENCE_OK \
    "${julia_command[@]}" "${repository}/scripts/validate_muspel_reference.jl" "${repository}/.."
run_case phase4_topology_parity success 600 PHASE4_FULL_FIELD_PARITY_OK \
    "${julia_command[@]}" "${repository}/scripts/validate_phase4_topology.jl"
run_case phase4_restart_parity success 600 PHASE4_RESTART_TOPOLOGY_PARITY_OK \
    "${julia_command[@]}" "${repository}/scripts/validate_phase4_restart.jl"
run_case phase5_mpi_topology_restart success 600 PHASE5_MPI_TOPOLOGY_RESTART_OK \
    "${julia_command[@]}" "${repository}/scripts/validate_phase5_mpi.jl"
run_case phase6_mpi_topology_restart success 600 PHASE6_MPI_TOPOLOGY_RESTART_OK \
    "${julia_command[@]}" "${repository}/scripts/validate_phase6_mpi.jl"
run_case cpu_mpi_success success 90 RUNTIME_MPI_PROBE_OK "${mpi_command[@]}" "${repository}/test/runtime_mpi_probe.jl" success
run_case cpu_mpi_intentional_stall timeout 30 intentional_cpu_stall_enter \
    "${mpi_command[@]}" "${repository}/test/runtime_mpi_probe.jl" stall
run_case cpu_mpi_post_timeout_success success 90 RUNTIME_MPI_PROBE_OK "${mpi_command[@]}" "${repository}/test/runtime_mpi_probe.jl" success
run_case hybrid_gpu_success success 240 RUNTIME_GPU_PROBE_OK "${mpi_command[@]}" "${repository}/test/runtime_hybrid_gpu_probe.jl" success
run_case hybrid_gpu_failure_recovery success 240 intentional_gpu_process_failure \
    "${mpi_command[@]}" "${repository}/test/runtime_hybrid_gpu_probe.jl" failure
run_case phase6_solver_mpi success 180 RUNTIME_PHASE6_SOLVER_OK "${mpi_command[@]}" "${repository}/test/runtime_phase6_solver_probe.jl" success
run_case phase6_rejected_trial_recovery success 120 RUNTIME_PHASE6_REJECTION_RECOVERY_OK \
    "${mpi_command[@]}" "${repository}/test/runtime_phase6_solver_probe.jl" rejection
run_case phase6_full_layout_memory success 300 RUNTIME_PHASE6_MEMORY_LAYOUT_OK \
    "${mpi_command[@]}" "${repository}/test/runtime_phase6_memory_probe.jl"
run_case phase6_rank0_gpu_autograd_vjp success 240 RUNTIME_GPU_VJP_PROBE_OK \
    "${mpi_command[@]}" "${repository}/test/runtime_hybrid_gpu_probe.jl" vjp
run_case phase6_production_fsdp_ffno_vjp success 600 RUNTIME_PRODUCTION_FSDP_FFNO_VJP_OK \
    "${mpi_command[@]}" "${repository}/test/runtime_hybrid_gpu_probe.jl" ffno_vjp
run_case phase6_persistent_fsdp_service success 900 RUNTIME_FSDP_SERVICE_INTEGRATION_OK \
    "${mpi_command[@]}" "${repository}/test/runtime_fsdp_service_probe.jl"

echo; echo "===== runtime test summary ($(hostname -s), GPUs ${gpus}, ${ranks} ranks) ====="
column -t -s $'\t' "${summary}" || cat "${summary}"
if [[ ${failures} -ne 0 ]]; then echo "RUNTIME_TESTS_FAILED count=${failures}"; exit 1; fi
echo "RUNTIME_TESTS_OK"
