#!/bin/bash
# Run inside a Slurm job (run_slurm_inversion.sbatch) after the site environment is loaded: prepares the run's Julia
# project and the native EOS library on the compute node, before any rank starts.

set -o errexit
set -o nounset
set -o pipefail

: "${SLURM_JOB_ID:?run this initializer inside a Slurm allocation}"
: "${FFNOML_RUN_DIR:?FFNOML_RUN_DIR must identify the run directory}"
: "${FFNO_PACKAGE_DIR:?FFNO_PACKAGE_DIR must identify FFNOInversion.jl}"

julia_candidate=${FFNO_JULIA:-julia}
julia_executable=$(command -v "${julia_candidate}") || {
  echo "Cannot resolve the Julia executable: ${julia_candidate}" >&2
  exit 2
}
julia_project=${FFNO_JULIA_PROJECT:-${FFNOML_RUN_DIR}/julia-environment}
julia_depot=${FFNO_JULIA_DEPOT:-${JULIA_DEPOT_PATH:-}}
export JULIA_PROJECT=${julia_project}
if [[ -n "${julia_depot}" ]]; then
  mkdir -p "${julia_depot%%:*}"
  export JULIA_DEPOT_PATH=${julia_depot}
fi

echo "Initializing the Julia environment before distributed work..."
echo "Package dir: ${FFNO_PACKAGE_DIR}"
echo "Julia project: ${JULIA_PROJECT}"
echo "Julia depot: ${JULIA_DEPOT_PATH:-default}"
echo "Julia: ${julia_executable}"

# Build to a temporary path, prove this node's Julia can load the result, and only then replace the run-local library.
# This also replaces an old library built on another node type, or a symlink, without following it.
wittmann_library=${FFNO_WITTMANN_LIBRARY:-${FFNOML_RUN_DIR}/inputs/wittmann/libwitt_ffno.so}
wittmann_directory=$(dirname -- "${wittmann_library}")
mkdir -p "${wittmann_directory}"
wittmann_staging=$(mktemp "${wittmann_library}.slurm-${SLURM_JOB_ID}.XXXXXX")
trap 'rm -f -- "${wittmann_staging}"' EXIT

# Recreate the disposable project from permanent sources on every job. Pkg
# operations are complete before the multi-node srun begins.
"${julia_executable}" --startup-file=no \
  "${FFNO_PACKAGE_DIR}/scripts/prepare_environment.jl" \
  "${FFNO_PACKAGE_DIR}" "${julia_project}"

# Always install: the copied Manifest only names the packages, and the depot may not hold them yet (job 3168963
# failed at `using MPIPreferences` when this ran only without a Manifest).
"${julia_executable}" --project="${JULIA_PROJECT}" --startup-file=no -e '
using Pkg
Pkg.instantiate(; allow_autoprecomp=false)
'

# MPI.jl on the system MPI; the site file may name its ABI (FFNO_MPI_ABI, e.g. OpenMPI or MPICH) and srun options
# (FFNO_SRUN_ARGS) when MPIPreferences cannot detect them
FFNO_MPI_ABI=${FFNO_MPI_ABI:-} FFNO_SRUN_ARGS=${FFNO_SRUN_ARGS:-} "${julia_executable}" --project="${JULIA_PROJECT}" --startup-file=no -e '
using MPIPreferences
srun = `srun $(split(ENV["FFNO_SRUN_ARGS"])) --exact --cpu-bind=cores`
abi = ENV["FFNO_MPI_ABI"]
isempty(abi) ? MPIPreferences.use_system_binary(mpiexec=srun) : MPIPreferences.use_system_binary(mpiexec=srun, abi=abi)
'

# MPIPreferences changes MPI-dependent artifact selection, so use a fresh
# process for the final installation and precompilation pass.
"${julia_executable}" --project="${JULIA_PROJECT}" --startup-file=no -e '
using Pkg
Pkg.instantiate()
Pkg.precompile()
println("FFNO_JULIA_ENVIRONMENT_READY")
'

# The Wittmann library is built after the environment exists: build_wittmann_backend.jl loads WittBifrostEOS (through
# FFNOInversion) from the run's project, which a fresh run directory does not have before the steps above (job 3161433).
compiler_candidate=${FFNO_CXX:-c++}
compiler_executable=$(command -v "${compiler_candidate}") || {
  echo "Cannot resolve the C++ compiler: ${compiler_candidate}" >&2
  exit 2
}
echo "C++ compiler: ${compiler_executable}"
echo "Building the Wittmann EOS library: ${wittmann_library}"
CXX="${compiler_executable}" "${julia_executable}" --startup-file=no \
  "${FFNO_PACKAGE_DIR}/scripts/build_wittmann_backend.jl" "${wittmann_staging}"
"${julia_executable}" --startup-file=no -e '
using Libdl
library = only(ARGS)
handle = Libdl.dlopen(library)
Libdl.dlclose(handle)
println("Wittmann EOS load check OK: ", library)
' "${wittmann_staging}"
mv -f -- "${wittmann_staging}" "${wittmann_library}"
trap - EXIT
file "${wittmann_library}"

