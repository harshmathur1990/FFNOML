#!/bin/bash
# Run the submission preflight (preflight_inversion.jl) on the login node, with the login node's own Julia and depot: on
# clusters whose login and compute nodes differ (CPU architecture, modules), nothing of the compute environment is used
# here. The site file FFNO_SITE_ENV is sourced with FFNO_SITE_CONTEXT=login and may load modules and set
# FFNO_PREFLIGHT_JULIA (default: julia) and FFNO_PREFLIGHT_JULIA_DEPOT (default: Julia's own depot).

set -o errexit
set -o nounset
set -o pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
package_dir=$(dirname "${script_dir}")
preflight_script=${script_dir}/preflight_inversion.jl

# never inherit the compute environment's Julia paths or package selections from the login shell
unset JULIA_PROJECT JULIA_LOAD_PATH
unset FFNO_JULIA FFNO_FSDP_PYTHON FFNO_JULIA_DEPOT FFNO_JULIA_PROJECT

site_environment=${FFNO_SITE_ENV:-}
if [[ -n "${site_environment}" ]]; then
  [[ -r "${site_environment}" ]] || { echo "Cannot read the site environment: ${site_environment}" >&2; exit 2; }
  export FFNO_SITE_CONTEXT=login
  source "${site_environment}"
fi

preflight_depot=${FFNO_PREFLIGHT_JULIA_DEPOT:-}
if [[ -n "${preflight_depot}" ]]; then
  case "${preflight_depot}" in
    /*) ;;
    *)
      echo "FFNO_PREFLIGHT_JULIA_DEPOT must be one absolute directory, not '${preflight_depot}'" >&2
      exit 2
      ;;
  esac
  mkdir -p "${preflight_depot}"
  export JULIA_DEPOT_PATH="${preflight_depot}"
fi
export JULIA_LOAD_PATH="@:@stdlib"
export JULIA_PKG_PRECOMPILE_AUTO=0

julia_candidate=${FFNO_PREFLIGHT_JULIA:-julia}
julia_executable=$(command -v "${julia_candidate}") || {
  echo "Cannot resolve the login-node Julia executable: ${julia_candidate}" >&2
  exit 2
}
preflight_project=${FFNO_PREFLIGHT_JULIA_PROJECT:-${package_dir}}

echo "Preflight environment: Julia=${julia_executable} depot=${JULIA_DEPOT_PATH:-default}"
echo "Ensuring login-node preflight dependencies are installed..."
"${julia_executable}" --project="${preflight_project}" --startup-file=no -e '
using Pkg
# Metadata validation loads Julia sources only. Native EOS build hooks belong
# to initialize_environment.sh inside the allocation.
Pkg.instantiate(; allow_build=false, allow_autoprecomp=false)
'
exec "${julia_executable}" --project="${preflight_project}" --startup-file=no \
  "${preflight_script}" "$@"
