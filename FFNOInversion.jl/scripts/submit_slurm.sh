#!/bin/bash
# Check a synthesis or inversion on the login node, then submit run_slurm_inversion.sbatch:
#   FFNOML_RUN_DIR=RUN FFNO_INVERSION_CONFIG=RUN/inversion.toml [FFNO_SITE_ENV=site.sh] submit_slurm.sh [SBATCH OPTIONS...]
# The networks come from the configuration's [ffno] tables; FFNO_INVERSION_FACTORY=model_factory.jl replaces them with a
# model factory file. A run that predicts populations needs GPUs (--gpus-per-node, here or in FFNO_SBATCH_ARGS); one of
# Kurucz lines or given populations only runs on CPUs alone: the preflight says which, and the job gets it as
# FFNO_SERVICE_REQUIRED.
# The preflight (run_login_preflight.sh) prints the run (mode, files, regions, outputs, layout) and checks the datasets,
# shapes, line lists, factory assets and rank layout; sbatch is called only after "Sanity check OK". The site file's
# FFNO_SBATCH_ARGS (account, partition, ...) come before the options given here.
set -o errexit
set -o nounset
set -o pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
batch_script=${script_dir}/run_slurm_inversion.sbatch
preflight_script=${script_dir}/preflight_inversion.jl
preflight_runner=${script_dir}/run_login_preflight.sh
initializer=${script_dir}/initialize_environment.sh
run_dir=${FFNOML_RUN_DIR:-${PWD}}

command -v sbatch >/dev/null 2>&1 || {
  echo "sbatch is not available; run this helper on a Slurm login node" >&2
  exit 2
}
[[ -r "${batch_script}" ]] || {
  echo "Cannot read batch script: ${batch_script}" >&2
  exit 2
}
[[ -r "${preflight_script}" ]] || {
  echo "Cannot read preflight script: ${preflight_script}" >&2
  exit 2
}
[[ -x "${preflight_runner}" ]] || {
  echo "Cannot execute login-node preflight runner: ${preflight_runner}" >&2
  exit 2
}
[[ -x "${initializer}" ]] || {
  echo "Cannot execute the environment initializer: ${initializer}" >&2
  exit 2
}
package_dir=$(cd -- "$(dirname -- "${script_dir}")" && pwd)
for initializer_input in \
    "${script_dir}/build_wittmann_backend.jl" \
    "${script_dir}/prepare_environment.jl"; do
  [[ -r "${initializer_input}" ]] || {
    echo "Missing initializer input: ${initializer_input}" >&2
    exit 2
  }
done

mkdir -p "${run_dir}"
run_dir=$(cd -- "${run_dir}" && pwd)
config_file=${FFNO_INVERSION_CONFIG:-${run_dir}/inversion.toml}
[[ "${config_file}" = /* ]] || config_file=${run_dir}/${config_file}
[[ -r "${config_file}" ]] || {
  echo "Missing ${config_file}" >&2
  exit 2
}
factory_file=${FFNO_INVERSION_FACTORY:-}
if [[ -n "${factory_file}" ]]; then
  [[ "${factory_file}" = /* ]] || factory_file=${run_dir}/${factory_file}
  [[ -r "${factory_file}" ]] || {
    echo "Missing ${factory_file}" >&2
    exit 2
  }
fi

site_environment=${FFNO_SITE_ENV:-}
if [[ -n "${site_environment}" ]]; then
  [[ "${site_environment}" = /* ]] || site_environment=${run_dir}/${site_environment}
  [[ -r "${site_environment}" ]] || { echo "Cannot read the site environment: ${site_environment}" >&2; exit 2; }
  site_sbatch=$(FFNO_SITE_CONTEXT=login bash -c 'source "$1" >/dev/null 2>&1; printf "%s" "${FFNO_SBATCH_ARGS:-}"' _ "${site_environment}")
  read -r -a site_options <<< "${site_sbatch}"
  set -- ${site_options[@]+"${site_options[@]}"} "$@"
fi
# The preflight report is kept in the run directory: preflight/preflight-<time>.log, and preflight-<job id>.log once
# the job is submitted (a failed preflight keeps its log too).
preflight_dir=${run_dir}/preflight
mkdir -p "${preflight_dir}"
preflight_log=${preflight_dir}/preflight-$(date +%Y%m%d-%H%M%S).log
echo "Checking submission inputs before requesting an allocation..."
echo "Preflight report: ${preflight_log}"
# the preflight checks the layout the job will get: the batch script's defaults with these sbatch options
FFNOML_RUN_DIR="${run_dir}" FFNO_SITE_ENV="${site_environment}" FFNO_SBATCH_ARGUMENTS="$*" "${preflight_runner}" \
  "${config_file}" "${factory_file}" "${run_dir}" "${batch_script}" 2>&1 | tee "${preflight_log}"

# the preflight's answer (scripts/ffno_service_required.jl decides the same in a job submitted with sbatch directly)
case "$(sed -n 's/^  FFNO service required: \([a-z]*\).*/\1/p' "${preflight_log}" | tail -n 1)" in
  yes) service_export=,FFNO_SERVICE_REQUIRED=1 ;;
  no) service_export=,FFNO_SERVICE_REQUIRED=0 ;;
  *) service_export= ;;
esac

{
  if (($#)); then
    printf 'Additional sbatch arguments:'
    printf ' %q' "$@"
    printf '\n'
  fi
  echo "Submitting validated ${config_file}..."
} | tee -a "${preflight_log}"

submission=$(sbatch --chdir="${run_dir}" \
  --output="${run_dir}/slurm-%j.out" \
  --error="${run_dir}/slurm-%j.err" \
  --export="ALL,FFNO_SUBMITTED_REPO_DIR=${package_dir},FFNOML_RUN_DIR=${run_dir},FFNO_SITE_ENV=${site_environment},FFNO_INVERSION_CONFIG=${config_file},FFNO_INVERSION_FACTORY=${factory_file}${service_export}" \
  "$@" "${batch_script}")
echo "${submission}" | tee -a "${preflight_log}"
job_id=$(awk '/Submitted batch job/ {print $4}' <<<"${submission}")
if [[ -n "${job_id}" ]]; then
  cp -- "${preflight_log}" "${preflight_dir}/preflight-${job_id}.log"
  echo "Preflight report saved: ${preflight_dir}/preflight-${job_id}.log"
fi
