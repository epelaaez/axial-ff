#!/usr/bin/env bash
set -euo pipefail

# Signal-injection closure study. Each line of points.txt is one Asimov fit: the production XML
# xml/asimov/<fit>.xml, fake data = the MC prediction with the axial signal spline(s) set to a
# known value (--inject-systs) and every other spline at its CV, fitted exactly like the
# production fits (CNP, iterated frozen covariance via xml/iterate_frozen.sh, profile stage with
# the MCMC chain). Because data and fit use the same MC, no model difference enters: with a flat
# prior the best fit must return the injected value with chi2 = 0, with a Gaussian prior it is
# pulled towards the prior by a predictable amount. Analysed by
# python/notebooks/28_signal_injection_closure.ipynb.
#
# Layout: OUTPUT_ROOT/closure_study_fit_results/<fit>/, outputs named <fit>_<label>_* where label is
# points.txt's second column (iterations <fit>_<label>_it<k>_global_fit.txt, reference
# <fit>_<label>_cov_reference.txt, final <fit>_<label>_PROfile.root and _global_fit.txt, logs
# profile_<label>.log and <label>_it<k>.log). The first point of each fit runs alone so that it
# alone writes the fit's *.bin caches; all other points then share them, JOBS at a time.
# Finished points (their _PROfile.root exists) are skipped, so the script resumes.
#
# STAGES=surface (after the fits): the two-dimensional profile scan of the two signal pulls of the
# z-expansion points, exactly the surface stage of xml/run_all.sh (same limits from
# python/scripts/profile_surface.py, same grid, covariance frozen at the point's reference).
# It gives the Delta chi^2 <= 1 band of F_A(Q^2) and the two-dimensional regions of notebook 28.
# Output <fit>_<label>_scan2d_surface.txt; dipole points have a single signal parameter and need none.

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
xml_dir="$(cd -- "${XML_DIR:-${script_dir}/../asimov}" && pwd)"
iterate_script="${script_dir}/../iterate_frozen.sh"
manifest="${MANIFEST:-${script_dir}/points.txt}"
output_root="${OUTPUT_ROOT:-/nevis/hopper/data/epelaez/axial_mass_cnpmu_iterfrozen}"
study_output="${output_root}/${STUDY_NAME:-closure_study}_fit_results"
profit_bin="${PROFIT_BIN:-/nevis/riverside/share/epelaez/PROfit/build/bin/PROfit}"
nthreads="${NTHREADS:-8}"
max_jobs="${JOBS:-4}"
mcmc_iterations="${MCMC_ITERATIONS:-500000}"
mcmc_burnin="${MCMC_BURNIN:-}"
dry_run="${DRY_RUN:-0}"
chi2="${CHI2:-CNP}"
stages="${STAGES:-fit}"
surface_grid="${SURFACE_GRID:-81}"
python_bin="${PYTHON_BIN:-${script_dir}/../../../.venv/bin/python}"

usage() {
    cat <<'USAGE'
Usage: ./run_all.sh [--fit NAME ...] [--point LABEL ...]

Runs every point of points.txt (see the header of this script and of points.txt).

Options:
  --fit NAME      only this fit (repeatable): ma, ma_uniform, minerva_k6_nuisance,
                  minerva_k6_uniform_nuisance
  --point LABEL   only this point label, e.g. MA_m2 or P1_1_P2_m1 (repeatable)
  -h, --help      show this help

Environment:
  JOBS=4 NTHREADS=8        fits at the same time / threads per fit (4 x 8 fills 32 cores)
  MCMC_ITERATIONS=500000   chain length of the profile stage (as the production fits)
  MCMC_BURNIN              PROfit default unless set
  CHI2=CNP                 statistic (as production)
  STAGES=fit               fit (default) and/or surface: two-dimensional scan of the z-expansion
                           points that have their fit (SURFACE_GRID=81 points per axis,
                           SURFACE_FORCE=1 to redo); about an hour per point on 16 threads
  TOL, MAX_ITER, PROFIT_SEED  passed on to iterate_frozen.sh
  XML_DIR=../asimov        directory holding <fit>.xml (a test configuration elsewhere)
  MANIFEST=points.txt      point list
  STUDY_NAME=closure_study outputs go to OUTPUT_ROOT/<STUDY_NAME>_fit_results/<fit>/
  OUTPUT_ROOT, PROFIT_BIN, DRY_RUN=1
USAGE
}

requested_fits=()
requested_points=()
while (($#)); do
    case "$1" in
        --fit) requested_fits+=("$2"); shift ;;
        --point) requested_points+=("$2"); shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
    shift
done

contains() {
    local needle="$1"; shift
    local item
    for item in "$@"; do [[ "${item}" == "${needle}" ]] && return 0; done
    return 1
}

if [[ ! -x "${profit_bin}" && "${dry_run}" != "1" ]]; then
    echo "PROfit executable is not available: ${profit_bin}" >&2
    exit 1
fi
metric_args=()
[[ "${chi2,,}" != "neyman" ]] && metric_args=(--chi2 "${chi2}")

# points grouped by fit, in file order
fits=()
declare -A fit_points=()
while read -r fit label rest; do
    [[ -z "${fit}" || "${fit}" == \#* ]] && continue
    if ((${#requested_fits[@]})) && ! contains "${fit}" "${requested_fits[@]}"; then continue; fi
    if ((${#requested_points[@]})) && ! contains "${label}" "${requested_points[@]}"; then continue; fi
    [[ -f "${xml_dir}/${fit}.xml" ]] || { echo "No ${xml_dir}/${fit}.xml" >&2; exit 2; }
    [[ -n "${fit_points[${fit}]+x}" ]] || { fits+=("${fit}"); fit_points[${fit}]=""; }
    fit_points[${fit}]+="${label} ${rest}"$'\n'
done < "${manifest}"
((${#fits[@]})) || { echo "Nothing selected from ${manifest}." >&2; exit 2; }

run_surface() {
    # run_surface <fit> <label> <spline> <value> ...: scan of the two signal pulls, same fake data
    local fit="$1" label="$2"
    shift 2
    local dir="${study_output}/${fit}"
    local profile_root="${dir}/${fit}_${label}_PROfile.root"
    local tag="${label}_scan2d"
    local surface_file="${dir}/${fit}_${tag}_surface.txt"
    if [[ ! -f "${profile_root}" ]]; then
        [[ "${dry_run}" == "1" ]] || echo "skipped ${fit}/${label}: no fit yet" >&2
        return 0
    fi
    if [[ "${SURFACE_FORCE:-0}" != "1" && -s "${surface_file}" ]] \
        && [[ "$(head -n 1 "${surface_file}")" == "Dimensions: ${surface_grid} ${surface_grid}" ]]; then
        return 0
    fi
    local options status=0
    options="$("${python_bin}" "${script_dir}/../../python/scripts/profile_surface.py" \
        --arguments "${profile_root}" --grid "${surface_grid}")" || status=$?
    ((status == 3)) && return 0     # not a fit with two signal pulls (dipole): nothing to scan
    ((status == 0)) && [[ -n "${options}" ]] || { echo "FAILED ${fit}/${label}: surface limits" >&2; return 1; }
    local surface_args
    read -r -a surface_args <<< "${options}"
    local cmd=("${profit_bin}" --xml "${xml_dir}/${fit}.xml" --tag "${fit}" --output "${tag}" --nthread "${nthreads}"
               --log "surface_${label}.log" --seed "${PROFIT_SEED:-1}" --fit-options latin_phys_only 0
               "${metric_args[@]}" --inject-systs "$@"
               --frozen-cov --cov-reference-file "${dir}/${fit}_${label}_cov_reference.txt"
               surface "${surface_args[@]}")
    if [[ "${dry_run}" == "1" ]]; then
        printf '(cd %q &&' "${dir}"; printf ' %q' "${cmd[@]}"; printf ')\n'
        return 0
    fi
    local start=${SECONDS}
    (cd "${dir}" && "${cmd[@]}" > "surface_${label}.out" 2>&1) && [[ -s "${surface_file}" ]] \
        || { echo "FAILED ${fit}/${label}: surface (see ${dir}/surface_${label}.out)" >&2; return 1; }
    # Minimum at the best fit, and projections equal to the one-dimensional scans.
    "${python_bin}" "${script_dir}/../../python/scripts/profile_surface.py" --validate "${surface_file}" "${profile_root}" \
        > "${dir}/surface_validation_${label}.txt" 2>&1 \
        || echo "WARNING ${fit}/${label}: surface validation failed (see ${dir}/surface_validation_${label}.txt)" >&2
    echo "done   ${fit}/${label} surface  $((SECONDS - start)) s"
}

run_point() {
    # run_point <fit> <label> <spline> <value> [<spline> <value> ...]
    local fit="$1" label="$2"
    shift 2
    [[ " ${stages} " == *" fit "* ]] || return 0
    local dir="${study_output}/${fit}"
    local xml="${xml_dir}/${fit}.xml"
    local result="${dir}/${fit}_${label}_PROfile.root"
    [[ -f "${result}" ]] && return 0
    local base=("${profit_bin}" --xml "${xml}" --tag "${fit}" --nthread "${nthreads}" "${metric_args[@]}" --inject-systs "$@")
    local fit_options=(latin_phys_only 0 MCMC-Iterations "${mcmc_iterations}")
    [[ -n "${mcmc_burnin}" ]] && fit_options+=(MCMC-Burnin "${mcmc_burnin}")
    local profile=("${base[@]}" --output "${label}" --log "profile_${label}.log"
                   --seed "${PROFIT_SEED:-1}" --fit-options "${fit_options[@]}"
                   --frozen-cov --cov-reference-file "${dir}/${fit}_${label}_cov_reference.txt"
                   profile --mcmc-correlations)
    if [[ "${dry_run}" == "1" ]]; then
        "${iterate_script}" "${dir}" "${fit}" "${label}_" "${base[@]}"
        printf '(cd %q &&' "${dir}"; printf ' %q' "${profile[@]}"; printf ')\n'
        return 0
    fi
    local start=${SECONDS}
    "${iterate_script}" "${dir}" "${fit}" "${label}_" "${base[@]}" || { echo "FAILED ${fit}/${label}: iterations" >&2; return 1; }
    (cd "${dir}" && "${profile[@]}" > "profile_${label}.out" 2>&1) && [[ -f "${result}" ]] \
        || { echo "FAILED ${fit}/${label}: profile stage (see ${dir}/profile_${label}.out)" >&2; return 1; }
    "${iterate_script}" --check "${dir}" "${fit}" "${label}_" "${label}"
    echo "done   ${fit}/${label}  $((SECONDS - start)) s"
}

failures="$(mktemp)"
trap 'rm -f "${failures}"' EXIT
[[ "${dry_run}" == "1" ]] && max_jobs=1
throttle() { while (($(jobs -rp | wc -l) >= max_jobs)); do wait -n || true; done; }

for stage in ${stages}; do
    [[ "${stage}" == "fit" || "${stage}" == "surface" ]] || { echo "Unknown stage: ${stage} (fit, surface)" >&2; exit 2; }
done
echo "==> ${#fits[@]} fits, stages: ${stages}, ${max_jobs} jobs x ${nthreads} threads, ${mcmc_iterations} MCMC iterations -> ${study_output}"
if [[ "${dry_run}" != "1" ]]; then
    mkdir -p "${study_output}"
    profit_src="$(dirname -- "$(dirname -- "$(dirname -- "${profit_bin}")")")"
    { git -C "${profit_src}" log -1 --format='PROfit %H %cd'; git -C "${profit_src}" status --short; } \
        > "${study_output}/profit_version.txt" 2>/dev/null || true
fi

# Phase 1: the first point of every fit (one per fit, so each fit builds its caches once).
for fit in "${fits[@]}"; do
    [[ "${dry_run}" == "1" ]] || mkdir -p "${study_output}/${fit}"
    read -r label rest <<< "$(head -n 1 <<< "${fit_points[${fit}]}")"
    throttle
    { run_point "${fit}" "${label}" ${rest} || echo "${fit} ${label}" >> "${failures}"; } &
done
wait
# Phase 2: every other point, JOBS at a time. A fit whose first point failed is skipped.
for fit in "${fits[@]}"; do
    if grep -q "^${fit} " "${failures}"; then
        echo "skipping the other points of ${fit}: its first point failed" >&2
        continue
    fi
    while read -r label rest; do
        [[ -z "${label}" ]] && continue
        throttle
        { run_point "${fit}" "${label}" ${rest} || echo "${fit} ${label}" >> "${failures}"; } &
    done < <(tail -n +2 <<< "${fit_points[${fit}]}")
done
wait

# Surfaces: after the fits, every selected point that has one (they only read the caches).
if [[ " ${stages} " == *" surface "* ]]; then
    for fit in "${fits[@]}"; do
        while read -r label rest; do
            [[ -z "${label}" ]] && continue
            throttle
            { run_surface "${fit}" "${label}" ${rest} || echo "${fit} ${label} surface" >> "${failures}"; } &
        done <<< "${fit_points[${fit}]}"
    done
    wait
fi

if [[ "${dry_run}" != "1" ]]; then
    mismatches=$(find "${study_output}" -name '*reference_mismatch.txt' | sort)
    [[ -n "${mismatches}" ]] && { echo "Profile best fit away from its covariance reference:" >&2; sed 's/^/  /' <<< "${mismatches}" >&2; }
fi
if [[ -s "${failures}" ]]; then
    echo "Failed (fit label):" >&2
    sed 's/^/  /' "${failures}" >&2
    exit 1
fi
