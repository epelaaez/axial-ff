#!/usr/bin/env bash
set -uo pipefail

# Everything again with the signal-only covariance iteration (COV_REFERENCE=signal, see
# xml/iterate_frozen.sh), into its OWN results root next to the current one, so the two can be compared
# before anything is replaced (2026-12-09). NOT ADOPTED (2026-12-12): the default method and root are the
# full iteration again; this script is kept as the record of how axial_mass_cnpmu_itersignal was filled. Nothing below axial_mass_cnpmu_iterfrozen is written; its
# *.bin input caches are only read (copied, step caches) so that no fit re-reads the 19 GB input.
#
# Steps, in this order (most important first; each resumes where it stopped):
#   caches      copy the *.bin caches of the current root (22 GB; valid: same XMLs, same inputs)
#   production  the 42 production fits, plot + profile stages          (~1.5 h on 2026-12-08)
#   surfaces    all-pairs profile surfaces of the production fits      (~1 h)
#   toys        closure toys, all ensembles, with their profile stage  (several hours)
#   toysurf     two-dimensional scans of the z-expansion closure toys
#   closure     the 74 Asimov closure fits
#   studies     injection, nuisance ladder, binning, low-p_n, one-dimensional (~12 h on 2026-12-08)
#
# Usage: ./run_signal_reference.sh [step ...]     (default: all steps, in the order above)
# Environment: NEW_ROOT, OLD_ROOT, TOY_JOBS=14, TOY_NTHREADS=2, DRY_RUN=1 (prints the runner commands).

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
old_root="${OLD_ROOT:-/nevis/hopper/data/epelaez/axial_mass_cnpmu_iterfrozen}"
export OUTPUT_ROOT="${NEW_ROOT:-/nevis/hopper/data/epelaez/axial_mass_cnpmu_itersignal}"
export COV_REFERENCE=signal
dry_run="${DRY_RUN:-0}"
[[ "${OUTPUT_ROOT}" != "${old_root}" ]] || { echo "NEW_ROOT must differ from OLD_ROOT" >&2; exit 2; }

all_steps=(caches production surfaces toys toysurf closure studies)
steps=("$@"); ((${#steps[@]})) || steps=("${all_steps[@]}")
for step in "${steps[@]}"; do
    [[ " ${all_steps[*]} " == *" ${step} "* ]] || { echo "No such step: ${step} (${all_steps[*]})" >&2; exit 2; }
done
log_dir="${OUTPUT_ROOT}/logs"
[[ "${dry_run}" == "1" ]] || mkdir -p "${log_dir}"
stamp="$(date +%Y%m%d_%H%M%S)"
failed=()

run() {
    # run <name> <command...>
    local name="$1"; shift
    echo "==> [$(date '+%F %T')] ${name}: $*"
    if [[ "${dry_run}" == "1" ]]; then echo "    (dry run)"; return 0; fi
    "$@" > "${log_dir}/${stamp}_signalref_${name}.log" 2>&1 \
        || { failed+=("${name}"); echo "!!! ${name} FAILED (log: ${log_dir}/${stamp}_signalref_${name}.log); continuing"; }
}

surfaces() {
    # as the production step of run_cnp_iterfrozen.sh: the three families side by side
    local family pids=() status=0
    local -A skip=([asimov]="--no-nuwro --no-opendata" [nuwro]="--no-asimov --no-opendata" [opendata]="--no-asimov --no-nuwro")
    for family in asimov nuwro opendata; do
        # shellcheck disable=SC2086
        STAGES=surface SURFACE_PAIRS=all NTHREADS=10 "${script_dir}/run_all.sh" ${skip[${family}]} \
            > "${log_dir}/${stamp}_signalref_surfaces_${family}.log" 2>&1 &
        pids+=("$!")
    done
    for pid in "${pids[@]}"; do wait "${pid}" || status=1; done
    return "${status}"
}

toys() {
    JOBS="${TOY_JOBS:-14}" NTHREADS="${TOY_NTHREADS:-2}" "${script_dir}/pseudo_experiments/run_toys.sh" \
        --ensemble closure --ensemble covshift --method iterfrozen "$@"
}

trap 'trap - INT TERM; echo "interrupted: stopping all child processes" >&2; kill 0' INT TERM
echo "==> signal-only covariance iteration -> ${OUTPUT_ROOT} (steps: ${steps[*]})"
for step in "${steps[@]}"; do
    case "${step}" in
        caches)     run caches rsync -a --prune-empty-dirs --exclude='/spline_ladder/' --exclude='/logs/' \
                        --include='*/' --include='*.bin' --exclude='*' "${old_root}/" "${OUTPUT_ROOT}/" ;;
        production) run production "${script_dir}/run_cnp_iterfrozen.sh" --only production ;;
        surfaces)   run surfaces surfaces ;;
        toys)       run toys toys ;;
        toysurf)    run toysurf toys --surface ;;
        closure)    run closure "${script_dir}/closure_study/run_all.sh" ;;
        studies)    run studies "${script_dir}/run_cnp_iterfrozen.sh" --only injection --only ladder --only binning --only lowpn --only oned ;;
    esac
done
echo "==> [$(date '+%F %T')] finished"
if ((${#failed[@]})); then echo "Failed steps: ${failed[*]}" >&2; exit 1; fi
