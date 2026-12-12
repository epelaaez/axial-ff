#!/usr/bin/env bash
set -euo pipefail

# Pseudo-experiments for the covariance-treatment study: each toy is one PROfit
# --pseudo-experiment (floated splines thrown from their priors unless held by --inject-systs,
# covariance shift scaled by the thrown prediction, Poisson) followed by a global fit, once per
# METHOD on the SAME pseudo-data (same --seed). Analysed by python/scripts/collect_pseudo_experiments.py
# (tables/pseudo_experiments/toys.csv).
#
# Ensembles (fit XML from xml/asimov, i.e. the production configuration):
#   A        ma                            nothing held: M_A and the knobs thrown from their priors
#                                          (calibration of the published posterior)
#   B10/B11/B12  ma_uniform                M_A held at 1.0 / 1.1 / 1.2 GeV, knobs thrown
#                                          (bias against a fixed truth, no M_A prior pull)
#   C00/C12  minerva_k6_uniform_nuisance   (PCA1, PCA2) held at (0, 0) / (0, -1.2), knobs thrown
#                                          (can the z expansion recover an injected F_A with a uniform prior;
#                                          (0, -1.2) is close to the open-data best fit)
#   D        minerva_k6_nuisance           nothing held: PCA1, PCA2 and the knobs thrown from their priors
#            (A and D are the prior-calibration ensembles of the closure study: the truth is drawn from
#            the same prior the fit uses, so its rank within each posterior should be uniform)
#
# Closure study (2026-12-08, python/notebooks/28_signal_injection_closure.ipynb section 7): the signal is held
# at a fixed truth, two levels of fluctuation.
#   S<point>  stat only: Asimov at the truth (every other spline at its CV), Poisson-thrown (--poisson-throw)
#   F<point>  stat + syst: --pseudo-experiment, i.e. every other floated spline from its prior, a covariance
#             shift and Poisson
#   V<point>  covariance shift only (2026-12-08): --pseudo-experiment with the five floated knobs held at 0,
#             so only the covariance shift and Poisson vary; F minus V isolates the bias from the knob throws.
#             VM11 and VZ00 only (--ensemble covshift)
#   points    M09/M11/M13 = ma_uniform at M_A 0.9/1.1/1.3 GeV (MaCCQE -2/0/2);
#             Z00/Z0m12/Z2m2 = minerva_k6_uniform_nuisance at (PCA1, PCA2) = (0, 0)/(0, -1.2)/(2, -2)
# Every iterfrozen toy of these ensembles (and of A and D) ends with a profile stage at its converged
# reference (FINAL_PROFILE=1), which gives the profile-likelihood intervals next to the posterior.
#
# Methods (PROfit develop >= 9e9d61c), named with --method:
#   rescaled    PROfit default: M rebuilt from the prediction at every tested point
#   frozencov   --frozen-cov, M held at the CV prediction
#   iterfrozen  --frozen-cov iterated: the frozencov fit of the same toy is iteration 0 (run first
#               if it is not there yet), then the fit is repeated with --cov-reference-file = the
#               previous best fit until no parameter moves by more than TOL (at most MAX_ITER
#               refits). Every refit overwrites <fit>_<ensemble>_iterfrozen_s<seed>*, so the files
#               left are those of the last iteration (M frozen at the fixed point within TOL);
#               *_trajectory.txt lists chi2 and max |delta| per iteration and *.converged marks success.
#   itersignal  (2026-12-09) as iterfrozen, but the reference of each refit keeps only the SIGNAL parameters
#               of the previous best fit and puts every floated knob back to its CV: the covariance has the
#               size that goes with the fitted F_A, without following the knob fluctuations (see xml/spline_ladder_study; not
#               adopted, 1,000 toys show no smaller bias than iterfrozen). No profile stage. COV_REFERENCE=signal
#               makes --method iterfrozen use this reference under its own file names, profile stage included
#               (how axial_mass_cnpmu_itersignal was filled); the default COV_REFERENCE=bestfit is the full iteration. Files: <fit>_<ensemble>_itersignal_s<seed>*.
#   lndet       --lndet (not pursued, kept for reference)
#
# Statistic: CHI2 (CNP default; neyman, pearson) goes to every method. Every fit passes
# --fit-options latin_phys_only 0 (see xml/iterate_frozen.sh); the toy's own --seed fixes the swarm.
#
# All toys of one fit share one directory, OUTPUT_ROOT/pseudo_experiments/<fit>/, so the input is
# processed into <fit>_*.bin once (the first toy runs alone for that) and every later toy loads it.
# Finished toys (their *_PROglobal.root exists) are skipped, so the script can be rerun to extend
# or resume. Do not rebuild PROfit in the middle of a campaign.

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# XML_DIR / CLOSURE_OUTPUT: other fit XMLs under the same ensemble names, in their own output tree (own
# *.bin caches: PROfit's cache key ignores the systematic types). Used by xml/spline_ladder_study/run_ladder.sh.
xml_dir="${XML_DIR:-${script_dir}/../asimov}"
output_root="${OUTPUT_ROOT:-/nevis/hopper/data/epelaez/axial_mass_cnpmu_iterfrozen}"
study_output="${output_root}/pseudo_experiments"
# Closure-study ensembles get their own tree (separate *.bin caches; the older ensembles' caches there
# predate the 2026-12-08 [-3, 3] switch range, and restrict= is stored in *_syst.bin).
closure_output="${CLOSURE_OUTPUT:-${output_root}/closure_toys}"
profit_bin="${PROFIT_BIN:-/nevis/riverside/share/epelaez/PROfit/build/bin/PROfit}"
nthreads="${NTHREADS:-2}"
max_jobs="${JOBS:-12}"
mcmc_iterations="${MCMC_ITERATIONS:-20000}"
dry_run="${DRY_RUN:-0}"
keep_pdfs="${KEEP_PDFS:-0}"

declare -A ENSEMBLE_FIT=(
    [A]=ma [B10]=ma_uniform [B11]=ma_uniform [B12]=ma_uniform
    [C00]=minerva_k6_uniform_nuisance [C12]=minerva_k6_uniform_nuisance [D]=minerva_k6_nuisance
)
declare -A ENSEMBLE_INJECT=()
declare -A ENSEMBLE_THROW=()   # --pseudo-experiment unless set
for level in S F; do
    for point in M09:-2 M11:0 M13:2; do
        ENSEMBLE_FIT[${level}${point%%:*}]=ma_uniform
        ENSEMBLE_INJECT[${level}${point%%:*}]="MaCCQE_UBGenie ${point##*:}"
    done
    for point in Z00:0:0 Z0m12:0:-1.2 Z2m2:2:-2; do
        IFS=: read -r name p1 p2 <<< "${point}"
        ENSEMBLE_FIT[${level}${name}]=minerva_k6_uniform_nuisance
        ENSEMBLE_INJECT[${level}${name}]="weight_spline_FAzexpMinervaK6PCA1 ${p1} weight_spline_FAzexpMinervaK6PCA2 ${p2}"
    done
done
FLOATED_KNOBS_AT_0="RPA_CCQE_UBGenie 0 FrCEx_N_UBGenie 0 MFP_N_UBGenie 0 XSecShape_CCMEC_UBGenie 0 DecayAngMEC_UBGenie 0"
for point in M11 Z00; do
    ENSEMBLE_FIT[V${point}]=${ENSEMBLE_FIT[F${point}]}
    ENSEMBLE_INJECT[V${point}]="${ENSEMBLE_INJECT[F${point}]} ${FLOATED_KNOBS_AT_0}"
done
COVSHIFT_ENSEMBLES="VM11 VZ00"
for ensemble in "${!ENSEMBLE_FIT[@]}"; do
    [[ "${ensemble}" == S* ]] && ENSEMBLE_THROW[${ensemble}]="--poisson-throw"
done
CLOSURE_ENSEMBLES="SM09 SM11 SM13 SZ00 SZ0m12 SZ2m2 FM09 FM11 FM13 FZ00 FZ0m12 FZ2m2 A D"
ALL_CLOSURE_ENSEMBLES="${CLOSURE_ENSEMBLES} ${COVSHIFT_ENSEMBLES}"   # output routing and final profile
final_profile="${FINAL_PROFILE:-1}"
frozen_profile="${FROZEN_PROFILE:-0}"   # 1: --method frozencov adds a profile stage (covariance at the CV) to closure toys
ENSEMBLE_INJECT+=(
    [A]="" [D]=""
    [B10]="MaCCQE_UBGenie -1" [B11]="MaCCQE_UBGenie 0" [B12]="MaCCQE_UBGenie 1"
    [C00]="weight_spline_FAzexpMinervaK6PCA1 0 weight_spline_FAzexpMinervaK6PCA2 0"
    [C12]="weight_spline_FAzexpMinervaK6PCA1 0 weight_spline_FAzexpMinervaK6PCA2 -1.2"
)
declare -A METHOD_ARGS=( [rescaled]="" [frozencov]="--frozen-cov" [iterfrozen]="--frozen-cov" [itersignal]="--frozen-cov" [lndet]="--lndet" )
tol="${TOL:-0.01}"
max_iter="${MAX_ITER:-30}"
chi2="${CHI2:-CNP}"
metric_args=()
[[ "${chi2,,}" != "neyman" ]] && metric_args=(--chi2 "${chi2}")
frozen_args=(--frozen-cov)

usage() {
    cat <<'USAGE'
Usage: ./run_toys.sh --ensemble NAME [--ensemble NAME ...] [options]

Options:
  --ensemble NAME    A, B10, B11, B12, C00, C12, D, or a closure ensemble S<point>/F<point> (repeatable;
                     see the header of this script); --ensemble closure = all closure-study ensembles,
                     --ensemble covshift = the covariance-shift-only ensembles VM11, VZ00
  --method NAME      rescaled, frozencov, iterfrozen, itersignal or lndet (repeatable; default: rescaled
                     frozencov iterfrozen; iterfrozen produces the frozencov fit as well)
  --seeds FIRST-LAST Seeds to run, e.g. 1-200 (default 1-200)
  --surface          Run no fit: add the two-dimensional profile scan (SURFACE_GRID=41 points per axis)
                     to every converged z-expansion closure toy of the chosen ensembles that has its
                     profile stage (dipole ensembles are skipped)
  --smoke            Two seeds only, PDFs kept, timing printed: use it once before a campaign
  -h, --help         Show this help

Environment:
  JOBS=12              toys fitted at the same time
  NTHREADS=2           threads per toy
  MCMC_ITERATIONS=20000  chain length per toy
  KEEP_PDFS=1          keep the per-toy PDFs (deleted by default)
  TOL=0.01, MAX_ITER=30 iterfrozen: convergence threshold (largest parameter change, prior sigma)
                       and the largest number of refits
  CHI2=CNP             statistic for every method (default; neyman, pearson)
  FINAL_PROFILE=1      closure ensembles: profile stage after an iterfrozen toy converges
  FROZEN_PROFILE=1     closure ensembles, --method frozencov only: profile stage with the covariance at the CV
                       as well (2026-12-11, comparison of the covariance references). Run it on its own,
                       never at the same time as iterfrozen / itersignal toys of the same seeds
  OUTPUT_ROOT, PROFIT_BIN, DRY_RUN=1
USAGE
}

ensembles=()
methods=()
seed_first=1
seed_last=200
smoke=0
surface_only=0
python_bin="${PYTHON_BIN:-${script_dir}/../../../.venv/bin/python}"
surface_grid="${SURFACE_GRID:-41}"
while (($#)); do
    case "$1" in
        --ensemble) case "$2" in
                        closure)  read -r -a more <<< "${CLOSURE_ENSEMBLES}"; ensembles+=("${more[@]}") ;;
                        covshift) read -r -a more <<< "${COVSHIFT_ENSEMBLES}"; ensembles+=("${more[@]}") ;;
                        *) ensembles+=("$2") ;;
                    esac; shift ;;
        --method) methods+=("$2"); shift ;;
        --seeds) seed_first="${2%-*}"; seed_last="${2#*-}"; shift ;;
        --smoke) smoke=1 ;;
        --surface) surface_only=1 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
    shift
done
((${#ensembles[@]})) || { usage >&2; exit 2; }
((${#methods[@]})) || methods=(rescaled frozencov iterfrozen)
for ensemble in "${ensembles[@]}"; do
    [[ -n "${ENSEMBLE_FIT[${ensemble}]:-}" ]] || { echo "No such ensemble: ${ensemble}" >&2; exit 2; }
done
for method in "${methods[@]}"; do
    [[ -n "${METHOD_ARGS[${method}]+x}" ]] || { echo "No such method: ${method}" >&2; exit 2; }
done
# iterfrozen runs the frozencov fit of its toy itself (as iteration 0): launching both as separate
# jobs would run that fit twice at the same time, so frozencov is dropped from the job list.
if [[ " ${methods[*]} " == *" iterfrozen "* || " ${methods[*]} " == *" itersignal "* ]]; then
    kept=()
    for method in "${methods[@]}"; do [[ "${method}" == "frozencov" ]] || kept+=("${method}"); done
    methods=("${kept[@]}")
fi
if [[ "${smoke}" == "1" ]]; then
    seed_last=$((seed_first + 1))
    keep_pdfs=1
fi
[[ -x "${profit_bin}" ]] || { echo "PROfit executable is not available: ${profit_bin}" >&2; exit 1; }

# max_abs_delta <previous global_fit.txt> <current global_fit.txt>: largest |change| over the
# parameters, matched by position (same helper as xml/iterate_frozen.sh).
max_abs_delta() {
    awk -F' : ' '
        FNR == 1 { file++ ; n = 0 }
        NF < 2 { next }
        { n++; value = $NF; name = $0; sub(/ : [^:]*$/, "", name) }
        file == 1 { names[n] = name; previous[n] = value; count = n }
        file == 2 {
            if (name != names[n]) bad = 1
            d = value - previous[n]; if (d < 0) d = -d
            if (d > max) max = d
            count2 = n
        }
        END { if (bad || count != count2 || count == 0) exit 1; printf "%.6f\n", max }
    ' "$1" "$2"
}

ensemble_dir() {
    if [[ " ${ALL_CLOSURE_ENSEMBLES} " == *" $1 "* ]]; then
        echo "${closure_output}/${ENSEMBLE_FIT[$1]}"
    else
        echo "${study_output}/${ENSEMBLE_FIT[$1]}"
    fi
}

wants_profile() {
    [[ "${final_profile}" == "1" && " ${ALL_CLOSURE_ENSEMBLES} " == *" $1 "* ]]
}

run_final_profile() {
    # run_final_profile <ensemble> <seed>: profile stage of a converged iterfrozen toy, covariance frozen at
    # its converged best fit (<name>_cov_reference.txt). Writes <name>_PROfile.root (profile-likelihood
    # intervals in one_sigma_errs, chain) and overwrites <name>_global_fit.txt with the profile best fit;
    # <name>.mismatch holds max |delta| when that best fit is more than TOL from the reference.
    # run_final_profile <ensemble> <seed> frozencov (FROZEN_PROFILE=1): the same for the frozencov fit, covariance
    # at the CV (no reference file). Its global best fit, which is iteration 0 of the iterated methods, is kept
    # as <name>_first_fit.txt before the profile stage overwrites <name>_global_fit.txt.
    local ensemble="$1" seed="$2" method="${3:-iterfrozen}"
    local fit="${ENSEMBLE_FIT[${ensemble}]}"
    local dir; dir="$(ensemble_dir "${ensemble}")"
    local name="${fit}_${ensemble}_${method}_s${seed}"
    local reference="${dir}/${name}_cov_reference.txt"
    local reference_args=(--cov-reference-file "${reference}")
    [[ -f "${dir}/${name}_PROfile.root" ]] && return 0
    if [[ "${method}" == "frozencov" ]]; then
        reference="${dir}/${name}_first_fit.txt"
        reference_args=()
        [[ -s "${reference}" ]] || cp "${dir}/${name}_global_fit.txt" "${reference}" || return 1
    fi
    [[ -s "${reference}" ]] || { echo "FAILED ${name}: no ${reference} for the profile stage" >&2; return 1; }
    local inject=()
    read -r -a inject <<< "${ENSEMBLE_INJECT[${ensemble}]}"
    local cmd=("${profit_bin}" --xml "${xml_dir}/${fit}.xml" --tag "${fit}" --output "${ensemble}_${method}_s${seed}"
               --nthread "${nthreads}" --seed "${seed}" --log "${name}_profile.log" ${ENSEMBLE_THROW[${ensemble}]:---pseudo-experiment})
    ((${#inject[@]})) && cmd+=(--inject-systs "${inject[@]}")
    cmd+=("${metric_args[@]}" "${frozen_args[@]}" "${reference_args[@]}" --fit-options latin_phys_only 0 MCMC-Iterations "${mcmc_iterations}" profile --mcmc-correlations)
    (cd "${dir}" && "${cmd[@]}" > "${name}_profile.out" 2>&1) && [[ -f "${dir}/${name}_PROfile.root" ]] \
        || { echo "FAILED ${name} profile stage (see ${dir}/${name}_profile.out)" >&2; return 1; }
    # Compare like with like: with the signal-only reference the knobs are 0 in the reference file, so the
    # profile best fit is masked the same way first (otherwise every toy is flagged with its largest knob pull).
    local delta compare="${dir}/${name}_global_fit.txt"
    if [[ "${method}" != "frozencov" ]]; then
        compare="${dir}/${name}_profile_masked.txt"
        make_reference "${method}" "${dir}/${name}_global_fit.txt" "${compare}"
    fi
    delta="$(max_abs_delta "${reference}" "${compare}")" || delta=nan
    [[ "${method}" != "frozencov" ]] && rm -f "${compare}"
    if [[ "${delta}" == nan ]] || ! awk -v d="${delta}" -v t="${tol}" 'BEGIN { exit !(d < t) }'; then
        echo "${delta}" > "${dir}/${name}.mismatch"
    fi
    [[ "${keep_pdfs}" == "1" ]] || rm -f "${dir}/${name}"*.pdf
}

run_surface() {
    # run_surface <ensemble> <seed>: two-dimensional profile scan of the two signal pulls of a converged
    # closure toy that has its profile stage (z-expansion fits only; --surface). Same pseudo-data (seed,
    # throw, held splines), same frozen covariance reference and search options as that profile stage;
    # limits from the toy's own one-dimensional Delta chi^2 <= 3.84 intervals. Writes
    # <name>_scan2d_surface.txt, read by python/scripts/collect_pseudo_experiments.py for the F_A interval.
    local ensemble="$1" seed="$2"
    local fit="${ENSEMBLE_FIT[${ensemble}]}"
    local dir; dir="$(ensemble_dir "${ensemble}")"
    local name="${fit}_${ensemble}_iterfrozen_s${seed}"
    local reference="${dir}/${name}_cov_reference.txt"
    [[ -s "${dir}/${name}_scan2d_surface.txt" ]] && return 0
    [[ -f "${dir}/${name}_PROfile.root" && -s "${reference}" ]] || return 0      # not converged: nothing to scan
    local options
    options="$("${python_bin}" "${script_dir}/../../python/scripts/profile_surface.py" \
        --arguments "${dir}/${name}_PROfile.root" --grid "${surface_grid}" 2> "${dir}/${name}_surface.out")" \
        || { echo "FAILED ${name} surface limits (see ${dir}/${name}_surface.out)" >&2; return 1; }
    local inject=() surface_args=()
    read -r -a inject <<< "${ENSEMBLE_INJECT[${ensemble}]}"
    read -r -a surface_args <<< "${options}"
    local cmd=("${profit_bin}" --xml "${xml_dir}/${fit}.xml" --tag "${fit}" --output "${ensemble}_iterfrozen_s${seed}_scan2d"
               --nthread "${nthreads}" --seed "${seed}" --log "${name}_surface.log" ${ENSEMBLE_THROW[${ensemble}]:---pseudo-experiment})
    ((${#inject[@]})) && cmd+=(--inject-systs "${inject[@]}")
    cmd+=("${metric_args[@]}" "${frozen_args[@]}" --cov-reference-file "${reference}" --fit-options latin_phys_only 0 surface "${surface_args[@]}")
    if [[ "${dry_run}" == "1" ]]; then
        printf '(cd %q &&' "${dir}"; printf ' %q' "${cmd[@]}"; printf ')\n'
        return 0
    fi
    local start=${SECONDS}
    (cd "${dir}" && "${cmd[@]}" >> "${name}_surface.out" 2>&1) && [[ -s "${dir}/${name}_scan2d_surface.txt" ]] \
        || { echo "FAILED ${name} surface (see ${dir}/${name}_surface.out)" >&2; return 1; }
    # keep the scan only: the log is ~3 MB per toy
    rm -f "${dir}/${name}_scan2d"*.pdf "${dir}/${name}_scan2d_surf.root" "${dir}/${name}_scan2d_global_fit.txt" "${dir}/${name}_surface.log"
    [[ "${smoke}" == "1" ]] && echo "done   ${name} surface  $((SECONDS - start)) s"
    return 0
}

make_reference() {
    # make_reference <method> <best fit file> <reference file>: the covariance reference of the next refit.
    # iterfrozen: the best fit itself. itersignal: the best fit with every non-signal parameter (the floated
    # knobs) set to 0, their CV in fit units; the signal parameters are MACCQE / MaCCQE and the FAzexp pulls.
    # COV_REFERENCE=signal (as xml/iterate_frozen.sh) makes --method iterfrozen do the same under its own
    # file names, profile stage included: how a whole results root is produced with the signal-only iteration.
    if [[ "$1" == "itersignal" || "${COV_REFERENCE:-bestfit}" == "signal" ]]; then
        awk -F' : ' 'NF < 2 { print; next }
                     { name = $0; sub(/ : [^:]*$/, "", name)
                       if (name ~ /^[ \t]*(MACCQE|MaCCQE|FAzexp|weight_spline_FAzexp)/) print; else print name " : 0" }' "$2" > "$3"
    else
        cp "$2" "$3"
    fi
}

run_iterated_toy() {
    # run_iterated_toy <ensemble> <seed> [iterfrozen|itersignal]: the iterated methods (see the header).
    # itersignal: the covariance reference of each refit is the previous best fit with every parameter
    # that is not a signal parameter put back to its CV (mask_to_signal), so the covariance follows the
    # fitted signal but not the fitted knobs. Convergence is still judged on the full best fit.
    local ensemble="$1" seed="$2" method="${3:-iterfrozen}"
    local fit="${ENSEMBLE_FIT[${ensemble}]}"
    local dir; dir="$(ensemble_dir "${ensemble}")"
    local name="${fit}_${ensemble}_${method}_s${seed}"
    local first="${dir}/${fit}_${ensemble}_frozencov_s${seed}_global_fit.txt"
    # after a FROZEN_PROFILE stage that file is the profile best fit; the global one is kept here
    [[ -s "${first%_global_fit.txt}_first_fit.txt" ]] && first="${first%_global_fit.txt}_first_fit.txt"
    if [[ -f "${dir}/${name}.converged" ]]; then
        [[ "${method}" == "iterfrozen" ]] && wants_profile "${ensemble}" && [[ "${dry_run}" != "1" ]] && { run_final_profile "${ensemble}" "${seed}" || return 1; }
        return 0
    fi
    if [[ "${dry_run}" == "1" ]]; then
        run_toy "${ensemble}" frozencov "${seed}"
        echo "    then, until max |delta| < ${tol} (at most ${max_iter} times): the same command with --output ${ensemble}_${method}_s${seed} --cov-reference-file <previous global_fit.txt$([[ "${method}" == "itersignal" || "${COV_REFERENCE:-bestfit}" == "signal" ]] && echo ", knobs put back to their CV")>"
        [[ "${method}" == "iterfrozen" ]] && wants_profile "${ensemble}" && echo "    then the same command with --log ${name}_profile.log --cov-reference-file ${name}_cov_reference.txt ... profile --mcmc-correlations"
        return 0
    fi
    # iterfrozen and itersignal of one toy share this first fit and may start at the same time: the lock
    # makes the second one wait instead of running the same PROfit command into the same files.
    (
        flock 9
        [[ -s "${first}" ]] || run_toy "${ensemble}" frozencov "${seed}"
    ) 9> "${first}.lock" || return 1
    rm -f "${first}.lock"
    [[ -s "${first}" ]] || { echo "FAILED ${name}: no ${first}" >&2; return 1; }
    local inject=()
    read -r -a inject <<< "${ENSEMBLE_INJECT[${ensemble}]}"
    local reference="${dir}/${name}_reference.txt" result="${dir}/${name}_global_fit.txt"
    local previous="${dir}/${name}_previous.txt"       # last best fit, unmasked: what convergence is judged on
    local k delta start=${SECONDS}
    cp "${first}" "${previous}"
    make_reference "${method}" "${previous}" "${reference}"
    printf 'iteration\tchi2\tmax_abs_delta\n' > "${dir}/${name}_trajectory.txt"
    for ((k = 1; k <= max_iter; k++)); do
        local cmd=("${profit_bin}" --xml "${xml_dir}/${fit}.xml" --tag "${fit}" --output "${ensemble}_${method}_s${seed}"
                   --nthread "${nthreads}" --seed "${seed}" --log "${name}.log" ${ENSEMBLE_THROW[${ensemble}]:---pseudo-experiment})
        ((${#inject[@]})) && cmd+=(--inject-systs "${inject[@]}")
        cmd+=("${metric_args[@]}" "${frozen_args[@]}" --cov-reference-file "${reference}" --fit-options latin_phys_only 0 MCMC-Iterations "${mcmc_iterations}" global --mcmc-correlations)
        rm -f "${result}"
        (cd "${dir}" && "${cmd[@]}" > "${name}.out" 2>&1) && [[ -s "${result}" ]] \
            || { echo "FAILED ${name} iteration ${k} (see ${dir}/${name}.out)" >&2; return 1; }
        delta="$(max_abs_delta "${previous}" "${result}")" || { echo "FAILED ${name}: parameter lists differ" >&2; return 1; }
        # chi2 of this refit (minimum at the covariance frozen at the previous best fit)
        printf '%s\t%s\t%s\n' "${k}" "$(sed -n '1s/.*chi2 = *\([^ ]*\).*/\1/p' "${result}")" "${delta}" >> "${dir}/${name}_trajectory.txt"
        if awk -v d="${delta}" -v t="${tol}" 'BEGIN { exit !(d < t) }'; then
            make_reference "${method}" "${result}" "${dir}/${name}_cov_reference.txt"
            touch "${dir}/${name}.converged"
            rm -f "${previous}"
            [[ "${keep_pdfs}" == "1" ]] || rm -f "${dir}/${name}"*.pdf
            if [[ "${method}" == "iterfrozen" ]] && wants_profile "${ensemble}"; then run_final_profile "${ensemble}" "${seed}" || return 1; fi
            [[ "${smoke}" == "1" ]] && echo "done   ${name}  ${k} refits, $((SECONDS - start)) s"
            return 0
        fi
        cp "${result}" "${previous}"
        make_reference "${method}" "${previous}" "${reference}"
    done
    [[ "${keep_pdfs}" == "1" ]] || rm -f "${dir}/${name}"*.pdf
    echo "NOT CONVERGED ${name} after ${max_iter} refits (last max |delta| ${delta})" >&2
    return 1
}

run_toy() {
    # run_toy <ensemble> <method> <seed>
    local ensemble="$1" method="$2" seed="$3"
    if [[ "${method}" == "iterfrozen" || "${method}" == "itersignal" ]]; then
        run_iterated_toy "${ensemble}" "${seed}" "${method}"
        return
    fi
    local fit="${ENSEMBLE_FIT[${ensemble}]}"
    local dir; dir="$(ensemble_dir "${ensemble}")"
    local out="${ensemble}_${method}_s${seed}"
    local name="${fit}_${out}"
    if [[ -f "${dir}/${name}_PROglobal.root" ]]; then
        if [[ "${method}" == "frozencov" && "${frozen_profile}" == "1" && "${dry_run}" != "1" ]] && wants_profile "${ensemble}"; then
            run_final_profile "${ensemble}" "${seed}" frozencov || return 1
        fi
        return 0
    fi
    local inject=() extra=()
    read -r -a inject <<< "${ENSEMBLE_INJECT[${ensemble}]}"
    read -r -a extra <<< "${METHOD_ARGS[${method}]}"
    local cmd=("${profit_bin}" --xml "${xml_dir}/${fit}.xml" --tag "${fit}" --output "${out}" --nthread "${nthreads}"
               --seed "${seed}" --log "${name}.log" ${ENSEMBLE_THROW[${ensemble}]:---pseudo-experiment})
    ((${#inject[@]})) && cmd+=(--inject-systs "${inject[@]}")
    cmd+=("${metric_args[@]}")
    ((${#extra[@]})) && cmd+=("${extra[@]}")
    cmd+=(--fit-options latin_phys_only 0 MCMC-Iterations "${mcmc_iterations}" global --mcmc-correlations)
    if [[ "${dry_run}" == "1" ]]; then
        printf '(cd %q &&' "${dir}"; printf ' %q' "${cmd[@]}"; printf ')\n'
        return 0
    fi
    local start=${SECONDS}
    if (cd "${dir}" && "${cmd[@]}" > "${name}.out" 2>&1); then
        [[ "${keep_pdfs}" == "1" ]] || rm -f "${dir}/${name}"*.pdf
        [[ "${smoke}" == "1" ]] && echo "done   ${name}  $((SECONDS - start)) s"
        if [[ "${method}" == "frozencov" && "${frozen_profile}" == "1" ]] && wants_profile "${ensemble}"; then
            run_final_profile "${ensemble}" "${seed}" frozencov || return 1
        fi
        return 0
    fi
    echo "FAILED ${name} (see ${dir}/${name}.out)" >&2
    return 1
}

failures="$(mktemp)"
trap 'rm -f "${failures}"' EXIT
for ensemble in "${ensembles[@]}"; do
    fit="${ENSEMBLE_FIT[${ensemble}]}"
    dir="$(ensemble_dir "${ensemble}")"
    [[ "${dry_run}" == "1" ]] || mkdir -p "${dir}"
    if [[ "${surface_only}" == "1" ]]; then
        if [[ "${fit}" != minerva_k6* || " ${ALL_CLOSURE_ENSEMBLES} " != *" ${ensemble} "* ]]; then
            echo "==> ensemble ${ensemble}: no surface (not a z-expansion closure ensemble)"
            continue
        fi
        echo "==> ensemble ${ensemble} (${fit}): surfaces, seeds ${seed_first}-${seed_last}, ${max_jobs} jobs -> ${dir}"
        for seed in $(seq "${seed_first}" "${seed_last}"); do
            if [[ "${dry_run}" == "1" ]]; then run_surface "${ensemble}" "${seed}"; continue; fi
            while (($(jobs -rp | wc -l) >= max_jobs)); do wait -n || true; done
            { run_surface "${ensemble}" "${seed}" || echo "${ensemble} surface ${seed}" >> "${failures}"; } &
        done
        wait
        [[ "${dry_run}" == "1" ]] || echo "    $(find "${dir}" -maxdepth 1 -name "${fit}_${ensemble}_iterfrozen_s*_scan2d_surface.txt" | wc -l) surfaces for ensemble ${ensemble}"
        continue
    fi
    echo "==> ensemble ${ensemble} (${fit}; held: ${ENSEMBLE_INJECT[${ensemble}]:-nothing}), methods ${methods[*]}, seeds ${seed_first}-${seed_last}, ${max_jobs} jobs -> ${dir}"
    if [[ "${dry_run}" != "1" ]]; then
        git -C "$(dirname -- "$(dirname -- "$(dirname -- "${profit_bin}")")")" log -1 --format='PROfit %H %cd' > "${dir}/profit_version_${ensemble}.txt" 2>/dev/null || true
        git -C "$(dirname -- "$(dirname -- "$(dirname -- "${profit_bin}")")")" status --short >> "${dir}/profit_version_${ensemble}.txt" 2>/dev/null || true
    fi
    for seed in $(seq "${seed_first}" "${seed_last}"); do
        for method in "${methods[@]}"; do
            # The first toy of a fit runs alone so that it alone writes the shared *.bin caches.
            if [[ "${dry_run}" == "1" || ! -f "${dir}/${fit}_prop.bin" ]]; then
                wait
                run_toy "${ensemble}" "${method}" "${seed}" || echo "${ensemble} ${method} ${seed}" >> "${failures}"
                continue
            fi
            while (($(jobs -rp | wc -l) >= max_jobs)); do wait -n || true; done
            { run_toy "${ensemble}" "${method}" "${seed}" || echo "${ensemble} ${method} ${seed}" >> "${failures}"; } &
        done
    done
    wait
    if [[ "${dry_run}" != "1" ]]; then
        done_count=$(find "${dir}" -maxdepth 1 -name "${fit}_${ensemble}_*_PROglobal.root" | wc -l)
        echo "    ${done_count} finished toy fits for ensemble ${ensemble}"
    fi
done
if [[ -s "${failures}" ]]; then
    echo "Failed toys (ensemble method seed):" >&2
    sed 's/^/  /' "${failures}" >&2
    exit 1
fi
