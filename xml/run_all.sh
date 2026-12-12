#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
output_root="${OUTPUT_ROOT:-/nevis/hopper/data/epelaez/axial_mass_cnpmu_iterfrozen}"
profit_bin="${PROFIT_BIN:-/nevis/riverside/share/epelaez/PROfit/build/bin/PROfit}"
nthreads="${NTHREADS:-8}"
stages="${STAGES:-plot profile}"
dry_run="${DRY_RUN:-0}"
plot_with_splines="${PLOT_WITH_SPLINES:-1}"
plot_with_covar="${PLOT_WITH_COVAR:-1}"
fit_name="${FIT:-}"
mcmc_iterations="${MCMC_ITERATIONS:-}"
mcmc_burnin="${MCMC_BURNIN:-}"
# STAGES="surface": two-dimensional profile scan (see the stage below). SURFACE_GRID points per axis.
python_bin="${PYTHON_BIN:-${script_dir}/../../.venv/bin/python}"
surface_grid="${SURFACE_GRID:-81}"
# SURFACE_PAIRS=signal (default): the signal coefficients only, what the reported intervals need.
# SURFACE_PAIRS=all: every pair of fitted parameters (knobs and M_A included), for the profile corner figures.
surface_pairs_flag=""
[[ "${SURFACE_PAIRS:-signal}" == "all" ]] && surface_pairs_flag="--all-pairs"
# CHI2: PROfit statistic (CNP default since 2026-11-24; neyman, pearson), passed to every stage.
# COV=iterfrozen: before the profile stage, iterate the frozen-covariance reference with
# xml/iterate_frozen.sh and run the profile stage with --frozen-cov at the converged reference.
# COV=dynamic: covariance rebuilt at every tested point. Neither changes the output directory:
# the default OUTPUT_ROOT is the CNP + iterated-frozen tree, so give another OUTPUT_ROOT for
# anything else (the Neyman / dynamic results are in /nevis/hopper/data/epelaez/axial_mass).
chi2="${CHI2:-CNP}"
cov_mode="${COV:-iterfrozen}"
if [[ "${cov_mode}" != "dynamic" && "${cov_mode}" != "iterfrozen" ]]; then
    echo "Unknown COV=${cov_mode} (dynamic, iterfrozen)" >&2
    exit 2
fi

run_nuwro="${RUN_NUWRO:-1}"
run_asimov="${RUN_ASIMOV:-1}"
run_opendata="${RUN_OPENDATA:-1}"

usage() {
    cat <<'EOF'
Usage: ./run_all.sh [options]

Run every XML in the nuwro, asimov, and opendata subdirectories.

Options:
  --no-nuwro                   Disable nuwro
  --no-asimov                  Disable asimov
  --no-opendata                Disable opendata
  --fit NAME                   Run only this fit name (repeatable)
  -h, --help                   Show this help

The same groups can be disabled with RUN_NUWRO=0, RUN_ASIMOV=0, or
RUN_OPENDATA=0. OUTPUT_ROOT is the common target root; each XML family and fit
is written to OUTPUT_ROOT/<family>_fit_results/<fit>/. FIT accepts one or more
space-separated XML filenames or stems. This is equivalent to repeated --fit
options.

MCMC_ITERATIONS and MCMC_BURNIN are passed to PROfit's profile stage as
MCMC-Iterations and MCMC-Burnin fit options. If unset, PROfit uses its defaults.

Defaults: CHI2=CNP and COV=iterfrozen (profile stage with the covariance frozen at
the iterated best fit, xml/iterate_frozen.sh; TOL and MAX_ITER apply), written to
the CNP + iterated-frozen OUTPUT_ROOT. CHI2=neyman|pearson and COV=dynamic select
the other treatments; they keep the same layout, so give them their own OUTPUT_ROOT.
EOF
}

requested_fits=()
if [[ -n "${fit_name}" ]]; then
    read -r -a fit_list <<< "${fit_name}"
    requested_fits+=("${fit_list[@]}")
fi

while (($#)); do
    case "$1" in
        --no-nuwro)
            run_nuwro=0
            ;;
        --no-asimov)
            run_asimov=0
            ;;
        --no-opendata)
            run_opendata=0
            ;;
        --fit)
            if (($# < 2)); then
                echo "--fit requires a fit name" >&2
                exit 2
            fi
            requested_fits+=("$2")
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
    shift
done

for index in "${!requested_fits[@]}"; do
    requested_fits[index]="${requested_fits[index]##*/}"
    requested_fits[index]="${requested_fits[index]%.xml}"
done

families=()
[[ "${run_nuwro}" == "1" ]] && families+=(nuwro)
[[ "${run_asimov}" == "1" ]] && families+=(asimov)
[[ "${run_opendata}" == "1" ]] && families+=(opendata)

if ((${#families[@]} == 0)); then
    echo "All XML families are disabled; nothing to run."
    exit 0
fi

if [[ ! -x "${profit_bin}" ]]; then
    echo "PROfit executable is not available: ${profit_bin}" >&2
    exit 1
fi

xml_files=()
for family in "${families[@]}"; do
    family_dir="${script_dir}/${family}"
    if [[ ! -d "${family_dir}" ]]; then
        echo "XML family directory does not exist: ${family_dir}" >&2
        exit 1
    fi

    shopt -s nullglob
    family_xmls=("${family_dir}"/*.xml)
    shopt -u nullglob
    if ((${#family_xmls[@]} == 0)); then
        echo "No XML files found in: ${family_dir}" >&2
        exit 1
    fi
    xml_files+=("${family_xmls[@]}")
done

if ((${#requested_fits[@]})); then
    selected_xmls=()
    for requested_fit in "${requested_fits[@]}"; do
        matched=0
        for xml in "${xml_files[@]}"; do
            if [[ "$(basename -- "${xml}" .xml)" == "${requested_fit}" ]]; then
                selected_xmls+=("${xml}")
                matched=1
            fi
        done
        if [[ "${matched}" == "0" ]]; then
            echo "No enabled XML family contains: ${requested_fit}.xml" >&2
            exit 2
        fi
    done
    xml_files=("${selected_xmls[@]}")
fi

missing_inputs=()
while IFS= read -r input_file; do
    [[ -f "${input_file}" ]] || missing_inputs+=("${input_file}")
done < <(
    grep -ho 'filename="[^"]*"' "${xml_files[@]}" \
        | cut -d'"' -f2 \
        | sort -u
)

if ((${#missing_inputs[@]})); then
    echo "The following configured inputs do not exist yet:" >&2
    printf '  %s\n' "${missing_inputs[@]}" >&2
    if [[ "${dry_run}" != "1" ]]; then
        exit 1
    fi
fi

read -r -a stage_list <<< "${stages}"
if ((${#stage_list[@]} == 0)); then
    echo "STAGES does not contain any stages to run." >&2
    exit 1
fi

mkdir -p "${output_root}"

for family in "${families[@]}"; do
    family_dir="${script_dir}/${family}"
    family_output="${output_root}/${family}_fit_results"
    mkdir -p "${family_output}"

    shopt -s nullglob
    family_xmls=("${family_dir}"/*.xml)
    shopt -u nullglob

    echo "==> ${family}"
    for xml in "${family_xmls[@]}"; do
        fit="$(basename -- "${xml}" .xml)"
        if ((${#requested_fits[@]})); then
            selected=0
            for requested_fit in "${requested_fits[@]}"; do
                if [[ "${fit}" == "${requested_fit}" ]]; then
                    selected=1
                    break
                fi
            done
            [[ "${selected}" == "1" ]] || continue
        fi
        fit_output="${family_output}/${fit}"
        mkdir -p "${fit_output}"

        echo "    ${fit}"
        for stage in "${stage_list[@]}"; do
            echo "        ${stage}"
            global_stage_args=()
            subcommand_args=()
            if [[ "${chi2,,}" != "neyman" ]]; then
                global_stage_args+=(--chi2 "${chi2}")
            fi
            if [[ "${stage}" == "plot" && "${plot_with_splines}" == "1" ]]; then
                subcommand_args+=(--with-splines)
            fi
            # --with-covar is off by default in PROfit, but the Covariance directory it
            # writes is what 12_spline_factorization_validation.ipynb reads as the
            # fractional covariance. Without it that notebook cannot build its grids.
            if [[ "${stage}" == "plot" && "${plot_with_covar}" == "1" ]]; then
                subcommand_args+=(--with-covar)
            fi
            if [[ "${stage}" == "profile" ]]; then
                # --mcmc-correlations: PROfit develop >= 9e9d61c writes the _mcmc_chain TTree (read by every
                # post-fit notebook) and the post-fit correlation matrix only with this flag.
                subcommand_args+=(--mcmc-correlations)
                # One --fit-options flag: the search fix of xml/iterate_frozen.sh plus the chain settings.
                fit_options=(latin_phys_only 0)
                [[ -n "${mcmc_iterations}" ]] && fit_options+=(MCMC-Iterations "${mcmc_iterations}")
                [[ -n "${mcmc_burnin}" ]] && fit_options+=(MCMC-Burnin "${mcmc_burnin}")
                global_stage_args+=(--seed "${PROFIT_SEED:-1}" --fit-options "${fit_options[@]}")
            fi

            if [[ "${stage}" == "surface" ]]; then
                # Two-dimensional profile scans of the signal coefficients, everything else minimised:
                # one scan for the k_max = 6 z-expansion fits (<fit>_scan2d_surface.txt), one per pair of
                # coefficients for k_max = 7, 8 (<fit>_scan2d_p<i>p<j>_surface.txt), none for the dipole
                # fits. Limits come from the fit's own one-dimensional Delta chi^2 <= 3.84 intervals, so
                # the profile stage must have run. Same chi^2 as the profile stage: covariance frozen at
                # the converged reference, same seed and search options. Own output tags, so that no
                # profile-stage file is overwritten. Read by python/scripts/profile_surface.py.
                profile_root="${fit_output}/${fit}_v1_PROfile.root"
                if [[ ! -f "${profile_root}" ]]; then
                    echo "        skipped: ${profile_root} missing (run the profile stage first)" >&2
                    continue
                fi
                surface_jobs="$("${python_bin}" "${script_dir}/../python/scripts/profile_surface.py" \
                    --jobs "${profile_root}" --grid "${surface_grid}" ${surface_pairs_flag})"
                if [[ -z "${surface_jobs}" ]]; then
                    echo "        skipped: no pair of parameters to scan"
                    continue
                fi
                surface_global=(--seed "${PROFIT_SEED:-1}" --fit-options latin_phys_only 0)
                [[ "${chi2,,}" != "neyman" ]] && surface_global+=(--chi2 "${chi2}")
                if [[ "${cov_mode}" == "iterfrozen" ]]; then
                    surface_global+=(--frozen-cov --cov-reference-file "${fit_output}/${fit}_cov_reference.txt")
                fi
                while read -r surface_tag surface_options; do
                    read -r -a surface_args <<< "${surface_options}"
                    surface_file="${fit_output}/${fit}_${surface_tag}_surface.txt"
                    if [[ "${SURFACE_FORCE:-0}" != "1" && -s "${surface_file}" ]] \
                        && [[ "$(head -n 1 "${surface_file}")" == "Dimensions: ${surface_grid} ${surface_grid}" ]]; then
                        echo "        ${surface_tag}: already done on this grid (SURFACE_FORCE=1 to redo)"
                        continue
                    fi
                    command=("${profit_bin}" --xml "${xml}" --tag "${fit}" --output "${surface_tag}"
                             --nthread "${nthreads}" --log "surface_${surface_tag}.log" --progress
                             "${surface_global[@]}" surface "${surface_args[@]}")
                    if [[ "${dry_run}" == "1" ]]; then
                        printf '        (cd %q &&' "${fit_output}"; printf ' %q' "${command[@]}"; printf ')\n'
                        continue
                    fi
                    echo "        ${surface_tag}"
                    ( cd "${fit_output}" && "${command[@]}" )
                    # Minimum at the global best fit, and projections equal to the one-dimensional scans.
                    "${python_bin}" "${script_dir}/../python/scripts/profile_surface.py" \
                        --validate "${surface_file}" "${profile_root}" \
                        | tee "${fit_output}/surface_validation_${surface_tag}.txt" \
                        || echo "        WARNING: surface validation failed for ${fit} ${surface_tag}" >&2
                done <<< "${surface_jobs}"
                continue
            fi

            if [[ "${stage}" == "profile" && "${cov_mode}" == "iterfrozen" ]]; then
                iteration_args=()
                [[ "${chi2,,}" != "neyman" ]] && iteration_args=(--chi2 "${chi2}")
                "${script_dir}/iterate_frozen.sh" "${fit_output}" "${fit}" "" \
                    "${profit_bin}" --xml "${xml}" --tag "${fit}" --nthread "${nthreads}" "${iteration_args[@]}"
                global_stage_args+=(--frozen-cov --cov-reference-file "${fit_output}/${fit}_cov_reference.txt")
            fi

            if [[ "${dry_run}" == "1" ]]; then
                printf '        (cd %q && %q --xml %q --tag %q --output v1 --nthread %q --log %q --progress' \
                    "${fit_output}" "${profit_bin}" "${xml}" "${fit}" "${nthreads}" \
                    "${stage}.log"
                if ((${#global_stage_args[@]})); then
                    printf ' %q' "${global_stage_args[@]}"
                fi
                printf ' %q' "${stage}"
                if ((${#subcommand_args[@]})); then
                    printf ' %q' "${subcommand_args[@]}"
                fi
                printf ')\n'
                continue
            fi

            (
                cd "${fit_output}"
                "${profit_bin}" \
                    --xml "${xml}" \
                    --tag "${fit}" \
                    --output v1 \
                    --nthread "${nthreads}" \
                    --log "${stage}.log" \
                    --progress \
                    "${global_stage_args[@]}" \
                    "${stage}" \
                    "${subcommand_args[@]}"
            )
            if [[ "${stage}" == "profile" && "${cov_mode}" == "iterfrozen" ]]; then
                "${script_dir}/iterate_frozen.sh" --check "${fit_output}" "${fit}" "" v1
            fi
        done
    done
done
