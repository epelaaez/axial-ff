#!/usr/bin/env bash
set -euo pipefail
# Spline ladder (python/scripts/make_spline_ladder_xmls.py): the stat + syst closure ensemble at M_A = 1.1 GeV
# (FM11 of xml/pseudo_experiments/run_toys.sh) refitted with more and more covariance terms promoted to fitted
# splines. Each rung has its own XML and its own output tree, OUTPUT_ROOT/spline_ladder/<rung>/ma_uniform/.
# Every toy is fitted three times on the same pseudo-data: covariance frozen at the CV (frozencov), iterated
# to the best fit (iterfrozen, production) and iterated in the signal parameters only (itersignal); the readout
# is the difference of the best fits (python/scripts/spline_ladder_summary.py).
# No profile stage (FINAL_PROFILE=0): only the best fits and the chain of the global stage are needed.
#
#   ./run_ladder.sh --smoke [rung ...]     two toys per rung, with timing
#   ./run_ladder.sh [rung ...]             seeds 1-200 (SEEDS=1-200); default rungs: all
# JOBS, NTHREADS, OUTPUT_ROOT, PROFIT_BIN, DRY_RUN as in run_toys.sh.
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# The ladder compares the full iteration (iterfrozen) with the signal-only one (itersignal), so the
# reference of --method iterfrozen must stay the full best fit whatever the runner default is.
export COV_REFERENCE=bestfit   # also the default
output_root="${OUTPUT_ROOT:-/nevis/hopper/data/epelaez/axial_mass_cnpmu_iterfrozen}"
extra=()
if [[ "${1:-}" == "--smoke" ]]; then extra=(--smoke); shift; fi
rungs=("$@")
((${#rungs[@]})) || rungs=(s0 s5 s6mec s10 s15 s25 s62)
for rung in "${rungs[@]}"; do
    [[ -f "${script_dir}/${rung}/ma_uniform.xml" ]] || { echo "No such rung: ${rung}" >&2; exit 2; }
    echo "=== rung ${rung}"
    XML_DIR="${script_dir}/${rung}" CLOSURE_OUTPUT="${output_root}/spline_ladder/${rung}" FINAL_PROFILE=0 \
        "${script_dir}/../pseudo_experiments/run_toys.sh" --ensemble FM11 --method iterfrozen --method itersignal \
        --seeds "${SEEDS:-1-200}" "${extra[@]}" || echo "rung ${rung}: some toys failed (listed above)" >&2
done
