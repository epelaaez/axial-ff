#!/usr/bin/env python3
"""Readout of the spline ladder (xml/spline_ladder_study/run_ladder.sh).

For every rung with toys below OUTPUT_ROOT/spline_ladder/<rung>/, collects them
(collect_pseudo_experiments.py -> tables/spline_ladder/<rung>.csv) and prints, for M_A:

  frozen     best-fit bias with the covariance frozen at the CV, in posterior sigma
  iterated   best-fit bias with the iterated covariance (the production method)
  feedback   iterated - frozen on the same toy: the part of the bias that appears only when the
             covariance follows the fit. Its error is ~3 times smaller than that of the biases.
  signal_only  the same for the signal-only iteration (itersignal: covariance reference = best-fit signal,
             knobs at their CV), with its difference to frozen and to iterated on the same toys
  cred68/95  coverage of the chain interval, per method
  converged  toys that converged / toys run, per method

The first row, 'production', is the FM11 ensemble of the closure toys (same model as rung s5).
Usage: spline_ladder_summary.py [--no-collect]
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python" / "scripts"))
LADDER_ROOT = Path("/nevis/hopper/data/epelaez/axial_mass_cnpmu_iterfrozen")   # the ladder was run in the old results root

TABLES = ROOT / "tables" / "spline_ladder"
P, BEST = "MaCCQE", "best_MACCQE"


def readout(table, label):
    table = table[table.ensemble == "FM11"]
    frozen = table[table.method == "frozencov"].set_index("seed")
    row = dict(rung=label, fitted=sum(c.startswith("best_") for c in table.columns if table[c].notna().any()))
    pulls = {}
    for method, short in (("iterfrozen", "iterated"), ("itersignal", "signal_only")):
        runs = table[table.method == method]
        if runs.empty:
            continue
        converged = runs[runs.converged.eq(True)].set_index("seed")
        j = converged[[BEST, f"truth_{P}", f"q16_{P}", f"q84_{P}", f"q025_{P}", f"q975_{P}"]].join(
            frozen[[BEST]], rsuffix="_frozen").dropna(subset=[BEST, BEST + "_frozen"])
        truth, sigma = j[f"truth_{P}"], (j[f"q84_{P}"] - j[f"q16_{P}"]) / 2
        n = max(len(j), 1)
        se = lambda x: x.std() / np.sqrt(n)   # noqa: E731
        this, fr = (j[BEST] - truth) / sigma, (j[BEST + "_frozen"] - truth) / sigma
        pulls[short] = (j[BEST] - truth), sigma
        if short == "iterated":
            row.update(toys=len(j), frozen=fr.mean(), frozen_se=se(fr))
        row.update({f"{short}": this.mean(), f"{short}_se": se(this),
                    f"{short}_minus_frozen": (this - fr).mean(), f"{short}_minus_frozen_se": se(this - fr),
                    f"{short}_sigma": sigma.mean(), f"{short}_converged": f"{len(converged)}/{len(runs)}",
                    f"{short}_cred68": ((j[f"q16_{P}"] <= truth) & (truth <= j[f"q84_{P}"])).mean(),
                    f"{short}_cred95": ((j[f"q025_{P}"] <= truth) & (truth <= j[f"q975_{P}"])).mean()})
    if len(pulls) == 2:                       # the two iterated methods on the same toys, in iterated sigma
        common = pulls["iterated"][0].index.intersection(pulls["signal_only"][0].index)
        d = (pulls["signal_only"][0][common] - pulls["iterated"][0][common]) / pulls["iterated"][1][common]
        row.update(signal_only_minus_iterated=d.mean(), signal_only_minus_iterated_se=d.std() / np.sqrt(max(len(d), 1)))
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-collect", action="store_true", help="reuse tables/spline_ladder/<rung>.csv")
    args = parser.parse_args()
    rows = [readout(pd.read_csv(ROOT / "tables" / "closure_study" / "closure_toys.csv", low_memory=False), "production")]
    ladder = LADDER_ROOT / "spline_ladder"
    for directory in sorted(ladder.glob("s*"), key=lambda p: (int("".join(filter(str.isdigit, p.name))), p.name)) if ladder.is_dir() else []:
        output = TABLES / f"{directory.name}.csv"
        if not args.no_collect:
            subprocess.run([sys.executable, str(ROOT / "python/scripts/collect_pseudo_experiments.py"),
                            "--study", f"spline_ladder/{directory.name}", "--output", str(output)],
                           check=True, stdout=subprocess.DEVNULL,
                           env={**os.environ, "AXIAL_MASS_OUTPUT_ROOT": str(LADDER_ROOT)})
        if output.is_file():
            rows.append(readout(pd.read_csv(output, low_memory=False), directory.name))
    summary = pd.DataFrame(rows)
    TABLES.mkdir(parents=True, exist_ok=True)
    summary.to_csv(TABLES / "spline_ladder_summary.csv", index=False)
    with pd.option_context("display.width", 250):
        print(summary.round(3).T.to_string(header=False))


if __name__ == "__main__":
    main()
