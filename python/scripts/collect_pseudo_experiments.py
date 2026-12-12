#!/usr/bin/env python3
"""Collect the pseudo-experiment fits of xml/pseudo_experiments/run_toys.sh into one table.

One row per toy fit (ensemble, method, seed): the thrown truth of every floated parameter, the
best fit and chi2 at the minimum, the posterior median and 68 % interval of every parameter when
the fit wrote a chain, and the normalization of the pseudo-data relative to the CV prediction.

The thrown truth and the best fit are parsed from the PROfit log of each toy; the chain and the
data / CV spectra are read from ``<fit>_<ensemble>_<method>_s<seed>_PROglobal.root`` when they are
there. Missing pieces become NaN rather than errors, so the script also works on a partial run.

Output: ``tables/pseudo_experiments/toys.csv`` (all fits) unless --output is given.

Usage:
    python/scripts/collect_pseudo_experiments.py
    python/scripts/collect_pseudo_experiments.py --fit ma --inspect   # list what one toy's ROOT file holds
"""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import uproot

from profile_intervals import profile_intervals

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = Path(os.environ.get("AXIAL_MASS_OUTPUT_ROOT", "/nevis/hopper/data/epelaez/axial_mass_cnpmu_iterfrozen"))
STUDY_ROOT = OUTPUT_ROOT / "pseudo_experiments"   # --study closure_toys for the closure-study ensembles
CHANNEL = "nu_uBooNE_numuCC1p"

NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
TOY_NAME = re.compile(r"^(?P<fit>.+)_(?P<ensemble>[A-Z][A-Za-z0-9]*)_(?P<method>[a-z]+)_s(?P<seed>\d+)\.log$")
INJECTED_LINE = re.compile(rf"Injected syst: (\S+) shifted by ({NUMBER})")
Q2_POINTS = (0.1, 0.25, 0.5, 1.0)   # GeV^2, F_A quantiles stored per toy
THROWN_LINE = re.compile(r"Pseudo-experiment thrown spline pulls \(sigma\):\s*(.*)")
THROWN_ITEM = re.compile(rf"([\w:.]+)=({NUMBER})( \(injected\))?")
CHI2 = re.compile(rf"Global Best Fit chi\^2:\s*({NUMBER})")
PARAMETER = re.compile(rf"\|\|\s+([\w:.]+)\s+:\s*({NUMBER})\s*$", re.M)

short = lambda name: name.removesuffix("_UBGenie").removeprefix("weight_spline_")


def parse_log(path):
    text = path.read_text(errors="replace")
    row = {}
    thrown = THROWN_LINE.search(text)
    if thrown:
        for name, value, held in THROWN_ITEM.findall(thrown.group(1)):
            row[f"truth_{short(name)}"] = float(value)
            row[f"held_{short(name)}"] = bool(held)
    else:
        # --poisson-throw (stat-only) toys: the injected splines are the truth, everything else is at 0.
        for name, value in INJECTED_LINE.findall(text):
            row[f"truth_{short(name)}"] = float(value)
            row[f"held_{short(name)}"] = True
        row["stat_only"] = bool(INJECTED_LINE.search(text))
    chi2 = CHI2.findall(text)
    if chi2:
        row["chi2"] = float(chi2[-1])
        block = text.rsplit("Global Best Fit chi^2:", 1)[-1].split("####", 1)[0]
        # Plotnames in the log (MACCQE, FAzexpMinervaK6PCA1, ...) are matched to the spline names
        # case-insensitively by the notebook; here they are stored as PROfit printed them.
        for name, value in PARAMETER.findall(block):
            row[f"best_{name}"] = float(value)
    row["finished"] = "Total run time" in text
    return row


_ZEXP = {}


def fa_values(fit, signal):
    """F_A at Q2_POINTS for rows of signal pulls (MaCCQE, or PCA1/PCA2 of the nu-bar-H k_max = 6 prior)."""
    q2 = np.asarray(Q2_POINTS)
    signal = np.atleast_2d(signal)
    if fit.startswith("ma"):
        ma = 1.1 + 0.1 * signal[:, :1]
        return -1.2723 / (1 + q2[None, :] / ma ** 2) ** 2
    if not _ZEXP:
        from postfit_physical_parameters import MINERVA_K6_PRIOR, _zexp_transform
        _ZEXP["prior"] = MINERVA_K6_PRIOR
        _ZEXP["central"], _ZEXP["matrix"] = _zexp_transform(MINERVA_K6_PRIOR)
    prior = _ZEXP["prior"]
    a = _ZEXP["central"] + signal @ _ZEXP["matrix"].T
    z = ((np.sqrt(prior.t_cut_gev2 + q2) - np.sqrt(prior.t_cut_gev2 - prior.t0_gev2))
         / (np.sqrt(prior.t_cut_gev2 + q2) + np.sqrt(prior.t_cut_gev2 - prior.t0_gev2)))
    return a @ np.vander(z, N=a.shape[1], increasing=True).T


def signal_branches(fit):
    if fit.startswith("ma"):
        return ["MaCCQE_UBGenie"]
    if fit.startswith("minerva_k6"):
        return ["weight_spline_FAzexpMinervaK6PCA1", "weight_spline_FAzexpMinervaK6PCA2"]
    return []


def read_root(path, truth=None, fit=""):
    """Chain quantiles (16/50/84 and 2.5/97.5), the truth's rank in the chain, profile-likelihood
    intervals (PROfile.root only: one_sigma_errs, labelled by global_fit_result) and F_A quantiles."""
    row = {}
    truth = truth or {}
    if not path.is_file():
        return row
    with uproot.open(path) as f:
        names = {key.split(";")[0] for key in f.keys()}
        chains = [name for name in names if name.endswith("_mcmc_chain")]
        if chains:
            arrays = f[chains[0]].arrays(library="np")
            for name, values in arrays.items():
                if values.ndim != 1 or values.dtype.kind not in "fiu":
                    continue
                q025, q16, q50, q84, q975 = np.percentile(values, [2.5, 16, 50, 84, 97.5])
                key = short(name)
                row.update({f"med_{key}": q50, f"q16_{key}": q16, f"q84_{key}": q84,
                            f"q025_{key}": q025, f"q975_{key}": q975})
                if f"truth_{key}" in truth:
                    row[f"rank_{key}"] = float(np.mean(values < truth[f"truth_{key}"]))
            row["chain_samples"] = len(next(iter(arrays.values())))
            branches = signal_branches(fit)
            if branches and all(b in arrays for b in branches):
                curves = fa_values(fit, np.column_stack([arrays[b] for b in branches]))
                qs = np.percentile(curves, [2.5, 16, 50, 84, 97.5], axis=0)
                true_signal = [truth.get(f"truth_{short(b)}", 0.0) for b in branches]
                fa_true = fa_values(fit, np.array(true_signal)[None, :])[0]
                for j, q2 in enumerate(Q2_POINTS):
                    tag = f"FA{q2:g}".replace(".", "p")
                    row.update({f"q025_{tag}": qs[0, j], f"q16_{tag}": qs[1, j], f"med_{tag}": qs[2, j],
                                f"q84_{tag}": qs[3, j], f"q975_{tag}": qs[4, j], f"truth_{tag}": fa_true[j],
                                f"rank_{tag}": float(np.mean(curves[:, j] < fa_true[j]))})
        if "one_sigma_errs" in names and "global_fit_result" in names:
            # PROfit's own bounds (straight-line walk of the 19-point scan from its lowest point), kept
            # for comparison as pfit_lo/pfit_hi
            labels = list(f["global_fit_result"].axis().labels())
            graph = f["one_sigma_errs"]
            _, centre = graph.values()
            low, high = graph.errors("low")[1], graph.errors("high")[1]
            for i, label in enumerate(labels[:len(centre)]):
                row[f"pfit_lo_{label}"] = centre[i] - low[i]
                row[f"pfit_hi_{label}"] = centre[i] + high[i]
        if f"{CHANNEL}_data2d" in names and f"{CHANNEL}_cv2d" in names:
            data = f[f"{CHANNEL}_data2d"].values().sum()
            cv = f[f"{CHANNEL}_cv2d"].values().sum()
            row.update(data_events=float(data), cv_events=float(cv), data_over_cv=float(data / cv) if cv else np.nan)
    # Delta chi^2 = 1 intervals as reported (profile_intervals.py: best fit added to the scan, cubic spline)
    points = path.with_name(path.name.replace("_PROfile.root", "_PROfile_points.txt"))
    if path.name.endswith("_PROfile.root") and points.is_file():
        for label, iv in profile_intervals(path).items():
            row[f"prof_lo_{label}"], row[f"prof_hi_{label}"] = iv["low"], iv["high"]
            row[f"prof_open_{label}"] = bool(iv["low_open"] or iv["high_open"])
        # Delta chi^2 <= 3.84: the profile-likelihood 95 % interval (open = not reached inside the scan)
        for label, iv in profile_intervals(path, level=3.84).items():
            row[f"prof95_lo_{label}"], row[f"prof95_hi_{label}"] = iv["low"], iv["high"]
            row[f"prof95_open_{label}"] = bool(iv["low_open"] or iv["high_open"])
        row.update(fa_profile_intervals(path, fit, row))
    return row


def fa_profile_intervals(path, fit, row):
    """Profile-likelihood interval of F_A at Q2_POINTS (prof_lo/hi and prof95_lo/hi per F_A tag).

    Dipole fits: F_A at the two ends of the M_A interval (exact, F_A is monotonic in M_A).
    z-expansion fits: range of F_A over the Delta chi^2 <= 1 (3.84) region of the two-dimensional
    scan <toy>_scan2d_surface.txt (run_toys.sh --surface); nothing without that file.
    prof_src_FA names the construction, prof_open_FA / prof95_open_FA an interval cut by a scan edge."""
    out = {}
    tags = [f"FA{q2:g}".replace(".", "p") for q2 in Q2_POINTS]
    if fit.startswith("ma"):
        for prefix in ("prof", "prof95"):
            if f"{prefix}_lo_MACCQE" not in row:
                return {}
            edges = fa_values(fit, np.array([[row[f"{prefix}_lo_MACCQE"]], [row[f"{prefix}_hi_MACCQE"]]]))
            for j, tag in enumerate(tags):
                out[f"{prefix}_lo_{tag}"], out[f"{prefix}_hi_{tag}"] = edges[:, j].min(), edges[:, j].max()
            out[f"{prefix}_open_FA"] = bool(row[f"{prefix}_open_MACCQE"])
        out["prof_src_FA"] = "profile"
        return out
    surface_file = path.with_name(path.name.replace("_PROfile.root", "_scan2d_surface.txt"))
    if not fit.startswith("minerva_k6") or not surface_file.is_file():
        return {}
    from profile_surface import ProfileSurface
    try:
        surface = ProfileSurface.read(surface_file)
    except ValueError as error:                 # incomplete grid
        print(f"  skipped {surface_file.name}: {error}")
        return {}
    with uproot.open(path) as f:
        hist = f["global_fit_result"]
        best = dict(zip(hist.axis().labels(), hist.values()))
    columns = [0 if name.endswith("PCA1") else 1 for name in surface.names]
    reference = max(0.0, surface.at(*[best[name] for name in surface.names]))
    offset = fa_values(fit, np.zeros((1, 2)))[0]
    weights = np.column_stack([fa_values(fit, np.eye(2)[[k]])[0] - offset for k in columns])   # F_A is linear in the pulls
    for prefix, level in (("prof", 1.0), ("prof95", 3.84)):
        try:
            low, high, is_open = surface.linear_range(offset, weights, level=level, reference=reference)
        except ValueError:                      # no contour inside the grid
            continue
        for j, tag in enumerate(tags):
            out[f"{prefix}_lo_{tag}"], out[f"{prefix}_hi_{tag}"] = low[j], high[j]
        out[f"{prefix}_open_FA"] = bool(is_open)
    out["prof_src_FA"] = "surface"
    out["surface_reference"] = reference
    return out


def read_trajectory(log):
    """Iterated frozen covariance: number of refits, last max |delta| and the convergence marker."""
    path = log.with_name(log.stem + "_trajectory.txt")
    if not path.is_file():
        return {}
    steps = pd.read_csv(path, sep="\t")
    return dict(refits=len(steps), last_max_delta=steps["max_abs_delta"].iloc[-1] if len(steps) else np.nan,
                converged=log.with_name(log.stem + ".converged").is_file())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fit", action="append", help="only this fit directory (repeatable)")
    parser.add_argument("--study", default="pseudo_experiments",
                        help="directory below OUTPUT_ROOT: pseudo_experiments (default) or closure_toys")
    parser.add_argument("--output", type=Path, default=ROOT / "tables" / "pseudo_experiments" / "toys.csv")
    parser.add_argument("--inspect", action="store_true", help="print the contents of one toy's ROOT file and log, then stop")
    args = parser.parse_args()

    study_root = OUTPUT_ROOT / args.study
    directories = [study_root / fit for fit in args.fit] if args.fit else sorted(p for p in study_root.iterdir() if p.is_dir())
    if args.inspect:
        for directory in directories:
            logs = sorted(directory.glob("*_s*.log"))
            if not logs:
                continue
            log = logs[0]
            root_file = log.with_name(log.stem + "_PROglobal.root")
            print(f"== {log}")
            print({key: value for key, value in parse_log(log).items()})
            print(f"== files of this toy: {sorted(p.name for p in directory.glob(log.stem + '*'))}")
            if root_file.is_file():
                with uproot.open(root_file) as f:
                    for key, classname in f.classnames().items():
                        if "slice" not in key:
                            print(f"   {key:60s} {classname}")
        return

    rows = []
    for directory in directories:
        for log in sorted(directory.glob("*_s*.log")):
            match = TOY_NAME.match(log.name)
            if not match:
                continue
            row = dict(match.groupdict())
            row["seed"] = int(row["seed"])
            row.update(parse_log(log))
            truth = {k: v for k, v in row.items() if k.startswith("truth_")}
            # A closure toy's final profile stage (run_toys.sh FINAL_PROFILE) holds the chain at the converged
            # reference and the profile-likelihood intervals; otherwise the last global fit's chain is used.
            profile_root = log.with_name(log.stem + "_PROfile.root")
            if profile_root.is_file():
                row.update(read_root(profile_root, truth, row["fit"]))
                row["has_profile"] = True
                profile_fit = log.with_name(log.stem + "_global_fit.txt")
                for line in profile_fit.read_text().splitlines()[1:] if profile_fit.is_file() else []:
                    if " : " in line:
                        label, value = line.rsplit(" : ", 1)
                        row[f"prof_best_{label.strip()}"] = float(value)
                mismatch = log.with_name(log.stem + ".mismatch")
                row["profile_mismatch"] = float(mismatch.read_text()) if mismatch.is_file() else 0.0
            else:
                row.update(read_root(log.with_name(log.stem + "_PROglobal.root"), truth, row["fit"]))
            row.update(read_trajectory(log))
            rows.append(row)
    if not rows:
        raise SystemExit(f"no toy logs below {STUDY_ROOT}")
    table = pd.DataFrame(rows).sort_values(["fit", "ensemble", "method", "seed"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False, float_format="%.6g")
    summary = table.groupby(["fit", "ensemble", "method"]).agg(toys=("seed", "size"), finished=("finished", "sum"))
    print(summary.to_string())
    print(f"wrote {args.output} ({len(table)} rows, {table.shape[1]} columns)")


if __name__ == "__main__":
    main()
