#!/usr/bin/env python3
"""Best-fit bias and coverage of the closure toys for the three covariance references.

The same stat + syst toys (same seeds, same pseudo-data) fitted with the fractional covariance
  frozen at the CV prediction                         (frozencov + FROZEN_PROFILE=1, in axial_mass_cnpmu_itersignal),
  iterated to the full best fit, knobs included       (iterfrozen in axial_mass_cnpmu_iterfrozen, the production method),
  iterated to the best-fit signal, floated knobs at 0 (iterfrozen in axial_mass_cnpmu_itersignal, COV_REFERENCE=signal,
                                                       tried 2026-12-10 to 2026-12-12 and not adopted).
Central value = profile best fit, interval = Delta chi2 <= 1 from the profile stage of each toy, as for the
reported results. Only toys with a profile stage in every available method are used (paired comparison);
a method without any profile stage yet is left out of the figure.

Input: two collect_pseudo_experiments.py tables (--study closure_toys), one per results root:
    AXIAL_MASS_OUTPUT_ROOT=/nevis/hopper/data/epelaez/axial_mass_cnpmu_iterfrozen \
        python/scripts/collect_pseudo_experiments.py --study closure_toys \
        --fit ma_uniform --fit minerva_k6_uniform_nuisance --output <old.csv>
    AXIAL_MASS_OUTPUT_ROOT=/nevis/hopper/data/epelaez/axial_mass_cnpmu_itersignal \
        python/scripts/collect_pseudo_experiments.py --study closure_toys \
        --fit ma_uniform --fit minerva_k6_uniform_nuisance --output <new.csv>
Output: figs/closure_study/covariance_reference_bias.pdf (+ .png) and
        tables/closure_study/covariance_reference_bias.csv

Usage: python/scripts/covariance_reference_bias_figure.py <old.csv> <new.csv>
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PCA1, PCA2 = "FAzexpMinervaK6PCA1", "FAzexpMinervaK6PCA2"
# (ensemble, best-fit column, truth / chain column, group label, truth label)
ROWS = [
    ("FM09", "MACCQE", "MaCCQE", r"$M_A$", "0.9 GeV"),
    ("FM11", "MACCQE", "MaCCQE", r"$M_A$", "1.1 GeV"),
    ("FM13", "MACCQE", "MaCCQE", r"$M_A$", "1.3 GeV"),
    ("FZ00", PCA1, PCA1, "PCA1", "(0, 0)"),
    ("FZ0m12", PCA1, PCA1, "PCA1", r"(0, $-$1.2)"),
    ("FZ2m2", PCA1, PCA1, "PCA1", r"(2, $-$2)"),
    ("FZ00", PCA2, PCA2, "PCA2", "(0, 0)"),
    ("FZ0m12", PCA2, PCA2, "PCA2", r"(0, $-$1.2)"),
    ("FZ2m2", PCA2, PCA2, "PCA2", r"(2, $-$2)"),
]
METHODS = [  # key, (table, method name in it), label, colour (Okabe-Ito), marker, vertical offset
    ("cv", ("new", "frozencov"), "CV prediction", "#0072B2", "s", +0.24),
    ("full", ("old", "iterfrozen"), "Full best fit (iterated)", "#D55E00", "o", 0.0),
    ("signal", ("new", "iterfrozen"), "Best-fit signal only (iterated)", "#009E73", "D", -0.24),
]
UNIT = "full"   # denominator of the bias for every method: mean Delta chi2 <= 1 half width of the production method
GAP = 0.7       # vertical space between the parameter groups


def main(old_table, new_table):
    tables = {"old": pd.read_csv(old_table, low_memory=False), "new": pd.read_csv(new_table, low_memory=False)}
    records = []
    for ensemble, best, name, group, truth_label in ROWS:
        wide = {}
        for key, (which, method), *_ in METHODS:
            t = tables[which]
            w = t[(t["ensemble"] == ensemble) & (t["method"] == method)].set_index("seed")
            if f"prof_lo_{best}" not in w or not len(w):
                continue
            w = w[w[[f"prof_best_{best}", f"prof_lo_{best}", f"prof_hi_{best}"]].notna().all(axis=1)]
            if len(w):
                wide[key] = w
        if UNIT not in wide:
            raise SystemExit(f"{ensemble}: no full-iteration toys with a profile stage in {old_table}")
        seeds = sorted(set.intersection(*(set(w.index) for w in wide.values())))
        ref = wide[UNIT].loc[seeds]
        unit = float(np.mean(0.5 * (ref[f"prof_hi_{best}"] - ref[f"prof_lo_{best}"])))
        for key, w in wide.items():
            w = w.loc[seeds]
            truth = w[f"truth_{name}"]
            delta = (w[f"prof_best_{best}"] - truth).to_numpy()
            inside = ((w[f"prof_lo_{best}"] <= truth) & (truth <= w[f"prof_hi_{best}"])).to_numpy()
            cover = inside.mean()
            records.append(dict(ensemble=ensemble, parameter=name, label=f"{group}, truth {truth_label}", method=key,
                                n=len(seeds), unit=unit, bias=delta.mean() / unit,
                                bias_se=delta.std(ddof=1) / np.sqrt(len(seeds)) / unit, bias_fit_units=delta.mean(),
                                cover68=cover, cover68_se=np.sqrt(cover * (1 - cover) / len(seeds))))
    out = pd.DataFrame(records)
    out.to_csv(ROOT / "tables" / "closure_study" / "covariance_reference_bias.csv", index=False)

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.linewidth": 0.8})
    fig, (ax_bias, ax_cover) = plt.subplots(1, 2, figsize=(7.4, 4.6), sharey=True,
                                            gridspec_kw=dict(width_ratios=[1.25, 1], wspace=0.16))
    # rows from top to bottom, with a gap between the parameter groups
    position, y, groups = {}, 0.0, {}
    for i, row in enumerate(ROWS):
        if i and row[3] != ROWS[i - 1][3]:
            y -= GAP
        position[(row[0], row[2])] = y
        groups.setdefault(row[3], []).append(y)
        y -= 1.0
    for ax in (ax_bias, ax_cover):
        for ys in groups.values():
            ax.axhspan(min(ys) - 0.5, max(ys) + 0.5, color="0.955", lw=0, zorder=0)
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", length=3, color="0.4")
        ax.spines["bottom"].set_color("0.4")
    ax_bias.axvline(0, color="0.25", lw=0.9, zorder=1)
    ax_cover.axvline(0.683, color="0.25", lw=0.9, zorder=1)
    for key, _, label, colour, marker, offset in METHODS:
        sub = out[out["method"] == key]
        if not len(sub):
            continue
        ys = np.array([position[(e, p)] for e, p in zip(sub["ensemble"], sub["parameter"])]) + offset
        style = dict(fmt=marker, color=colour, ms=5.5, lw=1.4, capsize=0, mec="white", mew=0.7, label=label, zorder=3)
        ax_bias.errorbar(sub["bias"], ys, xerr=sub["bias_se"], **style)
        ax_cover.errorbar(sub["cover68"], ys, xerr=sub["cover68_se"], **style)
    ax_bias.set_yticks([position[(r[0], r[2])] for r in ROWS], [r[4] for r in ROWS])
    ax_bias.set_ylim(min(position.values()) - 0.5, 0.5)
    to_axes = ax_bias.get_yaxis_transform()
    for group, ys in groups.items():
        ax_bias.text(-0.30, np.mean(ys), group, transform=to_axes, ha="center", va="center", rotation=90,
                     fontsize=11)
    ax_bias.text(-0.02, 1.0, "True value", transform=ax_bias.transAxes, ha="right", va="bottom", fontsize=9, color="0.35")
    ax_bias.set_xlim(-0.2, 0.2)
    ax_bias.set_xticks([-0.2, -0.1, 0, 0.1, 0.2])
    ax_cover.set_xticks([0.60, 0.65, 0.70, 0.75])
    ax_bias.set_xlabel("Bias / interval half width")
    ax_cover.set_xlabel("Fraction of intervals containing the truth")
    ax_bias.set_title("Best-fit bias", fontsize=10, loc="left", fontweight="bold")
    ax_cover.set_title("Coverage", fontsize=10, loc="left", fontweight="bold")
    ax_cover.text(0.683, 1.0, " 68.3 %", transform=ax_cover.get_xaxis_transform(), ha="left", va="bottom",
                  fontsize=8, color="0.35")
    # column at the right: toys of the row with a profile stage in every method drawn
    counts = out.drop_duplicates(["ensemble", "parameter"])
    to_axes = ax_cover.get_yaxis_transform()
    for e, par, n in zip(counts["ensemble"], counts["parameter"], counts["n"]):
        ax_cover.text(1.03, position[(e, par)], f"{n}", transform=to_axes, ha="left", va="center", fontsize=8, color="0.35")
    ax_cover.text(1.03, 1.0, "Toys", transform=ax_cover.transAxes, ha="left", va="bottom", fontsize=9, color="0.35")
    fig.legend(*ax_bias.get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 0.96), ncol=3,
               frameon=False, title="Covariance evaluated at", title_fontsize=10, handletextpad=0.3, columnspacing=1.4)
    for suffix in ("pdf", "png"):
        fig.savefig(ROOT / "figs" / "closure_study" / f"covariance_reference_bias.{suffix}", bbox_inches="tight", dpi=200)
    print(out[["label", "method", "n", "bias", "bias_se", "bias_fit_units", "cover68", "cover68_se"]].to_string(index=False, float_format=lambda v: f"{v:+.3f}"))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
