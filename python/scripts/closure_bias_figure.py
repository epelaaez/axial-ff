#!/usr/bin/env python3
"""Summary figure of the closure toys: bias and coverage of the reported result.

One row per realistic toy ensemble and quantity (statistical and systematic fluctuations, 1,000 toys each):
  flat-prior fits at three fixed truths (ensembles F...), and
  Gaussian-prior fits with the truth drawn from the prior (ensembles A and D).
The reported result is the profile best fit with its Delta chi2 <= 1 interval, so the figure shows
  the bias of the best fit, in units of the mean Delta chi2 <= 1 half width, and
  the fraction of toys whose Delta chi2 <= 1 and <= 3.84 intervals contain the truth.
Error bars are the standard errors over the toys.

Input:  tables/closure_study/closure_toys_summary.csv, written by notebook 28 (Part B).
Output: figs/closure_study/closure_bias_summary.pdf (+ .png)

Usage: python/scripts/closure_bias_figure.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
FLAT, PRIOR = "#0072B2", "#D55E00"   # Okabe-Ito blue and vermilion, as in the other closure figures
DIPOLE = [("FM09", "0.9 GeV"), ("FM11", "1.1 GeV"), ("FM13", "1.3 GeV"), ("A", "from prior")]
ZEXP = [("FZ00", "(0, 0)"), ("FZ0m12", r"(0, $-$1.2)"), ("FZ2m2", r"(2, $-$2)"), ("D", "from prior")]
GROUPS = [  # group label, quantity in the summary table, (ensemble, truth label)
    (r"$M_A$" + "\n(dipole)", "MA", DIPOLE),
    ("PCA1\n" + r"($z$ exp.)", "PCA1", ZEXP),
    ("PCA2\n" + r"($z$ exp.)", "PCA2", ZEXP),
    (r"$F_A(0.5\,\mathrm{GeV}^2)$" + "\n" + r"($z$ exp.)", "FA0p5", ZEXP),
]
GAP = 0.8   # vertical space between the groups


def main():
    summary = pd.read_csv(ROOT / "tables" / "closure_study" / "closure_toys_summary.csv").set_index(["ensemble", "quantity"])
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 4.4), sharey=True, gridspec_kw=dict(width_ratios=[1.25, 1, 1], wspace=0.08))
    panels = [("best_bias", "best_bias_se", 1.0), ("prof68", "prof68_se", 100.0), ("prof95", "prof95_se", 100.0)]
    y, ticks, labels, centres = 0.0, [], [], []
    for group, quantity, rows in GROUPS:
        start = y
        for ensemble, truth in rows:
            row = summary.loc[(ensemble, quantity)]
            prior = ensemble in ("A", "D")
            style = dict(color=PRIOR if prior else FLAT, marker="s" if prior else "o", ms=4.5, lw=1.2, capsize=0,
                         mfc="white" if prior else None, mew=1.2, ls="none")
            for ax, (value, error, scale) in zip(axes, panels):
                ax.errorbar(scale * row[value], y, xerr=scale * row[error], **style)
            ticks.append(y); labels.append(truth)
            y -= 1.0
        centres.append((group, 0.5 * (start + y + 1.0)))
        y -= GAP

    bias, cov68, cov95 = axes
    bias.axvspan(-0.1, 0.1, color="0.92", lw=0)
    bias.axvline(0, color="0.4", lw=0.8)
    bias.set_xlim(-0.3, 0.3)
    bias.set_xlabel("Bias of the best fit\n" + r"[$\Delta\chi^2 \leq 1$ half width]")
    cov68.axvline(68.3, color="0.4", lw=0.8, ls="--")
    cov68.set_xlim(58, 78)
    cov68.set_xlabel("Coverage [%]\n" + r"of $\Delta\chi^2 \leq 1$ intervals")
    cov95.axvline(95.0, color="0.4", lw=0.8, ls="--")
    cov95.set_xlim(89, 101)
    cov95.set_xlabel("Coverage [%]\n" + r"of $\Delta\chi^2 \leq 3.84$ intervals")
    for ax in axes:
        ax.tick_params(axis="both", labelsize=8, length=3)
        ax.tick_params(axis="y", length=0)
        ax.xaxis.label.set_size(9)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
    bias.set_yticks(ticks, labels)
    bias.set_ylim(y + GAP + 0.3, 0.7)
    for group, centre in centres:
        bias.text(-0.42, centre, group, transform=bias.get_yaxis_transform(), ha="right", va="center", fontsize=9)
    handles = [plt.Line2D([], [], color=FLAT, marker="o", ms=4.5, ls="none", label="Flat prior, fixed truth"),
               plt.Line2D([], [], color=PRIOR, marker="s", ms=4.5, mfc="white", mew=1.2, ls="none", label="Gaussian prior, truth drawn from it"),
               plt.Rectangle((0, 0), 1, 1, color="0.92", lw=0, label=r"$\pm 0.1\sigma$ guide")]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=8.5, bbox_to_anchor=(0.56, 0.98), columnspacing=1.2, handletextpad=0.4)
    fig.subplots_adjust(left=0.27, right=0.98, top=0.90, bottom=0.14)

    out = ROOT / "figs" / "closure_study"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "closure_bias_summary.pdf")
    fig.savefig(out / "closure_bias_summary.png", dpi=200)
    print(f"wrote {out / 'closure_bias_summary.pdf'}")


if __name__ == "__main__":
    main()
