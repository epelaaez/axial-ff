"""Diagnostic figures and tables for the two-dimensional profile scans (notebook 29).

The scans come from PROfit's ``surface`` stage (xml/run_all.sh, STAGES=surface) and are read
with :mod:`profile_surface`. Nothing here is a reported result: the figures are for looking
at the surfaces and spotting a bad minimisation, a cut region or a non-parabolic shape.
"""

from __future__ import annotations

from rounding import rounded
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import postfit_physical_parameters as P
from profile_intervals import profile_intervals, read_scan
from profile_surface import ProfileSurface, fit_labels, pair_tag
from scipy.interpolate import CubicSpline

CHI2_CMAP = "Spectral_r"          # background of every Delta chi^2 map: blue at the minimum, red far away
CHI2_MAX = 12.0
LEVELS = (1.0, 2.30, 5.99)        # 1D 68 %, 2D 68 %, 2D 95 %
LEVEL_STYLES = {1.0: ":", 2.30: "-", 5.99: "--"}
SPECS = {spec.key: spec for spec in P.SPECS}


def _short(name):
    return name.replace("weight_spline_", "").replace("_UBGenie", "")


def _pca(name):
    return "PCA" + name.rsplit("PCA", 1)[1]


def fit_directory(suite, key):
    return P._root_file(suite, key).parent


def surface_files(suite, key):
    """{output tag: path} of the surfaces of one fit."""
    return {path.name[len(key) + 1:].split("scan2d", 1)[1].replace("_surface.txt", "").lstrip("_") or "all": path
            for path in sorted(fit_directory(suite, key).glob(f"{key}_scan2d*_surface.txt"))}


def _scan_curve(suite, key, name):
    """One-dimensional profile scan of the parameter called ``name`` in the surface file."""
    root = P._root_file(suite, key)
    offset, scans = read_scan(root.with_name(root.name.replace("_PROfile.root", "_PROfile_points.txt")))
    for scan_name, x, delta in scans.values():
        if _short(scan_name) == _short(name):
            order = np.argsort(x)
            return x[order], delta[order] - offset
    raise KeyError(name)


def _interval(suite, key, name):
    intervals = profile_intervals(P._root_file(suite, key))
    return next(iv for iv in intervals.values() if _short(iv["branch"]) == _short(name))


def plot_surface(suite, key, tag="all", chain=True):
    """One surface: the Delta chi^2 map with its contours, and its two projections against the
    one-dimensional scans.

    Left: Delta chi^2 over the two scanned pulls, everything else minimised. Dotted, solid and
    dashed black lines are Delta chi^2 = 1, 2.30 and 5.99; the cross is the global best fit and
    the grey bars its one-dimensional Delta chi^2 <= 1 intervals; white lines are the 68 % and
    95 % regions of the MCMC chain. Right: the surface minimised over the other axis (line)
    against the points of the one-dimensional scan (they must agree)."""
    path = surface_files(suite, key)[tag]
    surface = ProfileSurface.read(path)
    fx, fy, delta = surface.fine()
    intervals = [_interval(suite, key, name) for name in surface.names]
    best = [iv["best"] for iv in intervals]
    reference = max(0.0, surface.at(*best))
    delta = delta - reference

    fig, axes = plt.subplot_mosaic([["map", "x"], ["map", "y"]], figsize=(11, 5),
                                   gridspec_kw=dict(width_ratios=[1.25, 1]), constrained_layout=True)
    ax = axes["map"]
    mesh = ax.pcolormesh(fx, fy, np.clip(delta, 0, CHI2_MAX).T, cmap=CHI2_CMAP, vmin=0, vmax=CHI2_MAX,
                         shading="auto", rasterized=True)
    fig.colorbar(mesh, ax=ax, label=r"$\Delta\chi^2$ (clipped at 12)")
    for level in LEVELS:
        ax.contour(fx, fy, delta.T, levels=[level], colors="k", linestyles=LEVEL_STYLES[level], linewidths=1.3)
    if chain:
        result = P.load_fit(SPECS[key], suite)
        labels = [_pca(name) for name in surface.names]
        all_pulls = result["eta_samples"]
        columns = [int(label[3:]) - 1 for label in labels]
        samples = all_pulls[:, columns]
        histogram, xe, ye = np.histogram2d(samples[:, 0], samples[:, 1], bins=60,
                                           range=[(fx[0], fx[-1]), (fy[0], fy[-1])])
        smoothed = P._smooth_density_2d(histogram, 1.0)
        chain_levels = P._credible_density_levels(smoothed)
        if chain_levels:
            ax.contour((xe[:-1] + xe[1:]) / 2, (ye[:-1] + ye[1:]) / 2, smoothed.T, levels=chain_levels,
                       colors="white", linewidths=1.3, linestyles=["--", "-"][-len(chain_levels):])
    ax.errorbar(best[0], best[1], xerr=[[best[0] - intervals[0]["low"]], [intervals[0]["high"] - best[0]]],
                yerr=[[best[1] - intervals[1]["low"]], [intervals[1]["high"] - best[1]]],
                fmt="x", color="k", ms=7, capsize=3, lw=1.2)
    ax.set_xlabel(_short(surface.names[0]))
    ax.set_ylabel(_short(surface.names[1]))
    handles = [plt.Line2D([], [], color="k", ls=LEVEL_STYLES[level], label=rf"$\Delta\chi^2={level:g}$")
               for level in LEVELS]
    handles.append(plt.Line2D([], [], color="k", marker="x", ls="-", label=r"best fit, 1D $\Delta\chi^2\leq1$"))
    if chain:
        handles.append(plt.Line2D([], [], color="white", label="chain 68 % / 95 %"))
    ax.legend(handles=handles, fontsize=8, loc="best", framealpha=.9, facecolor="0.55", labelcolor="white")
    ax.set_title(f"{suite.replace('_fit_results', '')}: {key}" + ("" if tag == "all" else f" ({tag})"), fontsize=10)

    for panel, axis, grid in (("x", 0, fx), ("y", 1, fy)):
        ax = axes[panel]
        projection = delta.min(axis=1 - axis)
        ax.plot(grid, projection, color="C0", lw=1.6, label="surface, other axis minimised")
        x, d = _scan_curve(suite, key, surface.names[axis])
        keep = (x >= grid[0]) & (x <= grid[-1])
        ax.plot(x[keep], d[keep], "o", color="k", ms=4, label="1D profile scan")
        ax.axhline(1.0, color="0.6", lw=.8, ls=":")
        ax.axhline(3.84, color="0.6", lw=.8, ls=":")
        ax.set_ylim(-0.3, 8)
        ax.set_xlabel(_short(surface.names[axis]))
        ax.set_ylabel(r"$\Delta\chi^2$")
        if panel == "x":
            ax.legend(fontsize=8)
    return fig


def plot_profiled_parameters(suite, key, tag="all"):
    """Best-fit value of every other parameter at each grid point of a surface (the profiled
    nuisances). A smooth map is a healthy minimisation; a sharp step or isolated cells mean the
    minimiser jumped between minima there. None for a fit with nothing else to profile."""
    surface = ProfileSurface.read(surface_files(suite, key)[tag])
    others = [i for i, name in enumerate(surface.parameter_names) if name not in surface.names]
    if not others:
        return None
    ncols = min(len(others), 5)
    nrows = int(np.ceil(len(others) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.1 * ncols, 2.9 * nrows), constrained_layout=True,
                             squeeze=False, sharex=True, sharey=True)
    for ax in axes.ravel()[len(others):]:
        ax.set_visible(False)
    for ax, index in zip(axes.ravel(), others):
        values = surface.parameters[:, :, index]
        limit = np.abs(values).max() or 1.0
        mesh = ax.pcolormesh(surface.x, surface.y, values.T, cmap="RdBu_r", vmin=-limit, vmax=limit,
                             shading="auto", rasterized=True)
        ax.contour(surface.x, surface.y, surface.delta.T, levels=[2.30, 5.99], colors="k",
                   linewidths=.8, linestyles=["-", "--"])
        fig.colorbar(mesh, ax=ax)
        ax.set_title(_short(surface.parameter_names[index]), fontsize=9)
    for ax in axes[-1]:
        ax.set_xlabel(_short(surface.names[0]))
    for ax in axes[:, 0]:
        ax.set_ylabel(_short(surface.names[1]))
    fig.suptitle(f"{suite.replace('_fit_results', '')}: {key}, profiled parameters over the surface", fontsize=10)
    return fig


def plot_pairwise(suite, key):
    """Every pairwise surface of a k_max = 7 or 8 fit: the true Delta chi^2 = 1 and 2.30 contours
    (black) against the ellipses of the covariance combined from all pairs (white dashed), over the
    Delta chi^2 map. They
    coincide when chi^2 is parabolic, which is what the combination assumes."""
    result = P.load_fit(SPECS[key], suite)
    combined = result["surface"]
    if combined is None or combined["kind"] != "pairwise":
        raise ValueError(f"{key} has no pairwise surfaces")
    files = {tag: path for tag, path in surface_files(suite, key).items() if re.fullmatch(r"p\d+p\d+", tag)}
    ncols = min(len(files), 3)
    nrows = int(np.ceil(len(files) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.8 * ncols, 3.5 * nrows), constrained_layout=True, squeeze=False)
    for ax in axes.ravel()[len(files):]:
        ax.set_visible(False)
    angle = np.linspace(0, 2 * np.pi, 361)
    circle = np.stack([np.cos(angle), np.sin(angle)])
    for ax, (tag, path) in zip(axes.ravel(), files.items()):
        surface = ProfileSurface.read(path)
        i, j = (int(n) - 1 for n in tag[1:].split("p"))
        best = combined["best"][[i, j]]
        fx, fy, delta = surface.fine()
        delta = delta - max(0.0, surface.at(*best))
        block = combined["surface"].covariance[np.ix_([i, j], [i, j])]
        root = np.linalg.cholesky(block)
        ax.pcolormesh(fx, fy, np.clip(delta, 0, CHI2_MAX).T, cmap=CHI2_CMAP, vmin=0, vmax=CHI2_MAX,
                      shading="auto", rasterized=True)
        for level, style in ((1.0, ":"), (2.30, "-")):
            ax.contour(fx, fy, delta.T, levels=[level], colors="k", linestyles=style, linewidths=1.4)
            ellipse = best[:, None] + np.sqrt(level) * root @ circle
            ax.plot(*ellipse, color="white", ls="--", lw=1.0)
        ax.plot(*best, "x", color="0.25")
        half = 2.2 * np.sqrt(np.diag(block))
        ax.set_xlim(best[0] - half[0], best[0] + half[0])
        ax.set_ylim(best[1] - half[1], best[1] + half[1])
        ax.set_xlabel(_pca(surface.names[0]))
        ax.set_ylabel(_pca(surface.names[1]))
    handles = [plt.Line2D([], [], color="k", ls=":", label=r"surface, $\Delta\chi^2=1$"),
               plt.Line2D([], [], color="k", ls="-", label=r"surface, $\Delta\chi^2=2.30$"),
               plt.Line2D([], [], color="white", ls="--", label="combined covariance")]
    axes[0, 0].legend(handles=handles, fontsize=7, loc="best", facecolor="0.55", labelcolor="white")
    scan = combined["surface"]
    fig.suptitle(f"{suite.replace('_fit_results', '')}: {key}   largest contour-ellipse distance "
                 f"{100 * scan.deviation:.1f} %, variance spread {100 * scan.variance_spread:.2f} %", fontsize=10)
    return fig


# ---- profile-likelihood corner ----------------------------------------------------------------
KNOB_ORDER = tuple(P.NUISANCE_LABELS)
KNOB_TEXT = {"RPA_CCQE": "RPA", "FrCEx_N": "FrCEx", "MFP_N": "MFP", "XSecShape_CCMEC": "MEC shape",
             "DecayAngMEC": "MEC angle", "MACCQE": r"$M_A$ [GeV]"}


def corner_parameters(suite, key):
    """Fitted parameters in figure order: signal first (M_A or the PCA pulls), then the knobs in the
    order of the other figures. Each is (label, axis text, scale, offset): the axis shows
    offset + scale * pull, which is GeV for M_A and the pull itself for everything else."""
    root = P._root_file(suite, key)
    labels = fit_labels(root)
    signal = [label for label in labels if label.startswith("FAzexp") or label == "MACCQE"]
    knobs = [label for label in KNOB_ORDER if label in labels]
    knobs += [label for label in labels if label not in signal and label not in knobs]
    parameters = []
    for label in signal + knobs:
        if label == "MACCQE":
            parameters.append((label, KNOB_TEXT[label], 0.1, 1.1))      # MaCCQE pull -> GeV
        elif label.startswith("FAzexp"):
            parameters.append((label, _pca(label), 1.0, 0.0))
        else:
            parameters.append((label, KNOB_TEXT.get(label, label), 1.0, 0.0))
    return parameters


def missing_corner_surfaces(suite, key):
    """Output tags of the pair surfaces a profile corner of this fit needs and does not have."""
    root = P._root_file(suite, key)
    labels = [p[0] for p in corner_parameters(suite, key)]
    directory = root.parent
    return [tag for i, a in enumerate(labels) for b in labels[i + 1:]
            for tag in [pair_tag(root, a, b)[0]] if not (directory / f"{key}_{tag}_surface.txt").is_file()]


# Style of the profile figures: that of the posterior corner figures (postfit_physical_parameters), so the
# two can be exchanged. One hue for the two-dimensional regions, black for the profile curves and the best
# fit, grey for the one-dimensional interval, red for the prior.
PROFILE_INTERVAL_FILL = "0.82"
PROFILE_CHI2_MAX = 5.0            # Delta chi^2 range of the one-dimensional panels


def _prior_sigma(key, label):
    """Width of the Gaussian prior of a fitted parameter in fit (pull) units, None for a uniform prior."""
    if label == "MACCQE":
        return None if key == "ma_uniform" else 1.0
    if label.startswith("FAzexp"):
        return None if "uniform" in key else 1.0
    return 1.0


def _profile_limits(root, parameters):
    wide = profile_intervals(root, level=3.84)
    limits = {}
    for label, _, scale, offset in parameters:
        low, high = wide[label]["low"], wide[label]["high"]
        pad = 0.20 * (high - low)            # the range the surfaces were scanned over (surface_arguments)
        limits[label] = (offset + scale * (low - pad), offset + scale * (high + pad))
    return limits


def _draw_profile_marginal(ax, suite, key, parameter, interval, limits, vertical=False, show_prior=True):
    """One-dimensional profile Delta chi^2 of one parameter (blue, as the two-dimensional regions), its Delta chi^2 <= 1 interval shaded,
    the best fit as a dashed line and the prior penalty (x - x0)^2 / sigma^2 in red. ``vertical`` turns the
    panel sideways (parameter on the y axis), for the right-hand column of the nuisance grid."""
    label, _, scale, offset = parameter
    x, d = _scan_curve(suite, key, interval["branch"])
    keep = np.abs(x - interval["best"]) > 1e-6 * max(1.0, np.ptp(x))
    xs, ds = np.append(x[keep], interval["best"]), np.append(d[keep], 0.0)
    order = np.argsort(xs)
    spline = CubicSpline(xs[order], ds[order])
    grid = np.linspace(x.min(), x.max(), 600)
    inside = np.linspace(interval["low"], interval["high"], 200)
    to_axis = lambda v: offset + scale * np.asarray(v)   # noqa: E731
    best = to_axis(interval["best"])
    curves = [(to_axis(grid), spline(grid), dict(color=P.CORNER_POSTERIOR_COLOR, lw=1.4, zorder=3))]
    sigma = _prior_sigma(key, label)
    if show_prior and sigma is not None:
        curves.append((to_axis(grid), (grid / sigma) ** 2, dict(color=P.CORNER_PRIOR_COLOR, lw=1.0, alpha=.6, zorder=2)))
    if vertical:
        ax.fill_betweenx(to_axis(inside), np.clip(spline(inside), 0, 1), 1.0, color=PROFILE_INTERVAL_FILL, lw=0)
        ax.axvline(1.0, color="0.45", lw=.6, ls=":")
        ax.axvline(3.84, color="0.45", lw=.6, ls=":")
        ax.axhline(best, color=P.CORNER_MEDIAN_COLOR, ls="--", lw=.8, zorder=4)
        for cx, cy, style in curves:
            ax.plot(cy, cx, **style)
        ax.set_xlim(0, PROFILE_CHI2_MAX)
        ax.set_ylim(limits[label])
        ax.set_xticks([1, 3.84], ["1", "3.84"])
    else:
        ax.fill_between(to_axis(inside), np.clip(spline(inside), 0, 1), 1.0, color=PROFILE_INTERVAL_FILL, lw=0)
        ax.axhline(1.0, color="0.45", lw=.6, ls=":")
        ax.axhline(3.84, color="0.45", lw=.6, ls=":")
        ax.axvline(best, color=P.CORNER_MEDIAN_COLOR, ls="--", lw=.8, zorder=4)
        for cx, cy, style in curves:
            ax.plot(cx, cy, **style)
        ax.set_ylim(0, PROFILE_CHI2_MAX)
        ax.set_xlim(limits[label])
        ax.set_yticks([1, 3.84], ["1", "3.84"])
    ax.tick_params(which="both", direction="in")


def _interval_title(parameter, interval):
    """Best fit and Delta chi^2 <= 1 interval of one parameter, in the units of its axis, rounded with
    the common rule (``rounding``): two significant figures on the smaller uncertainty."""
    _, _, scale, offset = parameter
    best, minus, plus = rounded(offset + scale * interval["best"], scale * interval["minus"], scale * interval["plus"])
    return rf"${best}_{{-{minus}}}^{{+{plus}}}$"


def _draw_profile_joint(ax, root, key, xpar, ypar, intervals, limits, show_prior=True):
    """Two-dimensional profile Delta chi^2 of a pair, everything else minimised: the Delta chi^2 <= 2.30
    (68 %) and <= 5.99 (95 %) regions filled, the best fit as dashed lines, the prior regions in red."""
    (xlabel, _, xscale, xoffset), (ylabel, _, yscale, yoffset) = xpar, ypar
    tag, (first, second) = pair_tag(root, xlabel, ylabel)
    surface = ProfileSurface.read(root.parent / f"{key}_{tag}_surface.txt")
    fx, fy, delta = surface.fine()
    delta = delta - max(0.0, surface.at(intervals[first]["best"], intervals[second]["best"]))
    if first == xlabel:
        gx, gy, field = xoffset + xscale * fx, yoffset + yscale * fy, delta.T
    else:                                    # the surface has this panel's y parameter on its x axis
        gx, gy, field = xoffset + xscale * fy, yoffset + yscale * fx, delta
    ax.contourf(gx, gy, field, levels=[-np.inf, 2.30, 5.99], colors=[P.CORNER_68_FILL, P.CORNER_95_FILL])
    ax.contour(gx, gy, field, levels=[2.30, 5.99], colors=P.CORNER_POSTERIOR_COLOR, linewidths=.6)
    sx, sy = _prior_sigma(key, xlabel), _prior_sigma(key, ylabel)
    if show_prior and sx is not None and sy is not None:
        angle = np.linspace(0, 2 * np.pi, 200)
        for level, style in ((2.30, "-"), (5.99, "--")):
            radius = np.sqrt(level)
            ax.plot(xoffset + xscale * sx * radius * np.cos(angle), yoffset + yscale * sy * radius * np.sin(angle),
                    color=P.CORNER_PRIOR_COLOR, lw=.9, ls=style, alpha=.6)
    ax.axvline(xoffset + xscale * intervals[xlabel]["best"], color=P.CORNER_MEDIAN_COLOR, ls="--", lw=.8, zorder=3)
    ax.axhline(yoffset + yscale * intervals[ylabel]["best"], color=P.CORNER_MEDIAN_COLOR, ls="--", lw=.8, zorder=3)
    ax.set_xlim(limits[xlabel])
    ax.set_ylim(limits[ylabel])


def _profile_legend(any_prior, curve=True):
    """Legend of the profile figures; ``curve=False`` leaves out the entry of the profile curve (the
    nuisance grid, whose legend slot is small and whose Delta chi^2 axes are labelled)."""
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=P.CORNER_68_FILL, edgecolor=P.CORNER_POSTERIOR_COLOR, lw=.6),
               plt.Rectangle((0, 0), 1, 1, facecolor=P.CORNER_95_FILL, edgecolor=P.CORNER_POSTERIOR_COLOR, lw=.6),
               plt.Line2D([], [], color=P.CORNER_MEDIAN_COLOR, ls="--", lw=1.0),
               plt.Line2D([], [], color=P.CORNER_POSTERIOR_COLOR, lw=1.4),
               plt.Rectangle((0, 0), 1, 1, facecolor=PROFILE_INTERVAL_FILL, edgecolor="none")]
    labels = [r"$\Delta\chi^2 \leq 2.30$ (68%)", r"$\Delta\chi^2 \leq 5.99$ (95%)", "Best fit",
              r"Profile $\Delta\chi^2$", r"$\Delta\chi^2 \leq 1$"]
    if not curve:
        del handles[3], labels[3]
    if any_prior:
        handles.append(plt.Line2D([], [], color=P.CORNER_PRIOR_COLOR, lw=1.0, alpha=.6))
        labels.append("Prior")
    return dict(handles=handles, labels=labels)


def _profile_inputs(suite, key):
    missing = missing_corner_surfaces(suite, key)
    if missing:
        raise FileNotFoundError(f"{suite}/{key}: {len(missing)} pair surfaces missing, e.g. {missing[0]}")
    root = P._root_file(suite, key)
    parameters = corner_parameters(suite, key)
    return root, parameters, profile_intervals(root), _profile_limits(root, parameters)


def plot_profile_corner(suite, key, show_prior=True, figure_width=None, placed_width=None):
    """Corner figure of the profile likelihood: no chain involved. Same style as the posterior corner.

    Diagonal: the one-dimensional profile Delta chi^2 of each fitted parameter (black), with its
    Delta chi^2 <= 1 interval shaded in grey, dotted lines at Delta chi^2 = 1 and 3.84, and the best fit
    with that interval written above the panel. Below the
    diagonal: the Delta chi^2 <= 2.30 (68 %) and <= 5.99 (95 %) regions of the two-dimensional profile of
    each pair, everything else minimised. Dashed lines: the best fit. Red: the Gaussian prior (its penalty
    on the diagonal, its 68 % / 95 % regions in the joint panels). Axes are in fit coordinates: prior sigma
    for the PCA pulls and the knobs, units of the alternative model for the two MEC switches, GeV for M_A.

    Needs the surface of every pair (STAGES=surface SURFACE_PAIRS=all ./run_all.sh)."""
    root, parameters, intervals, limits = _profile_inputs(suite, key)
    n = len(parameters)
    if figure_width is None:
        figure_width = P.COLUMN_WIDTH if n <= 4 else P.TEXT_WIDTH
    placed_width = placed_width or figure_width
    fonts = P.column_font_sizes(figure_width, placed_width)
    any_prior = show_prior and any(_prior_sigma(key, p[0]) is not None for p in parameters)
    with plt.rc_context({**P.PUBLICATION_FONT_RC, **P.column_font_rc(figure_width, placed_width)}):
        fig, axes = plt.subplots(n, n, figsize=(figure_width, figure_width), squeeze=False)
        for row, ypar in enumerate(parameters):
            for col, xpar in enumerate(parameters):
                ax = axes[row, col]
                if col > row:
                    ax.set_visible(False)
                    continue
                if row == col:
                    _draw_profile_marginal(ax, suite, key, xpar, intervals[xpar[0]], limits, show_prior=show_prior)
                    P._style_corner_ticks(ax, x_only=True)
                    ax.set_title(_interval_title(xpar, intervals[xpar[0]]), fontsize=fonts["tick"], pad=3)
                    if row == 0:
                        ax.set_ylabel(r"$\Delta\chi^2$", fontsize=fonts["label"])
                    else:
                        ax.set_yticklabels([])
                else:
                    _draw_profile_joint(ax, root, key, xpar, ypar, intervals, limits, show_prior=show_prior)
                    P._style_corner_ticks(ax)
                    if col == 0:
                        ax.set_ylabel(ypar[1], fontsize=fonts["label"])
                    else:
                        ax.set_yticklabels([])
                if row == n - 1:
                    ax.set_xlabel(xpar[1], fontsize=fonts["label"])
                else:
                    ax.set_xticklabels([])
                ax.tick_params(labelsize=fonts["tick"])
        fig.align_ylabels(axes[:, 0])
        fig.tight_layout(pad=.3, h_pad=.25, w_pad=.25)
        corner = axes[0, n - 1].get_position()
        fig.legend(**_profile_legend(any_prior), loc="upper right", bbox_to_anchor=(corner.x1, corner.y1),
                   fontsize=fonts["legend"], frameon=False, labelspacing=.4, handlelength=1.3, handletextpad=.5,
                   borderaxespad=0)
    return fig


def plot_profile_nuisance_grid(suite, key, show_prior=True, figure_width=None, placed_width=None):
    """Profile-likelihood version of ``postfit_physical_parameters.plot_physical_nuisance_grid``: the signal
    parameters (rows) against every floated knob (columns), with the one-dimensional profile of each knob in
    the top row and of each signal parameter, sideways, in the right-hand column. Panels as in
    :func:`plot_profile_corner`; the knob-knob panels are left out."""
    root, parameters, intervals, limits = _profile_inputs(suite, key)
    signal = [p for p in parameters if p[0] == "MACCQE" or p[0].startswith("FAzexp")]
    knobs = [p for p in parameters if p not in signal]
    if not knobs:
        raise ValueError(f"{key!r} floats no modeling knobs")
    figure_width = figure_width or P.TEXT_WIDTH
    placed_width = placed_width or figure_width
    fonts = P.column_font_sizes(figure_width, placed_width)
    marginal_height, marginal_width = .6, .9
    panel = figure_width / (len(knobs) + marginal_width)
    any_prior = show_prior and any(_prior_sigma(key, p[0]) is not None for p in parameters)
    with plt.rc_context({**P.PUBLICATION_FONT_RC, **P.column_font_rc(figure_width, placed_width)}):
        fig, axes = plt.subplots(
            len(signal) + 1, len(knobs) + 1, squeeze=False,
            figsize=(figure_width, panel * (len(signal) + marginal_height) + .35),
            gridspec_kw={"height_ratios": [marginal_height] + [1] * len(signal),
                         "width_ratios": [1] * len(knobs) + [marginal_width]})
        for j, knob in enumerate(knobs):
            ax = axes[0, j]
            _draw_profile_marginal(ax, suite, key, knob, intervals[knob[0]], limits, show_prior=show_prior)
            P._style_corner_ticks(ax, x_only=True)
            ax.set_title(_interval_title(knob, intervals[knob[0]]), fontsize=fonts["tick"], pad=3)
            ax.set_xticklabels([])
            if j == 0:
                ax.set_ylabel(r"$\Delta\chi^2$", fontsize=fonts["label"])
            else:
                ax.set_yticklabels([])
            ax.tick_params(labelsize=fonts["tick"])
        axes[0, len(knobs)].set_visible(False)
        for i, row in enumerate(signal):
            for j, knob in enumerate(knobs):
                ax = axes[i + 1, j]
                _draw_profile_joint(ax, root, key, knob, row, intervals, limits, show_prior=show_prior)
                P._style_corner_ticks(ax)
                if i == len(signal) - 1:
                    ax.set_xlabel(knob[1], fontsize=fonts["label"])
                else:
                    ax.set_xticklabels([])
                if j == 0:
                    ax.set_ylabel(row[1], fontsize=fonts["label"])
                else:
                    ax.set_yticklabels([])
                ax.tick_params(labelsize=fonts["tick"])
            ax = axes[i + 1, len(knobs)]
            _draw_profile_marginal(ax, suite, key, row, intervals[row[0]], limits, vertical=True, show_prior=show_prior)
            ax.yaxis.set_major_locator(axes[i + 1, 0].yaxis.get_major_locator())
            ax.set_yticklabels([])
            # outside the panel, as the titles of the top row: it cannot meet the curve
            ax.yaxis.set_label_position("right")
            ax.set_ylabel(_interval_title(row, intervals[row[0]]), fontsize=fonts["tick"], rotation=270,
                          labelpad=3, va="bottom")
            if i == len(signal) - 1:
                ax.set_xlabel(r"$\Delta\chi^2$", fontsize=fonts["label"])
            else:
                ax.set_xticklabels([])
            ax.tick_params(labelsize=fonts["tick"])
        fig.tight_layout(pad=.3)
        slot = axes[0, len(knobs)].get_position()
        fig.legend(**_profile_legend(any_prior, curve=False), loc="upper right", bbox_to_anchor=(slot.x1, slot.y1),
                   fontsize=fonts["legend"] * .85, frameon=False, labelspacing=.15, handlelength=1.3, handletextpad=.5,
                   borderaxespad=0)
    return fig


def summary_table(suites=tuple(P.SUITE_DATA_DIRS)):
    """One row per surface of every fit: where its minimum is, how well its projections reproduce
    the one-dimensional intervals, whether a region is cut by the grid edge, and how rough it is.

    ``roughness`` is the largest |Delta chi^2 - smooth neighbours' mean| over the grid cells with
    Delta chi^2 < 6 (a failed minimisation at one grid point shows up as a spike)."""
    rows = []
    for suite in suites:
        for key in SPECS:
            if P._root_file(suite, key) is None:
                continue
            for tag, path in surface_files(suite, key).items():
                surface = ProfileSurface.read(path)
                intervals = [_interval(suite, key, name) for name in surface.names]
                best = [iv["best"] for iv in intervals]
                reference = max(0.0, surface.at(*best))
                mx, my, md = surface.minimum()
                worst = 0.0
                for axis, iv in enumerate(intervals):
                    low, high, _ = surface.axis_interval(axis, reference=reference)
                    worst = max(worst, abs(low - iv["low"]) / (iv["high"] - iv["low"]) * 2,
                                abs(high - iv["high"]) / (iv["high"] - iv["low"]) * 2)
                opened = {}
                for level in (1.0, 2.30, 5.99):
                    try:
                        opened[level] = surface.boundary(level, reference)[1]
                    except ValueError:
                        opened[level] = True
                d = surface.delta
                neighbours = (d[:-2, 1:-1] + d[2:, 1:-1] + d[1:-1, :-2] + d[1:-1, 2:]) / 4
                inner = d[1:-1, 1:-1]
                rough = np.abs(inner - neighbours)[inner < 6]
                rows.append(dict(
                    suite=suite.replace("_fit_results", ""), fit=key, surface=tag,
                    grid=f"{len(surface.x)}x{len(surface.y)}",
                    min_dchi2=md - reference, best_fit_dchi2=reference,
                    min_offset=max(abs(mx - best[0]) / (intervals[0]["high"] - intervals[0]["low"]) * 2,
                                   abs(my - best[1]) / (intervals[1]["high"] - intervals[1]["low"]) * 2),
                    worst_1d_difference=worst, cut_68=opened[1.0], cut_2d68=opened[2.30], cut_2d95=opened[5.99],
                    roughness=rough.max() if rough.size else np.nan,
                ))
    return pd.DataFrame(rows)
