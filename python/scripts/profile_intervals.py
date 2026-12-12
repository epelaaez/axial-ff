"""Profile-likelihood (Delta chi^2) intervals from a PROfit ``profile`` stage.

The reported central values are the global best fit and the Delta chi^2 = 1
interval of each parameter, nuisances profiled (decision of 2026-12-08, after
the closure toys of notebook 28).

PROfit's own ``one_sigma_errs`` is not used: it walks a straight-line
interpolation of the 19-point scan and measures Delta chi^2 from the lowest
*scan point*, not from the best fit. With a scan step of 0.9 sigma (MaCCQE on
[-8, 8]) both effects move the bounds. Here the best fit itself is added to
the scan (Delta chi^2 = its chi^2 above the scan baseline, normally 0) and the
curve is interpolated with a not-a-knot cubic spline, which is exact for a
parabola; the crossings of ``level`` are then solved for on each side of the
best fit.

Inputs are ``<output>_PROfile_points.txt`` (columns ``param_index param_type
param_name fixed_value delta_chi2 chi_post``, Delta chi^2 relative to the scan
baseline written in its header) and ``global_fit_result`` / the global fit
text file for the best fit.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

_BASELINE = re.compile(r"baseline \(global minimum chi2\):\s*(\S+)")
_CALLER = re.compile(r"caller's global fit chi2 =\s*(\S+)\)")


def read_scan(points_file):
    """Return (baseline_offset, {param_index: (name, x, delta_chi2)}).

    ``baseline_offset`` is the global fit's chi^2 above the scan baseline: 0 unless
    the scan found a lower minimum than the global fit (stated in the header)."""
    points_file = Path(points_file)
    offset = 0.0
    scans = {}
    for line in points_file.read_text().splitlines():
        if line.startswith("#"):
            baseline, caller = _BASELINE.search(line), _CALLER.search(line)
            if baseline and caller:
                offset = max(0.0, float(caller.group(1)) - float(baseline.group(1)))
            continue
        fields = line.split()
        if len(fields) < 5:
            continue
        index, name = int(fields[0]), fields[2]
        entry = scans.setdefault(index, (name, [], []))
        entry[1].append(float(fields[3]))
        entry[2].append(float(fields[4]))
    return offset, {i: (name, np.asarray(x), np.asarray(d)) for i, (name, x, d) in scans.items()}


def interval(x, delta_chi2, best, best_delta=0.0, level=1.0):
    """Delta chi^2 <= level interval around ``best`` from scan points.

    Returns (low, high, low_open, high_open): a bound that the curve does not reach
    inside the scan range is set to the range edge and flagged open."""
    x, d = np.asarray(x, float), np.asarray(delta_chi2, float)
    keep = np.abs(x - best) > 1e-6 * max(1.0, np.ptp(x))   # the best fit replaces a coinciding scan point
    x, d = np.append(x[keep], best), np.append(d[keep], best_delta)
    order = np.argsort(x)
    x, d = x[order], d[order]
    spline = CubicSpline(x, d)
    target = best_delta + level

    def crossing(side):
        grid = x[x <= best][::-1] if side < 0 else x[x >= best]
        for a, b in zip(grid[:-1], grid[1:]):
            fa, fb = spline(a) - target, spline(b) - target
            if fa < 0 <= fb or fa <= 0 < fb:
                return brentq(lambda t: spline(t) - target, min(a, b), max(a, b)), False
        return grid[-1], True

    (low, low_open), (high, high_open) = crossing(-1), crossing(+1)
    return low, high, low_open, high_open


def read_best_fit(global_fit_file):
    """{label: value} from a ``<output>_global_fit.txt``."""
    values = {}
    for line in Path(global_fit_file).read_text().splitlines()[1:]:
        if " : " in line:
            label, value = line.rsplit(" : ", 1)
            values[label.strip()] = float(value)
    return values


def profile_intervals(profile_root, level=1.0):
    """Best fit and Delta chi^2 <= level interval of every scanned parameter.

    ``profile_root`` is ``<output>_PROfile.root``; the scan points are read from
    ``<output>_PROfile_points.txt`` next to it and the best fit from its
    ``global_fit_result`` histogram (fit-parameter order, the scan's param_index).
    Returns {label: dict(best, low, high, minus, plus, low_open, high_open, branch)}
    in fit (pull) units."""
    import uproot

    profile_root = Path(profile_root)
    points = profile_root.with_name(profile_root.name.replace("_PROfile.root", "_PROfile_points.txt"))
    with uproot.open(profile_root) as root:
        hist = root["global_fit_result"]
        labels, values = list(hist.axis().labels()), np.asarray(hist.values(), float)
    offset, scans = read_scan(points)
    out = {}
    for index, (branch, x, d) in scans.items():
        label, best = labels[index], values[index]
        low, high, low_open, high_open = interval(x, d, best, offset, level)
        out[label] = dict(best=best, low=low, high=high, minus=best - low, plus=high - best,
                          low_open=low_open, high_open=high_open, branch=branch)
    return out
