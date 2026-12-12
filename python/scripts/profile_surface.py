"""Two-dimensional profile-likelihood surface of a fit with two signal parameters.

For the k_max = 6 z-expansion fits the signal is (PCA1, PCA2). Every reported quantity
that depends on both (F_A(Q^2) at fixed Q^2, each a_k, r_A^2) is a LINEAR function of
them, so its exact Delta chi^2 <= level interval is the range of that function over the
region of the (PCA1, PCA2) plane with Delta chi^2 <= level, the other parameters
minimised. That region comes from PROfit's ``surface`` stage:

    PROfit ... --frozen-cov --cov-reference-file <fit>_cov_reference.txt \
        surface --xvar <PCA1> --yvar <PCA2> --linx --liny --xlims a b --ylims c d -g N

which writes ``<tag>_<output>_surface.txt``: a header (grid size, the indices of the two
pinned parameters, the parameter names), then one row per grid point,
``xval yval delta_chi2 p0 p1 ...``, with Delta chi^2 relative to the lower of the global
fit and the best grid point. PROfit places the N points of an axis at
``lo + i (hi - lo) / N``, i = 0..N-1, so the upper limit itself is not a grid point;
``surface_arguments`` stretches the limits to put the last point on the wanted edge.

Fits with more than two signal parameters (k_max = 7, 8) are not covered: their bands
stay the posterior ones from the chain (decision of 2026-12-09).

Command line (used by xml/run_all.sh):
    profile_surface.py --arguments <fit>_v1_PROfile.root [--grid 41]   # prints the surface options
    profile_surface.py --validate  <fit>_v1_surface.txt <fit>_v1_PROfile.root
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import RectBivariateSpline

from profile_intervals import interval, profile_intervals, read_scan

SIGNAL_PREFIX = "FAzexp"          # plot names of the z-expansion signal splines
FINE = 601                        # points per axis of the interpolated surface


def signal_labels(profile_root):
    """Signal parameters (labels of ``global_fit_result`` starting with FAzexp), in fit order."""
    import uproot

    with uproot.open(profile_root) as root:
        labels = list(root["global_fit_result"].axis().labels())
    return [label for label in labels if label.startswith(SIGNAL_PREFIX)]


def fit_labels(profile_root):
    """Every fitted parameter (labels of ``global_fit_result``), in fit order."""
    import uproot

    with uproot.open(profile_root) as root:
        return list(root["global_fit_result"].axis().labels())


def pair_tag(profile_root, first, second):
    """Output tag of the surface of two fitted parameters (labels), and the two in x, y order.

    Pairs of signal coefficients keep the tags of the signal scans (``scan2d`` when the fit has
    exactly two, else ``scan2d_p<i>p<j>``, 1-based); any other pair is
    ``scan2d_<x label>__<y label>``, x before y in fit order."""
    labels = fit_labels(profile_root)
    first, second = sorted((first, second), key=labels.index)
    signal = [label for label in labels if label.startswith(SIGNAL_PREFIX)]
    if first in signal and second in signal:
        if len(signal) == 2:
            return "scan2d", (first, second)
        return f"scan2d_p{signal.index(first) + 1}p{signal.index(second) + 1}", (first, second)
    return f"scan2d_{first}__{second}", (first, second)


def surface_jobs(profile_root, grid=41, all_pairs=False):
    """[(output tag, surface options)] for the fit behind ``profile_root``.

    Default: the signal coefficients only (one scan for two of them, one per pair for more, none
    for fewer), which is what the reported intervals need. ``all_pairs``: every pair of fitted
    parameters, knobs and M_A included, which is what a profile-likelihood corner figure needs."""
    labels = fit_labels(profile_root)
    if not all_pairs:
        labels = [label for label in labels if label.startswith(SIGNAL_PREFIX)]
    jobs = []
    for i, first in enumerate(labels):
        for second in labels[i + 1:]:
            tag, pair = pair_tag(profile_root, first, second)
            jobs.append((tag, surface_arguments(profile_root, grid=grid, labels=pair)))
    return jobs


def surface_arguments(profile_root, grid=41, level=3.84, pad=0.2, labels=None):
    """Options of PROfit's ``surface`` stage for the fit behind ``profile_root``: the two signal
    parameters, or the two given ``labels``. None when no labels are given and the fit does
    not have exactly two signal parameters.

    Limits per axis: the one-dimensional Delta chi^2 <= ``level`` interval of that parameter
    (the projection of the two-dimensional region onto the axis), widened by ``pad`` times
    its width on each side and kept inside the range of the one-dimensional scan."""
    profile_root = Path(profile_root)
    labels = list(labels) if labels is not None else signal_labels(profile_root)
    if len(labels) != 2:
        return None
    intervals = profile_intervals(profile_root, level=level)
    points = profile_root.with_name(profile_root.name.replace("_PROfile.root", "_PROfile_points.txt"))
    _, scans = read_scan(points)
    scan_range = {name: (x.min(), x.max()) for name, x, _ in scans.values()}
    arguments = []
    for flag, limits_flag, label in (("--xvar", "--xlims", labels[0]), ("--yvar", "--ylims", labels[1])):
        iv = intervals[label]
        width = iv["high"] - iv["low"]
        low, high = iv["low"] - pad * width, iv["high"] + pad * width
        branch_range = scan_range.get(iv["branch"])
        if branch_range is not None:
            low, high = max(low, branch_range[0]), min(high, branch_range[1])
        # PROfit's last grid point is lo + (N - 1) (hi - lo) / N: stretch hi to land it on `high`
        stretched = low + (high - low) * grid / (grid - 1)
        arguments += [flag, label, limits_flag, f"{low:.6g}", f"{stretched:.6g}"]
    return arguments + ["--linx", "--liny", "-g", str(grid)]


class ProfileSurface:
    """Delta chi^2 over the plane of two pinned parameters, the rest minimised."""

    def __init__(self, names, x, y, delta, parameter_names=None, parameters=None):
        self.names = tuple(names)                 # (x parameter, y parameter)
        self.x, self.y = np.asarray(x, float), np.asarray(y, float)
        self.delta = np.asarray(delta, float)     # shape (len(x), len(y))
        self.parameter_names, self.parameters = parameter_names, parameters
        if not np.isfinite(self.delta).all():
            missing = int((~np.isfinite(self.delta)).sum())
            raise ValueError(f"surface has {missing} grid points without a fit result")
        self._spline = RectBivariateSpline(self.x, self.y, self.delta, kx=3, ky=3)
        self._fine = None

    @classmethod
    def read(cls, path):
        lines = Path(path).read_text().splitlines()
        nx, ny = (int(v) for v in lines[0].split(":")[1].split())
        ix, iy = (int(v) for v in lines[1].split(":")[1].split())
        header = next(i for i, line in enumerate(lines) if line.startswith("xval yval"))
        names = [line.strip() for line in lines[3:header] if line.strip()]
        rows = np.array([[float(v) for v in line.split()] for line in lines[header + 1:] if line.strip()])
        x, y = np.unique(rows[:, 0]), np.unique(rows[:, 1])
        if len(x) != nx or len(y) != ny:
            raise ValueError(f"{path}: expected a {nx} x {ny} grid, found {len(x)} x {len(y)} distinct values")
        delta = np.full((nx, ny), np.nan)
        parameters = np.full((nx, ny, rows.shape[1] - 3), np.nan)
        i, j = np.searchsorted(x, rows[:, 0]), np.searchsorted(y, rows[:, 1])
        delta[i, j] = rows[:, 2]
        parameters[i, j] = rows[:, 3:]
        return cls((_plain(names[ix]), _plain(names[iy])), x, y, delta, [_plain(n) for n in names], parameters)

    # ---- the interpolated surface -------------------------------------------------------------
    def fine(self):
        if self._fine is None:
            fx = np.linspace(self.x[0], self.x[-1], FINE)
            fy = np.linspace(self.y[0], self.y[-1], FINE)
            self._fine = fx, fy, self._spline(fx, fy)
        return self._fine

    def at(self, x, y):
        """Interpolated Delta chi^2 at one point."""
        return float(self._spline(x, y)[0, 0])

    def minimum(self):
        """(x, y, delta) of the minimum of the interpolated surface."""
        fx, fy, d = self.fine()
        i, j = np.unravel_index(np.argmin(d), d.shape)
        return fx[i], fy[j], d[i, j]

    def boundary(self, level=1.0, reference=0.0):
        """Points (n, 2) on the contour Delta chi^2 = reference + level, and whether the region
        touches the edge of the grid (open: the true region is larger than what is returned).

        ``reference`` is the Delta chi^2 of the best fit, 0 unless the surface found a lower
        minimum than the global fit."""
        import contourpy

        fx, fy, d = self.fine()
        target = reference + level
        lines = contourpy.contour_generator(fx, fy, d.T).lines(target)     # contourpy wants z[y, x]
        edge = np.concatenate([d[0], d[-1], d[:, 0], d[:, -1]])
        open_region = bool((edge <= target).any())
        if not lines:
            raise ValueError(f"no Delta chi^2 = {target:g} contour inside the grid")
        points = np.vstack(lines)
        if open_region:                       # add the part of the grid edge inside the region
            gx, gy = np.meshgrid(fx, fy, indexing="ij")
            border = np.zeros(d.shape, bool)
            border[0] = border[-1] = border[:, 0] = border[:, -1] = True
            inside = border & (d <= target)
            points = np.vstack([points, np.column_stack([gx[inside], gy[inside]])])
        return points, open_region

    def linear_range(self, offset, weights, level=1.0, reference=0.0):
        """Range of f = offset + weights . (x, y) over the region Delta chi^2 <= level.

        ``offset`` (...,) and ``weights`` (..., 2) broadcast over any leading shape (one entry per
        Q^2 point, per coefficient, ...). Returns (low, high, open). A linear function takes its
        extremes on the boundary, so the contour points are enough."""
        points, open_region = self.boundary(level, reference)
        offset, weights = np.asarray(offset, float), np.asarray(weights, float)
        values = offset[..., None] + weights @ points.T
        return values.min(axis=-1), values.max(axis=-1), open_region

    def axis_interval(self, axis, level=1.0, reference=0.0):
        """Delta chi^2 <= level interval of one of the two parameters (0 = x, 1 = y), the other
        profiled: must reproduce the one-dimensional profile scan."""
        weights = np.eye(2)[axis]
        low, high, open_region = self.linear_range(0.0, weights, level, reference)
        return float(low), float(high), open_region


    def quadratic(self, best, window=2.0):
        """2 x 2 covariance of the quadratic form u^T C^-1 u (u measured from ``best``) fitted to
        the surface where Delta chi^2 <= ``window``, and the largest relative distance between
        the true Delta chi^2 = 1 contour and that ellipse (0 for an exactly parabolic chi^2)."""
        fx, fy, d = self.fine()
        gx, gy = np.meshgrid(fx - best[0], fy - best[1], indexing="ij")
        reference = max(0.0, self.at(*best))
        keep = d - reference <= window
        design = np.column_stack([gx[keep] ** 2, 2 * gx[keep] * gy[keep], gy[keep] ** 2])
        hxx, hxy, hyy = np.linalg.lstsq(design, d[keep] - reference, rcond=None)[0]
        hessian = np.array([[hxx, hxy], [hxy, hyy]])
        contour, _ = self.boundary(1.0, reference)
        u = contour - np.asarray(best)
        deviation = float(np.abs(np.sqrt(np.einsum("ni,ij,nj->n", u, hessian, u)) - 1).max())
        return np.linalg.inv(hessian), deviation


class PairwiseSurfaces:
    """Fits with more than two signal parameters (k_max = 7, 8): one surface per pair of them,
    each profiled over everything else, combined into the covariance of the signal parameters.

    Each surface gives the exact two-dimensional Delta chi^2 region of its pair, i.e. the
    2 x 2 block of the covariance when chi^2 is parabolic; all pairs together fix the whole
    matrix, and the interval of a linear function f = offset + w . eta is then
    f(best) +- sqrt(level w^T C w). This is exact for a parabolic chi^2 and only for one:
    the pairwise regions do not determine the full region otherwise. ``deviation`` (largest
    relative distance of any true Delta chi^2 = 1 contour from its fitted ellipse) and
    ``variance_spread`` (largest relative disagreement between the variances of one parameter
    seen in different pairs) measure how well that holds."""

    def __init__(self, best, surfaces):
        """``surfaces``: {(i, j): ProfileSurface}, x axis = parameter i, y axis = parameter j."""
        self.best = np.asarray(best, float)
        n = len(self.best)
        if set(surfaces) != {(i, j) for i in range(n) for j in range(i + 1, n)}:
            raise ValueError(f"need every pair of {n} parameters, got {sorted(surfaces)}")
        variances = [[] for _ in range(n)]
        self.covariance = np.zeros((n, n))
        self.deviation = 0.0
        for (i, j), surface in surfaces.items():
            block, deviation = surface.quadratic(self.best[[i, j]])
            self.deviation = max(self.deviation, deviation)
            variances[i].append(block[0, 0])
            variances[j].append(block[1, 1])
            self.covariance[i, j] = self.covariance[j, i] = block[0, 1]
        self.variance_spread = max(np.ptp(v) / np.mean(v) for v in variances)
        self.covariance[np.diag_indices(n)] = [np.mean(v) for v in variances]
        if np.linalg.eigvalsh(self.covariance).min() <= 0:
            raise ValueError("combined covariance is not positive definite")

    def linear_range(self, offset, weights, level=1.0, reference=0.0):
        offset, weights = np.asarray(offset, float), np.asarray(weights, float)
        centre = offset + weights @ self.best
        half = np.sqrt(level * np.einsum("...i,ij,...j", weights, self.covariance, weights))
        return centre - half, centre + half, False


def _plain(name):
    return name.replace("weight_spline_", "")


def validate(surface_file, profile_root, tolerance=0.05):
    """Compare a surface with the fit it belongs to. Prints the comparison and returns True when
    (i) the surface minimum sits at the global best fit and (ii) its projection on each axis
    reproduces the one-dimensional Delta chi^2 <= 1 interval, both within ``tolerance`` times
    the interval half width."""
    surface = ProfileSurface.read(surface_file)
    intervals = profile_intervals(profile_root)
    by_branch = {_plain(iv["branch"]): iv for iv in intervals.values()}
    by_branch.update(intervals)
    mx, my, md = surface.minimum()
    ok = True
    print(f"{Path(surface_file).name}: {len(surface.x)} x {len(surface.y)} grid, "
          f"interpolated minimum Delta chi^2 = {md:+.4f} at ({mx:+.4f}, {my:+.4f})")
    for axis, (name, at_minimum) in enumerate(zip(surface.names, (mx, my))):
        iv = by_branch[name]
        half = 0.5 * (iv["high"] - iv["low"])
        low, high, open_region = surface.axis_interval(axis)
        worst = max(abs(at_minimum - iv["best"]), abs(low - iv["low"]), abs(high - iv["high"])) / half
        passed = worst < tolerance and not open_region
        ok &= passed
        print(f"  {name:24s} best fit {iv['best']:+.4f} (surface {at_minimum:+.4f})   1D scan [{iv['low']:+.4f}, {iv['high']:+.4f}]"
              f"   surface [{low:+.4f}, {high:+.4f}]   worst difference {worst:.3f} half widths"
              f"{'   OPEN' if open_region else ''}   {'ok' if passed else 'FAIL'}")
    return ok


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arguments", metavar="PROFILE_ROOT", help="print the surface-stage options for this fit")
    parser.add_argument("--jobs", metavar="PROFILE_ROOT",
                        help="print one line per surface to run: output tag, then its options")
    parser.add_argument("--all-pairs", action="store_true",
                        help="with --jobs: every pair of fitted parameters, not only the signal coefficients")
    parser.add_argument("--grid", type=int, default=41)
    parser.add_argument("--validate", nargs=2, metavar=("SURFACE_TXT", "PROFILE_ROOT"))
    args = parser.parse_args()
    if args.arguments:
        arguments = surface_arguments(args.arguments, grid=args.grid)
        if arguments is None:
            sys.exit(3)                       # not a two-signal-parameter fit: the caller skips it
        print(" ".join(arguments))
    if args.jobs:
        for tag, arguments in surface_jobs(args.jobs, grid=args.grid, all_pairs=args.all_pairs):
            print(tag, " ".join(arguments))
    if args.validate:
        sys.exit(0 if validate(*args.validate) else 1)


if __name__ == "__main__":
    main()
