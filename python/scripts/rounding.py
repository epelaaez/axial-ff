"""One rounding rule for every reported number (figures, tables, paper text).

The uncertainty is quoted with two significant figures and the central value with the same number of
decimals. For an asymmetric interval the smaller of the two uncertainties sets the decimals, so both
sides keep at least two significant figures:

    1.1923 +0.0748 -0.0731  ->  1.192 +0.075 -0.073
    1.326  +0.153  -0.129   ->  1.33  +0.15  -0.13
    -1.04  +3.21   -3.34    ->  -1.0  +3.2   -3.3
"""
import numpy as np

SIGNIFICANT_FIGURES = 2


def uncertainty_decimals(*uncertainties, significant=SIGNIFICANT_FIGURES):
    """Decimals that give the smallest of ``uncertainties`` ``significant`` significant figures."""
    finite = [abs(u) for u in uncertainties if np.isfinite(u) and u != 0]
    if not finite:
        return significant
    smallest = min(finite)
    decimals = significant - 1 - int(np.floor(np.log10(smallest)))
    # 0.0996 rounds to 0.10: one decimal fewer is enough once rounding carries into the next digit
    if float(f"{smallest:.{max(decimals, 0)}f}") >= 10.0 ** (significant - decimals):
        decimals -= 1
    return max(decimals, 0)


def fixed(value, decimals):
    """``value`` with ``decimals`` decimals, without a negative zero."""
    if abs(value) < 0.5 * 10.0 ** -decimals:
        value = 0.0
    return f"{value:.{decimals}f}"


def rounded(best, minus, plus=None):
    """(best, minus, plus) as strings under the rule; ``plus=None`` for a symmetric uncertainty."""
    plus = minus if plus is None else plus
    decimals = uncertainty_decimals(minus, plus)
    return fixed(best, decimals), fixed(abs(minus), decimals), fixed(abs(plus), decimals)


def interval_latex(best, minus, plus=None, symmetric_tolerance=0.0):
    """LaTeX (no dollar signs): ``b^{+p}_{-m}``, or ``b \\pm e`` when both sides round to the same."""
    b, m, p = rounded(best, minus, plus)
    if m == p or abs(float(m) - float(p)) <= symmetric_tolerance:
        return rf"{b} \pm {m}" if m == p else rf"{b}^{{+{p}}}_{{-{m}}}"
    return rf"{b}^{{+{p}}}_{{-{m}}}"
