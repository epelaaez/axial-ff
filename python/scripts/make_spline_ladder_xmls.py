#!/usr/bin/env python3
"""Generate the spline-ladder XMLs: covariance terms promoted to fitted splines, a few at a time.

Question (2026-12-09): the closure toys show a best-fit bias of about -0.2 sigma in M_A with
stat + syst fluctuations, and about two thirds of it appears only when the fractional covariance
is rebuilt at the fitted point (iterated minus frozen-at-CV on the same toy, notebook 28 data).
A systematic that is a fitted spline has no covariance to follow the fit, so the bias should
shrink as covariance terms become splines. This ladder tests that.

Order: the share of the linearised M_A variance each ``spline_to_covariance`` source carries
(tables/spline_ladder/covariance_ranking.csv, written by the ranking step of this script).
Detector variations are left out (their var/CV ratios are not safe to fit, see the DetVar
notes), and the five plain covariances (flux hadron production, reinteraction, POT, MC stat)
cannot be promoted at all: they set the floor of what this ladder can remove.

    s0    no floated knob: the production five demoted to covariance terms (M_A is the only fitted
          parameter), i.e. what a fit "without nuisance parameters" does
    s5    the production set (five floated knobs)
    s10   + the 5 largest promotable sources
    s15   + the next 5
    s25   + the next 10
    s62   every promotable source (57)
    s6mec the production set + NormCCMEC only: the largest fractional covariance on the total rate
          (6.7 %, 12 % of the covariance trace) but a negligible share of the M_A variance, so it
          tests whether the feedback follows the size of a covariance or its overlap with M_A

A source is promoted by switching ``type="spline_to_covariance"`` to ``type="spline"``; two-point
switches (two knob values) also get ``restrict="-3, 3" mirror="false"`` like the production
switches. Output: ``xml/spline_ladder_study/<rung>/ma_uniform.xml`` (Asimov family: the toys
throw their own pseudo-data). Run with ``xml/spline_ladder_study/run_ladder.sh``.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "xml" / "asimov" / "ma_uniform.xml"
TARGET = ROOT / "xml" / "spline_ladder_study"
RANKING = ROOT / "tables" / "spline_ladder" / "covariance_ranking.csv"
# promoted sources per rung: a count from the top of the ranking, None = all, or an explicit list
STEPS = {"s0": "demote", "s5": 0, "s6mec": ["NormCCMEC_UBGenie"], "s10": 5, "s15": 10, "s25": 20, "s62": None}

LINE = re.compile(r"^(?P<indent>[ \t]*)<systematic (?P<attrs>[^>]*)>(?P<name>[^<]+)</systematic>", re.M)


def promotable(text):
    """name -> attribute string of every uncommented spline_to_covariance line with a weight branch."""
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    return {m["name"].strip(): m["attrs"] for m in LINE.finditer(text) if 'type="spline_to_covariance"' in m["attrs"]}


def promote(text, name):
    matches = [m for m in LINE.finditer(text) if m["name"].strip() == name and 'type="spline_to_covariance"' in m["attrs"]]
    if len(matches) != 1:
        raise ValueError(f"expected one spline_to_covariance line for {name}, found {len(matches)}")
    m = matches[0]
    attrs = m["attrs"].replace('type="spline_to_covariance"', 'type="spline"')
    knobvals = re.search(r'knobvals="([^"]*)"', attrs)
    if knobvals and len(knobvals.group(1).split(",")) == 2 and "restrict=" not in attrs:
        attrs += ' restrict="-3, 3" mirror="false"'
    return text[:m.start()] + f"{m['indent']}<systematic {attrs}>{m['name']}</systematic>" + text[m.end():]


PRODUCTION_FIVE = ("RPA_CCQE_UBGenie", "XSecShape_CCMEC_UBGenie", "MFP_N_UBGenie", "DecayAngMEC_UBGenie", "FrCEx_N_UBGenie")


def demote(text, name):
    """A floated knob back to a covariance term (the range attributes of a floated switch are dropped)."""
    matches = [m for m in LINE.finditer(text) if m["name"].strip() == name and 'type="spline"' in m["attrs"]]
    if len(matches) != 1:
        raise ValueError(f"expected one spline line for {name}, found {len(matches)}")
    m = matches[0]
    attrs = m["attrs"].replace('type="spline"', 'type="spline_to_covariance"')
    attrs = re.sub(r' (restrict|mirror)="[^"]*"', "", attrs)
    return text[:m.start()] + f"{m['indent']}<systematic {attrs}>{m['name']}</systematic>" + text[m.end():]


def main():
    text = SOURCE.read_text()
    available = promotable(text)
    ranking = pd.read_csv(RANKING)
    order = [name for name in ranking.name if name in available]
    missing = sorted(set(available) - set(order))
    if missing:
        raise ValueError(f"not in the ranking: {missing}")
    print(f"{len(order)} promotable sources; largest first: {', '.join(order[:10])}, ...")
    for rung, count in STEPS.items():
        out = text
        if count == "demote":
            added = []
            for name in PRODUCTION_FIVE:
                out = demote(out, name)
        else:
            added = order if count is None else list(count) if isinstance(count, list) else order[:count]
        for name in added:
            out = promote(out, name)
        header = (f"<!-- Generated by python/scripts/make_spline_ladder_xmls.py from xml/asimov/ma_uniform.xml.\n"
                  f"     Spline-ladder rung '{rung}': {len(added)} covariance terms promoted to fitted splines"
                  f" ({', '.join(added) or 'none'})"
                  + ("; the five production knobs demoted to covariance terms" if count == "demote" else "")
                  + ". Do not edit by hand. -->\n")
        declaration = re.match(r"<\?xml[^>]*\?>\s*\n", out)
        out = out[:declaration.end()] + header + out[declaration.end():] if declaration else header + out
        target = TARGET / rung
        target.mkdir(parents=True, exist_ok=True)
        (target / "ma_uniform.xml").write_text(out)
        share = ranking.set_index("name").loc[added, "ma_variance_share"].sum() if added else 0.0
        print(f"  {rung:4s} {len(added):3d} promoted, {len(re.findall(chr(60) + 'systematic type=.spline. ', re.sub('<!--.*?-->', '', out, flags=re.S)))} splines in total, "
              f"M_A variance share moved out of the covariance: {share:.3f}")


if __name__ == "__main__":
    main()
