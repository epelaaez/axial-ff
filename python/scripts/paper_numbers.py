"""Numbers quoted in the prose of the paper that no notebook prints.

Usage (from anywhere):  python python/scripts/paper_numbers.py [suite]
with suite = opendata_fit_results (default) or nuwro_fit_results.

Prints: fractional F_A uncertainty at Q^2 = 0.5 GeV^2 (prior -> posterior),
posterior/prior median ratio, uniform-prior fit vs the LQCD and nubar-H priors,
shifts from floating the nuisance parameters, and post-fit/pre-fit spectrum
ratios per bin (via the loaders of notebook 21).
"""
import json, sys
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'python/scripts'))
import os; os.chdir(REPO / 'python/notebooks')
import matplotlib; matplotlib.use('Agg')
import postfit_physical_parameters as P
np.set_printoptions(precision=3, suppress=True, linewidth=220)
specs = {s.key: s for s in P.SPECS}
SUITE = sys.argv[1] if len(sys.argv) > 1 else 'opendata_fit_results'
q2 = np.round(np.arange(0.0, 2.0001, 0.01), 4)
i05 = int(np.argmin(abs(q2 - 0.5)))
R = {}
def load(k):
    if k not in R: R[k] = P.load_fit(specs[k], SUITE, burn_in=0, thin=1)
    return R[k]
def band(k, prior=False):
    if not prior:
        # a fit (since 2026-12-09): F_A at the profile best fit and its Delta chi^2 <= 1 band
        # (P.fa_band); 'med' and 'mean' are both the best-fit curve, 'std' half the band width
        lo, best, hi, _ = P.fa_band(load(k), q2, max_samples=100_000)
        lo, best, hi = -hi, -best, -lo
        return dict(lo=lo, med=best, hi=hi, mean=best, std=(hi - lo) / 2)
    c = -P._fa_curves(load(k), q2, use_prior=prior, max_samples=100_000)
    lo, med, hi = np.quantile(c, [.16, .5, .84], axis=0)
    return dict(lo=lo, med=med, hi=hi, mean=c.mean(0), std=c.std(0))
print('=====', SUITE)
print('--- fractional uncertainty at Q2=0.5 (std/mean, %), prior -> posterior')
for k in ('minerva_k6', 'lqcd_k6', 'minerva_lqcd_k6'):
    pr, po = band(k, True), band(k)
    print(f'{k}: {100*pr["std"][i05]/pr["mean"][i05]:.2f} -> {100*po["std"][i05]/po["mean"][i05]:.2f}')
    r = po['med'] / pr['med']
    j = int(np.nanargmax(np.abs(r[1:] - 1))) + 1
    above = q2[(po['med'] > pr['hi'])]; below = q2[(po['med'] < pr['lo'])]
    print(f'   post/prior median ratio: max dev {100*(r[j]-1):+.1f}% at Q2={q2[j]:.2f}; at 0.1/0.3/0.5/1.0: {r[10]:.3f} {r[30]:.3f} {r[50]:.3f} {r[100]:.3f}')
    print(f'   post median above prior 84% for Q2 in [{above.min() if above.size else None}, {above.max() if above.size else None}] n={above.size}; below prior 16%: n={below.size}')
print('--- uniform vs LQCD prior / minerva prior')
lq, mn = band('lqcd_k6', True), band('minerva_k6', True)
for k in ('minerva_k6_uniform', 'minerva_k6_uniform_nuisance'):
    u = band(k); sig = (u['hi'] - u['lo']) / 2
    for name, ref in (('LQCD', lq), ('nubarH', mn)):
        ratio, pull = u['med'] / ref['med'], (u['med'] - ref['med']) / sig
        w = (q2 >= 0.05) & (q2 <= 0.5); h = q2 >= 0.8
        cross = q2[1:][np.diff(np.sign(ratio - 1)) != 0]
        print(f'{k} vs {name}: 0.05-0.5 ratio {ratio[w].min():.3f}-{ratio[w].max():.3f}, pull {pull[w].min():.2f}-{pull[w].max():.2f}; Q2>=0.8 ratio {ratio[h].min():.3f}-{ratio[h].max():.3f} pull {pull[h].min():.2f}..{pull[h].max():.2f}; ratio crosses 1 at {cross}')
print('--- nuisance vs no nuisance')
for a, b in (('minerva_k6', 'minerva_k6_nuisance'), ('lqcd_k6', 'lqcd_k6_nuisance'), ('minerva_lqcd_k6', 'minerva_lqcd_k6_nuisance'), ('minerva_k6_uniform', 'minerva_k6_uniform_nuisance')):
    ra, rb = load(a), load(b)
    # best fit and Delta chi^2 <= 1 half width of the independent a_k (profile scans)
    def best_sigma(r):
        t = r['summary'].loc[r['joint_names']]
        return t.profile_best_fit.to_numpy(), ((t.profile_high - t.profile_low) / 2).to_numpy()
    (ma, sa), (mb, sb) = best_sigma(ra), best_sigma(rb)
    A, B = band(a), band(b)
    w = (q2 >= 0.05) & (q2 <= 1.0)
    sh = (B['mean'] - A['mean']) / A['std']
    j = np.argmax(np.abs(sh[w])); 
    print(f'{a}: a shift/sigma {(mb-ma)/sa}, sigma ratio {sb/sa}; F_A shift max {sh[w][j]:+.3f} sigma at Q2={q2[w][j]:.2f}; F_A sigma ratio range {np.nanmin((B["std"]/A["std"])[w]):.3f}-{np.nanmax((B["std"]/A["std"])[w]):.3f}')
    print(f'    means {ma} -> {mb}; std {sa} -> {sb}')
# spectra
nb = json.load(open('21_prefit_postfit_distributions.ipynb'))
g = {'display': lambda *a, **k: None}
for i in (1, 2, 3, 4):
    exec(''.join(nb['cells'][i]['source']), g)
fam = SUITE.split('_')[0]
print('--- spectra post/pre')
for fit in ('ma', 'ma_uniform', 'minerva_lqcd_k6', 'lqcd_k6', 'minerva_k6'):
    st = g['load_fit_spectra'](g['SUITES'][fam], fit)
    for name in ('q2', 'pn'):
        s = st['projections'][name]
        r = s['postfit'] / s['prefit']
        ur = (s['prefit_upper'] - s['prefit_lower']) / (s['postfit_upper'] - s['postfit_lower'])
        d = s['data'] / s['prefit']
        print(f'{fit} {name} edges {s["edges"]}')
        print(f'   post/pre {r}')
        print(f'   pre-unc/post-unc {ur}')
        print(f'   data/pre {d}')
    print('   chi2', {k: (round(v, 2) if isinstance(v, float) else v) for k, v in st['chi2_post'].items()}, 'pre', st['chi2_pre'])
