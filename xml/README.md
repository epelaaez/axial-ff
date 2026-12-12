# PROfit XML runners

Run all XML measurements below this directory with:

```bash
./run_all.sh
```

The XML configurations are organized as:

```text
  nuwro/
  asimov/
  opendata/
```

PROfit writes the corresponding results below `OUTPUT_ROOT`:

```text
  nuwro_fit_results/<fit>/
  asimov_fit_results/<fit>/
  opendata_fit_results/<fit>/
```

Disable individual families with `--no-nuwro`, `--no-asimov`, or `--no-opendata`. The equivalent environment switches are `RUN_NUWRO=0`, `RUN_ASIMOV=0`, and `RUN_OPENDATA=0`.

To run one fit across the enabled families, provide its XML filename or stem through `FIT`:

```bash
FIT=lqcd_k6 ./run_all.sh
FIT=lqcd_k6.xml ./run_all.sh
```

For multiple fits, give `FIT` a space-separated value or repeat `--fit`:

```bash
FIT="lqcd_k6 minerva_k6" ./run_all.sh
./run_all.sh --fit lqcd_k6 --fit minerva_k6
```

On your machine, set `PROFIT_BIN` to the local PROfit executable:

```bash
PROFIT_BIN=/path/to/PROfit ./run_all.sh
```

Use `./run_all.sh --help` for a concise command reference.

## Statistic and covariance treatment

Every runner defaults to `CHI2=CNP COV=iterfrozen` and writes below
`/nevis/hopper/data/epelaez/axial_mass_cnpmu_iterfrozen`:

* `CHI2=CNP`: combined Neyman-Pearson statistical variance (needs PROfit
  develop >= 88c996a, where its Pearson part uses the full prediction).
* `COV=iterfrozen`: the covariance is held fixed during each minimization and
  iterated. `iterate_frozen.sh` runs `global` fits with `--frozen-cov`, first
  with the covariance at the CV prediction and then at a reference made from
  the previous best fit (`--cov-reference-file`), until no parameter moves by
  more than `TOL`
  (0.01, in units of the spline dial = prior sigma) between two iterations
  (at most `MAX_ITER`, 30). It writes `<fit>_cov_reference.txt` and
  `<fit>_trajectory.txt`; the `profile` stage then runs with the covariance
  frozen at that reference. Every fit passes `--seed` (`PROFIT_SEED`, 1) and
  `--fit-options latin_phys_only 0`, so the multistart covers the splines and
  successive iterations differ only through the reference.

The reference is the full previous best fit (`COV_REFERENCE=bestfit`, the
default). `COV_REFERENCE=signal` makes it the previous best fit with every
floated nuisance knob put back to its CV, so the covariance follows the fitted
signal (`MACCQE`, `FAzexp*`) but not the fitted knobs. That variant was run in
full into `/nevis/hopper/data/epelaez/axial_mass_cnpmu_itersignal`
(`./run_signal_reference.sh`, 2026-12-10) and not adopted: with 1,000 closure
toys per truth point it is not less biased than the full iteration (M_A +0.11
to +0.14 against -0.04 to -0.02 interval half widths, PCA1 -0.07 against -0.12,
PCA2 -0.08 against +0.05; same coverage), and PROfit's post-fit plots rebuild
the covariance at the full best fit, so they only match the full iteration.
Comparison figure: `python/scripts/covariance_reference_bias_figure.py`.
In the signal mode `<fit>_cov_reference.txt` is the masked reference and
`<fit>_cov_reference_bestfit.txt` the full converged best fit.

`CHI2=neyman|pearson` and `COV=dynamic` (covariance rebuilt at every tested
point) select the earlier treatments; give them their own `OUTPUT_ROOT`. The
Neyman / dynamic results used until 2026-11-24 are in
`/nevis/hopper/data/epelaez/axial_mass`.

`./run_cnp_iterfrozen.sh` runs the whole analysis in order (production,
injection, nuisance ladder, binning, low-p_n, one-dimensional, toys) with
500k-step chains; `--only STEP`, `--from STEP`, `DRY_RUN=1`. Finished fits are
skipped, so clear everything but the `*.bin` caches before a full rerun.

`python/notebooks/27_iterated_frozen_covariance.ipynb` is the method comparison
that led to this choice (frozen at the CV vs iterated, Neyman vs Pearson vs
CNP); it reads the Neyman / dynamic tree. Its runner and the other one-off
check scripts are in `archive/` at the top of the repository.

The validation studies below (binning, p_n range, one-dimensional, injection)
have their own runners; `./run_studies.sh` runs all of them in sequence after
deleting the PROfit `*.bin` caches that are older than the inputs or the study
XMLs. `./run_studies.sh --only oned --only lowpn` restricts it to some studies,
`--keep-bins` keeps the caches; see `./run_studies.sh --help`.

# Finer-binning study

`binning_study/<family>/<variant>/` holds the production XMLs regenerated with
finer reco binning, to test how the measurement improves with more bins. The
families are `nuwro` (NuWro fake data) and `asimov` (GENIE fake data, the
control: any drift of its best fit with the binning is an estimator artifact).
The XMLs are generated from `nuwro/` and `asimov/` and must not be edited by
hand:

```bash
python/scripts/make_binning_study_xmls.py            # write every family and variant
python/scripts/make_binning_study_xmls.py --check    # also print raw MC/NuWro occupancy per bin
python/scripts/make_binning_study_xmls.py --family asimov --fit minerva_k6
```

Rerun the generator whenever the production XMLs change. The variants are
the count-based grids in `binning_study/count_variants.json`, merged into
`VARIANTS` inside the generator. Production uses the `count50`
grid (9 x 8 = 72 bins), the outcome of this study: the finest grid whose DetVar
covariance stays physical (`count35` and finer carry bins with more than 100 %
detector uncertainty) while keeping at least 50 raw MC events per bin and every
bin wider than the reco resolution; finer grids gained no further precision
beyond the MCMC noise.

Use `python/notebooks/15_binning_occupancy.ipynb` to inspect the MC occupancy
of the variants or of any candidate edges before adding them to `VARIANTS`.

`python/notebooks/17_count_based_binning.ipynb` grows binnings from scratch with
a count-based greedy rule (split the most populated interval at its median while
every cell keeps at least N_min raw MC events and Q^2 bins stay wider than the
reco resolution) and writes them to `binning_study/count_variants.json`, one
variant per N_min (`count400` ... `count10`). The generator merges that file
into `VARIANTS`, so those rungs are ordinary variants for the runner and for
notebook 16.

Run the study with the dedicated runner, which mirrors `run_all.sh`:

```bash
MCMC_ITERATIONS=500000 binning_study/run_all.sh                   # every family, variant and fit
binning_study/run_all.sh --family asimov --variant count50 --fit minerva_k6
FAMILIES=nuwro FIT="minerva_k6 lqcd_k6" CHI2=CNP binning_study/run_all.sh
```

Results go to `OUTPUT_ROOT/binning_study_fit_results/<family>/<variant>/<fit>/`.
`--chi2`/`CHI2` selects PROfit's statistic (CNP, neyman, pearson) and `COV`
the covariance treatment; anything other than the default CNP + iterfrozen
writes to `<family>_<chi2>/`, `<family>_dynamic/` or `<family>_frozencov/`, so
it never overwrites the default results. Unlike `run_all.sh`, the study runner does not pass
`--with-covar` to the `plot` stage by default: the covariance PDFs take several
minutes at a few hundred bins and are not needed to compare fits. Set
`PLOT_WITH_COVAR=1` to write them, or `STAGES=profile` to skip plotting
altogether. 

Fits with different binning are compared through their
`<fit>_v1_global_fit.txt`, `<fit>_v1_PROfile.root` (`global_fit_result`,
`one_sigma_errs`, the MCMC chain) and `<fit>_v1_PROfile_points.txt`, which do
not depend on the binning. `python/notebooks/16_binning_study_comparison.ipynb`
does this for one family (`FAMILY`): chi^2/ndof, posterior widths, the F_A
fractional uncertainty, r_A^2 and the profile scans, each relative to
`REFERENCE_VARIANT`, and closes with an overlay of several families.

# p_n-range (low-p_n) study

A reviewer asked whether the fits should use only the low-p_n, CCQE-dominated
events, and why a MEC knob is floated if so. `lowpn_study/<family>/<variant>/`
holds the production XMLs with a restricted reco p_n range on the production
(`count50`) log10(Q^2) edges, generated by
`python/scripts/make_lowpn_study_xmls.py` (never edit them by hand):

* `lowpn`: the count50 p_n bins below `PN_CUT` (0.3 GeV, the Fermi momentum,
  where the MEC fraction crosses from 18 % to 40 %); PROfit drops the events
  above the cut because they fall outside the grid;
* `lowpn_ctrl`: the same plus one merged bin [0.3, 1] as an explicit
  normalization / MEC control bin without p_n shape;
* `highpn`: the complement, the count50 bins above the cut.

The axial splines are widened exactly as in the binning study, so the natural
reference is `binning_study_fit_results/<family>/count50`.

```bash
python/scripts/make_lowpn_study_xmls.py --check          # write the XMLs, print the occupancy
lowpn_study/run_all.sh --family asimov                   # same options/environment as binning_study/run_all.sh
MCMC_ITERATIONS=500000 lowpn_study/run_all.sh            # every family, variant and fit
```

`lowpn_study/run_all.sh` is the binning-study runner with `STUDY_DIR` and
`STUDY_NAME` set; results go to `OUTPUT_ROOT/lowpn_study_fit_results/<family>/<variant>/<fit>/`.
`python/notebooks/22_pn_range_study.ipynb` compares the variants with the
reference (`REFERENCE_KIND`: the binning-study `count50` or the production
fits): the composition of the p_n bins and their response to the axial
parameters, chi^2/ndof, delta_F(Q^2) and the F_A band, the best-fit shift,
the nuisance pulls (which knobs the restricted fits still constrain), r_A^2
and the profile scans; the summary table goes to `tables/lowpn_study/`.

# One-dimensional (Q^2-only) study

The complement of the p_n-range study: the same review asked whether the p_n
slicing helps at all. `oned_study/<family>/<variant>/` holds the production
XMLs with the p_n axis collapsed to a single bin on the production (`count50`)
log10(Q^2) edges, generated by `python/scripts/make_oned_study_xmls.py` (never
edit them by hand):

* `q2_all`: one p_n bin [0, 1], every selected event integrated over p_n (no
  p_n information at all, 9 bins);
* `q2_lowpn`: one p_n bin [0, 0.3], the CCQE-dominated region without p_n
  shape (a pure purity cut; the events above the cut are dropped).

With the 2D `count50` fit and the `lowpn` / `lowpn_ctrl` variants this spans
no p_n information, purity only, slices only, slices plus control bin and the
full grid: if `count50` beats `q2_all` but `q2_lowpn` does not, the gain comes
from the in-situ QE/MEC separation rather than from purity. The grid stays a
`<bins2D>` block with one p_n bin so the runner and the input handling are
unchanged. The axial splines are widened exactly as in the binning study, so
the natural reference is again `binning_study_fit_results/<family>/count50`.

```bash
python/scripts/make_oned_study_xmls.py --check           # write the XMLs, print the occupancy
oned_study/run_all.sh --family asimov                    # same options/environment as binning_study/run_all.sh
MCMC_ITERATIONS=500000 oned_study/run_all.sh             # every family, variant and fit
```

`oned_study/run_all.sh` is the binning-study runner with `STUDY_DIR` and
`STUDY_NAME` set; results go to `OUTPUT_ROOT/oned_study_fit_results/<family>/<variant>/<fit>/`.
`python/notebooks/23_oned_study.ipynb` compares the variants with the
reference along the p_n-information ladder (`q2_all`, `q2_lowpn`, then `lowpn`
and `lowpn_ctrl` from the p_n-range study, then the full grid): a fit-free,
statistics-only Fisher forecast of sigma(M_A) and of the M_A-nuisance
correlations per binning, the Q^2 composition of the 1D bins, then chi^2/ndof,
delta_F(Q^2) and the F_A band, the best-fit shift, the nuisance pulls and their
width over the prior along the ladder, r_A^2 and the profile scans; the summary
and verdict tables go to `tables/oned_study/`. Expect the LQCD-prior fits to
show nothing (they are prior dominated); the M_A, uniform and MINERvA-prior
fits carry the comparison. The 9-bin fits float the same nuisances as
production, so several nuisance posteriors will return their prior; their width
ratios are the visible symptom of the degeneracy the slicing removes.

# Injection (bias) study

`injection_study/` tests which modeling knobs are degenerate with the axial
form factor: one knob X is injected into the Asimov fake data, held at its CV
in the fit (`--fix`), and the shift of the fitted F_A parameters is the bias X
would cause. PROfit injects and fixes only `type="spline"` systematics, so each
XML is a binning-study base fit with only X turned from `spline_to_covariance`
into `spline`. Every other modeling knob is a `spline_to_covariance`, including
the five knobs the M_A and `*_nuisance` fits float (also in the baselines), so
only the axial parameters are free; everything else keeps its production
treatment.

The study's outcome (2026-10-03, `count50`) fixed the nuisance set of the
production fits: `RPA_CCQE`, `XSecShape_CCMEC`, `MFP_N`, `DecayAngMEC` and
`FrCEx_N` are the knobs whose 1 sigma mis-modelling biases F_A by more than
0.2 delta_F (0.3 to 0.9 delta_F in the M_A fit, RPA alone in the LQCD fit) and
are floated as `type="spline"` in `ma`, `ma_uniform` and every `*_nuisance`
fit; the two-point model switches are restricted to [0, 1]. `NormCCMEC`
(bias 0.02 delta_F) went back into the covariance. The former `ma_no_axff`
is now `ma`: the dipole fit no longer floats `AxFFCCQEshape`, so the Gaussian
and uniform M_A fits differ only in the M_A prior.

1. `python/notebooks/19_modeling_knob_screen.ipynb` screens every `*_UBGenie` and
   `*_SCC` knob in the variant's binning (per-bin `N(k)/N(0)`, as PROfit builds
   it) and writes the knobs worth injecting, their shifts in sigma, the binning
   variant and the base fits to `injection_study/knobs.json`.
2. `python/scripts/make_injection_study_xmls.py` writes
   `injection_study/<variant>/<fit>/<knob>.xml`, a `baseline.xml` per base fit,
   and the run manifest `injection_study/runs.txt`.
3. `injection_study/run_all.sh` runs the manifest:

```bash
injection_study/run_all.sh
injection_study/run_all.sh --fit lqcd_k6 --knob RPA_CCQE_UBGenie
DRY_RUN=1 injection_study/run_all.sh --knob baseline
```

Each XML is processed once in
`OUTPUT_ROOT/injection_study_fit_results/<variant>/<fit>/<knob>/` and its injections reuse the binaries there, one `global` fit each
(`STAGES`), written with `--output inj<sigma>`. The baselines run `profile`
(`BASELINE_STAGES`) for the F_A uncertainties the shifts are compared with.

# Nuisance-ladder study

`nuisance_ladder_study/<family>/<variant>/` tests the 0.2 sigma[F_A] cut of
the injection study by floating the next knobs of its ranking cumulatively:
`n5` is the production set, `n6` ... `n10` add `VecFFCCQEshape`,
`FracPN_CCMEC`, `xsr_scc_Fv3_SCC`, `FrAbs_N` and `NormCCMEC`. The XMLs come
from `python/scripts/make_nuisance_ladder_study_xmls.py` (fits `ma` and
`minerva_k6_nuisance`; families asimov, nuwro, opendata) and run with
`nuisance_ladder_study/run_all.sh`, the binning-study runner again. Results go
to `OUTPUT_ROOT/nuisance_ladder_study_fit_results/<family>/<variant>/<fit>/`;
`python/notebooks/25_nuisance_ladder_study.ipynb` compares the rungs and
`26_hidden_covariance_pulls.ipynb` shows the pulls of the knobs left in the
covariance.

# Pseudo-experiments

`pseudo_experiments/run_toys.sh` throws and fits toys from the Asimov XMLs
(ensembles A, B10/B11/B12, C00/C12, D: which parameters are thrown from their
priors and which are held at an injected truth is listed at the top of the
script), one directory per fit below `OUTPUT_ROOT/pseudo_experiments/`.
`--method iterfrozen` is the production treatment; a toy that does not reach
`TOL` within `MAX_ITER` refits has no `.converged` marker and is reported as
not converged. `python/scripts/collect_pseudo_experiments.py` gathers the toys
into `tables/pseudo_experiments/toys.csv`.

# Signal-injection closure

`closure_study/run_all.sh` fits Asimov fake data with a known axial signal
injected (`--inject-systs`, everything else at the CV), using the production
XMLs from `asimov/` and the production procedure (CNP, iterated frozen
covariance, `profile` stage, 500k-step chain). The points are listed in
`closure_study/points.txt`: `ma_uniform` and `ma` at M_A = 0.8...1.4 GeV, and
`minerva_k6_uniform_nuisance` and `minerva_k6_nuisance` on a 5 x 5
(PCA1, PCA2) grid plus (0, -1.2). Because data and fit share the MC, a
flat-prior fit must return the injected point with chi2 = 0. Each fit also has
`XSecShape_1` and `DecayAngMEC_1`: a floated MEC switch injected at its
alternative model, to measure the axial shift it leaves (notebook section 6).
`XML_DIR`, `MANIFEST` and `STUDY_NAME` run the same procedure on a test
configuration, e.g. `xml_testing/unbounded_switches` (switches on [-3, 3]). Results go to
`OUTPUT_ROOT/closure_study_fit_results/<fit>/<fit>_<label>_*`; the first point
of each fit runs alone to build the caches, and finished points are skipped.

```bash
DRY_RUN=1 closure_study/run_all.sh
closure_study/run_all.sh --fit ma_uniform --point MA_m2
```

`python/notebooks/28_signal_injection_closure.ipynb` analyses them.

Fluctuated closure (toys, notebook 28 section 5): `pseudo_experiments/run_toys.sh
--ensemble closure --method iterfrozen` runs the `S<point>` (Asimov + Poisson,
`--poisson-throw`) and `F<point>` (`--pseudo-experiment`: nuisances and
covariance shifts from their priors + Poisson) ensembles of `ma_uniform` and
`minerva_k6_uniform_nuisance` at fixed truths, and the prior-calibration
ensembles `A` (`ma`) and `D` (`minerva_k6_nuisance`). Each converged toy ends
with a `profile` stage (profile-likelihood intervals next to the posterior).
`--ensemble covshift` adds `VM11` and `VZ00`: the same pseudo-experiments with
the five floated knobs held at 0, so only the covariance shift and Poisson
vary (separates the stat+syst bias into knob throws and covariance shift).
Outputs go to `OUTPUT_ROOT/closure_toys/<fit>/` (own caches), collected with

```bash
python/scripts/collect_pseudo_experiments.py --study closure_toys --output tables/closure_study/closure_toys.csv
```

# PROfit weight conventions

The spline branches in these configurations use two different conventions:

- `*_UBGenie` and the axial-form-factor PCA branches are absolute cross-section weights. Their `include_only_weights` must include selection and non-GENIE factors, but not another central cross-section weight.
- Flux and SCC spline branches are relative multipliers whose zero-knob value is one. Their `include_only_weights` must include the complete central prediction.

Every MC branch therefore has `weight_2 = non_genie_net_weight` and `weight_3` = the central cross-section weight, and uses `1,2` for absolute branches and `1,2,3` for relative branches. In the prior (z-expansion) fits `weight_3` is the prior's CV weight, e.g. `weight_lqcd_k6_FA`. In the dipole M_A fits it is the GENIE tune factor, `net_weight/(non_genie_net_weight + (non_genie_net_weight == 0))`, so the CV prediction is exactly `net_weight`

Detector variations remain factorized around the detector-variation sample's own `net_weight`.
