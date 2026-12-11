# Handoff: robust replicate reduction

## Scope

Phase 2 of `docs/handoffs/20261024_speckit-2.0-blueprint.md`, limited to
the fourth prototype: a robust reduction of the Hann segment replicates
on the rows `vectorized_ltf_plan` already chose. The plan, the Hann
WOSA mean, `fit_band`, and the DPSS average stay as they are.

In:

- the per-segment one-sided periodogram already stored on `Xseg`
- groups of 16 segments, contiguous in start order, and the median of
  those group means
- an algebraic check that identical replicates return themselves
- a clean Gaussian check against the gamma median, with no fitted scale
- one seeded white series, clean and with the impulses written below
- the half-bin cosine, scored against the Hann WOSA level at the
  neighbor
- a notebook that prints both white errors, the group length, and the
  number of groups on one row

Out:

- a raw median of the segment periodograms, and any division by
  `ln(2)`. That correction is for one exponential draw. It moves a
  coherent tone. This note uses group means so a repeated value stays
  put
- a scale fitted on the clean series or on the impulses. The gamma
  median is the predicted center of the clean check. It is not a factor
  in the estimator
- changing the group length after seeing either series. Sixteen is the
  length in this note
- Thomson weights, a new `NW`, or a robust reduction of the DPSS
  tapers. `speckit/multitaper.py` stays as recorded
- any edit to `ltf_plan`, `vectorized_ltf_plan`, `lpsd_plan`, or
  `new_ltf_plan`
- any edit to `fit_band`, its basis, its floor, or its weights
- any edit to `_overlap_dof`. The stored `nu` hash in
  `tests/integration/test_estimator_contract.py` already disagrees with
  the current function. This note does not chase that hash
- debiasing the robust level. `fit_band`'s pink risk `5.00e-4` is not
  the number to beat. A robust mean does not undo the window blur
- a cross-spectrum, a transfer function, or a detrend of order `0`,
  `1`, or `2`
- the N-channel matrix, gap filling, coherence intervals, and adapters
- a real instrument record
- a second impulse amplitude, a second set of indices, or a search
  over the glitch
- a version bump. Stay on `1.0.3`. A public name, if one is earned, is
  recorded under `## Unreleased` in `CHANGELOG.md`

Do not delete or rewrite the ten feature handoffs. Phase 0, Phase 1,
the response-scheduler note, `docs/handoffs/20261211_debiased-wosa.md`,
and `docs/handoffs/20261211b_dynamic-multitaper.md` stay as written.

## Goal

Replace the average of the Hann segment periodograms with the median of
their group means, and keep a coherent tone in place. The baseline is
the Hann WOSA mean of the same plan, `order=-1`. A missed calibration,
or a contaminated error that is not lower than the WOSA error, keeps
the module out of the public API. That outcome is still a finished
result.

## Current status

Implemented (11 Dec 2026). `speckit/robust.py` returns the median of
means of 16 one-sided Hann replicates,
`p_k = 2 * |Xseg|**2 / (fs * S2)`. `import speckit` exports
`robust_level`, `robust_band`, and `RobustBand`. `compute_spectrum`
still returns the Hann WOSA mean. `vectorized_ltf_plan` is still the
default. The package version is `1.0.3`. The level is not divided by
`ln(2)` or by the gamma median.

The clean gamma check passed. Two hundred trials, seeds
`20261211 + trial`, `K = 640`, no overlap, Hann, `order=-1`,
`fs = 256`, `L = 64`, frequency 16 Hz, 40 groups. The sample mean of
the robust levels was `7.655223e-3`. The gamma median
`gamma.median(16, scale=(2/fs)/16)` is `7.650356e-3`. The standard
error of that sample mean was `2.819e-5`, so the difference is 0.17
standard errors. The one-sided truth `2/fs = 7.8125e-3` is 5.58
standard errors away.

Clean white band, seed `20261211`, 8–64 Hz, 921067 segment-samples.
WOSA error `2.676103e-8`. Robust error `6.222460e-8`. The groups on
those nine plan rows are 56, 70, 86, 106, 133, 164, 199, 246, and 304.

Contaminated series, the same seed plus the 20 impulses of amplitude
50. WOSA error `5.797676e-5`. Robust error `5.529664e-7`. The robust
error is lower.

Half-bin cosine, `fs = 64`, `N = 64 * 32`, length 36. Hann squared
leakage `1.786329e-2`. The robust neighbor level divided by the Hann
WOSA neighbor level is `1.000004`. The midpoint of 1 and `ln(2)` is
`0.846574`. The midpoint of 1 and `1/ln(2)` is `1.221348`. The ratio
lies between them, so a division by `ln(2)` fails that check.

The win rule holds, so the module is exported. The default estimator
is unchanged.

The Hann WOSA numbers a clean comparison must reproduce, from the
scheduler note and the two prototypes already recorded:

- White. `fs = 256`, `N = 256 * 200`, band 8–64 Hz. Mean risk
  `3.50e-8` at 921067 segment-samples. That risk is the predicted
  variance of the WOSA mean. It is not the squared error of one
  realization. This note's white comparison is one seeded realization,
  defined below.
- Pink. `fs = 256`, `N = 2**16`, band 2–8 Hz. WOSA mean risk `1.29e-3`
  at 784599 segment-samples. `fit_band` reported `5.00e-4`. The DPSS
  average reported `2.21e-3`. None of those three is the target of
  this reduction.
- Half-bin tone. `fs = 64`, `N = 64 * 32`. The analysis bin nearest
  8 Hz has length 36. Hann squared leakage `1.79e-2`.

## Context

**Estimand.** One-sided spectrum of a uniformly sampled, complete, real
series. Generator `psd` is two-sided, so `white_noise(psd=1/fs)` has
variance 1 and one-sided level `2/fs`. `Gxx = 2 * XX / (fs * S2)` with
`XX` the average of `|Xseg|**2`. This note estimates auto-spectra only.
`order=-1`. The window is Hann.

**Replicates.** For one plan row, segment `k` starts at `D[k]` and has
length `L`. `Xseg[k]` is the direct coefficient
`sum y[n] exp(-i omega n)` after the window.
`speckit.core.segment_coefficients` returns that array.
`storage="replicates"` on `compute_single_bin` stores it. The
one-sided replicate is

```
p_k = 2 * |Xseg[k]|**2 / (fs * S2)
```

The Hann WOSA level is the ordinary mean of `p_k`. The robust level
uses the same `p_k`. A second Fourier kernel is a different estimator.

**Groups.** Sort the starts. Let `K` be the number of segments. The
group length is 16. The number of groups is `g = floor(K / 16)`. The
reduction uses the first `16 * g` segments in that order and drops the
remainder. A short last group would have a different sampling
distribution. The 16 replicates in group `j` are contiguous in start
order, so a time-local glitch falls in one group, or in two when a
segment overlaps the boundary. The group value is the ordinary mean of
its 16 replicates. The robust level is `numpy.median` of those `g`
means. For odd `g` that is the middle order statistic. For even `g` it
is the average of the two middle ones.

Sixteen is long enough that one group mean is much less skewed than a
single periodogram, and short enough that the impulses below land in a
minority of the groups on the frozen white plan. A different length
after seeing those impulses is a different note.

**Why not the median of `p_k`.** Under the locally white Gaussian
model, away from DC and Nyquist, one segment periodogram is
exponential with mean equal to the expected one-sided level. The
median of an exponential is that mean times `ln(2)`. Dividing by
`ln(2)` undoes that bias. The same division moves a value that is
repeated in every segment, and a coherent tone is that kind of value.
This note does not apply it.

**Clean center.** The mean of 16 i.i.d. exponential draws with mean
`μ` is Gamma with shape 16 and scale `μ/16`. Its median is

```
scipy.stats.gamma.median(16, scale=μ/16)
```

which sits below `μ`. The median of many such group means estimates
that gamma median. The estimator does not divide by it. The clean
Monte Carlo checks that the sample mean of the robust levels lands on
that gamma median. A factor chosen so the Monte Carlo lands on `μ`
instead is the scale this note leaves out.

**Overlap.** Segments that overlap are dependent. Each segment's
marginal, away from DC and Nyquist, is still the exponential above.
The groups are contiguous, so the group means are not independent
either. The gamma median is the i.i.d. prediction. The overlapped
frozen plan is where that prediction can miss. The miss is reported.
It is not repaired by a new factor.

**Glitches.** One seeded series, then the same series plus impulses.

```
fs = 256
N = 256 * 200
seed = 20261211
x = white_noise(f_sample=fs, psd=1/fs, seed=seed).get_series(N)
indices = 1000 + 2500 * arange(20)
x[indices] += 50
```

The clean series is `x` before those additions. The RMS of the clean
series is 1. The added value is 50. The indices run from 1000 through
48500, inside `N`. The plan is `vectorized_ltf_plan` with `olap=0.5`,
`bmin=1`, `Lmin=1`, `Jdes=48`, `Kdes=40`. The band is 8–64 Hz. The
truth in that band is `2/fs`. The error of an estimate is the
unweighted mean, over the plan frequencies in the band, of
`(estimate(f) - 2/fs)**2`.

**Tone.** The cosine, the analysis frequency nearest 8 Hz, and the
neighbor one resolution step `fs/L` higher are the ones in
`test_half_bin_leakage_at_matched_cost`. The Hann level at the
neighbor is `leaked_density`. The robust level uses the same pure
cosine, the same Hann window, and the same starts. A stationary cosine
is present in every segment. The robust level stays with the WOSA
level of those replicates.

**Where the code lives.** A new module, `speckit/robust.py`. The
scheduler map does not import it. `speckit/__init__.py` imports it
only when the win rule below holds. It may call
`segment_coefficients` or `compute_single_bin` with
`storage="replicates"`. It must not add a second Goertzel kernel. The
summary kernels stay on the statistic they already compute.

**Annotation style.** Python 3.9. Keep `typing.Optional`, `Union`,
`Tuple`, `List`, and `Dict` in the new module. `ruff` `UP006`,
`UP035`, and `UP045` on those forms stay as they are.

## Settled decisions

- The baseline is the Hann WOSA mean on `vectorized_ltf_plan`,
  `order=-1`. `fit_band` and the DPSS average are different
  estimators. Their pink risks are not the numbers to beat.
- The robust level is the median of means of 16 one-sided replicates.
  Remainder segments are dropped. Groups follow start order.
- Identical replicates return that value. The implementation does not
  divide by `ln(2)` or by the gamma median.
- The clean no-overlap check uses the gamma median as the predicted
  center. A miss stops the work.
- The impulse amplitude, the indices, and the seed stay as written. A
  weaker or stronger glitch after seeing the error is a different
  note.
- The pink `score_band` risk stays a statement about window blur. This
  reduction is not required to beat it.
- The 1.0.3 lock on `Gxx` stays put. `_overlap_dof` stays put.
- One-sided estimates and two-sided generator levels stay as they are.

## Success criteria

- Sixteen equal replicates, repeated for two further groups of the
  same value: the robust level equals that value at a relative
  tolerance of `0`, because every group mean equals the value. Three
  groups of 16, the first two equal to 1 and the third equal to 100:
  `numpy.median` of the three group means is 1, and the robust level
  equals 1.
- Clean Gaussian, no overlap, Hann, `order=-1`, `fs = 256`, `L = 64`,
  frequency 16 Hz, `K = 640` segments so there are 40 groups. The
  one-sided truth is `2/fs`. Two hundred trials, seeds
  `20261211 + trial`. The sample mean of the robust levels agrees with
  `scipy.stats.gamma.median(16, scale=(2/fs)/16)` to within three
  standard errors of that sample mean. The estimator is not rescaled
  onto `2/fs`. A result on `2/fs` rather than on the gamma median
  stops the work.
- Clean frozen white plan, the seeded series above, band 8–64 Hz. The
  test prints the WOSA band error and the robust band error. Both are
  errors against `2/fs`. The sample count of the plan rows in the band
  is 921067.
- Contaminated series, the same seed plus the 20 impulses. The test
  prints both band errors. The robust error is lower than the WOSA
  error, or the test asserts that it is higher. A higher robust error
  keeps the module unexported.
- The pure half-bin cosine. Let `r` be the robust neighbor level
  divided by the Hann WOSA neighbor level. `r` lies above the midpoint
  of 1 and `ln(2)`. A division by `ln(2)` fails that check. The Hann
  squared leakage remains `1.79e-2`.
- The module is imported from `speckit/__init__.py` only when the
  clean gamma check passes, the contaminated robust error is lower,
  and the tone ratio passes. Otherwise update **Current status** with
  the two white errors and the tone ratio, and stop.
- `python -m pytest tests/integration/test_estimator_contract.py tests/unit/test_schedulers.py tests/unit/test_plan_risk.py tests/integration/test_response_scheduler.py tests/unit/test_debias.py tests/integration/test_debiased_wosa.py tests/unit/test_multitaper.py tests/integration/test_multitaper.py -q`
  passes, plus the new robust tests, except the pre-existing `nu`
  hash failure. The actual `nu` hash remains `f87d6588396c8ea3`
  against stored `19adb46c868c1ece`. The `Gxx` lock and the 424 length
  differences are unchanged.
- `ruff format --check` passes on the new Python. `ruff check` on the
  new tests passes. Annotation findings that repeat the `typing` forms
  above are left in place.
- `docs/reference/spectral-contract.md` gains a short paragraph that
  the default estimator is still the Hann WOSA mean, and points here.
  `notebooks/1.10_robust-replicates.ipynb` prints the group length,
  the clean band errors, and the contaminated band errors.

## Recommended next steps

1. Implement the identical-replicate identity and the three-group
   glitch toy in `speckit/robust.py`. A missed identity stops the
   work. Do not divide by `ln(2)` to repair a later test.
2. Run the 200-trial gamma check at `K = 640`. Leave the group length
   at 16. A miss against the gamma median stops the work.
3. Run the clean and contaminated white series. Report the tone ratio.
   Export the module only if the win rule above holds. Otherwise
   update **Current status** with those numbers and stop.
4. Phase 2 of the blueprint is then recorded. The next design note is
   a Phase 3 subject, the shared spectral matrix. Keep
   `vectorized_ltf_plan` as it is in that note. That note is
   `docs/handoffs/20261211d_shared-spectral-matrix.md`.

## Files touched

- `speckit/robust.py` — group means and their median. Imported by
  `speckit/__init__.py` because the win rule was met
- `tests/unit/test_robust.py` — identical replicates, the three-group
  toy, and the gamma median check
- `tests/integration/test_robust_replicates.py` — clean white,
  contaminated white, and the half-bin cosine
- `docs/reference/spectral-contract.md` — the public spectrum is still
  the Hann WOSA mean
- `notebooks/1.10_robust-replicates.ipynb` — group length and both
  white errors
- `CHANGELOG.md` — `robust_level` and `robust_band` under Unreleased

`speckit/plan_risk.py`, `speckit/debias.py`, `speckit/multitaper.py`,
`speckit/core.py`, and `speckit/schedulers.py` stayed as they are. The
version stays `1.0.3`.

## Test gaps

The identical-replicate identity, the three-group toy, the gamma
check, and the three comparisons are in `tests/unit/test_robust.py`
and `tests/integration/test_robust_replicates.py`. Still open after
this note: a robust cross-spectrum, a detrend of order `0` or higher,
a group length other than 16, adaptive taper weights, and a real
instrument record. The band error remains an average of pointwise
squared errors on one realization.

## References

- `docs/handoffs/20261024_speckit-2.0-blueprint.md` — Phase 2, robust
  replicate reduction
- `docs/handoffs/20261211b_dynamic-multitaper.md` — the DPSS average,
  recorded and left unexported
- `docs/handoffs/20261211_debiased-wosa.md` — `fit_band` is not this
  baseline
- `docs/handoffs/20261025_response-scheduler.md` — the frozen Hann
  cases
- `docs/handoffs/20261025_estimator-contract.md` — the 1.0.3 `Gxx`
  lock and the pre-existing `nu` hash
- `docs/reference/spectral-contract.md`
- `speckit/analysis.py` — `Xseg`, `Gxx = 2 * XX / (fs * S2)`
- `speckit/core.py` — `segment_coefficients`
- `scipy.stats.gamma.median` — predicted center of a clean group mean
- `tests/integration/test_response_scheduler.py` — the tone neighbor
