# Handoff: dynamic multitaper on a fixed plan

## Scope

Phase 2 of `docs/handoffs/20261024_speckit-2.0-blueprint.md`, limited to
the third prototype: several orthogonal tapers on the segments
`vectorized_ltf_plan` already chose. The plan, the Hann baseline, and
`fit_band` stay as they are.

In:

- discrete prolate spheroidal sequences (DPSS, or Slepian tapers) from
  `scipy.signal.windows.dpss`, with `NW`, the taper count, `sym=False`,
  and `norm=2` written down here
- an unweighted mean of the one-sided tapered periodograms on each plan
  row
- a variance for that mean, from the taper cross-correlation and the
  actual segment starts, that reduces to `_overlap_dof` for one taper
- a flat-spectrum identity for one taper and for the average
- the same white, pink, and half-bin tone cases as
  `docs/handoffs/20261025_response-scheduler.md`
- a notebook that prints both pink risks, `NW`, the taper count, and
  the transform multiplier

Out:

- Thomson's adaptive weights. Equal weights are the estimator in this
  note. Adaptive weights are a later note
- robust replicate reduction. That is the remaining Phase 2 prototype
- any edit to `ltf_plan`, `vectorized_ltf_plan`, `lpsd_plan`, or
  `new_ltf_plan`
- any edit to `fit_band`, its basis, its floor, or its weights
- any edit to `_overlap_dof`. The stored `nu` hash in
  `tests/integration/test_estimator_contract.py` already disagrees with
  the current function. This note does not chase that hash
- a rule `nu = 2 * (segments) * (tapers)` on overlapped segments
- a new length search, a ridge, or a line taper added after the tone
- debiasing the multitaper mean
- the N-channel matrix, gap filling, coherence intervals, and adapters
- a real instrument record
- a version bump. Stay on `1.0.3`. A public name, if one is earned, is
  recorded under `## Unreleased` in `CHANGELOG.md`

Do not delete or rewrite the ten feature handoffs. Phase 0, Phase 1,
the response-scheduler note, and
`docs/handoffs/20261211_debiased-wosa.md` stay as written.

## Goal

Estimate the one-sided spectrum at each existing plan frequency as the
average of several DPSS-tapered periodograms, and attach a variance
that counts the overlap of those tapers. The baseline is the Hann WOSA
mean of the same plan, scored by `score_band`. A higher pink risk, or a
variance that does not match `_overlap_dof` for one taper, keeps the
module out of the public API. That outcome is still a finished result.

## Current status

Recorded 11 Dec 2026. `speckit/multitaper.py` averages three DPSS
tapers, `NW = 2`, `sym=False`, `norm=2`, on the rows
`vectorized_ltf_plan` already chose. One Hann taper matches
`_overlap_dof`. A flat one-sided `G` comes back equal to `G` for one
Hann taper and for the average of the three DPSS tapers. The pink mean
risk is higher than the Hann WOSA mean, so `speckit/__init__.py` leaves
the module unimported. The half-bin tone is lower than the Hann
leakage. The package version is still `1.0.3`. `ltf_plan`,
`vectorized_ltf_plan`, `fit_band`, and `_overlap_dof` were not edited.

Hann, `order=-1`, same scheduler settings as the response-scheduler
note:

- White. `fs = 256`, `N = 256 * 200`, band 8–64 Hz, nine bins.
  Multitaper mean risk `1.95e-8` against the WOSA mean `3.50e-8`, both
  at 921067 segment-samples. `M = 3`, so the transform count is three
  times the Hann count. The sample count is the plan's count. The
  shortest segment in the band still has length 21.
- Pink. `fs = 256`, `N = 2**16`, band 2–8 Hz, six bins. Lengths still
  run from 162 to 479. Multitaper mean risk `2.21e-3` against the WOSA
  mean `1.29e-3`, both at 784599 segment-samples. The same `NW`, `M`,
  and variance formula as the white case. The mean variance fell from
  `1.13e-3` to `6.77e-4`. The mean squared bias rose from `1.60e-4` to
  `1.53e-3`. `fit_band`'s `5.00e-4` is a different estimator. The
  higher multitaper risk keeps the module out of the public API.
- Half-bin tone. `fs = 64`, `N = 64 * 32`. The analysis bin nearest
  8 Hz has length 36. Hann squared leakage `1.79e-2`. The square of
  the averaged DPSS level in the neighbor one resolution step higher
  is `6.49e-3`. That square is the bias term alone.

The next design note is
`docs/handoffs/20261211c_robust-replicates.md`.

## Context

**Estimand.** One-sided WOSA of a uniformly sampled, complete, real
series. For one window with `S2 = sum(w²)`,
`Gxx = 2 * XX / (fs * S2)`. Generator `psd` is two-sided, so a flat
generator level compares with `Gxx = 2 * psd`. For
`white_noise(psd=1/fs)` the one-sided level is `2/fs`. Pink noise is
two-sided `f**(-1)` and one-sided `2/f`, floored at 0.2 Hz as in
`_pink`. `Gxy = X * conj(Y)`. This note estimates auto-spectra only.

**Tapers, fixed before any comparison.** For a row of length `L`,

```
NW = 2
M = 3
v = dpss(L, NW=2, Kmax=3, sym=False, norm=2)
```

`NW` is the time-bandwidth product. `M = floor(2*NW - 1)` is the usual
count of well-concentrated tapers. `sym=False` is the periodic taper
SciPy documents for spectral analysis. `norm=2` is the ℓ₂ norm. On a
short window that norm is not exactly 1. At `L = 21` the three sums of
squares are about 1.000, 0.997, and 0.972. Each taper keeps the `S2`
SciPy returned. A second normalization is a different window.

The half-bandwidth is `NW` bins of the length-`L` DFT, so the
concentration width is `2 * NW = 4` bins. That is wider than the Hann
main lobe. The extra width is part of the estimator. It is not a
defect to be removed after the pink result.

**Mean.** Segment `j` starts at `D[j]` and has length `L`. Taper `a`
has samples `v_a` and `S2_a = sum(v_a²)`. Its one-sided contribution
is the same blur `predicted_means` already implements, with `v_a` in
place of the Hann window. The row's multitaper level is the ordinary
average of those `M` blurs. For a flat one-sided `G`, each blur returns
`G`, because `sum |H|² = L * S2_a`. The average returns `G`. No extra
factor of 2 is applied. If a flat `G` does not come back, stop.

**Variance.** This is the locally white Gaussian model already used by
`_overlap_dof`. It ignores the detrend, the slope of `G` across the
main lobe, and the DC and Nyquist bins. Let

```
rho_ab(d) = sum_n v_a[n] v_b[n+d] / sqrt(S2_a * S2_b)
```

and `rho_ab(d) = 0` when the lag falls outside the tapers. For `K`
segments the unweighted mean over tapers and segments has

```
Var = G**2 / (M * K)**2 * sum_a sum_b sum_j sum_k |rho_ab(s_j - s_k)|**2
```

`G` here is the predicted multitaper mean at that row, the same level
`row_risk` puts in `2 * mean**2 / nu`. With one taper,
`Var = 2 * G**2 / nu` and `nu = _overlap_dof(v, starts)`. That match is
a stop. Segments that do not overlap and tapers with
`rho_ab(0) = 1` if `a = b` and `0` otherwise give `Var = G**2 / (M*K)`,
which is `nu = 2 * M * K`. That identity is the no-overlap check. It is
not the formula for the frozen plans. Those plans use overlap 0.5.
Writing `nu = 2 * M * K` on them is the inspection the blueprint
forbids.

**Risk.** At each scored frequency,

```
risk(f) = (multitaper_mean(f) - G(f))**2 + Var(f)
```

`mean_risk` is the unweighted average of `risk(f)` over the band, the
same reduction as `BandScore.mean_risk`. Neighboring bins share
samples, so a mean of pointwise risks is not the variance of a sum
across the band. Tapers do not remove that sharing.

**Cost.** Segment-samples stay `sum (number of segments) * L` for the
rows in the band. The tapers reuse those samples. The transform count
is `M` times the Hann WOSA count. `M = 3` is printed beside the risk.
This note does not drop segments to pay for the extra transforms.

**Tone.** The cosine, the analysis frequency nearest 8 Hz, and the
neighbor one resolution step `fs/L` higher are the ones in
`test_half_bin_leakage_at_matched_cost`. The raw squared leakage is the
Hann `leaked_density` squared, recorded as `1.79e-2`. The multitaper
number is the square of the averaged tapered level at that neighbor.
The variance term is not added. A cosine is not random. The baseline
tone risk did not add `2 * G**2 / nu` either.

**Where the code lives.** A new module, `speckit/multitaper.py`. The
scheduler map does not import it. `speckit/__init__.py` imports it only
when the win rule below holds. It may call `predicted_means`,
`_overlap_dof`, `leaked_density`, and `vectorized_ltf_plan`. It must
not call the Goertzel kernel to build a taper spectrum. The summary
kernels stay on the statistic they already compute.

**Annotation style.** Python 3.9. Keep `typing.Optional`, `Union`,
`Tuple`, `List`, and `Dict` in the new module. `ruff` `UP006`,
`UP035`, and `UP045` on those forms stay as they are.

## Settled decisions

- The baseline is `score_band` on `vectorized_ltf_plan` with a Hann
  window. `fit_band` is a different estimator. Its pink risk `5.00e-4`
  is not the number to beat.
- `NW = 2` and `M = 3` on every row. A different `NW` after seeing the
  pink band is a different note.
- `sym=False` and `norm=2`. `sym=True` is the filter-design window.
  `norm='approximate'` normalizes by the maximum and is not this `S2`.
- Each taper uses its own `S2`. A flat spectrum returns itself because
  of that `S2`, not because every taper was rescaled to unit energy.
- `order=-1` only. The Hann baseline is still Hann. The DPSS path does
  not detrend.
- One taper passed through this variance code, with the Hann window and
  the plan's starts, matches `_overlap_dof`. A miss stops the work.
- Overlapped rows use the double sum. `nu = 2 * M * K` is only the
  no-overlap identity.
- The pink comparison uses the risk above. A wider kernel can raise the
  bias and still lower the variance. The metric stays the mean risk.
- The 1.0.3 lock on `Gxx` stays put. `_overlap_dof` stays put.
- One-sided estimates and two-sided generator levels stay as they are.

## Success criteria

- On Hann, `order=-1`, one interior bin, a flat one-sided `G`: one
  taper's `predicted_means` equals `G` at a relative tolerance written
  next to the assertion and justified by the DFT sum, in line with the
  `1e-12` check in `tests/unit/test_plan_risk.py`. The average of the
  three DPSS tapers equals that same `G`.
- One Hann taper and the starts of one frozen row: this module's
  variance equals `2 * G**2 / _overlap_dof(window, starts)`. No overlap,
  `M` orthonormal tapers, `K` segments: the variance equals
  `G**2 / (M * K)`. An overlapped row does not return
  `nu = 2 * M * K`.
- White case, `fs = 256`, `N = 256 * 200`, `olap = 0.5`, `bmin = 1`,
  `Lmin = 1`, `Jdes = 48`, `Kdes = 40`, band 8–64 Hz, truth `2/fs`:
  the recorded WOSA mean risk is `3.50e-8` at 921067 segment-samples.
  The multitaper test prints its mean risk, the segment-samples, and
  `M = 3`. The sample count matches the plan.
- Pink case, `fs = 256`, `N = 2**16`, same scheduler settings, band
  2–8 Hz, truth `_pink`: the recorded WOSA mean risk is `1.29e-3` at
  784599 segment-samples. A movement of that baseline means the plan
  or the Hann blur changed, and the comparison stops. The test records
  the multitaper mean risk. It does not replace the baseline with
  `fit_band`.
- The white and pink runs use the same `NW`, the same `M`, and the same
  variance formula.
- The tone case, `fs = 64`, `N = 64 * 32`, `Jdes = 32`, `Kdes = 20`,
  overlap 0.5, reports the squared multitaper level in the neighbor
  one resolution step above the analysis frequency nearest 8 Hz. The
  Hann squared leakage remains `1.79e-2`.
- The module is imported from `speckit/__init__.py` only when the pink
  mean risk is lower than `1.29e-3` and the tone level is at most the
  Hann leakage. A higher pink risk is asserted as a higher risk.
- `python -m pytest tests/integration/test_estimator_contract.py tests/unit/test_schedulers.py tests/unit/test_plan_risk.py tests/integration/test_response_scheduler.py tests/unit/test_debias.py tests/integration/test_debiased_wosa.py -q`
  passes, plus the new taper tests, except the pre-existing `nu` hash
  failure named under Current status. The `Gxx` lock and the 424 length
  differences are unchanged. This note does not edit either one.
- `ruff format --check` passes on the new Python. `ruff check` on the
  new tests passes. Annotation findings that repeat the `typing` forms
  above are left in place.
- `docs/reference/spectral-contract.md` gains a short paragraph that
  the default estimator is still the Hann WOSA mean, and points here.
  `notebooks/1.9_multitaper.ipynb` prints `NW`, `M`, both pink risks,
  and the segment-sample totals.

## Recommended next steps

1. Implement the flat-spectrum identity and the one-taper reduction to
   `_overlap_dof` in `speckit/multitaper.py`. A missed identity stops
   the work. Do not multiply `nu` by `M` to repair it.
2. Run the white and pink risks with `NW = 2` and `M = 3`. Record the
   numbers. Leave `NW` fixed.
3. Report the tone level. Export the module only if the win rule above
   holds. Otherwise update **Current status** with the three numbers
   and stop.
4. The next design note after that record is robust replicate
   reduction. Keep `ltf_plan` and `vectorized_ltf_plan` as they are in
   that note.

## Files touched

- `speckit/multitaper.py` — DPSS tapers, the averaged one-sided mean,
  and the overlap variance. `speckit/__init__.py` does not import it
- `tests/unit/test_multitaper.py` — flat identity, one-taper reduction,
  no-overlap identity, pairwise sum
- `tests/integration/test_multitaper.py` — white, pink, and tone
  against `score_band`. The pink risk is the higher one.
  `pyproject.toml` sets pytest `--import-mode=importlib` so this file
  and the unit module can share the basename `test_multitaper`
- `docs/reference/spectral-contract.md` — the public spectrum is still
  the Hann WOSA mean
- `notebooks/1.9_multitaper.ipynb` — pink and white risks, `NW`, and `M`

`speckit/plan_risk.py`, `speckit/debias.py`, `speckit/response.py`,
`speckit/core.py`, and `speckit/schedulers.py` were not edited. No
public name, so `CHANGELOG.md` has no new entry. The version stays
`1.0.3`.

## Test gaps

The flat identity, the one-taper reduction, the no-overlap identity,
and the three comparisons are in `tests/unit/test_multitaper.py` and
`tests/integration/test_multitaper.py`. Still open after this note:
adaptive taper weights, a detrended taper (`order >= 0`), a
cross-frequency covariance, robust replicate reduction, and a real
instrument record. The mean risk remains an average of pointwise risks.

## References

- `docs/handoffs/20261024_speckit-2.0-blueprint.md` — Phase 2, dynamic
  multitaper
- `docs/handoffs/20261025_response-scheduler.md` — the Hann baseline
  and the frozen cases
- `docs/handoffs/20261211_debiased-wosa.md` — `fit_band` is not this
  baseline
- `docs/handoffs/20261025_estimator-contract.md` — the 1.0.3 `Gxx` lock
- `docs/reference/spectral-contract.md`
- Thomson, “Spectrum estimation and harmonic analysis,” *Proceedings of
  the IEEE* 70 (1982), doi:10.1109/PROC.1982.12433
- Percival and Walden, *Spectral Analysis for Physical Applications*,
  Cambridge University Press (1993), chapter 7 and eq. 292b. The
  overlap formula is eq. 292b. The multitaper chapter is the taper
  definition, not a license to multiply `nu` by `M` under overlap
- Slepian, “Prolate spheroidal wave functions, Fourier analysis, and
  uncertainty — V: The discrete case,” *Bell System Technical Journal*
  57 (1978)
- `scipy.signal.windows.dpss` — `sym=False`, `norm=2`
- `speckit/core.py` — `_overlap_dof`
- `speckit/plan_risk.py` — `predicted_means`, `score_band`,
  `leaked_density`
- `tests/integration/test_response_scheduler.py` — the tone neighbor
