# Handoff: debiased dynamic WOSA

## Scope

Phase 2 of `docs/handoffs/20261024_speckit-2.0-blueprint.md`, limited to
the second prototype: undo the blur of the current estimator on a plan
that is already fixed. The blur is the one `speckit/plan_risk.py` already
computes. The plan is `vectorized_ltf_plan`.

In:

- a basis of three one-sided power laws, written down in this note
- a design matrix whose column `m` is that basis spectrum passed through
  `predicted_means` at each plan row in the scored band
- a weighted least-squares solve for the coefficients, with the weights
  written down here
- a noiseless recovery check on the white and pink spectra below
- the same pointwise risk as `row_risk`, now applied to the reconstructed
  spectrum, under the diagonal variance approximation this note names
- a report of the half-bin tone, with no extra basis column added for it
- a notebook that prints the pink coefficients, the condition number, and
  both risks

Out:

- dynamic multitaper and robust replicate reduction. Those are the
  remaining Phase 2 prototypes. They wait until this comparison is recorded
- any edit to `ltf_plan`, `vectorized_ltf_plan`, `lpsd_plan`, or
  `new_ltf_plan`, including a second copy with a patched rounder
- a new length search. `search_constant_length` already lost the pink
  band. This note keeps that plan and changes the estimator
- a line atom, a ridge, a positivity clip, or a cross-frequency covariance
- debiasing a cross-spectrum, a transfer function, or a detrend of order
  `0`, `1`, or `2`
- exporting the fit, or registering it on `SpectrumAnalyzer`, unless the
  win rule below is met
- the N-channel matrix, gap filling, coherence intervals, and adapters
- a real instrument record
- a version bump. Stay on `1.0.3`. A public estimator name, if one is
  earned, is recorded under `## Unreleased` in `CHANGELOG.md`

Do not delete or rewrite the ten feature handoffs. Phase 0, Phase 1, and
`docs/handoffs/20261025_response-scheduler.md` stay as written.

## Goal

Recover the unblurred one-sided spectrum as a short linear combination of
known shapes, after each shape has been passed through the bin response
the estimator actually uses. The baseline is the blurred mean of
`vectorized_ltf_plan` on the same rows. A fit that misses the predeclared
coefficients, or that has a higher mean risk on the pink band, stays out
of the public API. That outcome is still a finished result.

## Current status

Implemented 11 Dec 2026. `speckit/debias.py` fits the three power laws.
The solve scales columns internally and returns coefficients of `B0`,
`B1`, and `B2`. No ridge was added. `fit_band` and `DebiasFit` are
exported from `speckit` because the pink mean risk is lower and the
tone gate below passes. `compute_spectrum` still returns the WOSA mean
of `vectorized_ltf_plan`. The package version is still `1.0.3`.
`ltf_plan` and `vectorized_ltf_plan` were not edited.

Hann, `order=-1`:

- White. `fs = 256`, `N = 256 * 200`, band 8–64 Hz, nine bins.
  Coefficients `(2/fs, 0, 0)`. Unscaled condition number `2.97e6`.
  Mean risk `1.20e-8` against the WOSA mean `3.50e-8`, both at 921067
  segment-samples.
- Pink. `fs = 256`, `N = 2**16`, band 2–8 Hz, six bins. Coefficients
  `(0, 2, 0)`. Condition number `3.37e4`. Mean risk `5.00e-4` against
  the WOSA mean `1.29e-3`, both at 784599 segment-samples. `g_hat`
  stays positive. The constant-length search's `1.57e-3` is not this
  baseline.
- Half-bin tone. `fs = 64`, `N = 64 * 32`. Raw squared leakage
  `1.79e-2`. The squared power-law level at the neighbor is `5.33e-4`.
  That is the value of `c0*B0 + c1*B1 + c2*B2` at the neighbor. The
  Hann window's leakage of the cosine is unchanged.

## Context

**Estimand.** One-sided WOSA of a uniformly sampled, complete, real series.
`Gxx = 2 * XX / (fs * S2)` with `S2 = sum(w²)`. Generator `psd` is
two-sided, so a flat generator level compares with `Gxx = 2 * psd`. For
`white_noise(psd=1/fs)` the one-sided level is `2/fs`. Pink noise is
two-sided `f**(-1)` and one-sided `2/f`. `Gxy = X * conj(Y)`. This note
fits auto-spectra only.

**Blur already implemented.** `order=-1` only. For a Hann window of length
`L`, analysis frequency `f`, and one-sided truth `G`,

```
predicted_mean(f) = sum_k |H(f_k)|**2 * G(|f_k|) / (L * S2)
```

`f_k = k * fs / L` runs over the DFT grid of the segment. `H` matches
`BinResponse.coefficient`. A flat `G` returns `G`, because
`sum |H|**2 = L * S2`. On Hann, `L = 256`, `fs = 256`, `f = 32`, that
residual was about `1e-16`. The sum has no extra factor of 2. Each row of
`vectorized_ltf_plan` has its own `L`, so each row has its own kernel.
`predicted_means` is that sum for many analysis frequencies that share one
window. Building a column with one shared Welch window would be a different
operator.

**Basis, fixed before any fit.** Three positive one-sided shapes. The
floor `0.2` Hz is the floor already used by `_pink` in
`tests/integration/test_response_scheduler.py`, so the value at 0 Hz is
finite.

```
B0(f) = 1
B1(f) = 1 / max(f, 0.2)
B2(f) = 1 / max(f, 0.2)**2
```

White truth on the 8–64 Hz band is `(2/fs) * B0`. Pink truth on the
2–8 Hz band is `2 * B1`. A half-bin cosine is outside this span. This note
does not add a fourth column for it.

**Design matrix.** Keep the plan rows whose `f` lies in the scored band,
the same rows `score_band` keeps. Row `j` uses `L[j]`, the Hann window
`numpy.hanning(L[j])`, and the starts `D[j]`. Column `m` is

```
A[j, m] = predicted_means(window_j, fs, f[j], B_m)
```

`A` has one row per scored bin and three columns. The call is one
frequency at a time when neighboring rows have different lengths.

**Solve.** Let `mu[j]` be `predicted_means` of the true `G` at row `j`,
and let `nu[j]` be `_overlap_dof(window_j, D[j])`. The weight is the
reciprocal of the pointwise variance `row_risk` already uses:

```
w[j] = nu[j] / (2 * mu[j]**2)
```

`c` minimizes `sum_j w[j] (mu[j] - (A c)[j])**2`. With positive weights,
a `mu` that lies in the column space has residual zero, so the solve
returns that `c` whenever `A` has full column rank. The reconstructed
spectrum at frequency `f` is

```
G_hat(f) = c0 * B0(f) + c1 * B1(f) + c2 * B2(f)
```

**Variance this note is allowed to quote.** Treat the scored bins as
independent, with `Var(mu[j]) = 2 * mu[j]**2 / nu[j]`. Then
`Var(c) = (A.T W A)^{-1}` with `W = diag(w)`. At a frequency `f`,

```
b = (B0(f), B1(f), B2(f))
var(G_hat(f)) = b.T @ Var(c) @ b
risk(f) = (G_hat(f) - G(f))**2 + var(G_hat(f))
```

`mean_risk` is the unweighted mean of `risk(f)` over the scored bins, the
same reduction as `BandScore.mean_risk`. Neighboring bins share samples, so
this variance is a lower bound on the variance of a sum across the band.
It is the same approximation the baseline uses. It is not a coverage claim.

**What a win is.** The baseline risk is `score_band` on
`vectorized_ltf_plan` for that case. Segment-samples stay the plan's
count, `(number of segments) * L`, summed over the band. The fit does not
add segments. On the pink band the recorded baseline mean risk is
`1.29e-3`. A lower debiased mean risk on that band, together with the
white recovery below, is the scientific result. The tone is reported and
does not add a basis function. The fit is exported only when the pink
mean risk is lower and the tone's squared leakage into the quiet neighbor
is lower than or equal to the baseline `1.79e-2`. A miss on either one
keeps the module unexported.

**Where the code lives.** A new module, `speckit/debias.py`. The scheduler
map does not import it. `speckit/__init__.py` imports `fit_band` and
`DebiasFit` only when the win rule below holds. The module may call
`predicted_means`, `_overlap_dof`, and `vectorized_ltf_plan`. It must not
call the Goertzel kernel to build `A`. The summary kernels stay on the
statistic they already compute.

**Annotation style.** Python 3.9. Keep `typing.Optional`, `Union`, `Tuple`,
`List`, and `Dict` in the new module. `ruff` `UP006`, `UP035`, and `UP045`
on those forms stay as they are.

## Settled decisions

- The baseline is `vectorized_ltf_plan` scored by `score_band`. The
  constant-length search is not the baseline. `ltf_plan` and
  `vectorized_ltf_plan` keep their present lengths, including the 424
  differences on the scheduler fixture.
- The basis is `B0`, `B1`, `B2` above, with floor `0.2` Hz. A fourth
  column, a log-polynomial, or a different floor is a different note.
- The weight is `nu / (2 * mu**2)` from the blurred true level. A weight
  built from a random `Gxx` is a later check, on seed `20261025`, and it
  is labeled as that check. It does not replace the predicted risk.
- `order=-1` and a Hann window. `SpectrumResult.ENBW` stays the raw-window
  formula.
- The flat-spectrum identity is a stop. `predicted_means` of a constant
  returns that constant. If `A[:, 0]` is not that constant, or the solved
  `c` is not `(2/fs, 0, 0)` on the white band, stop. A factor of 2, an
  ENBW applied at the call site, or a wider tolerance that hides a scale
  error does not repair it.
- Full column rank is a stop. Record the condition number of `A.T @ W @ A`.
  If the noiseless pink coefficient `c1` misses `2` by more than the
  tolerance written next to the assertion, stop. A ridge chosen after that
  miss is a different estimator.
- The reconstructed spectrum stays the linear combination above. A negative
  value is recorded. Clipping it at zero changes the estimator.
- The pink comparison uses the risk formula above. A smaller bias with a
  larger variance can lose. The metric stays the mean risk. It is not
  switched to integrated squared bias after the run.
- The tone uses the continuum basis as it stands. The quiet neighbor and
  the cosine frequency stay the ones in
  `test_half_bin_leakage_at_matched_cost`.
- The 1.0.3 lock hashes stay put. `missing="raise"` stays the default.
- One-sided estimates and two-sided generator levels stay as they are.

## Success criteria

- On the white case (`fs = 256`, `N = 256 * 200`, Hann, `order=-1`,
  `olap = 0.5`, `bmin = 1`, `Lmin = 1`, `Jdes = 48`, `Kdes = 40`, band
  8–64 Hz, truth `2/fs`): `A[:, 0]` equals `1` at a relative tolerance
  justified by the DFT sum, in line with the `1e-16` flat residual.
  The solved coefficient vector equals `(2/fs, 0, 0)` at a tolerance
  written next to the assertion. `G_hat` equals `2/fs` on the scored
  frequencies.
- On the pink case (`fs = 256`, `N = 2**16`, same scheduler settings,
  band 2–8 Hz, truth `_pink`): the solved coefficients equal `(0, 2, 0)`
  at that same tolerance whenever `A` has full column rank. `G_hat(f)`
  equals `2 / max(f, 0.2)` on the scored frequencies. The test records
  `cond(A.T @ W @ A)`, the baseline mean risk, and the debiased mean risk.
  The recorded baseline is `1.29e-3`. A movement of that baseline means
  the plan or the blur changed, and the comparison stops.
- The white and pink solves use the same basis, the same weight formula,
  and the same solver. The pink run does not receive a setting the white
  run lacked.
- The tone case (`fs = 64`, `N = 64 * 32`, `Jdes = 32`, `Kdes = 20`,
  overlap `0.5`, Hann) reports the squared leakage of the reconstructed
  continuum into the neighbor one resolution step above the analysis
  frequency nearest 8 Hz. The baseline value is `1.79e-2`. The basis is
  still the three power laws.
- `mean_risk` and `segment_samples` are printed for the baseline and the
  fit on white and on pink. The sample counts match the plan. The module
  is imported from `speckit/__init__.py` only when the pink mean risk is
  lower than `1.29e-3` and the tone leakage is at most the baseline. A
  higher pink risk is asserted as a higher risk.
- `python -m pytest tests/integration/test_estimator_contract.py tests/unit/test_schedulers.py tests/unit/test_plan_risk.py tests/integration/test_response_scheduler.py -q`
  passes, plus the new recovery and comparison tests. The lock hashes and
  the 424 length differences are unchanged.
- `ruff format --check` passes on the new Python. `ruff check` on the new
  tests passes. Annotation findings that repeat the `typing` forms above
  are left in place.
- `docs/reference/spectral-contract.md` gains a short paragraph that the
  public estimator is still the WOSA mean, and points here.
  `notebooks/1.8_debiased-wosa.ipynb` prints the pink coefficients, the
  condition number, the baseline risk, and the debiased risk.

## What was tried

The unscaled Gram matrix on the white band has condition number `2.97e6`,
because `B2` is much smaller than `B0` on 8–64 Hz. The solve divides each
column by its weighted norm and divides the coefficients back. That is the
same least-squares problem. The white and pink coefficients land on
`(2/fs, 0, 0)` and `(0, 2, 0)` to about `1e-15`. A ridge was not added.

The tone target is `leaked_density` at every plan frequency, with equal
weights. A weight `nu / (2 * mu**2)` would divide by a near-zero sidelobe
and pull the continuum toward zero. The squared level that clears the gate
is the power-law curve at the neighbor, `5.33e-4`, not a change in the
window. The cosine still leaks `1.79e-2` through that Hann window.

```
python -m pytest tests/unit/test_debias.py \
  tests/integration/test_debiased_wosa.py \
  tests/unit/test_plan_risk.py \
  tests/integration/test_response_scheduler.py \
  tests/integration/test_estimator_contract.py \
  tests/unit/test_schedulers.py -q
```

The new tests and the scheduler tests passed. `test_released_103_spectra_stay_put`
fails on `_sha(auto.nu)`, actual `f87d6588396c8ea3` against stored
`19adb46c868c1ece`. The `Gxx` hash for `order=-1` is still
`b07ae51263a2fd37`. Removing the `fit_band` export does not restore `nu`.
This note does not change `_overlap_dof`.

## Recommended next steps

1. Leave the basis, the floor, and the weights as written. A ridge, a
   fourth column, or a weight taken from a random `Gxx` is a different note.
2. The next design note is dynamic multitaper or robust replicate
   reduction. Keep `ltf_plan` and `vectorized_ltf_plan` as they are in
   that note.
3. A cross-frequency covariance would raise the variance quoted here.
   Until that exists, describe `fit_band` with the independent-bin
   formula above.

## Files touched

- `speckit/debias.py` — basis, design matrix, weighted solve, tone report
- `speckit/__init__.py` — exports `fit_band` and `DebiasFit`
- `tests/unit/test_debias.py` — flat column, white and pink coefficients
- `tests/integration/test_debiased_wosa.py` — risks, tone, export
- `docs/reference/spectral-contract.md` — `compute_spectrum` is still the
  WOSA mean; `fit_band` is the separate reconstruction
- `notebooks/1.8_debiased-wosa.ipynb` — pink coefficients and both risks
- `CHANGELOG.md` under `## Unreleased`

`speckit/plan_risk.py`, `speckit/response.py`, and `speckit/schedulers.py`
were not edited. The version stays `1.0.3`.

## Test gaps

The flat column, both coefficient vectors, both mean risks, and the tone
report are tested. Still open: a weight built from a seeded `Gxx` rather
than from `mu`, a detrended blur (`order >= 0`), a cross-frequency
covariance, dynamic multitaper, robust replicate reduction, and a real
instrument record. The mean risk remains an average of pointwise risks.

## References

- `docs/handoffs/20261024_speckit-2.0-blueprint.md` — Phase 2, debiased
  dynamic WOSA
- `docs/handoffs/20261025_response-scheduler.md` — the blur, the frozen
  cases, and the pink loss of the length search
- `docs/handoffs/20261025b_spectral-plan.md` — `BinResponse`
- `docs/handoffs/20261025_estimator-contract.md` — the 1.0.3 lock
- `docs/reference/spectral-contract.md` — the default plan is still the
  heuristic
- `docs/reference/spectrum-estimation.md` — `Gxx` and `ENBW`
- Astfalck, Sykulski, and Cripps, “Debiasing Welch's method for spectral
  density estimation,” *Biometrika* 111 (2024), doi:10.1093/biomet/asae033.
  The adaptation here is the per-row kernel, not a single Welch window
- Heinzel, Rüdiger, and Schilling (2002) — the kernel behind `ENBW`
- Percival and Walden (1993), eq. 292b — `nu`
- `speckit/plan_risk.py` — `predicted_means`, `row_risk`, `score_band`
- `speckit/response.py` — `BinResponse.coefficient`
- `speckit/core.py` — `_overlap_dof`
- `tests/integration/test_response_scheduler.py` — `_pink` and the tone
  neighbor
