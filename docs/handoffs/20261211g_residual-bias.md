# Handoff: bias of the MISO residual mean

## Scope

Step 5 of `docs/handoffs/20261211e_miso-residual.md`. The residual is
low where `K` is small. This note decides whether that mean follows
`1 - q / K`, `1 - q / (nu / 2)`, or neither. It does not build a
variance or an interval.

In:

- the 60-seed means already recorded in the residual note, recomputed
  on the same model
- the three predictions below, scored on rows 2, 12, and 40
- a selection rule written before the run
- a notebook that prints the three mean ratios and the three
  predictions

Out:

- any edit to `residual_spectrum`. The complement stays uncorrected.
  A factor that wins is not multiplied into that return value
- any edit to `MISO_numeric_optimal_spectral_analysis`. It has the
  same bias. `speckit/systems.py` stays as it is
- a fourth formula. `nu - 2 q`, a fitted coefficient, and a factor
  chosen after seeing which row looks closer are different notes
- a residual variance, a confidence interval, and a coherence interval
- shrinkage, partial coherence, and whitening. `whitening_matrix`
  stays the inverse square root it is
- any edit to `ltf_plan`, `vectorized_ltf_plan`, `lpsd_plan`, or
  `new_ltf_plan`
- any edit to `_overlap_dof`. The stored `nu` hash is
  `f87d6588396c8ea3`. This note does not chase that hash
- any edit to `fit_band`, the DPSS average, or `robust_level`
- gap filling, adapters, and a real instrument record
- a version bump. Stay on `1.0.3`. A public name, if one is earned, is
  recorded under `## Unreleased` in `CHANGELOG.md`

Do not delete or rewrite the residual note or the whitening note. The
pointers at residual step 5 and whitening step 4 name this file.

## Goal

State which of the three predictions matches the mean residual on the
recorded model. A prediction that is not separated from the others by
the rule below is not a correction. `residual_spectrum` stays the
floored Schur complement either way.

## Current status

Recorded (11 Dec 2026). No prediction is selected. `residual_spectrum`
stays the floored Schur complement. `residual_mean_scale` is not
added. The package version is `1.0.3`. `vectorized_ltf_plan` is still
the default.

Seeds `1000` to `1059` print `0.274`, `0.915`, and `1.005`. The sample
standard deviation uses divisor `59`.

- Row 2. `K = 3`, `nu = 5.63060619547261`. Mean ratio `0.273612`,
  `s = 0.269499`. Absolute errors: `1` is `0.726388`, `1 - q/K` is
  `0.059721`, `1 - q/(nu/2)` is `0.015985`. Three standard errors are
  `0.104377`. The overlap factor is closer, and it is not separated
  from `1 - q/K`.
- Row 12. `K = 17`, `nu = 30.64851787743483`. Mean ratio `0.914849`,
  `s = 0.229142`. Absolute errors: `1` is `0.085151`, `1 - q/K` is
  `0.032496`, `1 - q/(nu/2)` is `0.045361`. Three standard errors are
  `0.088746`. The segment-count factor is closer, and it is not
  separated from the overlap factor.
- Row 40. `K = 511`, `nu = 916.0976075212957`. Mean ratio `1.005030`,
  `s = 0.046492`. Absolute errors: `1` is `0.005031`, `1 - q/K` is
  `0.008944`, `1 - q/(nu/2)` is `0.009397`. Three standard errors are
  `0.018006`. None is separated from the others.

The table rounds `nu` to six figures. The test locks the full values
above at a relative tolerance of `1e-12`. The plan does not read the
samples, so every seed has the same `K` and the same `nu`.

| Row | `f` (Hz) | `K` | `nu` | `1 - q/K` | `1 - q/(nu/2)` |
|-----|----------|-----|------|-----------|----------------|
| 2 | 0.15531 | 3 | 5.63061 | 0.333333 | 0.289597 |
| 12 | 1.58947 | 17 | 30.6485 | 0.882353 | 0.869488 |
| 40 | 46.4878 | 511 | 916.098 | 0.996086 | 0.995634 |

`q = 2`. The third prediction is `1`. `2 / fs = 0.01`.

## Context

**Estimand.** The one-sided residual of the last channel. `q` is the
input count, `n_chan = q + 1`. The returned value is

```
max(real(d - conj(c) @ solve(A, c)), 0)
```

with `A`, `c`, and `d` the blocks in the residual note. Densities are
one-sided. `Gxy = X * conj(Y)`. For unit-variance white noise the
one-sided level is `2 / fs`. Generator draws are `standard_normal`,
which has variance 1, so that level is the truth for the added noise.

**The model.** Each seed builds the well-conditioned series from the
residual note:

```
rng = np.random.default_rng(seed)
x = rng.standard_normal(4096)
y = rng.standard_normal(4096)
noise = rng.standard_normal(4096)
output = 0.5 * x + 0.25 * y + noise
```

`fs = 200`, `Jdes = 64`, `Kdes = 20`, `order = -1`, the default Kaiser
window, and the default scheduler. Seeds run from `1000` through
`1059`, one spectrum each. The ratio at a row is
`residual_spectrum(...)[row] / (2 / fs)`. The mean is the mean of
those 60 ratios. Rows 0 and 1 have `K <= q` and are NaN. They are not
scored.

**Three predictions.** `K` is the segment count on that row. `nu` is
`SpectrumResult.nu` on that row, from `_overlap_dof`. With no overlap,
`nu = 2 K`. The predictions for the mean ratio are

```
1
1 - q / K
1 - q / (nu / 2)
```

The second is the independent-segment count. Fitting `q` complex
coefficients to `K` segments leaves a factor `1 - q / K` when the
residual is the average of `K` outer products. The third replaces `K`
by `nu / 2`, the overlap-corrected count already used for the PSD
variance. `nu` is still the periodogram degrees of freedom. It is not
a degrees-of-freedom formula derived for the residual. On these three
rows `nu / 2 > q`, so both factors are positive. A row where
`nu / 2 <= q` is reported and is not given a negative factor.

**Selection.** Let `s` be the sample standard deviation of the 60
ratios at that row, with divisor `59`. The standard error is
`s / sqrt(60)`. Prediction A is separated from prediction B on that
row when

```
|mean - A| + 3 * s / sqrt(60) < |mean - B|
```

A prediction is selected only when it is separated from both others on
row 2, on row 12, and on row 40. The same prediction has to win all
three rows. Otherwise no prediction is selected. The `3` is the
predeclared separation. It is not refit after the run.

**Where the code lives.** The 60-seed comparison lives in
`tests/integration/test_residual_bias.py`. It calls `residual_spectrum`
and reads `nu`. It does not change either one. A factor function is
added in `speckit/matrix.py` only when one prediction is selected. It
returns that factor and does not call `residual_spectrum`.
`speckit/__init__.py` imports it only in that case. The name is
`residual_mean_scale(k, nu, q)`.

**Annotation style.** Python 3.9. Keep `typing.Optional`, `Union`,
`Tuple`, `List`, and `Dict` in any new code. `ruff` `UP006`, `UP035`,
and `UP045` on those forms stay as they are.

## Settled decisions

- `residual_spectrum` stays the uncorrected complement. So does the
  MISO solver in `systems.py`.
- The only predictions are `1`, `1 - q / K`, and `1 - q / (nu / 2)`.
- `nu` comes from `_overlap_dof`. This note does not derive a new
  residual degrees of freedom.
- A prediction is selected only by the separation rule above, on all
  three rows. A closer value on one row is not a selection.
- The recorded three-digit means are the check that this is the same
  experiment. They are not a curve to fit.
- One-sided estimates stay one-sided. `vectorized_ltf_plan` stays put.
  The version stays `1.0.3`.

## Success criteria

- Recomputing seeds `1000` to `1059` prints the mean ratio at rows 2,
  12, and 40 to three digits as `0.274`, `0.915`, and `1.005`. A
  different digit stops the work. Do not change the model to recover
  the digits.
- On that same run the test prints, for each of those rows, `K`, `nu`,
  the mean ratio, `s`, and the absolute error of each prediction. The
  `K` and `nu` values match the table above. `K` is exact. `nu`
  matches to a relative tolerance of `1e-12`.
- The separation rule is applied to those printed errors. The test
  records which prediction, if any, is separated on all three rows.
  A prediction that wins on one row and loses on another is not
  selected.
- `residual_mean_scale` is imported from `speckit/__init__.py` only
  when one prediction is selected. It returns that prediction at the
  three rows. `residual_spectrum` on the well-conditioned series is
  still the uncorrected complement: multiplying it by the factor is a
  failed check. When no prediction is selected, no name is added, and
  **Current status** records the three means and the three errors.
- `python -m pytest tests/integration/test_estimator_contract.py tests/unit/test_schedulers.py tests/unit/test_plan_risk.py tests/integration/test_response_scheduler.py tests/unit/test_debias.py tests/integration/test_debiased_wosa.py tests/unit/test_multitaper.py tests/integration/test_multitaper.py tests/unit/test_robust.py tests/integration/test_robust_replicates.py tests/unit/test_spectral_matrix.py tests/integration/test_spectral_matrix.py tests/unit/test_residual.py tests/integration/test_miso_residual.py tests/unit/test_whitening.py tests/integration/test_whitening.py -q`
  passes, plus the new bias test. The `nu` hash stays
  `f87d6588396c8ea3`. The whitening identity error stays `2.443e-15`.
- `ruff format --check` passes on the new Python. `ruff check` on the
  new tests passes. Annotation findings that repeat the `typing` forms
  above are left in place.
- `docs/reference/spectral-contract.md` gains a short paragraph that
  `residual_spectrum` is still the uncorrected complement, states
  whether a prediction was selected, and points here.
  `notebooks/1.14_residual-bias.ipynb` prints the three mean ratios and
  the three predictions at rows 2, 12, and 40.

## Recommended next steps

1. Recompute the 60 mean ratios. A three-digit mismatch with `0.274`,
   `0.915`, or `1.005` stops the work.
2. Score the three predictions with the separation rule. Do not add a
   coefficient to close a remaining gap.
3. Export `residual_mean_scale` only if one prediction is separated on
   all three rows. Leave `residual_spectrum` uncorrected either way.
   If none is separated, update **Current status** and stop.
4. The next design note after this one is shrinkage, for a matrix
   `whitening_matrix` refuses. That note is
   `docs/handoffs/20261211h_spectral-shrinkage.md`. Keep
   `vectorized_ltf_plan` as it is.

## Files touched

- `tests/integration/test_residual_bias.py` — the 60-seed means, the
  three errors, and the separation rule. No prediction is selected
- `docs/reference/spectral-contract.md` — the uncorrected complement,
  and that none of the three predictions is selected
- `notebooks/1.14_residual-bias.ipynb` — the three means and the three
  predictions

`speckit/matrix.py` was not given `residual_mean_scale`.
`residual_spectrum` stayed as it is. `speckit/__init__.py`,
`speckit/systems.py`, `speckit/core.py`, `speckit/schedulers.py`,
`speckit/debias.py`, `speckit/multitaper.py`, and `speckit/robust.py`
stayed as they are. No public name, so `CHANGELOG.md` has no new
entry. The version stays `1.0.3`.

## Test gaps

The 60-seed means, the three absolute errors, and the failed
separation are in `tests/integration/test_residual_bias.py`. Still
open after this note: a residual variance, shrinkage, partial
coherence, and a real instrument record.

## References

- `docs/handoffs/20261211e_miso-residual.md` — step 5, the recorded
  means, and the uncorrected complement
- `docs/handoffs/20261211f_matrix-whitening.md` — whitening is done;
  shrinkage waits until this bias note is recorded
- `docs/handoffs/20261024_speckit-2.0-blueprint.md` — Phase 3,
  uncertainty after the replicate count is explicit
- `docs/reference/spectral-contract.md` — `nu` is Percival and Walden
  eq. 292b, and the residual is the Schur complement
- `speckit/matrix.py` — `residual_spectrum`
- `speckit/core.py` — `_overlap_dof`
- `speckit/systems.py` — `MISO_numeric_optimal_spectral_analysis`
