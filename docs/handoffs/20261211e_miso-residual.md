# Handoff: MISO residual of the spectral matrix

## Scope

Phase 3 of `docs/handoffs/20261024_speckit-2.0-blueprint.md`, limited to
one reduction of the matrix in
`docs/handoffs/20261211d_shared-spectral-matrix.md`. The residual is the
one-sided spectrum of the last channel after the linear prediction from
the earlier channels has been removed. Matrix whitening stays in
`docs/handoffs/20261024_color-whiten-spectrum.md`. That note's
one-channel filter is still unstarted, and a singular matrix still has
no shrinkage rule.

In:

- the Schur complement of the last channel, written below
- the same floor at 0 that `GyyRx` already applies
- a refusal when the input block is singular, with no `pinv`
- the 2-channel lock, compared with `GyyRx`
- an exact linear dependence of three channels, whose residual is
  roundoff
- one well-conditioned series, printed against
  `MISO_numeric_optimal_spectral_analysis`
- a notebook that prints the input count, the 2-channel comparison,
  and that printed difference

Out:

- whitening, partial coherence, and a named multiple coherence. The
  residual is the only new number
- shrinkage, a condition-number cutoff chosen after a run, and any use
  of `pinv`. `MISO_numeric_optimal_spectral_analysis` keeps the cutoff
  it has. This note does not edit `speckit/systems.py`
- an uncertainty for the residual
- any edit to `ltf_plan`, `vectorized_ltf_plan`, `lpsd_plan`, or
  `new_ltf_plan`
- any edit to `_overlap_dof`. The stored `nu` hash remains
  `f87d6588396c8ea3` against stored `19adb46c868c1ece`. This note does
  not chase that hash
- any edit to `fit_band`, the DPSS average, or `robust_level`
- a second Goertzel kernel. The residual reads `spectral_matrix`
- gap filling, coherence intervals, and adapters
- a real instrument record
- a version bump. Stay on `1.0.3`. A public name, if one is earned, is
  recorded under `## Unreleased` in `CHANGELOG.md`

Do not delete or rewrite the ten feature handoffs. The spectral-matrix
note stays as written.

## Goal

Remove the part of the last channel that is a linear combination of the
earlier channels, frequency by frequency, using the matrix already
computed. On two channels the result is `GyyRx`. A residual that misses
`GyyRx`, or that replaces a singular input block with `pinv`, stays out
of the package. That outcome is still a finished result.

## Current status

Implemented (11 Dec 2026). `residual_spectrum(matrix, counts)` in
`speckit/matrix.py` returns `max(real(d - conj(c) @ solve(A, c)), 0)` on
each row. `speckit/__init__.py` exports it, because every check below
passed. `speckit/systems.py`, the schedulers, and `GyyRx` were not
edited. The version is `1.0.3`.

The first measurement found two gaps in this note, and the user settled
both on 11 Dec 2026. They are recorded under **Settled decisions**.

- **Rows with few segments.** On this plan row 0 has `K = 1` and row 1
  has `K = 2`. A mean of `K` outer products has rank at most `K`. When
  `K < q` the input block is singular for any data. Under the rule as
  first written, the exact-dependence call and the MISO call raised
  `ValueError` at row 0. When `K = q` the block is full rank, but the
  true residual is exactly 0. There this function returned `0` and the
  MISO solver returned `4.3e-19`, a relative difference of 1. The
  decision: rows with `K <= q` return NaN. A singular block on a row
  with `K > q` still raises.
- **The `GyyRx` tolerance.** Relative `1e-12` against `GyyRx` failed at
  every order. The worst miss was `1.1e-10`, at order 1 on row 1, where
  `1 - coh = 4.0e-6`. Both formulas subtract nearly equal numbers, so a
  few `eps * Gyy` of roundoff becomes `~ eps / (1 - coh)` relative to
  `GyyRx`. The matrix note's bound, `n_chan * K * eps`, also failed: on
  the `K = 1` row at order `-1` the difference was `2.5 * eps * Gyy`,
  above `2`. The decision: `|residual - GyyRx| <= 24 * eps * Gyy` on
  every row with `K > q`. `24` counts the roundings in the two formulas,
  about 12 each. It comes from that count, not from the measured
  maximum of `3.4`.

Measured after those decisions:

- Lock pair, `q = 1`. The largest `|residual - GyyRx| / (eps * Gyy)` is
  `2.616`, `2.507`, `2.339`, and `3.379` at orders `-1`, `0`, `1`, and
  `2`. Where `GyyRx` is 0, the residual is 0. Row 0 (`K = 1`) is NaN.
- Exact dependence, order `-1`. On rows with `K > 2` the largest
  residual is `1.939e-15` times the output auto-spectrum. The limit is
  `1e-12`. Rows 0 and 1 are NaN.
- Three copies of the lock channel, order `-1`. Rows 0 and 1 are NaN.
  Row 2 (`K = 3`) has `lambda_min / trace = 0.0`, below
  `sqrt(eps) = 1.49e-8`, so the call raises `ValueError`. No `pinv` is
  used.
- Well-conditioned series. The largest relative difference from the
  squared MISO ASD is `1.228e-13`, on the 45 rows with `K > 2`. The
  limit is `1e-6`. The two frequency grids are identical.

**Bias, found while plotting.** The residual is biased low where `K` is
small. Fitting `q` coefficients to `K` segments uses `q` degrees of
freedom. For independent Gaussian segments the mean is `(1 - q / K)`
times the true level. Overlapping segments lower it a little more. Over
60 seeded records of the well-conditioned model (seeds `1000` to
`1059`), row 2 (`K = 3`) averages `0.274` of `2 / fs`, against
`1 - 2 / 3 = 0.333`. Row 12 (`K = 17`) averages `0.915`, and row 40
(`K = 511`) averages `1.005`. The MISO solver has the same bias. This
note does not correct it.

Before this work (11 Dec 2026), the status read: `spectral_matrix` has shape
`(nf, n_chan, n_chan)`. Entry `[j, a, b]` is
`2 * mean(z_a * conj(z_b)) / (fs * S2)`. For one channel that diagonal
is `Gxx`. For two channels `[j, 0, 1]` is `Gxy`, with
`Pxy = X * conj(Y)`, and `[j, 1, 0]` is `conj(Gxy)`. `GyyRx` and
`GyySx` are `max(1 - coh, 0) * Gyy`, which is
`Gyy - |Gxy|**2 / Gxx` after that floor.
`MISO_numeric_optimal_spectral_analysis` builds the same residual from
separate `ltf` calls and returns its square root. When the input-block
condition number exceeds `1e12` it uses `pinv`. The package version is
`1.0.3`. `vectorized_ltf_plan` is still the default.

## Context

**Which channel is removed.** Channels `0` through `q - 1` are the
inputs. Channel `q` is the output. `n_chan = q + 1`. On a two-channel
result the output is channel 1, so the residual lines up with `GyyRx`.
Putting the output in channel 0 would subtract `Y` from `X` and would
not match that name.

**Schur complement.** At frequency `j`,

```
A = G[j, :q, :q]
c = G[j, :q, q]
d = G[j, q, q]
```

`A[a, b]` is the input matrix. `c[a] = G[j, a, q]` is
`mean(z_a * conj(z_out))` times `2 / (fs * S2)`. Because `G` is
Hermitian, the output row is `conj(c)`. The residual before the floor
is

```
d - conj(c) @ solve(A, c)
```

`solve` is a linear solve. It is not a pseudoinverse. The value that is
returned is the real part of that complement, then
`max(that, 0)`, the same floor `GyyRx` uses when `1 - coh` is a
roundoff-negative number.

**When the inputs are singular.** Let `lambda_min` be the smallest
eigenvalue of `A`, and let `trace` be the real part of `trace(A)`. Let
`eps` be the float64 unit roundoff. The solve runs only when
`trace > 0` and `lambda_min >= sqrt(eps) * trace`. Otherwise the
function raises `ValueError`. Two copies of one series sit near
`lambda_min / trace ~ 1e-16`, which is below `sqrt(eps) ~ 1.5e-8`.
Independent channels of comparable level sit well above it. A cutoff
moved after seeing a series is a different note.

**Two channels.** `A` is `Gxx`, `c` is `Gxy`, and `d` is `Gyy`. The
complement is `Gyy - |Gxy|**2 / Gxx`. After the floor this is `GyyRx`
on bins where `Gxx > 0`.

**Exact dependence.** With `order=-1` the detrend is absent, so a
sample-by-sample linear combination passes through the window and the
DFT. The two inputs are independent draws, so the input block is not
the delayed lock pair.

```
rng = np.random.default_rng(20261211)
x = rng.standard_normal(4096)
y = rng.standard_normal(4096)
output = 0.5 * x + 0.25 * y
```

Then `z_out = 0.5 * z_x + 0.25 * z_y` on every segment. The same
`fs`, `Jdes`, `Kdes`, window, and scheduler as the well-conditioned
series below. After the floor, wherever `G[j, q, q] > 1e-30`, the
residual is at most `1e-12` times that auto-spectrum. A larger
residual stops the work. Do not widen `1e-12` after measuring it.

**Well-conditioned series.** One comparison with the existing MISO
solver, not a hash.

```
rng = np.random.default_rng(20261211)
x = rng.standard_normal(4096)
y = rng.standard_normal(4096)
noise = rng.standard_normal(4096)
output = 0.5 * x + 0.25 * y + noise
```

`fs = 200`, `Jdes = 64`, `Kdes = 20`, `order = -1`, the default Kaiser
window, and the default scheduler. The MISO call gets the inputs
`(x, y)` and this `output`, with those same keywords.
`MISO_numeric_optimal_spectral_analysis` returns an ASD. The squared
ASD is the residual it computed. The test prints the maximum relative
difference between that square and this note's residual, on bins where
the squared ASD exceeds `1e-30`. A difference above `1e-6` stops the
export. The number is not a scale factor to be fitted.

**Lock pair.** The two-channel comparison uses the series in
`tests/integration/test_estimator_contract.py`. Seed `20261025`,
`N = 4096`, `fs = 200`, `Jdes = 64`, `Kdes = 20`. Channel 0 is
`standard_normal(N)`. Channel 1 starts with the next three normal draws
and then copies channel 0 delayed by 3 samples. Orders `-1`, `0`, `1`,
and `2`. The window and the scheduler are the defaults.

**Where the code lives.** `residual_spectrum` in `speckit/matrix.py`.
It takes `spectral_matrix` and the per-frequency segment counts `K`.
It does not call a scheduler. `speckit/__init__.py` imports it only
when the `GyyRx` check, the exact-dependence check, and the singular
refusal all pass, and the printed MISO difference is at most `1e-6`.
`compute_spectrum` stays the estimator it is.

**Annotation style.** Python 3.9. Keep `typing.Optional`, `Union`,
`Tuple`, `List`, and `Dict` in the new code. `ruff` `UP006`, `UP035`,
and `UP045` on those forms stay as they are.

## Settled decisions

- The output is the last channel. The inputs are the channels before it.
- The residual is the floored real part of the Schur complement. The
  solve is `numpy.linalg.solve`.
- An input block with `lambda_min < sqrt(eps) * trace`, or with
  `trace <= 0`, raises. It is not repaired with `pinv`.
- On two channels the residual is `GyyRx`.
- `systems.py` stays as it is. Whitening waits.
- One-sided estimates stay one-sided. `vectorized_ltf_plan` stays put.
  The version stays `1.0.3`.
- Added 11 Dec 2026, user decision. Rows with `K <= q` return NaN. This
  is what the `counts` argument is for. A row with `K > q` and a
  singular input block still raises `ValueError`.
- Added 11 Dec 2026, user decision. The two-channel lock is
  `|residual - GyyRx| <= 24 * eps * Gyy` on every row with `K > q`. This
  replaces relative `1e-12` against `GyyRx`, which no two float64
  evaluations of `1 - coh` can meet where the coherence is close to 1.
  Rows where `GyyRx` is 0 still require a residual of 0.

## Success criteria

The first and second criteria were amended on 11 Dec 2026 by the two
user decisions under **Settled decisions**. The original wording is
kept, and each amendment follows it.

- The lock pair, orders `-1`, `0`, `1`, and `2`. Where `GyyRx > 1e-30`,
  the residual agrees with `GyyRx` at a relative tolerance of `1e-12`.
  Where `GyyRx` is 0, the residual is 0. A miss stops the work.
  *Amended:* on rows with `K > 1`,
  `|residual - GyyRx| <= 24 * eps * Gyy`. Row 0 (`K = 1`) is NaN.
- `output = 0.5 * x + 0.25 * y` with the two independent draws under
  **Exact dependence**, `order=-1`. After the floor, wherever
  `G[j, q, q] > 1e-30`, the residual is at most `1e-12` times that
  auto-spectrum. A miss stops the work. *Amended:* the bound applies on
  rows with `K > 2`. Rows 0 and 1 are NaN. `1e-12` was not widened.
- The lock channel stacked three times, `order=-1`, with the same
  `fs`, `Jdes`, and `Kdes` as the lock pair. The inputs are two copies
  of that channel and the output is the third copy. The call raises
  `ValueError`. A finite residual from `pinv` stops the work.
- The well-conditioned series above. The test prints the maximum
  relative difference between the residual and the squared MISO ASD.
  A difference above `1e-6` stops the export.
- `residual_spectrum` is imported from `speckit/__init__.py` only when
  those three checks pass and the printed difference is at most
  `1e-6`. Otherwise update **Current status** with the difference and
  stop.
- `python -m pytest tests/integration/test_estimator_contract.py tests/unit/test_schedulers.py tests/unit/test_plan_risk.py tests/integration/test_response_scheduler.py tests/unit/test_debias.py tests/integration/test_debiased_wosa.py tests/unit/test_multitaper.py tests/integration/test_multitaper.py tests/unit/test_robust.py tests/integration/test_robust_replicates.py tests/unit/test_spectral_matrix.py tests/integration/test_spectral_matrix.py -q`
  passes, plus the new residual tests, except the pre-existing `nu`
  hash failure. The `Gxx` lock and the 424 length differences are
  unchanged.
- `ruff format --check` passes on the new Python. `ruff check` on the
  new tests passes. Annotation findings that repeat the `typing` forms
  above are left in place.
- `docs/reference/spectral-contract.md` gains a short paragraph that
  `GyyRx` is still the two-channel residual, and points here.
  `notebooks/1.12_miso-residual.ipynb` prints the input count, the
  2-channel comparison, and the MISO difference.

## Recommended next steps

1. Implement the two-channel residual and match `GyyRx`. A miss stops
   the work. Do not edit `GyyRx` to repair it.
2. Implement the exact linear dependence and the singular refusal. A
   `pinv` path stops the work.
3. Print the well-conditioned MISO difference. Export
   `residual_spectrum` only if that difference is at most `1e-6` and
   the earlier checks passed. Otherwise update **Current status** and
   stop.
4. The next design note, after this one is recorded, is matrix
   whitening. It waits on a shrinkage rule. Keep
   `vectorized_ltf_plan` as it is in that note.
   That note is `docs/handoffs/20261211f_matrix-whitening.md`. It uses
   the singular refusal already settled here, and it does not add a
   shrinkage rule.
5. Added 11 Dec 2026. A residual uncertainty note should start from the
   low bias above. For independent segments the mean is `(1 - q / K)`
   times the true level. With overlap the effective `K` is smaller. It
   should state whether a correction uses `K`, `nu / 2`, or neither. It
   should check that correction against the 60-seed means recorded in
   **Current status**, and it should leave `residual_spectrum` as the
   uncorrected complement. That note is
   `docs/handoffs/20261211g_residual-bias.md`.

## Files touched

- `speckit/matrix.py` — `residual_spectrum`. Imported by
  `speckit/__init__.py` because the checks passed
- `speckit/__init__.py` — exports `residual_spectrum`
- `tests/unit/test_residual.py` — `GyyRx` on the lock pair, the NaN rows,
  the singular refusal, a hand-built Schur complement, and shape checks
- `tests/integration/test_miso_residual.py` — the exact linear
  dependence, the printed MISO difference, and the export
- `docs/reference/spectral-contract.md` — `GyyRx` stays the
  two-channel residual
- `notebooks/1.12_miso-residual.ipynb` — input count, the 2-channel
  comparison, the MISO difference, and the few-segment bias
- `CHANGELOG.md` — `residual_spectrum` under Unreleased

`speckit/systems.py`, `speckit/core.py`, `speckit/schedulers.py`,
`speckit/analysis.py`, `speckit/debias.py`, `speckit/multitaper.py`, and
`speckit/robust.py` stayed as they are. The version stays `1.0.3`.

## Test gaps

The `GyyRx` comparison, the exact linear dependence, the singular
refusal, and the MISO print are in `tests/unit/test_residual.py` and
`tests/integration/test_miso_residual.py`. The few-segment bias is
measured in the notebook and in **Current status**, not in a test.
Still open after this note: whitening, partial coherence, shrinkage, a
residual uncertainty and bias correction, and a real instrument record.

## References

- `docs/handoffs/20261024_speckit-2.0-blueprint.md` — Phase 3, MISO
  residuals as a matrix reduction
- `docs/handoffs/20261211d_shared-spectral-matrix.md` — the matrix this
  residual reads
- `docs/handoffs/20261024_gyysx-residual.md` — `GyyRx` is
  `Gyy - |Gxy|**2 / Gxx`, floored at 0
- `docs/handoffs/20261024_color-whiten-spectrum.md` — whitening, still
  waiting
- `docs/handoffs/20261024_csd-convention-vs-scipy.md` — `Gxy` is
  `X * conj(Y)`
- `speckit/matrix.py` — `spectral_matrix`, `pair_matrix`
- `speckit/systems.py` — `MISO_numeric_optimal_spectral_analysis`
- `speckit/analysis.py` — `GyyRx`
