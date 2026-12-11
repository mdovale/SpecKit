# Handoff: matrix whitening

## Scope

Phase 3 of `docs/handoffs/20261024_speckit-2.0-blueprint.md`, limited to
one reduction of the matrix in
`docs/handoffs/20261211d_shared-spectral-matrix.md`. The residual note
says this reduction waits on a shrinkage rule. This note does not add
one. A singular matrix raises, with the cutoff
`residual_spectrum` already uses. Shrinkage stays the later note, for a
matrix that cutoff refuses. The time-domain filter stays in
`docs/handoffs/20261024_color-whiten-spectrum.md`. That note's
one-channel filter is still unstarted.

In:

- the Hermitian positive-definite inverse square root of `G`, written
  below
- the same singular test `residual_spectrum` uses, and the same NaN
  rows, with `n_chan` in place of `q + 1`
- a refusal when a row with enough segments is singular, with no
  `pinv`
- the closed form for one 2 by 2 matrix
- three independent channels, whose whitened matrix is the identity
- three copies of one series, which raise
- a notebook that prints the channel count, the number of NaN rows,
  and the largest entry of `W @ G @ W - I`

Out:

- shrinkage, a cutoff moved after a run, and any use of `pinv`
- a time-domain coloring or whitening filter. This note does not edit
  `speckit/noise.py` or `speckit/dsp.py`
- partial coherence, ordinary coherence, and multiple coherence. After
  whitening, the ordinary coherence is 0 because the matrix is `I`.
  That is a consequence, not a new return value
- the few-segment bias of `residual_spectrum`. The complement stays
  uncorrected. Its note is
  `docs/handoffs/20261211g_residual-bias.md`
- any edit to `residual_spectrum`. A whitening that repairs the
  residual stays out
- any edit to `ltf_plan`, `vectorized_ltf_plan`, `lpsd_plan`, or
  `new_ltf_plan`
- any edit to `_overlap_dof`. The stored `nu` hash is
  `f87d6588396c8ea3`, and the contract test requires it. This note
  does not chase that hash
- any edit to `fit_band`, the DPSS average, or `robust_level`
- a second Goertzel kernel. Whitening reads `spectral_matrix`
- applying `W` to the time series
- gap filling, coherence intervals, and adapters
- a real instrument record
- a version bump. Stay on `1.0.3`. A public name, if one is earned, is
  recorded under `## Unreleased` in `CHANGELOG.md`

Do not delete or rewrite the feature handoffs. The residual note stays
as written, apart from the pointer at its step 4.

## Goal

Turn a well-conditioned one-sided spectral matrix into the identity,
frequency by frequency, by the Hermitian inverse square root. A result
that misses the identity, or that replaces a singular matrix with
`pinv` or with shrinkage, stays out of the package. That outcome is
still a finished result.

## Current status

Implemented (11 Dec 2026). `whitening_matrix(matrix, counts)` in
`speckit/matrix.py` returns
`U @ diag(1 / sqrt(lambda)) @ U.H` from `numpy.linalg.eigh` on each
row. `speckit/__init__.py` exports it, because every check below
passed. `residual_spectrum` was not edited. The version is `1.0.3`.
`vectorized_ltf_plan` is still the default. The `nu` hash
`f87d6588396c8ea3` matches
`tests/integration/test_estimator_contract.py`.

- Closed form `G = [[2, 1], [1, 2]]`, `K = 2`. `W` matches `a` and `b`
  at relative `1e-12`, and the largest absolute entry of
  `W @ G @ W - I` is at most `1e-12`.
- `G = diag(4, 1, 0.25)`, `K = 3`. `W` matches `diag(0.5, 1, 2)` at
  relative `1e-12`.
- Swapping channels 0 and 1 of the closed form swaps `W` at relative
  `1e-12`.
- Three independent draws, seed `20261211`, `N = 4096`, `fs = 200`,
  `Jdes = 64`, `Kdes = 20`, `order = -1`. The plan has 47 frequencies.
  Rows 0 and 1 (`K = 1` and `K = 2`) are NaN. On the other 45 rows the
  largest absolute entry of `W @ G @ W - I` is `2.443e-15`. The limit
  is `1e-8`.
- Three copies of the lock channel, order `-1`. The call raises
  `ValueError`. No `pinv` is used.

## Context

**What is whitened.** `G` is `SpectrumResult.spectral_matrix`, shape
`(nf, n_chan, n_chan)`. Entry `[j, a, b]` is
`2 * mean(z_a * conj(z_b)) / (fs * S2)`. It is one-sided, and
`Pxy = X * conj(Y)`. The whitening matrix `W[j]` is the Hermitian
positive-definite matrix with

```
W[j] @ G[j] @ W[j] = I
```

`I` is dimensionless. It is not the one-sided white level `2 / fs`.
Multiplying `W` by `sqrt(2 / fs)`, or by `sqrt(fs / 2)`, is a different
convention and fails the identity check.

**Which square root.** Let `lambda_i` be the eigenvalues of `G[j]` and
let the columns of `U` be the matching orthonormal eigenvectors, from
`numpy.linalg.eigh`. Then

```
W = U @ diag(1 / sqrt(lambda_i)) @ U.H
```

`W` is Hermitian. Its eigenvalues are positive. An eigenvector sign
cancels between `U` and `U.H`, so the sign `eigh` picks is not a
degree of freedom. The Cholesky factor is a different square root. It
depends on which channel is first. This note does not use it.

**When the matrix is singular.** Let `lambda_min` be the smallest
eigenvalue of `G[j]`, and let `trace` be the real part of
`trace(G[j])`. Let `eps` be the float64 unit roundoff. The square root
runs only when `trace > 0` and `lambda_min >= sqrt(eps) * trace`.
Otherwise the function raises `ValueError`. This is the test
`residual_spectrum` uses on an input block, applied here to the whole
matrix. A cutoff moved after seeing a series is a different note.

**Rows with too few segments.** A mean of `K` outer products has rank
at most `K`. On a row with `K < n_chan` the matrix cannot be whitened
to `I`. Those rows return a NaN matrix of shape `(n_chan, n_chan)`.
This is the same rank rule as the residual, where rows with
`K <= q` are NaN and `n_chan = q + 1`. A row with `K >= n_chan` that
fails the eigenvalue test still raises. It is not filled with NaN, and
it is not repaired.

**Closed form.** For

```
G = [[2, 1], [1, 2]]
```

the eigenvalues are `3` and `1`. The inverse square root is

```
a = (1 + 1 / sqrt(3)) / 2
b = (1 / sqrt(3) - 1) / 2
W = [[a, b], [b, a]]
```

The call uses `K = 2`, so the row is not a NaN row. `W` matches this
matrix at a relative tolerance of `1e-12`, and the largest absolute
entry of `W @ G @ W - I` is at most `1e-12`.

**Diagonal.** `G = diag(4, 1, 0.25)` with `K = 3` gives
`W = diag(0.5, 1, 2)`. A relative miss of `1e-12` stops the work.

**Channel order.** Let `P` be the permutation that swaps channels 0
and 1. Then `whitening(P @ G @ P.T)` equals `P @ W @ P.T`, at a
relative tolerance of `1e-12` on the closed form. A Cholesky whitener
does not have to satisfy that, which is why this note uses the
Hermitian square root.

**Independent channels.** Three draws, so the matrix is not the
delayed lock pair and not the exact linear dependence.

```
rng = np.random.default_rng(20261211)
data = rng.standard_normal((3, 4096))
```

`fs = 200`, `Jdes = 64`, `Kdes = 20`, `order = -1`, the default
Kaiser window, and the default scheduler. On this plan, row 0 has
`K = 1` and row 1 has `K = 2`, so those two whitening matrices are
NaN. On every later row the largest absolute entry of
`W @ G @ W - I` is at most `1e-8`. A convention error, such as a
factor `2` or a missing square root, moves an entry by order 1.
`1e-8` is that gate. It is not an ulp budget, and it is not widened
after the run. The test prints the largest entry.

**Three copies.** The lock channel stacked three times, `order = -1`,
with the same `fs`, `Jdes`, and `Kdes`. Rows 0 and 1 are NaN. The
first row with `K >= 3` has a zero eigenvalue, so the call raises
`ValueError`. A finite `W` from `pinv` stops the work.

**Where the code lives.** `whitening_matrix` in `speckit/matrix.py`.
It takes `spectral_matrix` and the per-frequency segment counts `K`.
It does not call a scheduler. `speckit/__init__.py` imports it only
when the closed form, the diagonal, the permutation, the NaN rows,
and the singular refusal all pass, and the printed identity error is
at most `1e-8`. `compute_spectrum` stays the estimator it is.
`residual_spectrum` stays the complement it is.

**Annotation style.** Python 3.9. Keep `typing.Optional`, `Union`,
`Tuple`, `List`, and `Dict` in the new code. `ruff` `UP006`, `UP035`,
and `UP045` on those forms stay as they are.

## Settled decisions

- `W` is the Hermitian positive-definite inverse square root from
  `numpy.linalg.eigh`. The Cholesky factor is not used.
- `W @ G @ W = I`. The identity is dimensionless. The one-sided level
  `2 / fs` is not applied.
- Rows with `K < n_chan` are NaN. A row with `K >= n_chan` and
  `lambda_min < sqrt(eps) * trace`, or with `trace <= 0`, raises.
  It is not repaired with `pinv` or with shrinkage.
- The cutoff is the one `residual_spectrum` already uses. It is not
  refitted.
- `residual_spectrum` and `systems.py` stay as they are. The
  time-domain filter waits in the October note.
- One-sided estimates stay one-sided. `vectorized_ltf_plan` stays put.
  The version stays `1.0.3`.

## Success criteria

- The closed form above, with `K = 2`. `W` matches `a` and `b` at a
  relative tolerance of `1e-12`. The largest absolute entry of
  `W @ G @ W - I` is at most `1e-12`. A miss stops the work.
- `G = diag(4, 1, 0.25)` with `K = 3`. `W` matches
  `diag(0.5, 1, 2)` at a relative tolerance of `1e-12`. A miss stops
  the work.
- Swapping channels 0 and 1 of the closed form swaps `W` the same
  way, at a relative tolerance of `1e-12`. A miss stops the work.
- The three independent draws above, `order = -1`. Rows with
  `K < 3` are NaN. On every later row the largest absolute entry of
  `W @ G @ W - I` is at most `1e-8`. The test prints that entry. A
  larger entry stops the export. If one of those rows fails the
  eigenvalue test, update **Current status** with the row and
  `lambda_min / trace`, and stop. Do not drop the row.
- The lock channel stacked three times, `order = -1`. The call raises
  `ValueError`. A finite whitening matrix stops the work.
- `whitening_matrix` is imported from `speckit/__init__.py` only when
  those checks pass and the printed entry is at most `1e-8`.
  Otherwise update **Current status** with the entry and stop.
- `python -m pytest tests/integration/test_estimator_contract.py tests/unit/test_schedulers.py tests/unit/test_plan_risk.py tests/integration/test_response_scheduler.py tests/unit/test_debias.py tests/integration/test_debiased_wosa.py tests/unit/test_multitaper.py tests/integration/test_multitaper.py tests/unit/test_robust.py tests/integration/test_robust_replicates.py tests/unit/test_spectral_matrix.py tests/integration/test_spectral_matrix.py tests/unit/test_residual.py tests/integration/test_miso_residual.py -q`
  passes, plus the new whitening tests. The `nu` hash stays
  `f87d6588396c8ea3`. The `Gxx` lock stays as it is.
- `ruff format --check` passes on the new Python. `ruff check` on the
  new tests passes. Annotation findings that repeat the `typing` forms
  above are left in place.
- `docs/reference/spectral-contract.md` gains a short paragraph that
  `Gxx` and `Gxy` are still the public spectra, and that `W @ G @ W`
  is the identity, and points here.
  `notebooks/1.13_matrix-whitening.ipynb` prints the channel count,
  the number of NaN rows, and the largest identity error.

## Recommended next steps

1. Implement the closed form and the diagonal. A miss stops the work.
   Do not switch to Cholesky to repair a permutation failure.
2. Implement the independent channels and the singular refusal. A
   `pinv` path, or a shrinkage intensity chosen after the run, stops
   the work.
3. Print the largest entry of `W @ G @ W - I`. Export
   `whitening_matrix` only if that entry is at most `1e-8` and the
   earlier checks passed. Otherwise update **Current status** and
   stop.
4. The next design note after this one is the residual bias in
   step 5 of `docs/handoffs/20261211e_miso-residual.md`.
   That note is `docs/handoffs/20261211g_residual-bias.md`. It
   leaves `residual_spectrum` as the uncorrected complement. Shrinkage,
   for a matrix this note refuses, is
   `docs/handoffs/20261211h_spectral-shrinkage.md`. Keep
   `vectorized_ltf_plan` as it is.

## Files touched

- `speckit/matrix.py` — `whitening_matrix`. Imported by
  `speckit/__init__.py` because the checks passed
- `speckit/__init__.py` — exports `whitening_matrix`
- `tests/unit/test_whitening.py` — the closed form, the diagonal, the
  permutation, the NaN rows, and the singular refusal
- `tests/integration/test_whitening.py` — the three independent
  channels, the printed identity error, and the export
- `docs/reference/spectral-contract.md` — `W @ G @ W` is the identity
- `notebooks/1.13_matrix-whitening.ipynb` — channel count, NaN rows,
  and the identity error
- `CHANGELOG.md` — `whitening_matrix` under Unreleased

`speckit/systems.py`, `speckit/core.py`, `speckit/schedulers.py`,
`speckit/noise.py`, `speckit/dsp.py`, `speckit/debias.py`,
`speckit/multitaper.py`, and `speckit/robust.py` stayed as they are.
`residual_spectrum` stayed as it is. The version stays `1.0.3`.

## Test gaps

The closed form, the diagonal, the permutation, the NaN rows, the
singular refusal, and the identity print are in
`tests/unit/test_whitening.py` and
`tests/integration/test_whitening.py`. Still open after this note:
shrinkage, partial coherence, a residual uncertainty, the time-domain
filter in the October note, and a real instrument record.

## References

- `docs/handoffs/20261024_speckit-2.0-blueprint.md` — Phase 3, matrix
  whitening as a reduction of the spectral matrix
- `docs/handoffs/20261211d_shared-spectral-matrix.md` — the matrix
  this whitening reads
- `docs/handoffs/20261211e_miso-residual.md` — the singular test and
  the NaN rows this note reuses, and the residual bias it leaves alone
- `docs/handoffs/20261024_color-whiten-spectrum.md` — the time-domain
  filter, still unstarted
- Schneider-Luftman and Walden, “Partial coherence estimation via
  spectral matrix shrinkage under quadratic loss,” *IEEE Transactions
  on Signal Processing* 64 (2016), doi:10.1109/TSP.2016.2582464. The
  shrinkage in that paper is the later note, not this square root
- `speckit/matrix.py` — `spectral_matrix`, `residual_spectrum`
