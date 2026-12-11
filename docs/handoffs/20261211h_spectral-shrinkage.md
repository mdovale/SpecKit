# Handoff: Hilbert-Schmidt shrinkage of the spectral matrix

## Scope

The shrinkage note named by
`docs/handoffs/20261211g_residual-bias.md` and by step 4 of
`docs/handoffs/20261211f_matrix-whitening.md`. A sample matrix that
`whitening_matrix` refuses has a zero eigenvalue. This note loads that
eigenvalue by shrinking the matrix toward a multiple of the identity.
The intensity is the plug-in of Schneider-Luftman and Walden's
Hilbert-Schmidt formula. It is not their quadratic-loss precision
estimator.

In:

- the shrunk one-sided matrix and the intensity `rho` on each row,
  written below
- the same NaN rows as `whitening_matrix`, where `K < n_chan`
- a scaled identity, which is unchanged and has `rho = 1`
- one rank-1 matrix, whose closed form is written below
- three copies of one series, which `whitening_matrix` refuses, and
  which this shrinkage must make acceptable to that same test
- three independent channels, whose off-diagonal entries shrink
- a notebook that prints `rho` and `lambda_min / trace` before and
  after shrinkage

Out:

- any edit to `whitening_matrix`. Shrinkage does not become the
  whitener. A caller may pass the shrunk matrix in afterwards
- the quadratic-loss estimators QLa, QLb, and QLP. QLP-est is the
  paper's recommendation for partial coherence. It needs an inverse
  and `K > n_chan + 1`. Partial coherence stays a later note
- replacing the segment count `K` by `nu / 2`. The residual-bias note
  did not select that substitution. Using it here is a different note
- an intensity fitted after the run, a ridge chosen by hand, and any
  use of `pinv`
- any edit to `residual_spectrum` or `residual_mean_scale`. The
  residual stays the uncorrected complement, and no mean factor was
  selected
- any edit to `ltf_plan`, `vectorized_ltf_plan`, `lpsd_plan`, or
  `new_ltf_plan`
- any edit to `_overlap_dof`. The stored `nu` hash is
  `f87d6588396c8ea3`. This note does not chase that hash
- any edit to `fit_band`, the DPSS average, or `robust_level`
- gap filling, adapters, and a real instrument record
- a version bump. Stay on `1.0.3`. A public name, if one is earned, is
  recorded under `## Unreleased` in `CHANGELOG.md`

Do not delete or rewrite the residual-bias note or the whitening note.
The pointers at residual-bias step 4 and whitening step 4 name this
file.

## Goal

Return a positive-definite one-sided matrix and the shrinkage intensity
that produced it. A scaled identity is unchanged. A rank-1 matrix
matches the closed form. Three copies of one series, which whitening
refuses, become a matrix whitening accepts. An intensity that misses
those checks stays out of the package.

## Current status

Implemented (11 Dec 2026). `shrunk_matrix(matrix, counts)` in
`speckit/matrix.py` returns `S_star` and `rho`.
`speckit/__init__.py` exports it, because every check below passed.
`whitening_matrix` was not edited. The version is `1.0.3`.
`vectorized_ltf_plan` is still the default.

- `S = 4 I`, `K = 3`, two channels. `rho = 1` and `S_star = S` within
  `1e-12`.
- Rank-1 `[[2, 2], [2, 2]]`, `K = 2`. `rho = 1/2` and `S_star` is
  `[[2, 1], [1, 2]]` at relative `1e-12`. A channel swap matches.
- Three copies of the lock channel, order `-1`. Row 2 is the first row
  with `K >= 3`. Raw `lambda_min / trace = -1.6488e-16`, so
  `whitening_matrix` raises. After shrinkage `rho = 0.333333` and
  `lambda_min / trace = 0.111111`, which is `1/9`. Whitening the
  shrunk matrix does not raise.
- Three independent draws, seed `20261211`. Rows 0 and 1 are NaN. The
  largest off-diagonal Frobenius ratio on the other rows is
  `0.752229`, strictly below 1.

## Context

**What is shrunk.** `G` is `SpectrumResult.spectral_matrix`, shape
`(nf, n_chan, n_chan)`. Entry `[j, a, b]` is
`2 * mean(z_a * conj(z_b)) / (fs * S2)`. It is one-sided, and
`Pxy = X * conj(Y)`. Let `p = n_chan`. On one row let `S` be that
block. The target is `(tr(S) / p) I`. The shrunk block is

```
S_star = (1 - rho) S + rho * (tr(S) / p) I
```

`S_star` stays one-sided, in the same units as `S`. Dividing by
`2 / fs`, or shrinking the two-sided matrix and scaling afterwards, is
a different convention.

**The intensity.** Schneider-Luftman and Walden (2016), equations (7)
and (8), give the Hilbert-Schmidt intensity for independent complex
replicates. Their `K` is that replicate count. Their `S` in (8) is the
true spectrum. This note substitutes the sample block and the segment
count:

```
t1 = real(trace(S))
t2 = real(trace(S @ S))
rho = 1 / (1 - K/p + K * t2 / t1**2)
```

For a positive-semidefinite Hermitian `S` with `t1 > 0`,
`t2 / t1**2` is at least `1/p`, so the denominator is at least 1 and
`rho` lies in `(0, 1]`. Equality `rho = 1` holds when `S` is a multiple
of `I`. Do not clip `rho` to force that range. A denominator below 1,
or a `rho` outside `(0, 1]`, stops the work. Do not replace `t2` by
`t2 - t1**2 / K`. That subtraction is the paper's trace estimator for
the oracle formula, and on a multiple of `I` it makes the denominator
0.

**Overlap.** The paper's replicates are independent. SpecKit's segments
overlap, so `K` is not `nu / 2`. This plug-in uses the segment count
anyway. It does not claim the oracle Hilbert-Schmidt risk.

**Rows with too few segments.** A mean of `K` outer products has rank
at most `K`. Rows with `K < p` stay NaN matrices, and `rho` is NaN
there. Shrinkage is not used to invent segments. A row with `K >= p`
and `t1 <= 0` raises `ValueError`.

**Scaled identity.** `S = 4 I`, with `K = 3` and `p = 2`. Then
`rho = 1` and `S_star = S`. The largest absolute entry of
`S_star - S` is at most `1e-12`, and `|rho - 1|` is at most `1e-12`.

**Rank-1 closed form.** With `K = 2`,

```
S = [[2, 2], [2, 2]]
```

`trace(S) = 4` and `trace(S @ S) = 16`, so `t2 / t1**2 = 1` and
`rho = 1/2`. Then

```
S_star = [[2, 1], [1, 2]]
```

`S_star` matches that matrix at a relative tolerance of `1e-12`, and
`|rho - 1/2|` is at most `1e-12`. Swapping the two channels swaps
`S_star` the same way, at a relative tolerance of `1e-12`. The target
is a multiple of `I`, so it commutes with that permutation.

**Three copies.** The lock channel stacked three times, `order = -1`,
`fs = 200`, `Jdes = 64`, `Kdes = 20`, the same call as the whitening
note. `whitening_matrix` on that matrix raises `ValueError`. On the
first row with `K >= 3`, `shrunk_matrix` returns a finite block.
`whitening_matrix` on the shrunk matrix does not raise. The test
prints `rho` and `lambda_min / trace` of the shrunk block on that row.
A shrunk block that still fails `lambda_min >= sqrt(eps) * trace`
stops the export. Do not lower the cutoff.

**Independent channels.** Three draws, so the matrix is not the
rank-1 example.

```
rng = np.random.default_rng(20261211)
data = rng.standard_normal((3, 4096))
```

`fs = 200`, `Jdes = 64`, `Kdes = 20`, `order = -1`, the default Kaiser
window, and the default scheduler. Rows 0 and 1 have `K < 3`, so those
shrunk blocks and those `rho` values are NaN. On every later row the
Frobenius norm of the off-diagonal part of `S_star` is `(1 - rho)`
times the same norm of `S`. The test prints the largest of those
ratios on rows whose off-diagonal norm exceeds `1e-30`. That largest
ratio is strictly less than 1. A ratio of 1 means `rho` was 0.

**Where the code lives.** `shrunk_matrix` in `speckit/matrix.py`. It
takes `spectral_matrix` and the per-frequency segment counts `K`. It
returns the shrunk matrix and `rho`, one value per frequency. It does
not call a scheduler or `whitening_matrix`. `speckit/__init__.py`
imports it only when the identity, the rank-1 form, the permutation,
the NaN rows, and the three-copy repair all pass, and the printed
off-diagonal ratio is strictly less than 1. `compute_spectrum` stays
the estimator it is.

**Annotation style.** Python 3.9. Keep `typing.Optional`, `Union`,
`Tuple`, `List`, and `Dict` in the new code. `ruff` `UP006`, `UP035`,
and `UP045` on those forms stay as they are.

## Settled decisions

- The shrinkage is (7) and (8) of Schneider-Luftman and Walden, with
  the sample block and the segment count substituted for the true
  spectrum and the independent-replicate count.
- `rho` is reported. It is not clipped after the fact.
- Rows with `K < n_chan` are NaN. A non-positive trace on a later row
  raises.
- `whitening_matrix` stays the inverse square root of the matrix it
  is given. This note does not call it inside `shrunk_matrix`.
- `residual_spectrum` stays the uncorrected complement.
- One-sided estimates stay one-sided. `vectorized_ltf_plan` stays put.
  The version stays `1.0.3`.

## Success criteria

- `S = 4 I`, `K = 3`, `p = 2`. `|rho - 1|` is at most `1e-12`, and the
  largest absolute entry of `S_star - S` is at most `1e-12`. A miss
  stops the work. Do not subtract `t1**2 / K` from `t2` to repair it.
- The rank-1 matrix above, `K = 2`. `|rho - 1/2|` is at most `1e-12`,
  and `S_star` matches `[[2, 1], [1, 2]]` at a relative tolerance of
  `1e-12`. A channel swap matches at the same tolerance. A miss stops
  the work.
- Rows with `K < n_chan` are NaN, including `rho`. A row of zeros with
  `K >= n_chan` raises `ValueError`.
- The three copies above. `whitening_matrix` raises on the raw matrix
  and does not raise on the shrunk matrix. The test prints `rho` and
  `lambda_min / trace` on the first row with `K >= 3`. A shrunk block
  that fails the existing cutoff stops the export.
- The three independent draws above. Rows with `K < 3` are NaN. The
  printed off-diagonal ratio is strictly less than 1. A ratio of 1, or
  a ratio above 1, stops the export.
- `shrunk_matrix` is imported from `speckit/__init__.py` only when
  those checks pass. Otherwise update **Current status** with the
  printed `rho`, the eigenvalue ratio, and the off-diagonal ratio, and
  stop.
- `python -m pytest tests/integration/test_estimator_contract.py tests/unit/test_schedulers.py tests/unit/test_plan_risk.py tests/integration/test_response_scheduler.py tests/unit/test_debias.py tests/integration/test_debiased_wosa.py tests/unit/test_multitaper.py tests/integration/test_multitaper.py tests/unit/test_robust.py tests/integration/test_robust_replicates.py tests/unit/test_spectral_matrix.py tests/integration/test_spectral_matrix.py tests/unit/test_residual.py tests/integration/test_miso_residual.py tests/unit/test_whitening.py tests/integration/test_whitening.py tests/integration/test_residual_bias.py -q`
  passes, plus the new shrinkage tests. The `nu` hash stays
  `f87d6588396c8ea3`. The whitening identity error stays `2.443e-15`.
  The residual digits stay `0.274`, `0.915`, and `1.005`.
- `ruff format --check` passes on the new Python. `ruff check` on the
  new tests passes. Annotation findings that repeat the `typing` forms
  above are left in place.
- `docs/reference/spectral-contract.md` gains a short paragraph that
  `whitening_matrix` is still the unshrunk inverse square root, that
  `rho` is the plug-in above, and points here.
  `notebooks/1.15_spectral-shrinkage.ipynb` prints `rho` and
  `lambda_min / trace` before and after shrinkage on the three-copy
  series.

## Recommended next steps

1. Implement the scaled identity and the rank-1 form. A denominator
   below 1, or a `rho` outside `(0, 1]`, stops the work. Do not clip
   `rho` and do not switch to QLP.
2. Implement the NaN rows, the three-copy repair, and the independent
   channels. A `pinv` path, or an edit to `whitening_matrix`, stops
   the work.
3. Print `rho`, `lambda_min / trace`, and the off-diagonal ratio.
   Export `shrunk_matrix` only if the repair passes the existing
   cutoff and the off-diagonal ratio is strictly less than 1.
   Otherwise update **Current status** and stop.
4. The next design note after this one is partial coherence from a
   shrunk precision matrix. QLP-est is that note's candidate, not
   this one. Keep `vectorized_ltf_plan` as it is.

## Files touched

- `speckit/matrix.py` — `shrunk_matrix`. Imported by
  `speckit/__init__.py` because the checks passed
- `speckit/__init__.py` — exports `shrunk_matrix`
- `tests/unit/test_shrinkage.py` — the scaled identity, the rank-1
  form, the permutation, and the NaN rows
- `tests/integration/test_shrinkage.py` — the three copies, the
  independent channels, the printed ratios, and the export
- `docs/reference/spectral-contract.md` — `rho` is the plug-in, and
  whitening is still unshrunk
- `notebooks/1.15_spectral-shrinkage.ipynb` — `rho` and
  `lambda_min / trace` before and after
- `CHANGELOG.md` — `shrunk_matrix` under Unreleased

`speckit/systems.py`, `speckit/core.py`, `speckit/schedulers.py`,
`speckit/debias.py`, `speckit/multitaper.py`, and `speckit/robust.py`
stayed as they are. `whitening_matrix` and `residual_spectrum` stayed
as they are. The version stays `1.0.3`.

## Test gaps

The identity, the rank-1 form, the three-copy repair, and the
off-diagonal ratio are in `tests/unit/test_shrinkage.py` and
`tests/integration/test_shrinkage.py`. Still open after this note:
partial coherence, QLP-est, a residual variance, and a real instrument
record.

## References

- Schneider-Luftman and Walden, “Partial coherence estimation via
  spectral matrix shrinkage under quadratic loss,” *IEEE Transactions
  on Signal Processing* 64 (2016), doi:10.1109/TSP.2016.2582464,
  equations (7) and (8). The quadratic-loss precision estimator in
  that paper is the later partial-coherence note
- `docs/handoffs/20261211f_matrix-whitening.md` — the cutoff this
  shrinkage has to satisfy, and the three-copy series it refuses
- `docs/handoffs/20261211g_residual-bias.md` — no mean factor was
  selected, and `K` is not replaced by `nu / 2`
- `docs/handoffs/20261024_speckit-2.0-blueprint.md` — Phase 3,
  shrinkage with a reported strength
- `speckit/matrix.py` — `spectral_matrix`, `whitening_matrix`
