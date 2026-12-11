# Handoff: shared spectral matrix

## Scope

Phase 3 of `docs/handoffs/20261024_speckit-2.0-blueprint.md`, limited to
the first subject: one set of channel Fourier vectors on the plan
`vectorized_ltf_plan` already chose, and the one-sided matrix of their
outer products. The October note
`docs/handoffs/20261024_nchannel-cross-spectral-matrix.md` stays as
written. Its Fourier-sign fix is already in `speckit/core.py`.

In:

- an array `spectral_matrix` of shape `(nf, n_chan, n_chan)`
- the entry `G[j, a, b] = 2 * mean_k(z_a[k] * conj(z_b[k])) / (fs * S2)`
- one plan for every channel, the plan of a single `compute_spectrum`
  call
- the 1-channel and 2-channel locks below, at orders `-1`, `0`, `1`,
  and `2`
- three copies of one series, and the rank-1 matrix that produces
- one third channel, drawn below, scored against
  `segment_coefficients` on that same plan
- a notebook that prints `n_chan`, the identical-channel eigenvalue
  ratio, and one off-diagonal comparison with the pair path

Out:

- matrix whitening, ordinary or multiple coherence, partial coherence,
  and MISO residuals. Those are later Phase 3 subjects.
  `speckit/systems.py` stays as it is
- shrinkage, a precision matrix, and any use of `pinv`
- an uncertainty for the matrix. `M2` on the 2-channel path stays the
  mean squared distance of `X * conj(Y)` from its mean
- storing every segment coefficient at every frequency. One bin may
  still use `storage="replicates"`. A full-plan replicate cube is a
  different note
- any edit to `ltf_plan`, `vectorized_ltf_plan`, `lpsd_plan`, or
  `new_ltf_plan`
- any edit to `_overlap_dof`. The stored `nu` hash in
  `tests/integration/test_estimator_contract.py` already disagrees with
  the current function. This note does not chase that hash
- any edit to `fit_band`, the DPSS average, or `robust_level`
- a second Goertzel kernel. The vectors come from
  `segment_coefficients` or from `_bin_stats`
- flipping `Gxy` to `conj(X) * Y`. That is SciPy's `csd`. SpecKit's
  pair path is `X * conj(Y)`
- a cross-spectrum detrend that differs from the per-channel detrend
  the pair path already applies
- gap filling, coherence intervals, and adapters
- a real instrument record
- a version bump. Stay on `1.0.3`. A public name, if one is earned, is
  recorded under `## Unreleased` in `CHANGELOG.md`

Do not delete or rewrite the ten feature handoffs. Phase 0, Phase 1,
Phase 2, and `docs/handoffs/20261025_response-scheduler.md` stay as
written.

## Goal

Estimate the one-sided spectral matrix of a uniformly sampled,
complete, real multichannel record as the average of one outer product
per segment. A 1-channel call and a 2-channel call keep the numbers
they return today. A matrix that misses those numbers, or that misses
the outer-product mean on the third channel below, stays out of
`compute_spectrum`. That outcome is still a finished result.

## Current status

Implemented (11 Dec 2026). `speckit/matrix.py` builds the one-sided
matrix. `compute_spectrum` accepts `(n_chan, n_time)` when `n_chan > 2`
and `n_time` is longer than `n_chan`. A square layout such as `(3, 3)`
still raises. `SpectrumResult.spectral_matrix` has shape
`(nf, n_chan, n_chan)`. For one channel it is that call's `Gxx`. For
two channels `[j, 0, 1]` is that call's `Gxy`. For three or more
channels the entries are the mean of `z_a * conj(z_b)` from
`segment_coefficients`. `SpectrumResult.G` is unchanged. The package
version is `1.0.3`. `vectorized_ltf_plan` was not edited.

The four checks passed.

- Lock, orders `-1`, `0`, `1`, and `2`. The real part of
  `spectral_matrix[:, 0, 0]` hashes as the locked `Gxx`. The bytes of
  `spectral_matrix[:, 0, 1]` hash as the locked `Gxy`. The plan has 47
  frequencies. `nu` is still `f87d6588396c8ea3`.
- Three copies of channel 0, order `-1`. Every entry equals the
  diagonal. The largest eigenvalue over `3` times the diagonal runs
  from `0.9999999999999998` to `1.0000000000000004`.
- The third channel, orders `-1` and `0`, matches the outer-product
  mean from `segment_coefficients` on the stored plan at relative
  tolerance `1e-12`.
- Each block is Hermitian to a few ulps. The smallest eigenvalue stays
  above `-n_chan * K * eps * trace`.

`segment_coefficients` and the bin-statistic mean differ by about
`1e-13` relative on this lock. The 1- and 2-channel matrix is filled
from `XX`, `YY`, and `XY` so the hashes stay the kernel's bytes. The
3-channel matrix is the coefficient mean. On the delayed pair, those
two accumulations of `[j, 0, 1]` differ by at most `6.25e-14` relative
to `|Gxy|`.

The 1.0.3 lock a compatible matrix must keep, from
`tests/integration/test_estimator_contract.py`:

- Seed `20261025`, `N = 4096`, `fs = 200`, `Jdes = 64`, `Kdes = 20`.
  The generator is `np.random.default_rng`, not `white_noise`. Channel
  0 is `standard_normal(N)`. Channel 1 starts with the next three normal
  draws and then copies channel 0 delayed by 3 samples. The window is
  the default Kaiser window, `psll = 200`. The scheduler is the default
  `vectorized_ltf_plan`.
- `Gxx` hashes: order `-1` `b07ae51263a2fd37`, order `0`
  `142152a44953f7bd`, order `1` `cfe85be791996e1d`, order `2`
  `0da321a96059e67f`.
- `Gxy` hashes, of the float view of the complex array: order `-1`
  `452a1cd3c87f9a1a`, order `0` `ba4a8bfef286d10d`, order `1`
  `c1d3e2c98107167c`, order `2` `b44fce947e17cea6`.
- The plan has 47 frequencies. The `nu` hash remains
  `f87d6588396c8ea3` against stored `19adb46c868c1ece`.

## Context

**Estimand.** One-sided spectral matrix of `n_chan` real series that
share one sample rate and one length. At frequency `f_j`, segment `k`
has start `D[j][k]` and length `L[j]`. Channel `a` contributes the
direct coefficient

```
z_a[k] = sum_n y_a[n] w[n] exp(-i omega_j n)
```

after that channel's own detrend and the shared window. The two-sided
segment product is the outer product `z[k] z[k].H`, whose entry
`(a, b)` is `z_a[k] * conj(z_b[k])`. The averaged matrix before
one-sided scaling is the ordinary mean of those products over the `K`
segments on that row. The reported matrix is

```
G[j, a, b] = 2 * mean_k(z_a[k] * conj(z_b[k])) / (fs * S2)
```

with `S2 = sum(w**2)`. The factor `2` is the same factor `Gxx` uses,
including at DC and Nyquist. Noise-generator `psd` arguments stay
two-sided. This note's lock series is not a noise-generator series.

**Pair path.** Channel 0 is `X` and channel 1 is `Y`. Then
`G[j, 0, 0]` is `Gxx`, `G[j, 1, 1]` is `Gyy`, and `G[j, 0, 1]` is
`Gxy`. `G[j, 1, 0]` is `conj(Gxy)`. The attribute `G` is left as it is.
The matrix lives on `spectral_matrix`.

**One plan.** `f`, `L`, `D`, the window, and `S2` come from one
scheduler call on `N` and `fs`. A second call on a pair, even when `N`
and `fs` match, is a different experiment. The test that counts is the
mean of outer products of coefficients from `segment_coefficients` on
the stored starts.

**Detrend.** `order` selects the same projection the pair path removes
from each segment of each channel before the window. The matrix is not
detrended after the average. Orders `-1`, `0`, `1`, and `2` are in
this note because the lock covers all four.

**Hermitian and rank.** Each outer product is Hermitian and positive
semidefinite, so the average is too, up to the roundoff of the sum. A
loop over pairs that mixes windows or starts can break that. Three
copies of one series make every entry equal to the auto-spectrum of
that series. The eigenvalues are `n_chan * G[j, 0, 0]`, `0`, and `0`.

**Third channel.** Draw it from a new generator so the lock pair is
untouched.

```
rng = np.random.default_rng(20261025)
x = rng.standard_normal(4096)
y = np.empty(4096)
y[:3] = rng.standard_normal(3)
y[3:] = x[:-3]
z = np.random.default_rng(20261211).standard_normal(4096)
```

`x` and `y` are the lock pair. `z` is channel 2. The call uses
`fs = 200`, `Jdes = 64`, `Kdes = 20`, the default Kaiser window, and
the default scheduler.

**Where the code lives.** A new module, `speckit/matrix.py`. It may
call `segment_coefficients`. It must not add a kernel. The scheduler
map does not import it. `speckit/__init__.py` and `compute_spectrum`
accept `(n_chan, n_time)` for `n_chan > 2` only when every check below
passes. The existing `2×N` / `N×2` reading stays for two channels. An
array with `n_chan > 2` is `(n_chan, n_time)` only.

**Annotation style.** Python 3.9. Keep `typing.Optional`, `Union`,
`Tuple`, `List`, and `Dict` in the new module. `ruff` `UP006`,
`UP035`, and `UP045` on those forms stay as they are.

## Settled decisions

- The matrix entry is `z_a * conj(z_b)`, averaged, then scaled by
  `2 / (fs * S2)`. The same scale as `Gxx` and `Gxy`.
- One plan, one window, one set of starts. The pair path is the
  `(0, 0)`, `(1, 1)`, `(0, 1)` slice of that matrix.
- `SpectrumResult.G` stays `Gxx` or `None`. The new array is
  `spectral_matrix`, shape `(nf, n_chan, n_chan)`.
- The 1.0.3 `Gxx` and `Gxy` hashes stay put. `_overlap_dof` stays put.
  `vectorized_ltf_plan` stays put.
- The October N-channel note is not rewritten. Whitening and MISO wait.
- One-sided estimates and two-sided generator levels stay as they are.

## Success criteria

- Orders `-1`, `0`, `1`, and `2` on the lock series. A 1-channel
  `spectral_matrix[:, 0, 0]` matches the locked `Gxx` hashes. A
  2-channel `spectral_matrix[:, 0, 1]` matches the locked `Gxy` hashes.
  The plan still has 47 frequencies. The `nu` hash is still
  `f87d6588396c8ea3`. A miss stops the work.
- Three copies of channel 0, order `-1`. Every entry equals
  `spectral_matrix[:, 0, 0]` at a relative tolerance of `1e-12`. The
  largest eigenvalue is `3` times that diagonal entry, at the same
  tolerance. Each of the other two eigenvalues has absolute value at
  most `1e-8` times the largest. A tolerance of `1e-2` is not this
  check. A miss stops the work.
- The third channel above, orders `-1` and `0`. At every plan
  frequency, `spectral_matrix[j]` equals the one-sided mean of
  `z[k] z[k].H` from `segment_coefficients` on that row's starts,
  length, window, and `S2`, at a relative tolerance of `1e-12` on the
  entries whose modulus exceeds `1e-30`. The reference uses the plan
  the matrix call stored. Three separate `compute_spectrum` pair calls
  are not the reference.
- `spectral_matrix[j]` is Hermitian at every frequency. Its smallest
  eigenvalue is at least `-n_chan * K * eps * trace`, with `K` the
  segment count on that row and `eps` the float64 unit roundoff.
  A constant floor, chosen after seeing an eigenvalue, stops the work.
- `compute_spectrum` accepts `(n_chan, n_time)` for `n_chan > 2`, and
  `spectral_matrix` is on the result, only when the four checks above
  pass. Otherwise update **Current status** and stop. The 1-D and
  `2×N` / `N×2` callers keep today's numbers either way.
- `python -m pytest tests/integration/test_estimator_contract.py tests/unit/test_schedulers.py tests/unit/test_plan_risk.py tests/integration/test_response_scheduler.py tests/unit/test_debias.py tests/integration/test_debiased_wosa.py tests/unit/test_multitaper.py tests/integration/test_multitaper.py tests/unit/test_robust.py tests/integration/test_robust_replicates.py -q`
  passes, plus the new matrix tests, except the pre-existing `nu`
  hash failure. The `Gxx` lock and the 424 length differences are
  unchanged.
- `ruff format --check` passes on the new Python. `ruff check` on the
  new tests passes. Annotation findings that repeat the `typing` forms
  above are left in place.
- `docs/reference/spectral-contract.md` gains a short paragraph that
  the public 1-channel and 2-channel spectra are still `Gxx` and
  `Gxy`, and points here. `notebooks/1.11_spectral-matrix.ipynb`
  prints `n_chan`, the identical-channel eigenvalue ratio, and the
  off-diagonal comparison.

## Recommended next steps

1. Implement the identical-channel matrix in `speckit/matrix.py`. A
   missed diagonal, or a second nonzero eigenvalue above the bound,
   stops the work.
2. Match the lock hashes at all four orders. A miss stops the work.
   Do not edit the scheduler or `_overlap_dof` to repair it.
3. Match the third-channel outer products at orders `-1` and `0`.
   Wire `(n_chan, n_time)` into `compute_spectrum` only if that match
   and the lock both hold. Otherwise update **Current status** and
   stop.
4. The next design note, after this one is recorded, is a later
   Phase 3 subject: whitening or a MISO residual as a reduction of
   this matrix. Keep `vectorized_ltf_plan` as it is in that note.
   That note is `docs/handoffs/20261211e_miso-residual.md`.

## Files touched

- `speckit/matrix.py` — outer-product mean and the pair-slice fill.
  Imported by `speckit/__init__.py` because the checks passed
- `speckit/analysis.py` — `(n_chan, n_time)` and `spectral_matrix`
- `tests/unit/test_spectral_matrix.py` — identical channels, Hermitian
  symmetry, eigenvalue floor
- `tests/integration/test_spectral_matrix.py` — lock hashes and the
  third-channel outer product
- `docs/reference/spectral-contract.md` — `Gxx` and `Gxy` stay the
  public pair spectra
- `notebooks/1.11_spectral-matrix.ipynb` — `n_chan`, the eigenvalue
  ratio, and one off-diagonal comparison
- `CHANGELOG.md` — `spectral_matrix` under Unreleased

`speckit/core.py`, `speckit/schedulers.py`, `speckit/systems.py`,
`speckit/debias.py`, `speckit/multitaper.py`, and `speckit/robust.py`
stayed as they are. The version stays `1.0.3`.

## Test gaps

The identical-channel identity, the lock-hash comparison, and the
third-channel outer product are in `tests/unit/test_spectral_matrix.py`
and `tests/integration/test_spectral_matrix.py`. Still open after this
note: whitening, partial coherence, a MISO residual of this matrix,
shrinkage, a matrix uncertainty, a full-plan replicate cube, and a
real instrument record.

## References

- `docs/handoffs/20261024_speckit-2.0-blueprint.md` — Phase 3, shared
  Fourier vectors and the spectral matrix
- `docs/handoffs/20261024_nchannel-cross-spectral-matrix.md` — the
  October note, left as written
- `docs/handoffs/20261211c_robust-replicates.md` — Phase 2 is recorded
- `docs/handoffs/20261024_csd-convention-vs-scipy.md` — `Gxy` is
  `X * conj(Y)`
- `docs/handoffs/20261025_estimator-contract.md` — the 1.0.3 lock and
  the pre-existing `nu` hash
- `docs/reference/spectral-contract.md`
- `speckit/analysis.py` — shape check, `Gxx`, `Gxy`, attribute `G`
- `speckit/core.py` — `segment_coefficients`, `_bin_stats`
- `tests/integration/test_estimator_contract.py` — the hashes above
