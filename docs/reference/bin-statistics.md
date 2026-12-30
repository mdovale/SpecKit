# Bin statistics

Each frequency bin is one Goertzel DFT of every overlapped segment. The
kernels return the same five numbers, as a `BinStats` record: mean powers,
the mean cross-spectrum, and the mean squared deviation of that
cross-spectrum.

## Goal

Turn a real series, a segment-start list, a window, and a digital frequency
into the sufficient statistics that `SpectrumResult` scales into one-sided
densities.

## Scope

In: the six Numba kernels (`_stats_*_auto` and `_stats_*_csd` for window-only,
mean removal, and polynomial detrend), their `_np` fallbacks, `_build_Q`,
`BinStats`, and the plan-wide Kaiser kernel `_plan_kaiser_stats`.

Out: choosing `L` and the starts, and multiplying by `2 / (fs * S2)`. Those
live in [frequency-scheduling.md](frequency-scheduling.md) and
[spectrum-estimation.md](spectrum-estimation.md).

## Behavior and conventions

`BinStats` is `(MXX, MYY, mu_r, mu_i, M2)`.

- `MXX`, `MYY`: mean over segments of `|X|²` and `|Y|²`. For an auto-spectrum,
  `MYY == MXX`.
- `mu_r`, `mu_i`: mean of `X * conj(Y)`. For an auto-spectrum, `mu_i == 0` and
  `mu_r == MXX`.
- `M2`: mean of `|XY_k - mean(XY)|²`. It is 0 when fewer than two segments
  are present.

`omega` is radians per sample, `2 π f / fs`, and may be fractional. The
analyzer passes that value. The kernels do not assume an integer bin.

Detrend happens on the raw segment, then the window multiplies the residual:

- window only: `v[n] = x[n] * w[n]`
- order 0: subtract the segment mean, then window
- order 1 or 2: subtract `Q @ (Q.T @ x_seg)`, then window

`_build_Q(L, order)` builds a centered Vandermonde on `t` from `-1` to `1`
with columns `1`, `t`, and `t²` when `order == 2`, then a reduced QR. `Q` has
shape `(L, order + 1)`. Only orders 1 and 2 are accepted.

`__init__.py` sets the Numba layer to `workqueue` and BLAS threads to 1. If
Numba cannot be imported, `_NUMBA_ENABLED` is false and `_njit` is a no-op,
so the Goertzel function bodies still run as Python.
`speckit.numba_status()` returns whether those kernels run. `enabled`
follows `_NUMBA_ENABLED`. When the kernels do not run, `reason` is the
import error, or a sentence saying Numba was switched off in this process.

`compute()` takes one of two paths. Both return the same bytes for `MXX`,
`MYY`, `mu_r`, `mu_i`, `M2`, `S1`, and `S2`.

- **Plan-wide Kaiser kernel.** With Numba on and the Kaiser window (the
  default), `_lpsd_core` makes one call to `_plan_kaiser_stats`. Its `prange`
  runs over the bins, not the segments. Each bin builds its window, `S1`,
  `S2`, and `nu`, then runs the Goertzel recurrence on eight segments at a
  time, or four segments of each channel for a cross-spectrum. The last
  segments run one at a time. The bins are ranked by `L` and dealt across
  the threads' contiguous runs, so the long windows land on different
  threads. Results are written by bin index.
- **Per-bin loop.** Every other window, and the NumPy path, loops over the
  bins in Python. Each bin builds its window with `_window_powers` and calls
  `_bin_stats`. The six compiled kernels call the same Reinsch helpers as
  the plan-wide kernel: eight segments at a time for an auto-spectrum, or
  four segments of each channel for a cross-spectrum.

`_bin_stats` is the per-bin dispatcher. It reads `_NUMBA_ENABLED` on every
call, so assigning `speckit.core._NUMBA_ENABLED = False` selects the `_np`
kernels for both `compute()` and `compute_single_bin`. `compute()` checks
the same flag before it chooses the plan-wide kernel, so that assignment
also turns the plan-wide kernel off. `x2 is None` selects an auto-spectrum.
Orders 1 and 2 require `Q`.

The plan-wide kernel reproduces the per-bin bytes in three ways:

- The window is `np.kaiser(L + 1, alpha * pi)[:-1]`. `_kaiser_fill` repeats
  NumPy's `kaiser`, `i0`, and `_chbevl` one operation at a time, with
  NumPy's coefficient tables `_i0A` and `_i0B`. It evaluates `i0` on half the
  samples and uses `w[n] == w[L - n]` for the rest.
- `S1` and `S2` are `np.sum(w)` and `np.sum(w * w)`. `_window_sums` adds in
  NumPy's pairwise order: blocks of at most 128 samples, eight running sums
  per block, and splits at `n // 2` rounded down to a multiple of 8.
- The Goertzel helpers keep `fastmath=True` and the same Reinsch
  expressions as the per-bin compiled path. Each helper forms `|X|²` and
  `X * conj(Y)` right after its recurrence. Forming them from stored `re`
  and `im` lets LLVM fuse a different multiply-add and changes the last
  bit. The low-frequency and high-frequency branches live in separate
  helpers so the sample loop does not carry both recurrences.

The window, sum, and `nu` helpers are compiled with `fastmath=False`. On Numba
0.68.1 a helper with no `fastmath` argument takes the setting of whichever
function compiles it first, so these helpers state it.

`omega` is `2 π f / fs`, computed in NumPy for every bin. `Q` comes from
`_build_Q`, called in Python for each length and packed into one array. The
starts are checked against `0 <= start <= N - L` before the kernel runs,
because Numba does not check array bounds. `compute_t` has no per-bin clock
on this path. Every entry holds the kernel call's wall time divided by the
number of bins.

## Algorithm

The compiled kernels evaluate the unnormalized DFT with kernel
`exp(-i ω n)` by Reinsch's form of the Goertzel recurrence. The classical
state `s` is the same sequence, but the recurrence stores an increment or a
sum so that a frequency near 0 or near Nyquist does not subtract two nearly
equal terms. Both states start at 0: `s_prev = 0`, `d_prev = 0`.

When `cos ω > 0`,

```
d = v[n] - 4 sin²(ω/2) * s_prev + d_prev
s = s_prev + d
```

and after the last sample

```
re = d_last + 2 sin²(ω/2) * s_penultimate
im = sin(ω) * s_penultimate
```

When `cos ω <= 0`,

```
d = v[n] + 4 cos²(ω/2) * s_prev - d_prev
s = d - s_prev
```

and

```
re = d_last - 2 cos²(ω/2) * s_penultimate
im = sin(ω) * s_penultimate
```

That pair is the classical Goertzel bin, including the common phase
`exp(i ω (L-1))`. For two channels the
cross-spectrum sample is

```
Re(X * conj(Y)) = re_x * re_y + im_x * im_y
Im(X * conj(Y)) = im_x * re_y - re_x * im_y
```

The NumPy fallbacks correlate the windowed segment with `exp(-i ω n)` and
form `X * conj(Y)` from those coefficients. `_direct_dft_tone` builds that
kernel for every NumPy direct path, including `segment_coefficients`. It
splits `ω` and each index `n` with Dekker's constant `2**27 + 1`, forms the
TwoProduct high and low parts of `ω n`, and returns
`exp(-i high) * exp(-i low)`. The sum `high + low` is the exact product
`ω n` in float64 arithmetic, so a long segment does not take the
exponential of a rounded `ω n`. The module note on `core.py` says the
Goertzel bin carries an extra common phase `exp(i ω (L-1))` per segment,
and that this phase cancels in `|X|²` and in `X * conj(Y)`.

`_overlap_dof(w, starts)` returns

```
nu = 2 K² / sum_{j,k} rho(|s_j - s_k|)²
rho(d) = sum_n w[n] w[n+d] / sum_n w[n]²
```

with `rho(d) = 0` for `d >= L`. No overlap gives `nu = 2 K`. The docstring
cites Percival and Walden (1993), eq. 292b, for an even hop. The
implementation uses the actual starts.

With Numba on, `_overlap_dof` calls `_overlap_dof_nb`, the lag walk the
plan-wide kernel also calls. Both paths compute each `rho(d)` with `np.dot`
and add the distinct lags in ascending order. `np.dot` is the BLAS `ddot`.
Its last bit can depend on where the window sits in memory, and the
plan-wide kernel allocates its own windows. On the 1.0.3 lock series `nu`
is unchanged. On the default plan a few rows differ from the per-bin `nu`,
by at most `2.6e-16` relative: 6 of 189 rows at `N = 10 000`, and 11 of 267
at `N = 100 000`.

`M2` is the mean squared distance of the per-segment `(mu_r, mu_i)` samples
from their mean, not a Welford update written as a running pair. The reduction
matches that definition in both `_reduce_stats` and `_reduce_stats_nb`.

## Numerical checks

`tests/integration/test_analysis_api.py` selects the `_np` kernels by
assigning `speckit.core._NUMBA_ENABLED = False` and wraps them in a call
counter, so each test fails if the fallback did not run.

- `test_numpy_vs_numba_parity` compares auto-spectrum `Gxx` at `rtol=5e-3`
  for `order` in `{-1, 0, 1, 2}`.
- `test_numpy_vs_numba_cross_parity` uses a two-channel series with a
  5-sample delay. For each order it requires `Gxy.real` and `Gxy.imag` to
  agree within `1e-6 * sqrt(Gxx * Gyy)`. The two families agree to about
  `1e-9` of that scale, and a conjugated fallback is off by `O(|Gxy|)`. The
  test also checks the NumPy-path `Hxy` phase against `-2 π f 5 / fs`, and
  that `compute_single_bin` uses the same kernel family as `compute()`.
- `test_numpy_csd_kernel_sign_on_delay` compares the window-only,
  mean-removal, and linear-detrend CSD kernels directly on a 3-sample delay,
  at `1e-12` relative.

- `test_numpy_vs_numba_parity_default_window` and
  `test_numpy_vs_numba_cross_parity_default_window` repeat the two parity
  comparisons above with the default Kaiser window, at the same
  tolerances. The Hann tests run the per-bin loop on both sides. These
  compare the plan-wide kernel with the NumPy per-bin loop.

`tests/integration/test_optional_numba.py` starts a fresh interpreter that
blocks Numba, then plans, estimates, and draws colored noise. The plan
digest matches the Numba process. `Gxx` uses the same `rtol=5e-3` as the
parity tests above. `Gxx_dev` and `compute_single_bin` are checked on that
same series. A kernel that raises still raises. The same file checks that
`numba_status()` follows `_NUMBA_ENABLED`, and that `import speckit`
succeeds when Matplotlib is missing.

`test_gxy_is_conjugate_of_scipy_csd` compares `Gxy` with the conjugate of
`scipy.signal.csd(x, y)` and `Hxy` with `csd(x, y) / csd(x, x)`. Where
`coh > 0.2`, the median absolute phase difference is below 5 degrees.

`tests/integration/test_plan_kernel.py` compares the plan-wide kernel with
the per-bin loop it replaces. On the 1.0.3 lock series, for every order and
for one and two channels, `XX`, `YY`, `XY`, `M2`, `S12`, and `S2` must be
equal under `np.array_equal`. A failure names the array behind a failing
lock hash. One thread and the full pool must give the same bytes. On the
default plan at `N = 100 000`, `nu` must match `_overlap_dof` to `1e-14`
relative.

`tests/unit/test_direct_dft.py` compares both compiled branches with an
independent direct sum, including tones within two bins of Nyquist.
`tests/unit/test_core.py` locks `_overlap_dof`. Non-overlapping starts give
`2 K`, and `K` identical starts give 2. The periodic Hann at 50% overlap
matches Percival and Walden's `nu ≈ 36 K / 19` at `rtol=1e-4`; the
finite-`K` term is about `2.6e-5` at `K = 2000`. For evenly spaced starts
under the default Kaiser window, the actual-start form equals eq. 292b.
The same file checks the plan-wide helpers. The window must equal
`np.kaiser(L + 1, beta)[:-1]` under `np.array_equal`. `S1` and `S2` must
equal `np.sum`. Both checks cover `L` from 1 to 300 and the lengths 4095,
4096, 4097, and 100003, for `psll` of 200 and 60. The Numba lag walk must
match the NumPy body of `_overlap_dof` to `1e-14` relative.

`tests/integration/test_estimator_contract.py` hashes `Gxx`, `Gxy`, and `nu`
from release 1.0.3 on the default Kaiser path. That is the plan-wide kernel
when Numba is on.

`benchmarks/benchmark_plan_kernel.py` times `compute_spectrum` with the
defaults on seeded white noise, and prints hashes of `Gxx`, `nu`, and
`Gxy`. On the machine in `docs/handoffs/20261211n_plan-wide-kernel.md` the
warmed time at `N = 1 000 000` went from 516 ms to 38 ms at `order = -1` and
from 533 ms to 47 ms at `order = 0`.

## Key files

- `speckit/core.py` — kernels, `_bin_stats`, `_overlap_dof`, and
  `_plan_kaiser_stats`
- `speckit/analysis.py` — `_lpsd_core` chooses the plan-wide kernel or the
  per-bin loop; `compute_single_bin` uses `_bin_stats`
- `tests/integration/test_analysis_api.py`
- `tests/integration/test_plan_kernel.py`
- `tests/unit/test_core.py`
- `benchmarks/benchmark_plan_kernel.py`
- `notebooks/1.2_polynomial-detrend.ipynb`

## Related docs

- [spectrum-estimation.md](spectrum-estimation.md)
- `docs/handoffs/20261024_numpy-csd-phase.md` — the NumPy kernels used
  `exp(+i ω n)` and conjugated the cross-spectrum. Resolved.
- `docs/handoffs/20261024_overlap-independent-segments.md` and
  `docs/handoffs/20261024_overlap-degrees-of-freedom.md` — `_overlap_dof` is
  the `nu` both notes asked for. `SpectrumResult.gxx_interval` is the
  chi-square interval on `Gxx`. Coherence intervals are still open.
- `docs/handoffs/20261024_csd-convention-vs-scipy.md` — `X * conj(Y)` is the
  complex conjugate of `scipy.signal.csd`.

## Known limitations

`_overlap_dof` assumes a locally white Gaussian process and ignores the
detrend. Near DC and Nyquist the pseudo-covariance terms it drops are not
small. `gxx_interval` uses that `nu` and inherits the same limits. The
NumPy kernels no longer replace non-finite samples or coefficients with
zero; a non-finite input stays non-finite in the returned statistic. The
public policy is `missing` on `SpectrumAnalyzer`.

Byte equality between the plan-wide kernel and the per-bin loop was
measured on one machine (Apple M5 Ultra, NumPy 2.5.5, Numba 0.68.1). On
another platform NumPy may compute `exp` with its own SIMD routine while
Numba calls the C library. The window test would then fail in the last bit.
The repository has no CI on a second platform.

The plan-wide kernel takes about 5 s to compile on a cold Numba cache, once.
Later processes load it from the cache.
