# Spectral contract

This note states the estimand behind `compute_spectrum` as of 1.0.3, the
scaling and the cross-spectrum orientation, and the claims that the pointwise
interval is allowed to make. The other reference notes own the pieces.

## Goal

Give one place that says what a reported spectrum is, which samples went
into it, and which uncertainties are not part of that statement.

## Scope

In: the one-sided WOSA estimator in `speckit/analysis.py`, the bin
statistics in `speckit/core.py`, the logarithmic plans in
`speckit/schedulers.py`, the missing-sample policy, and
`SpectrumResult.gxx_interval`.

Out: debiasing, multitaper, robust averaging, and the N-channel matrix.
`SpectralPlan`, the single-bin response, and optional segment coefficients
are below. The single-length comparison in `speckit/plan_risk.py` is
summarized with them. `SpectrumAnalyzer` keeps `vectorized_ltf_plan`.
Debiasing, multitaper, and robust reduction stay in
`docs/handoffs/20261024_speckit-2.0-blueprint.md`.

## Estimand

The public estimator is a one-sided windowed overlapped segment average of a
uniformly sampled, complete, real series. The frequency grid is the
logarithmic scheduling heuristic in
[frequency-scheduling.md](frequency-scheduling.md). It is not the solution
of a stated bias-variance loss.

For bin `j`, segment length `L_j`, starts `D_j`, window `w`, and detrend
order, each segment is detrended, multiplied by `w`, and correlated with
`exp(-i ω n)` at `ω = 2 π f_j / fs`. The Goertzel kernels return that sum
times `exp(i ω (L-1))`. The factor is common to both channels of a segment,
so it cancels in `|X|²` and in `X * conj(Y)`. The NumPy kernels form the
direct sum. Both then average over segments.

The result is a description of that finite record under this operator. It is
not, by itself, an estimate of a local spectrum of a slowly varying process,
a transfer function under a named noise model, or a spectral matrix.

## Observation model

Samples are uniformly spaced and present. `missing="raise"` is the default:
a non-finite sample raises `ValueError`, and the message includes the count.
`missing="zero"` replaces non-finite samples with 0, which is the 1.0.3
behavior, and stores the count on `SpectrumAnalyzer.n_replaced`. That
replacement is a rectangular window of its own. There is no validity mask
and no interpolation.

A finite input that produces a non-finite kernel value keeps that value.
The reduction no longer passes outputs through `numpy.nan_to_num`.

## One-sided scaling and the cross-spectrum

`Gxx`, `Gyy`, and `Gxy` are one-sided densities on `[0, fs/2]`, in
signal²/Hz:

```
Gxx = 2 * XX / (fs * S2)
Gxy = 2 * XY / (fs * S2)
```

with `S2 = sum(w²)` and `XX`, `XY` the averaged segment products. For a real
signal with two-sided density `S2(f)`, `Gxx = 2 S2` on `(0, fs/2)`. Noise
generators in `speckit.noise` take and produce two-sided levels, so a
generate-then-estimate round trip compares `Gxx` with `2 * psd`. DC and
Nyquist are not given a separate one-sided factor of 1.

`Gxy = X * conj(Y)`, channel 0 as `X` and channel 1 as `Y`. That is the
complex conjugate of `scipy.signal.csd(x, y)`. `Hxy = conj(XY) / XX` matches
`csd(x, y) / csd(x, x)`.

## Detrend

`order` selects the projection removed from each segment before the window:

- `-1` — window only
- `0` — subtract the segment mean
- `1` — subtract the projection onto `{1, t}`
- `2` — subtract the projection onto `{1, t, t²}`

For orders 1 and 2, `t` runs from `-1` to `1` and the basis is a reduced QR
of that Vandermonde (`speckit.core._build_Q`). The same projection is what
`y - Q Q.T y` removes. The window is applied after the projection.

## Scheduler

`SpectrumAnalyzer` defaults to `vectorized_ltf_plan`. The same compromise is
implemented by `ltf_plan`, which walks one frequency at a time. The
vectorized plan evaluates it on a logarithmic grid of `10 * Jdes` points and
then steps by the resolution it looks up. Lengths on that path use
`numpy.round`. `ltf_plan` uses a half-up rounder. The two plans both satisfy
`r L = fs` and `f[j+1] - f[j] = r[j]` to roundoff. They do not return the
same `L` on every bin. The measured differences are in
[frequency-scheduling.md](frequency-scheduling.md).

`vectorized_ltf_plan` remains the rule of thumb described above.
`speckit/plan_risk.py` is a separate check for `order=-1`. It predicts
each bin from the DFT of the window and from the overlap degrees of
freedom, then tries one Hann length whose sample count stays within 5%
of the default plan. `SpectrumAnalyzer` keeps `vectorized_ltf_plan`. On
the 2–8 Hz pink example the single length has the higher average risk.
The numbers are in `docs/handoffs/20261025_response-scheduler.md`.

`compute_spectrum` is still that WOSA mean. `speckit/debias.py` fits three
one-sided power laws, `1`, `1/max(f, 0.2)`, and `1/max(f, 0.2)**2`, after
`predicted_means` blurs each one on the plan rows inside a band. `fit_band`
is exported because, on the frozen pink band, the independent-bin mean risk
of that reconstruction is lower than the WOSA mean, and the power-law level
at the half-bin tone's neighbor is below the raw window leakage. The
variance treats those bins as independent. It is not a coverage claim. The
comparison is in `docs/handoffs/20261211_debiased-wosa.md`.

`compute_spectrum` is still that Hann WOSA mean. `speckit/multitaper.py`
averages three DPSS tapers (`NW = 2`, `sym=False`, `norm=2`) on those
same plan rows. One taper's variance reduces to `_overlap_dof`. On the
2–8 Hz pink band the mean risk is `2.21e-3`, above the Hann mean's
`1.29e-3`, at the same 784599 segment-samples. The half-bin tone's
squared level is `6.49e-3`, below the Hann leakage `1.79e-2`. The pink
result leaves the module out of the package export. The comparison is
in `docs/handoffs/20261211b_dynamic-multitaper.md`.

`compute_spectrum` is still that Hann WOSA mean. `speckit/robust.py`
replaces the average of the Hann replicates with the median of means of
groups of 16. The one-sided replicate is `2 * |X|**2 / (fs * S2)`. The
level is not divided by `ln(2)` or by the gamma median of a group mean.
On one seeded white series, `fs = 256` and `N = 256 * 200`, the 8–64 Hz
band errors are `2.68e-8` for the WOSA mean and `6.22e-8` for the robust
level, at 921067 segment-samples. With 20 impulses of amplitude 50 the
errors are `5.80e-5` and `5.53e-7`. The robust error is lower. The
half-bin tone ratio is `1.000004`, above the midpoint of 1 and `ln(2)`.
The names are exported. The default estimator remains the Hann mean. The
comparison is in `docs/handoffs/20261211c_robust-replicates.md`.

`compute_spectrum` still returns `Gxx` for one channel and `Gxy` for
two. `SpectrumResult.spectral_matrix` has shape `(nf, n_chan, n_chan)`.
Entry `[j, a, b]` is `2 * mean(z_a * conj(z_b)) / (fs * S2)`. For one
channel the diagonal is that call's `Gxx`. For two channels `[j, 0, 1]`
is that call's `Gxy`. Three or more channels, shaped `(n_chan, n_time)`,
share one plan. Their matrix is the mean of the
`segment_coefficients` outer products. On the 1.0.3 lock the `Gxx` and
`Gxy` hashes are unchanged. Three copies of one series give a rank-1
matrix. The attribute `G` is still `Gxx` or `None`. The comparison is in
`docs/handoffs/20261211d_shared-spectral-matrix.md`.

`GyyRx` is still the two-channel residual, `max(1 - coh, 0) * Gyy`.
`residual_spectrum(spectral_matrix, K)` removes the linear prediction of
the last channel from the earlier channels. At each frequency it returns
the Schur complement `d - conj(c) @ solve(A, c)`, floored at 0. `A` is the
input block, `c` is the input-to-output column, and `d` is the output
auto-spectrum. On two channels that complement is `Gyy - |Gxy|**2 / Gxx`.
It agrees with `GyyRx` to within `24 * eps * Gyy` on the lock, where
`eps` is the float64 unit roundoff. Rows with `K` at most the input count
are NaN, because a mean of `K` outer products has rank at most `K`. A
singular input block on another row raises `ValueError` and is not
replaced with a pseudoinverse. The checks are in
`docs/handoffs/20261211e_miso-residual.md`.

On the well-conditioned model, seeds `1000` to `1059`, the mean of that
uncorrected residual divided by `2 / fs` is `0.274` at row 2, `0.915` at
row 12, and `1.005` at row 40. The predictions `1`, `1 - q / K`, and
`1 - q / (nu / 2)`, with `q = 2`, are not separated by three standard
errors of that 60-seed mean on those rows. None is selected.
`residual_spectrum` is not multiplied by a factor. The comparison is in
`docs/handoffs/20261211g_residual-bias.md`.

On those same records the sample variance of the ratio, with divisor
`59`, is `0.072630` at row 2, `0.052506` at row 12, and `0.002162` at
row 40. The predictions `2 / nu`, `(K - q) / K**2`, and
`(nu / 2 - q) / (nu / 2)**2` are not separated by three standard errors
of that variance on those rows. None is selected. `residual_spectrum`
is still the uncorrected complement. The comparison is in
`docs/handoffs/20261211j_residual-variance.md`.

On those same records the coverage of `2 / fs` by a 0.95 chi-square
interval is `32/60`, `56/60`, and `57/60` at row 2 for degrees of
freedom `nu`, `2(K - q)`, and `nu - 2q`. At row 12 the coverages are
`55/60`, `55/60`, and `56/60`. At row 40 they are `57/60`, `56/60`,
and `57/60`. Three nominal binomial standard errors of a 0.95 rate on
60 trials do not separate one interval from the other two on every
row. None is selected. `residual_spectrum` is still the uncorrected
complement. The comparison is in
`docs/handoffs/20261211k_residual-interval.md`.

`Gxx` and `Gxy` are still the public one- and two-channel spectra.
`whitening_matrix(spectral_matrix, K)` is the Hermitian positive-definite
inverse square root of `G`, from `numpy.linalg.eigh`. On a row with
`K >= n_chan` and `lambda_min >= sqrt(eps) * trace`, `W @ G @ W` is the
identity. The identity is dimensionless. It is not the one-sided level
`2 / fs`. Rows with `K < n_chan` are NaN. A later row that fails the
eigenvalue test raises `ValueError` and is not replaced with a
pseudoinverse. On the seeded three-channel series the largest absolute
entry of `W @ G @ W - I` is `2.443e-15`. `compute_spectrum` does not
apply `W` to the series. The checks are in
`docs/handoffs/20261211f_matrix-whitening.md`.

`whitening_matrix` is still that unshrunk inverse square root.
`shrunk_matrix(spectral_matrix, K)` returns `S_star` and the intensity
`rho`. With `p` the channel count,

```
rho = 1 / (1 - K/p + K * real(trace(S @ S)) / real(trace(S))**2)
S_star = (1 - rho) S + rho * (real(trace(S)) / p) I
```

`S_star` stays one-sided. On three copies of the lock channel, row 2 has
`rho = 1/3` and `lambda_min / trace = 1/9` after shrinkage. The raw
block has `lambda_min / trace = -1.6488e-16`, and `whitening_matrix`
raises on it. The shrunk block passes the same cutoff.
`whitening_matrix` is not called inside `shrunk_matrix`. The checks are
in `docs/handoffs/20261211h_spectral-shrinkage.md`.

`coh` is still the ordinary coherence `|Gxy|**2 / (Gxx Gyy)`.
`partial_coherence(spectral_matrix, K)` is separate. It forms the QLP
precision `alpha * inv(S) + beta * I` and reads
`|C[a, b]|**2 / (C[a, a] C[b, b])`. `alpha` and `beta` are returned
and are not clipped. Rows with `K <= n_chan + 1` are NaN. A singular
later row raises `ValueError`. On `[[2, 1], [1, 2]]` at `K = 10`,
`alpha = 3/25`, `beta = 17/42`, and the off-diagonal partial coherence
is `1764/259081`. On three independent channels the mean QLP partial
coherence is `0.00497008`, below the raw-inverse mean `0.0350436`.
`partial_coherence` does not call `shrunk_matrix`. The checks are in
`docs/handoffs/20261211i_partial-coherence.md`.

On the GRACE Follow-On LRI record `notebooks/data.mat`, array
`RawPhase[:, 0]`, `N = 8273972` and `fs = 9.664`. The median one-sided
ASD on 1–3 Hz, 119 bins, is `0.166543` for the rectangular window,
`1.81131e-05` for Hann, `1.99795e-10` for the default Kaiser window,
and `1.78007e-10` for `HFT248D`. The rectangular median is `9.356e8`
times the `HFT248D` median, and the Hann median is `101755` times it.
Kaiser and `HFT248D` differ by a factor of `1.1224`. The rectangular
and Hann floors in that band are leakage above the shared
low-sidelobe level. The default window stays Kaiser. The comparison
is in `docs/handoffs/20261211l_grace-lri-floor.md`.

## Plan, hash, and one bin's response

`SpectrumAnalyzer.plan()` still returns the scheduler dict. `spectral_plan()`
returns a `SpectralPlan`: a write-protected copy of `f`, `r`, `b`, `L`, `K`,
`navg`, `D`, and `O`, plus `fs`, `N`, the resolved overlap, `bmin`, `Lmin`,
`Jdes`, `Kdes`, the scheduler name, the window name, Kaiser `psll` when that
window is used, the detrend order, the missing-sample policy, and `band` when
it removed rows. The recorded conventions are one-sided densities and
`X*conj(Y)`. Schema version is 1, separate from the package version.

`digest()` is SHA-256 of a little-endian layout documented on `SpectralPlan`.
`to_json` stores float arrays as hex of those bytes, so a round trip keeps
the digest. `report()` returns counts and ranges, including how many bins
have `K = 1` or `L` equal to `Lmin` or `N`. It does not change the plan.

`BinResponse` evaluates one row without calling Goertzel or a scheduler. The
coefficient of a complex exponential is the direct sum after the detrend and
the window. For `order=-1`, ENBW is `fs * S2 / S1**2`, and the same value
comes from the DFT of the window. For `order >= 0` the reported ENBW is the
ENBW of the analysis tap after the projection. `SpectrumResult.ENBW` remains
the raw-window formula.

`compute_single_bin(..., storage="replicates")` keeps those direct
coefficients on `Xseg` and, for a cross-spectrum, `Yseg`. The default
`storage="summary"` is the five bin statistics. The mean of `|Xseg|**2` is
`XX`. The mean of `Xseg * conj(Yseg)` is the cross-spectrum mean. Keeping
the replicates does not set `nu` to `2 * K`.

## Degrees of freedom and the pointwise interval

`nu` is Percival and Walden (1993), eq. 292b, from the window autocorrelation
and the actual starts. With no overlap, `nu = 2 * navg`. Analytic and
empirical errors divide by `n_d = nu / 2`. The formula assumes a Gaussian
process whose spectrum is flat across the window, ignores the detrend, and
drops the pseudo-covariance that matters at DC and Nyquist.

`SpectrumResult.gxx_interval(conf)` inverts that model. With
`alpha = 1 - conf`,

```
G_low  = nu * Gxx / chi2.ppf(1 - alpha/2, nu)
G_high = nu * Gxx / chi2.ppf(alpha/2, nu)
```

`nu` is unrounded. The interval is pointwise. It does not say that a
fraction `conf` of the bins on one spectrum fall inside it together, because
neighboring bins share samples. `Gxx_dev = Gxx * sqrt(2 / nu)` is the
plug-in standard deviation under the same model, not this interval.

`M2` is the mean squared distance of the per-segment cross-spectrum from its
mean. `*_emp_*` divides that scatter by `nu / 2`. It is not an
assumption-free uncertainty of the mean.

The coverage claim for `gxx_interval` is the Monte Carlo in
`tests/integration/test_estimator_contract.py`: Hann window, `order=-1`, no
overlap, one interior bin, white Gaussian noise. Detrended bins, colored
spectra, DC, and Nyquist are outside that claim.

## What this contract does not claim

- A bias correction inside `compute_spectrum`. `fit_band` is a separate
  reconstruction, described above.
- A leakage level from a line inside `compute_spectrum`.
- A covariance between frequency bins.
- A stationarity test.
- A coherence interval. `coh_dev` remains the Bendat formula.
- That `vectorized_ltf_plan` optimizes a declared risk.

## Numerical checks

- `tests/integration/test_estimator_contract.py` locks the 1.0.3 `Gxx`,
  `Gxy`, `nu`, and plan arrays for a seeded series at every detrend order,
  and checks the missing-sample policy and the interval coverage.
- `tests/unit/test_direct_dft.py` compares both kernel families with
  `tests/direct_dft_oracle.py`. The absolute tolerance is
  `8 * L * eps * sum(|y_windowed|)` on the Fourier coefficient.
- `tests/unit/test_schedulers.py` includes `vectorized_ltf_plan` and the
  counted differences from `ltf_plan`.
- `tests/unit/test_plan_risk.py` checks that a flat one-sided `G` is
  recovered from the DFT sum.
  `tests/integration/test_response_scheduler.py` scores the
  constant-length search against `vectorized_ltf_plan`.
- `tests/unit/test_debias.py` checks the flat design-matrix column and the
  white and pink coefficients. `tests/integration/test_debiased_wosa.py`
  compares `fit_band` with `score_band` on those bands and on the half-bin
  tone.
- `tests/unit/test_multitaper.py` checks the flat identity, the one-taper
  reduction to `_overlap_dof`, and the no-overlap variance.
  `tests/integration/test_multitaper.py` scores the DPSS average against
  `score_band` on the white, pink, and half-bin cases.
- `tests/unit/test_robust.py` checks that identical replicates return
  themselves and that 200 no-overlap trials land on the gamma median.
  `tests/integration/test_robust_replicates.py` scores the robust level
  against the Hann mean on the clean white series, the same series with
  20 impulses, and the half-bin cosine.
- `tests/unit/test_spectral_matrix.py` checks that three copies of one
  series give a rank-1 matrix. `tests/integration/test_spectral_matrix.py`
  checks the 1.0.3 `Gxx` and `Gxy` hashes and the third channel against
  `segment_coefficients`.
- `tests/unit/test_residual.py` checks the residual against `GyyRx` on the
  lock pair and the refusal of three copies of one series.
  `tests/integration/test_miso_residual.py` checks an exact linear
  dependence and prints the difference from
  `MISO_numeric_optimal_spectral_analysis`.
- `tests/unit/test_whitening.py` checks the closed form, the diagonal,
  the channel swap, the NaN rows, and the refusal of three copies of one
  series. `tests/integration/test_whitening.py` prints the identity
  error on three independent channels.
- `tests/integration/test_residual_bias.py` recomputes the 60-seed
  residual means. None of `1`, `1 - q / K`, and `1 - q / (nu / 2)` is
  separated on rows 2, 12, and 40.
- `tests/integration/test_residual_variance.py` recomputes the 60-seed
  residual variances. None of `2 / nu`, `(K - q) / K**2`, and
  `(nu / 2 - q) / (nu / 2)**2` is separated on rows 2, 12, and 40.
- `tests/integration/test_residual_interval.py` recomputes the 60-seed
  residual coverages. None of the `nu`, `2(K - q)`, and `nu - 2q`
  chi-square intervals is separated on rows 2, 12, and 40.
- `tests/integration/test_grace_lri_floor.py` scores
  `notebooks/data.mat` on 1–3 Hz. The rectangular and Hann medians
  exceed the `HFT248D` median by more than 10, and Kaiser agrees with
  `HFT248D` within a factor of 2. The test skips when that file is
  absent.
- `tests/unit/test_shrinkage.py` checks the scaled identity and the
  rank-1 closed form. `tests/integration/test_shrinkage.py` checks that
  three copies of one series become acceptable to `whitening_matrix`.
- `tests/unit/test_partial_coherence.py` checks the identity and the
  fractions `3/25`, `17/42`, and `1764/259081`.
  `tests/integration/test_partial_coherence.py` checks the raw inverse
  against `coh` and the independent-channel means.

## Key files

- `speckit/analysis.py` — `missing`, `n_replaced`, `gxx_interval`, `spectral_plan`
- `speckit/plan.py` — `SpectralPlan`
- `speckit/response.py` — `BinResponse`
- `speckit/core.py` — kernels, `_overlap_dof`, `segment_coefficients`
- `speckit/schedulers.py` — `vectorized_ltf_plan`, `ltf_plan`
- `speckit/plan_risk.py` — predicted row risk; not a scheduler name
- `speckit/debias.py` — `fit_band`
- `speckit/multitaper.py` — DPSS average on a fixed plan; the public mean stays Hann WOSA
- `speckit/robust.py` — median of Hann group means; the public spectrum stays the Hann WOSA mean
- `speckit/matrix.py` — one-sided spectral matrix; `Gxx` and `Gxy` stay the pair spectra; `residual_spectrum` is its MISO residual; `whitening_matrix` is its Hermitian inverse square root; `shrunk_matrix` is the Hilbert-Schmidt plug-in; `partial_coherence` is the QLP partial coherence
- `tests/direct_dft_oracle.py`
- [spectrum-estimation.md](spectrum-estimation.md),
  [bin-statistics.md](bin-statistics.md),
  [frequency-scheduling.md](frequency-scheduling.md)

## Known limitations

The interval and `nu` share one locally white Gaussian model. A spectrum that
varies across the main lobe, a polynomial detrend, and the bins next to DC
and Nyquist are not covered by the Monte Carlo above. Cross-frequency
dependence is not reported.
