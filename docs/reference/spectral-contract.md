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

The public estimator is that one-sided WOSA mean. `import speckit` exports
the estimator (`compute_spectrum`, `SpectrumAnalyzer`, `SpectrumResult`),
its plan (`SpectralPlan`), a finite plan search (`design_spectrum`),
one bin's response (`BinResponse`), and
reductions of the same WOSA spectral matrix (`spectral_matrix`,
`residual_spectrum`, `whitening_matrix`, `shrunk_matrix`,
`partial_coherence`). `SpectrumAnalyzer` defaults to `ltf_plan`.
`vectorized_ltf_plan` remains a separate scheduler name.

Out: any estimate that replaces that mean. The single-length search in
`speckit/plan_risk.py`, the power-law fit in `speckit/debias.py`, the DPSS
average in `speckit/multitaper.py`, and the robust level in
`speckit/robust.py` are research comparisons. They are summarized below
next to the numbers they lost or won. They are imported from their
submodules and are not on `import speckit`. Each returns to the package
only through a gated note:

- the scheduler search: `docs/handoffs/20261212b_default-plan-risk.md`
- a debias from a measured `Gxx`: `docs/handoffs/20261212c_debias-from-data.md`.
  The fit was built and lost on the bump, so it stays off the package
- the DPSS average of measured segments:
  `docs/handoffs/20261212d_multitaper-on-samples.md`. The average was
  built and has the higher mean error on the default plan, so it stays
  off the package
- the robust level: no gated note. A correction that changes its estimand
  needs a new note, as `docs/handoffs/20261212_narrow-2.0-claim.md` states
- the matrix claim: `docs/handoffs/20261212e_residual-point-estimate.md`
  for the residual, which stays a point estimate with no interval, and
  `docs/handoffs/20261212f_partial-coherence-count.md` for the count
  passed to `partial_coherence`, which stays the overlapped segment
  count `K`

The research bar for any wider claim stays in
`docs/handoffs/20261024_speckit-2.0-blueprint.md`. No comparison below has
met it.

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

`SpectrumAnalyzer` defaults to `ltf_plan`, the 2008 LTF recurrence that
walks one frequency at a time. Starts on that path follow
`q[k] = (2k(N-L)+K-1) // (2(K-1))` for `K > 1`, and `q[0] = 0` otherwise.
`vectorized_ltf_plan` evaluates the same compromise on a logarithmic grid
of `10 * Jdes` points and then steps by the resolution it looks up.
Lengths on that path use `numpy.round`. `ltf_plan` uses a half-up
rounder. The two plans both satisfy `r L = fs` and `f[j+1] - f[j] = r[j]`
to roundoff. They do not return the same `L` on every bin. The measured
differences are in [frequency-scheduling.md](frequency-scheduling.md).

`vectorized_ltf_plan` remains available as `scheduler="vectorized_ltf"`.
The [measurement design guide](measurement-design.md) explains how
`SpectrumAnalyzer.diagnose_plan()` checks the realized measurements and
`design_spectrum()` ranks feasible candidates by segment-samples.
Neither uses observed amplitudes. `speckit.experimental.select_plan`
can instead compare predicted errors at common physical frequencies
using a separate pilot. It does not replace the default scheduler.

`speckit/plan_risk.py` is a separate check. It predicts each bin's mean
from the DFT of the analysis tap, at `order=-1` or `order=0`, and its
variance from the overlap degrees of freedom of the raw window. The
search then tries one Hann length, at `order=-1`, whose sample count
stays within 5% of a Hann plan with overlap 0.5, `Jdes = 48`, and
`Kdes = 40`. `SpectrumAnalyzer` defaults to `ltf_plan`. On the
2–8 Hz pink example the single length has the higher average risk.
The numbers are in `docs/handoffs/20261025_response-scheduler.md`.

The plan users get has also been scored on that loss. It uses the Kaiser
window (`psll = 200`), `order=0`, overlap 0.7658, `Jdes = 500`, and
`Kdes = 100`. On the 8–64 Hz white band (`fs = 256`, `N = 256 * 200`)
the mean risk is `2.061e-7` over 102 rows at 22085609 segment-samples.
The frozen Hann plan has `3.501e-8` at 921067. On the 2–8 Hz pink band
(`fs = 256`, `N = 2**16`) the mean risk is `4.209e-3` over 60 rows at
16253495 segment-samples, against the Hann `1.292e-3` at 784599. Almost
all of the default-plan pink risk is variance: the squared bias is
`2.7e-7`, and `nu` runs from 118 to 320. For the half-bin cosine near
8 Hz (`fs = 64`, `N = 64 * 32`), the bin has `L = 221`, and the squared
leaked level in the next bin is `0.298` at 15912 segment-samples. The
Hann value is `1.79e-2` at 8136. That cosine sits inside the Kaiser
main lobe. The two plans touch very different sample counts, so these
pairs are not cost-matched comparisons. No search was run against the
default plan, and no scheduler name was added.

On every white and pink row the bin is at least 31 bins from 0 Hz. There a flat
`G` returns `G` at `order=0` to `1e-12`. Within about 8 bins of 0 Hz the
Kaiser main lobe reaches 0 Hz, and removing the segment mean also
removes part of the noise. A flat `G` then returns
`G * sum(|a|**2) / S2`, with `a` the analysis tap of `BinResponse`. That
is the level `Gxx` has on white noise at `order=0`. It is not rescaled.
The record is `docs/handoffs/20261212b_default-plan-risk.md`.

`compute_spectrum` is still that WOSA mean, with a Kaiser window
(`psll = 200`) by default. The comparisons in the next three paragraphs
were scored against a Hann WOSA mean, the window `score_band` uses by
default, on frozen plans with overlap 0.5, `order=-1`, `Jdes = 48`, and
`Kdes = 40`. Scored with the default Kaiser window on the same rows, the
WOSA mean risk is `5.474e-3` on the 2–8 Hz pink band and `3.340e-8` on
the 8–64 Hz white band. The Hann values are `1.292e-3` and `3.501e-8`.
On the pink rows the Kaiser main lobe reaches down to 0 Hz, where the
floored `2/f` is largest, and the extra risk is almost all bias. The
numbers are in `docs/handoffs/20261211m_review-findings.md`.

`speckit/debias.py` fits three one-sided power laws, `1`,
`1/max(f, 0.2)`, and `1/max(f, 0.2)**2`, after `predicted_means` blurs
each one on the plan rows inside a band. `fit_band` is a model check,
not an estimator: it takes the true one-sided spectrum as a function,
because the target and the weights both come from it, and it cannot be
applied to a measured `Gxx`. On the frozen pink band, the independent-bin
mean risk of that reconstruction (`5.00e-4`) is lower than the Hann WOSA
mean (`1.29e-3`), and the power-law level at the half-bin tone's neighbor
is below the raw window leakage. `fit_band` and `DebiasFit` are imported
from `speckit.debias` and are not on `import speckit`, because a fit that
needs the true spectrum is not an estimate from data. The fit to a measured
`Gxx` is the next paragraph. The pink and
white truths lie in the span of the basis, so the bias of the fit is zero
there by construction. A flat level plus a Gaussian bump at 5 Hz, width
0.3 Hz, has 7.43 times the Hann WOSA risk on the same band. Below 0.2 Hz
the last two shapes are constant. A band whose column-scaled basis Gram
matrix has a condition number above `1 / sqrt(eps)`, about `6.7e7`,
raises `ValueError`. The 1–100 mHz band at `fs = 1` reaches `6.2e16`, and
the frozen bands stay below `6.1e3`. The variance treats those bins as
independent. It is not a coverage claim. The comparison is in
`docs/handoffs/20261211_debiased-wosa.md`.

`fit_measured_band(plan, fs, f_min, f_max, gxx, nu)` fits the same three
blurred shapes to a measured spectrum. `gxx` and `nu` are the
`compute_spectrum` result on that plan with a Hann window at `order=-1`.
The target is `gxx` and the weight is `nu / (2 * gxx**2)`. The true
spectrum is not an input. A `nu` that is not the Hann overlap degrees of
freedom of the plan rows raises, and so does the 1–100 mHz band. The
series below are seeded Gaussian series shaped to a one-sided `G` on the
frozen Hann plans. Each score is the band mean of `(level - G)**2` for
the fit and for the measured WOSA mean, on the same rows.

- On white 8–64 Hz (seed 20261212) the errors are `1.61e-8` for the fit
  and `4.36e-8` for the WOSA mean.
- On pink 2–8 Hz they are `2.11e-5` and `2.11e-4`.
- On the bump, the fit's error is `1.51e-2` against `6.72e-3`, 2.24 times
  higher. Over seeds 0 to 99 the fit's error is higher on every seed, and
  the ratio of the mean errors is 2.11.

The bump is outside the span of the basis, so the fit keeps a bias that
the WOSA mean does not have. Adding the WOSA variance `2 * G**2 / nu` to
the fit's error and comparing with `score_band` gives 7.13 on the bump.
The fit already contains the noise, though, so that sum counts the
variance twice. The bump loss decides the export. `fit_measured_band`
is imported from `speckit.debias` and is not on `import speckit`. The
comparison is in `docs/handoffs/20261212c_debias-from-data.md`.

`speckit/multitaper.py` averages three DPSS tapers (`NW = 2`,
`sym=False`, `norm=2`) on those same plan rows. One taper's variance
reduces to `_overlap_dof`. On the 2–8 Hz pink band the mean risk is
`2.211e-3`, above the Hann mean's `1.292e-3` and below the default
Kaiser mean's `5.474e-3`, at the same 784599 segment-samples. On the
8–64 Hz white band it is `1.946e-8`, below both `3.501e-8` (Hann) and
`3.340e-8` (Kaiser). The half-bin tone's squared level is `6.49e-3`,
below the Hann leakage `1.79e-2`. The comparison is in
`docs/handoffs/20261211b_dynamic-multitaper.md`.

`multitaper_band(x, fs, plan, f_min, f_max)` averages the same three
tapers on a measured series. For each plan row it detrends every segment
with `segment_coefficients`, multiplies by each taper, and averages
`2 * |X|**2 / (fs * S2_a)` over tapers and segments. The level is on the
scale of `Gxx`, and it takes no spectrum callable. It was scored against
`compute_spectrum` on the default plan, with the Kaiser window
(`psll = 200`), overlap 0.7658, `order=0`, `Jdes = 500`, and
`Kdes = 100`. Both levels read the same rows. The error of each level is
the band mean of `(level - G)**2`.

- White 8–64 Hz, `fs = 256`, `N = 256 * 200`, 102 rows, 22085609
  segment-samples. On seed 20261212 the DPSS error is `2.707e-7` and the
  Kaiser error is `2.509e-7`.
- Pink 2–8 Hz, `G = 2/max(f, 0.2)`, `fs = 256`, `N = 2**16`, 60 rows,
  16253495 segment-samples. On seed 20261212 the errors are `5.270e-3`
  (DPSS) and `5.940e-3` (Kaiser).
- Over seeds 0 to 49, the mean errors are `2.139e-7` against `2.066e-7`
  on white, a ratio of 1.035, with DPSS lower on 14 seeds. On pink they
  are `4.568e-3` against `4.509e-3`, a ratio of 1.013, with DPSS lower
  on 23 seeds. The single-seed pink ordering is therefore not a win.
- A unit cosine half a bin above the default-plan bin nearest 8 Hz
  (`fs = 64`, `N = 64 * 32`, `L = 221`). The next row has `L = 217` and
  37 segments, 8029 segment-samples. Its squared Kaiser `Gxx` is `0.289`,
  and its squared DPSS level is `0.223`. This is a leakage level, not a
  detection probability.

On the frozen plan the DPSS average beat the Kaiser mean on both bands. On
the default plan it does not. The maintainer keeps `speckit.multitaper`
out of the package export, and `import speckit` does not load it. The
average uses equal weights and does not claim Thomson's harmonic F test.
The record is `docs/handoffs/20261212d_multitaper-on-samples.md`.

`speckit/robust.py` replaces the average of the Hann replicates with the
median of means of groups of 16. The one-sided replicate is
`2 * |X|**2 / (fs * S2)`. The level is not divided by `ln(2)` or by the
gamma median of a group mean. On one seeded white series, `fs = 256` and
`N = 256 * 200`, the 8–64 Hz band errors are `2.68e-8` for the Hann WOSA
mean and `6.22e-8` for the robust level, at 921067 segment-samples, so
on clean noise the robust error is 2.3 times higher. With 20 impulses of
amplitude 50 the errors are `5.80e-5` and `5.53e-7`, and the robust error
is lower. The half-bin tone ratio is `1.000004`, above the midpoint of 1
and `ln(2)`. `robust_level`, `robust_band`, and `RobustBand` are imported
from `speckit.robust` and are not on `import speckit`, because the robust
error is higher on clean noise. The default estimator remains the Kaiser
WOSA mean. The comparison is in
`docs/handoffs/20261211c_robust-replicates.md`.

`compute_spectrum` still returns `Gxx` for one channel and `Gxy` for
two. `SpectrumResult.spectral_matrix` has shape `(nf, n_chan, n_chan)`.
Entry `[j, a, b]` is `2 * mean(z_a * conj(z_b)) / (fs * S2)`. For one
channel the diagonal is that call's `Gxx`. For two channels `[j, 0, 1]`
is that call's `Gxy`. Three or more channels, shaped `(n_chan, n_time)`,
share one plan. Their matrix is the mean of the
`segment_coefficients` outer products. On the default-plan lock the
`Gxx` and `Gxy` hashes match the estimator-contract arrays. Three copies
of one series give a rank-1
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

The next three paragraphs use one rule. SE is the standard error of the
60-seed statistic. A prediction is rejected on a row when it is more than
3 SE from the measurement. A prediction is selected on a row when its
distance is smaller than every other prediction's distance by more than
3 SE.

On the well-conditioned model, seeds `1000` to `1059`, the mean of that
uncorrected residual divided by `2 / fs` is `0.274` at row 2 (`K = 3`),
`0.915` at row 12 (`K = 17`), and `1.004` at row 40 (`K = 497`). The
predictions are `1`, `1 - q / K`, and `1 - q / (nu / 2)`, with `q = 2`.
At row 2 the uncorrected `1` is 20.8 SE from the mean and is rejected.
The residual there is low by a factor of about 3.6. The two finite-`K`
predictions are 1.7 and 0.4 SE away and are not separated from each
other. Rows 12 and 40 reject none; at row 12 the `1` is 2.9 SE away. No
row selects a prediction. `residual_spectrum` is not multiplied by a
factor. The comparison is in `docs/handoffs/20261211g_residual-bias.md`.

On those same records the sample variance of the ratio, with divisor
`59`, is `0.073021` at row 2, `0.052484` at row 12, and `0.002270` at
row 40. The predictions are `2 / nu`, `(K - q) / K**2`, and
`(nu / 2 - q) / (nu / 2)**2`. At row 2 the uncorrected `2 / nu = 0.356`
is 12.4 SE from the variance and is rejected. The other two are 1.7 and
1.3 SE away. Rows 12 and 40 reject none. No row selects a prediction.
`residual_spectrum` is still the uncorrected complement. The comparison
is in `docs/handoffs/20261211j_residual-variance.md`.

On those same records the coverage of `2 / fs` by a 0.95 chi-square
interval is `32/60`, `56/60`, and `56/60` at row 2 for degrees of
freedom `nu`, `2(K - q)`, and `nu - 2q`. At row 12 the coverages are
`55/60`, `55/60`, and `56/60`. At row 40 they are `59/60`, `56/60`,
and `56/60`. SE is the nominal binomial value
`sqrt(0.95 * 0.05 / 60) = 0.0281`. At row 2 the `nu` interval is
14.8 SE low and is rejected. Rows 12 and 40 reject none. No row
selects an interval. `residual_spectrum` is still the uncorrected
complement. The comparison is in
`docs/handoffs/20261211k_residual-interval.md`. The resulting statement,
that the residual is a point estimate with no interval, is under
**What this contract does not claim**. The record is
`docs/handoffs/20261212e_residual-point-estimate.md`.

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
t1 = real(trace(S)),  t2 = real(trace(S @ S))
excess = (p * t2 - t1**2) / (p * t1**2)
rho = 1 / (1 + K * excess)
S_star = (1 - rho) S + rho * (t1 / p) I
```

That `rho` equals `1 / (1 - K/p + K * t2 / t1**2)`. For a Hermitian
block `excess >= 0`, with equality on a multiple of `I`. A rounded
`excess` in `[-4 * p * eps, 0)` is set to 0, so every scaled identity
returns `rho = 1` and `S_star = S`. A value below that raises. The
intensity is the paper's oracle formula with the sample `S` in place of
the true matrix. When the true matrix is a multiple of `I`, the oracle
intensity is 1 and the plug-in averages `0.56` at 3 channels and `0.51`
at 10 channels, for `K` from 10 to 500.

`S_star` stays one-sided. On three copies of the lock channel, row 2 has
`rho = 1/3` and `lambda_min / trace = 1/9` after shrinkage. The raw
block has `lambda_min / trace = -1.6488e-16`, and `whitening_matrix`
raises on it. The shrunk block passes the same cutoff.
`whitening_matrix` is not called inside `shrunk_matrix`. The checks are
in `docs/handoffs/20261211h_spectral-shrinkage.md`.

`coh` is still the ordinary coherence `|Gxy|**2 / (Gxx Gyy)`.
`partial_coherence(spectral_matrix, K)` is separate. It forms the QLP
precision `alpha * inv(S) + beta * I` and reads
`|C[a, b]|**2 / (C[a, a] C[b, b])`. `alpha` and `beta` are returned as
computed. Rows with `K <= n_chan + 1` are NaN. A singular later row
raises `ValueError`. The paper's model requires `alpha > 0`, and the
section VII trace estimator gives `alpha <= 0` on 55% to 79% of
independent-channel blocks. There `C` need not be positive definite,
and one seeded 5-channel block returned `3.87`. On a row with
`alpha <= 0` the off-diagonal partial coherence is 0, the value at
`alpha = 0`. On a row with `alpha > 0`, `beta > 0` too, so `C` is
positive definite and every value lies in `[0, 1]`. On `[[2, 1], [1, 2]]`
at `K = 10`, `alpha = 3/25`, `beta = 17/42`, and the off-diagonal partial
coherence is `1764/259081`. On three independent channels the mean QLP
partial coherence is `0.00181037`, below the raw-inverse mean
`0.0350436`.

`alpha` and `beta` minimize the precision loss `tr((C_hat @ S - I)**2)`,
not the squared error of the partial coherence, and they shrink every
value toward 0. With one coupled pair at true partial coherence 0.64,
QLP has the higher summed squared error at 3 channels for `K` of 10, 20,
and 50 (`0.174`, `0.056`, `0.011` against `0.063`, `0.019`, `0.005` for
the raw inverse), and at 10 channels for `K = 40` (`0.24` against
`0.088`). It has the lower error at true 0 and 0.09 in every cell, and
at 10 channels with `K = 12` or 16. The export is therefore not a
uniformly better coherence. `partial_coherence` does not call
`shrunk_matrix`. The checks are in
`docs/handoffs/20261211i_partial-coherence.md` and
`docs/handoffs/20261211m_review-findings.md`.

On a SpecKit result the count is `SpectrumResult.K`, the number of
segments averaged on each row, overlapped segments included. The paper's
`K` counts independent complex Wishart replicates. An overlapped row has
fewer than `K` independent replicates, so the QLP coefficients on a
SpecKit plan use a count the paper's derivation does not cover. The
overlap degrees of freedom are not substituted: `nu / 2` would be a
different estimator, and it has not been compared with the raw inverse.
On the notebook series (three independent channels, `N = 4096`,
`fs = 200`, `Jdes = 64`, `Kdes = 20`, `order=-1`, overlap 0.7658), 46 of
47 rows overlap, and `(K, nu / 2)` is `(3, 2.812)` on row 2, `(17, 15.29)`
on row 12, and `(497, 444.2)` on row 40. The record is
`docs/handoffs/20261212f_partial-coherence-count.md`.

`residual_spectrum`, `whitening_matrix`, and `partial_coherence` raise
for the whole call when one row is singular. The maintainer kept that
behavior over a NaN on the failing row.

On the GRACE Follow-On LRI record `notebooks/data.mat`, array
`RawPhase[:, 0]`, `N = 8273972` and `fs = 9.664`. The median one-sided
ASD on 1–3 Hz, 119 bins, is `0.166543` for the rectangular window,
`1.81131e-05` for Hann, `1.99795e-10` for the Kaiser window,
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

`SpectrumResult.gxx_interval(conf, *, method="plan", target="measured")`
defaults to the plan law. For real white noise the measured density
relative to the interior level is a weighted sum of chi-square
variables. The gain `g` is the mean of that law. Equal-tailed quantiles
`q_low` and `q_high` of `Gxx` divided by the measured mean come from
the analysis taps, the detrend, and the integer starts. The measured-mean
bounds are `Gxx / q_high` and `Gxx / q_low`. `target="white"` divides
those bounds by `g`.

For real Gaussian white noise, stack the real and imaginary parts of
the placed taps as the rows of `A`. Let `λ` be the eigenvalues of
`A Aᵀ / (K S2)`. Then `g = sum(λ)` and the variance of `Gxx / G0` is
`2 sum(λ²)`, where `G0` is the interior one-sided white level. Matching
the variance of a scaled chi-square gives `ν* = g² / sum(λ²)`.
When `K ≤ 256` and either `K ≤ 4` or `|ν* − ν| > 0.02 ν`, the plan
method inverts the weighted law numerically. Otherwise it approximates
`Gxx / (g G0)` by `χ²(ν*) / ν*`. The cutoff limits the size of the
eigenvalue problem. It does not bound the approximation error.

`method="overlap"` keeps the 1.1.0 chi-square interval. With
`alpha = 1 - conf`,

```
G_low  = nu * Gxx / chi2.ppf(1 - alpha/2, nu)
G_high = nu * Gxx / chi2.ppf(alpha/2, nu)
```

`nu` is unrounded. `target="white"` again divides by `g`. The interval
is pointwise. It does not say that a fraction `conf` of the bins on one
spectrum fall inside it together, because neighboring bins share samples.
`Gxx_dev = Gxx * sqrt(2 / nu)` is the plug-in standard deviation under
the overlap model, not this interval.

`M2` is the mean squared distance of the per-segment cross-spectrum from its
mean. `*_emp_*` divides that scatter by `nu / 2`. It is not an
assumption-free uncertainty of the mean.

The coverage claim for the default plan interval is the Monte Carlo in
`tests/integration/test_gxx_plan_interval.py`: default Kaiser plan,
`N = 4096`, `fs = 200` Hz, 4000 white Gaussian records, rows 0, 144, and
145. Measured-mean coverage on those rows is `0.9497`, `0.9470`, and
`0.9470`. The interior Hann check in
`tests/integration/test_estimator_contract.py` remains. Colored spectra
are outside that claim.

## What this contract does not claim

- A bias correction inside `compute_spectrum`. `fit_band` is a separate
  reconstruction, described above, and it needs the true spectrum.
- A debiased, multitaper, or robust level in place of the WOSA mean.
- A leakage level from a line inside `compute_spectrum`.
- A line test. No function computes Thomson's harmonic F statistic.
- A general covariance matrix for colored data. `diagnose_plan(adjacent=True)`
  gives neighboring PSD covariances for real Gaussian white noise only.
- A stationarity test. The pilot's block variance ratio is descriptive.
- A coherence interval. `coh_dev` remains the Bendat formula.
- A confidence interval for `residual_spectrum`. The residual is a point
  estimate: at each frequency it is the Schur complement
  `d - conj(c) @ solve(A, c)` of the one-sided spectral matrix, floored
  at 0, with no bias factor. SpecKit reports no interval for it, and
  `gxx_interval` covers `Gxx` only. The evidence is the 60-seed study
  above (seeds `1000` to `1059`, `q = 2`). The 0.95 chi-square
  coverages of `2 / fs` for degrees of freedom `nu`, `2(K - q)`, and
  `nu - 2q` are `32/60`, `56/60`, and `56/60` at row 2 (`K = 3`),
  `55/60`, `55/60`, and `56/60` at row 12 (`K = 17`), and `59/60`,
  `56/60`, and `56/60` at row 40 (`K = 497`). Row 2 rejects the `nu`
  interval. No row separates the other two rules, so none is selected.
- That `vectorized_ltf_plan` optimizes a declared risk.

## Numerical checks

- `tests/integration/test_estimator_contract.py` locks the default-plan
  `Gxx`, `Gxy`, `nu`, and plan arrays for a seeded series at every
  detrend order, and checks the missing-sample policy and the overlap
  interval. `Gxx` and `Gxy` bytes include the Reinsch kernels.
  `tests/integration/test_gxx_plan_interval.py` checks the default
  `ltf` plan, both interval methods, both targets, and edge coverage.
- `tests/unit/test_direct_dft.py` compares both kernel families with
  `tests/direct_dft_oracle.py`. The absolute tolerance is
  `8 * L * eps * sum(|y_windowed|)` on the Fourier coefficient.
- `tests/unit/test_schedulers.py` includes `vectorized_ltf_plan` and the
  counted differences from `ltf_plan`.
- `tests/unit/test_plan_risk.py` checks that a flat one-sided `G` is
  recovered from the DFT sum at `order=-1` (Hann) and at `order=0`
  (Kaiser, 32 bins from 0 Hz). It checks the main-lobe level
  `G * (1 - L * |mean(t)|**2 / S2)` 2 bins from 0 Hz, and the `order=0`
  leakage against `compute_single_bin`.
  `tests/integration/test_response_scheduler.py` scores the
  constant-length search against `vectorized_ltf_plan` on the frozen
  Hann plan, and locks the three default-plan risks and sample counts.
- `tests/unit/test_debias.py` checks the flat design-matrix column, the
  white and pink coefficients, and the refusal of the 1–100 mHz band. It
  checks that `fit_measured_band` takes no spectrum callable, returns
  `fit_band`'s coefficients on a noiseless `gxx`, and refuses bad inputs
  and the 1–100 mHz band.
  `tests/integration/test_debiased_wosa.py` compares `fit_band` with
  `score_band` on those bands, on the half-bin tone, and on the bump,
  where the fit loses. It scores `fit_measured_band` on seeded white,
  pink, and bump series. The in-span coefficients must lie within 3
  standard deviations of the 100-seed scatter. On the bump the fit must
  lose on one seed and on all of seeds 0 to 99.
- `tests/unit/test_multitaper.py` checks the flat identity, the one-taper
  reduction to `_overlap_dof`, and the no-overlap variance. It checks that
  one Hann taper on one segment at `order=0` returns `Gxx`, on both kernel
  families and against `tests/direct_dft_oracle.py`, at the direct-DFT
  tolerance carried through `2 * |X|**2 / (fs * S2)`.
  `tests/integration/test_multitaper.py` scores the DPSS average against
  the Hann and the default Kaiser `score_band` on the white and pink
  bands, and against the Hann leakage on the half-bin case. It locks the
  default-plan sample errors on seed 20261212, the 50-seed means, the
  half-bin tone levels, and that `import speckit` leaves the module
  unloaded.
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
  lock pair and the refusal of three copies of one series. It checks that
  neither `speckit` nor `speckit.matrix` has a `residual_interval`.
  `tests/integration/test_miso_residual.py` checks an exact linear
  dependence and prints the difference from
  `MISO_numeric_optimal_spectral_analysis`.
- `tests/unit/test_whitening.py` checks the closed form, the diagonal,
  the channel swap, the NaN rows, and the refusal of three copies of one
  series. `tests/integration/test_whitening.py` prints the identity
  error on three independent channels.
- `tests/integration/residual_study.py` runs the 60-seed simulation once
  per session for the next three tests.
- `tests/integration/test_residual_bias.py` recomputes the 60-seed
  residual means. It asserts that `1` is rejected at row 2, that rows 12
  and 40 reject none, and that no row selects one of `1`, `1 - q / K`,
  and `1 - q / (nu / 2)`.
- `tests/integration/test_residual_variance.py` recomputes the 60-seed
  residual variances. It asserts that `2 / nu` is rejected at row 2,
  that rows 12 and 40 reject none, and that no row selects one of
  `2 / nu`, `(K - q) / K**2`, and `(nu / 2 - q) / (nu / 2)**2`.
- `tests/integration/test_residual_interval.py` recomputes the 60-seed
  residual coverages. It asserts that the `nu` interval is rejected at
  row 2, that rows 12 and 40 reject none, and that no row selects one of
  the `nu`, `2(K - q)`, and `nu - 2q` chi-square intervals.
- `tests/integration/test_grace_lri_floor.py` scores
  `notebooks/data.mat` on 1–3 Hz. The rectangular and Hann medians
  exceed the `HFT248D` median by more than 10, and Kaiser agrees with
  `HFT248D` within a factor of 2. The test is marked `slow` and skips
  when that file is absent.
- `tests/unit/test_shrinkage.py` checks 28 scaled identities, the
  refusal of a non-Hermitian block, and the rank-1 closed form.
  `tests/integration/test_shrinkage.py` checks that three copies of one
  series become acceptable to `whitening_matrix`.
- `tests/unit/test_partial_coherence.py` checks the identity, the
  fractions `3/25`, `17/42`, and `1764/259081`, the `alpha <= 0` rule,
  and that 20000 seeded 5-channel blocks stay in `[0, 1]`.
  `tests/integration/test_partial_coherence.py` checks the raw inverse
  against `coh`, the independent-channel means, and the QLP wins and
  losses against the raw inverse at true partial coherence 0, 0.09,
  and 0.64. On the notebook series it checks that the counts are
  `SpectrumResult.K`, the plan's start counts, and differ from `nu / 2`
  on every overlapped row, and that the notebook passes `result.K`.

## Key files

- `speckit/analysis.py` — `missing`, `n_replaced`, `gxx_interval`, `spectral_plan`
- `speckit/plan.py` — `SpectralPlan`
- `speckit/response.py` — `BinResponse`
- `speckit/core.py` — kernels, `_overlap_dof`, `segment_coefficients`
- `speckit/schedulers.py` — `ltf_plan`, `vectorized_ltf_plan`
- `speckit/plan_risk.py` — predicted row risk; not a scheduler name
- `speckit/debias.py` — `fit_band`, a model check that needs the true spectrum; not on `import speckit`
- `speckit/multitaper.py` — DPSS average on a fixed plan, as an expected risk and on measured segments; the public mean stays the Kaiser WOSA mean; not imported by `speckit`
- `speckit/robust.py` — median of Hann group means; the public spectrum stays the Kaiser WOSA mean; not on `import speckit`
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
