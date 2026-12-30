# Changelog

Notable changes to SpecKit. Versions follow semantic versioning. A change to
the numbers a seeded generator or estimator returns is a behavioral change
and gets at least a minor version bump.

## 1.2.0 — 2026-12-29

### Changed (behavioral)

- `SpectrumAnalyzer` defaults to `scheduler="ltf"`, the 2008 LTF
  recurrence. Pass `scheduler="vectorized_ltf"` to keep the 1.1.0
  logarithmic-grid plan. Explicit `vectorized_ltf` is unchanged.
- The Goertzel kernels use Reinsch recurrence. Seeded `Gxx` and `Gxy`
  bytes change. The NumPy fallback computes the same statistic and keeps
  its own byte prefixes.
- The NumPy direct-sum kernels form `exp(-i omega n)` from Dekker's
  error-free product of `omega` and `n`. A long segment no longer
  evaluates the exponential at a rounded angle `omega * n`. Seeded
  NumPy `Gxx` and `Gxy` bytes change.
- For `K > 1`, LTF starts are
  `q[k] = (2k(N-L)+K-1) // (2(K-1))`. Otherwise `q[0] = 0`.
- `SpectrumResult.gxx_interval(conf=0.95, *, method="plan",
  target="measured")` defaults to the plan law of the analysis taps.
  Bounds are on the measured mean. `method="overlap"` keeps the 1.1.0
  chi-square interval. `target="white"` divides either pair of bounds
  by the white gain `g`.

### Fixed

- SpecKit now installs and runs without Numba. Use `pip install 'speckit[accel]'`
  for acceleration. If Numba is missing or cannot load, planning still works,
  spectra and single bins use the NumPy kernels, and the same colored-noise
  filter runs in Python. Kernel errors still propagate.
- `get_sample` and `get_series` on `white_noise`, `red_noise`, `pink_noise`,
  and `alpha_noise` share one sample stream. A block read returns samples
  already held in the 4096-sample buffer before drawing the rest. Colored
  samples in that buffer stay as filtered. A scalar-only loop and a
  block-only read return the same samples as before. A mixed read used to
  skip to the next refill and then resume inside the buffer.

### Added

- `SpectrumAnalyzer.diagnose_plan()` predicts bandwidth, white-noise
  response, scatter, neighboring correlations and integer-delay gain.
  `design_spectrum()` compares plans against stated limits without reading
  the sample values. The plan format is unchanged.
- `diagnose_plan()` reports `window_half_width`, the first-null
  half-width of the plan window in bins, and `below_half_width` for rows
  whose fractional bin is below that width. The scheduler default stays
  `bmin = 1`.
- `speckit.experimental` provides a pilot model and a fixed-target window
  comparison. The [design guide](docs/reference/measurement-design.md)
  describes cases in which a pilot can give a worse recommendation.
- `speckit.numba_status()` reports whether the Numba kernels run. It
  returns `NumbaStatus(enabled, reason)`. `reason` is `None` when the
  kernels run. Otherwise it holds the Numba import error, or says that
  Numba was switched off in this process.
- `import speckit` succeeds when Matplotlib is missing. Estimates still
  run. `speckit.default_rc` then raises `ImportError`. With Matplotlib
  installed, the import still loads it, applies `default_rc`, and exports
  `default_rc`. Matplotlib remains a required dependency.
- `SpectrumResult.asd_dev` and `asd_emp_dev` give analytic and empirical
  one-sigma widths in the same units as the one-sided ASD. Both are `None`
  for cross-spectra. Empirical widths are `NaN` where fewer than two
  segments contributed. `to_dataframe()` includes both auto-spectrum
  columns. The ASD plot now reads `asd_dev` without changing the band.
- `speckit-mcp` serves `plan_spectrum`, `compute_spectrum`, `probe_bin`,
  and `read_spectrum` over stdio. Install it with `pip install 'speckit[mcp]'`
  on Python 3.10 or newer. Each tool returns a short summary of the
  one-sided spectrum. The samples and the spectrum stay in files, and the
  archive matches `speckit spectrum`. `Gxy` is `X * conj(Y)`.

## 1.1.0 — 2026-12-12

### Changed (behavioral)

- Non-finite input samples raise `ValueError` by default
  (`missing="raise"`). The message includes the count.
  `missing="zero"` is the 1.0.3 behavior: replace those samples with 0 and
  record the count on `SpectrumAnalyzer.n_replaced`. Bin outputs and the
  derived error properties are no longer passed through `numpy.nan_to_num`.
  On a finite series, `Gxx`, `Gxy`, `nu`, and the plan are unchanged.

### Added

- `speckit spectrum` reads a series and writes a one-sided archive
  (`f`, `Gxx`, `nu`, `L`, `K`, and a `meta` record with the plan SHA-256
  and the sample SHA-256). On a terminal it draws the frequency plan,
  then the one-sided spectrum on the same frequency axis. `--dry-run`
  draws the plan and prints its digest without calling the kernel.
  `--missing zero` is the 1.0.3 replacement of non-finite samples with 0.
- `fit_band` is a model check of three blurred power laws,
  `c0 + c1 / max(f, 0.2) + c2 / max(f, 0.2)**2`, on the rows of
  `vectorized_ltf_plan`. It takes the true one-sided spectrum as a
  function, because the target `predicted_means` and the weights
  `nu / (2 * mu**2)` both come from it. It is not an estimate from data
  and cannot be applied to a measured `Gxx`. On the 2–8 Hz pink case the
  independent-bin mean risk is `5.00e-4`, below the Hann WOSA mean's
  `1.29e-3`. That truth is in the span of the basis. A flat level plus a
  Gaussian bump at 5 Hz has 7.43 times the Hann WOSA risk. A band whose
  column-scaled basis Gram matrix has a condition number above
  `1 / sqrt(eps)` raises `ValueError`; below 0.2 Hz the last two shapes
  are constant. The variance treats the scored bins as independent.
  `compute_spectrum` is still its default Kaiser WOSA mean
  (`psll = 200`), and `vectorized_ltf_plan` is still the default
  scheduler.
- `speckit.debias.fit_measured_band` fits the same three blurred power
  laws to a measured Hann `Gxx`, with weights `nu / (2 * Gxx**2)` from
  that measurement. It does not take the true spectrum. On a 2–8 Hz flat
  level plus a Gaussian bump at 5 Hz, its band error is higher than the
  measured WOSA mean's on all of seeds 0 to 99 (ratio of means 2.11), so
  it is not on `import speckit`. See
  `docs/handoffs/20261212c_debias-from-data.md`.
- `speckit.multitaper.multitaper_band` averages three DPSS tapers
  (`NW = 2`, `M = 3`) on the measured segments of a plan, after the
  `segment_coefficients` detrend at `order=0`. On the default plan, over
  seeds 0 to 49, its mean band error is 1.047 times the Kaiser WOSA error
  on 8–64 Hz white noise and 1.009 times on 2–8 Hz pink noise, so it is
  not on `import speckit`. It does not claim Thomson's harmonic F test.
  See `docs/handoffs/20261212d_multitaper-on-samples.md`.
- `SpectralPlan` is an immutable copy of a scheduler dict plus the window,
  detrend order, resolved overlap, missing-sample policy, and the one-sided
  `X*conj(Y)` convention. `SpectrumAnalyzer.plan()` still returns the dict.
  `SpectrumAnalyzer.spectral_plan()` returns the object. `digest()` is
  SHA-256 of a documented little-endian layout. `report()` states boundary
  counts and does not edit the plan.
- `BinResponse` evaluates one bin's direct-DFT response. For `order=-1`
  its ENBW is `fs * S2 / S1**2`. For a detrend, the reported ENBW is the
  projected analysis tap.
- `compute_single_bin(..., storage="replicates")` keeps per-segment direct
  coefficients. The default remains `storage="summary"`.
- `SpectrumResult.gxx_interval(conf=0.95)` returns the pointwise chi-square
  bounds on the one-sided PSD. `nu` is the unrounded overlap-corrected
  degrees of freedom. The interval assumes a locally white Gaussian
  process, ignores the detrend, and is not a simultaneous band. See
  `docs/reference/spectral-contract.md`.
- `robust_level` is the median of means of 16 one-sided Hann replicates.
  `robust_band` returns that level and the Hann WOSA mean on the rows of
  a plan. Neither level is divided by `ln(2)`. On the seeded 8–64 Hz
  white series with 20 impulses of amplitude 50, the robust band error
  is `5.53e-7`, below the Hann WOSA error `5.80e-5`. On the same series
  without impulses the robust error is `6.22e-8`, 2.3 times the Hann
  WOSA error `2.68e-8`. `compute_spectrum` is still its default Kaiser
  WOSA mean (`psll = 200`). See
  `docs/handoffs/20261211c_robust-replicates.md`.
- `SpectrumResult.spectral_matrix` is the one-sided matrix
  `2 * mean(z_a * conj(z_b)) / (fs * S2)`, shape
  `(nf, n_chan, n_chan)`. One channel stores that call's `Gxx`. Two
  channels store that call's `Gxy` at `[j, 0, 1]`. More than two
  channels are passed as `(n_chan, n_time)` and share one plan.
  `G` is unchanged. See
  `docs/handoffs/20261211d_shared-spectral-matrix.md`.
- `residual_spectrum(spectral_matrix, K)` is the one-sided spectrum of
  the last channel after the linear prediction from the earlier channels
  is removed. It returns `max(real(d - conj(c) @ solve(A, c)), 0)` at each
  frequency. On two channels it is `GyyRx` to within `24 * eps * Gyy`.
  Rows with `K` at most the input count are NaN. A singular input block
  raises `ValueError`, with no pseudoinverse. On the seeded two-input
  series it agrees with `MISO_numeric_optimal_spectral_analysis` to
  `1.23e-13` relative. `speckit/systems.py` is unchanged. See
  `docs/handoffs/20261211e_miso-residual.md`.
- `whitening_matrix(spectral_matrix, K)` is the Hermitian
  positive-definite inverse square root of the one-sided spectral
  matrix, from `numpy.linalg.eigh`. On a row it accepts,
  `W @ G @ W` is the identity. That identity is dimensionless. It is
  not the one-sided level `2 / fs`. Rows with `K < n_chan` are NaN.
  A later row with `lambda_min < sqrt(eps) * trace` raises
  `ValueError`, with no pseudoinverse. On the seeded three-channel
  series the largest absolute entry of `W @ G @ W - I` is
  `2.443e-15`. `compute_spectrum` does not apply `W` to the series.
  See `docs/handoffs/20261211f_matrix-whitening.md`.
- `shrunk_matrix(spectral_matrix, K)` returns the one-sided matrix
  shrunk toward `(tr(S) / n_chan) I`, and the intensity `rho`. `rho`
  is the Hilbert-Schmidt plug-in
  `1 / (1 - K/n_chan + K * tr(S@S) / tr(S)**2)`, computed as
  `1 / (1 + K * excess)` with
  `excess = (n_chan * tr(S@S) - tr(S)**2) / (n_chan * tr(S)**2)`. A
  rounded `excess` in `[-4 * n_chan * eps, 0)` is set to 0, so every
  scaled identity returns `rho = 1`. It is not otherwise clipped. The
  plug-in is low: when the true matrix is a multiple of `I` the oracle
  intensity is 1, and the plug-in averages about 0.5.
  On three copies of the lock channel, row 2 has `rho = 1/3` and the
  shrunk `lambda_min / trace` is `1/9`. `whitening_matrix` raises on
  the raw block and accepts the shrunk block. Whitening is not edited.
  See `docs/handoffs/20261211h_spectral-shrinkage.md`.
- `partial_coherence(spectral_matrix, K)` returns the partial coherence
  of the QLP precision `alpha * inv(S) + beta * I`, and returns
  `alpha` and `beta` as computed. On a row with `alpha <= 0` the
  off-diagonal partial coherence is 0, so every value lies in `[0, 1]`.
  Rows with `K <= n_chan + 1` are NaN. A singular later row raises
  `ValueError`, with no pseudoinverse. On `[[2, 1], [1, 2]]` at
  `K = 10`, `alpha = 3/25` and the off-diagonal partial coherence is
  `1764/259081`. `alpha` and `beta` minimize the precision loss
  `tr((C_hat @ S - I)**2)`, so QLP shrinks every partial coherence
  toward 0. At true partial coherence 0.64 on 3 channels its summed
  squared error is about 2 to 3 times the raw inverse's for `K` from 10
  to 50. Ordinary `coh` is unchanged. `shrunk_matrix` is not called. See
  `docs/handoffs/20261211i_partial-coherence.md` and
  `docs/handoffs/20261211m_review-findings.md`.

### Changed

- `fit_band`, `DebiasFit`, `robust_level`, `robust_band`, and
  `RobustBand` left the package export. They are imported from
  `speckit.debias` and `speckit.robust`, and their numbers are
  unchanged. `fit_band` is a model check that needs the true one-sided
  spectrum. The robust level has 2.3 times the Hann WOSA error on clean
  white noise. The public estimator is the one-sided Kaiser WOSA mean of
  `compute_spectrum`, stated in `docs/reference/spectral-contract.md`.
  See `docs/handoffs/20261212_narrow-2.0-claim.md`.
- With Numba on, a Kaiser window computes every bin of the plan in one
  call, parallel across bins. Other windows still run bin by bin. The
  call returns the same `MXX`, `MYY`, `X * conj(Y)`, `M2`, `S1`, and
  `S2` as the per-bin loop. On the 1.0.3 lock series, `Gxx`, `Gxy`,
  and `nu` are unchanged.

### Fixed

- `missing="zero"` replaces non-finite samples in a copy. It previously
  overwrote the caller's array when that array was already C-contiguous
  float64, which 1.0.3 also did.

## 1.0.3 — 2026-10-24

### Changed (behavioral)

- `speckit.noise.alpha_noise` and `pink_noise` now meet their documented
  two-sided level, `S2(f) = f**-alpha`, 1.0 at 1 Hz. The scale now comes from
  the filter cascade's own transfer function instead of `1 / f_max**(alpha/2)`.
  The old output was high by up to 13% in PSD (about 6% in amplitude): about
  13% at `alpha = 1`, 10% at `alpha = 0.5` and `1.5`, and correct at
  `alpha = 2`. For a given seed, realizations change by that factor. The
  spectral shape is unchanged.
- Analytic and empirical errors divide by the overlap-corrected segment
  count `n_d = nu / 2`. `SpectrumResult.nu` is Percival & Walden (1993),
  eq. 292b, from the window and the actual segment starts. With no overlap,
  `nu = 2 * navg` and these errors are unchanged. With overlap the old
  errors, which divided by `navg`, were small: about 1.39× for a Hann window
  at 75% overlap, and about 1.06× for Kaiser `psll=200` at overlap 0.766.
  `plot(..., errors=True)` uses `Gxx_dev`, so those bars move with it.
  `Gxx`, `Gxy`, `navg`, and `M2` are unchanged. The affected properties are
  `Gxx_dev`, `Gyy_dev`, `Gxy_dev`, `Hxy_dev`, `coh_dev`, the `*_error`
  properties, `XY_emp_var`, `XY_emp_dev`, `Gxx_emp_dev`, and `Gxy_emp_dev`.
- `Hxy_rad_error` is `sqrt(|1 - coh|) / sqrt(coh * 2 * n_d)`, the same value
  as `Hxy_mag_error`. `Hxy_deg_error` is that value in degrees. The previous
  numerator was `arcsin(sqrt(|1 - coh|))`, high by about 11% at coherence 0.5
  and 24% at 0.2, before the overlap correction above.
- `GyySx` is the coherent residual, the same array as `GyyRx`:
  `max(1 - coh, 0) * Gyy`, which is `Gyy - |Gxy|**2 / Gxx`. The old expansion
  matched that residual only at zero CSD phase. On a delayed two-channel
  series the median ratio on mid-coherence bins was about 7.5.
  `SISO_optimal_spectral_analysis` returns `sqrt(GyySx)`, so that ASD changes
  with it. The MISO residuals already used this quantity. The floor at 0 also
  removes a roundoff-negative `GyyRx` on single-segment bins.

### Documentation

- `white_noise`: the docstring RMS is now `sqrt(psd * f_sample)`, matching
  the code. It previously read `sqrt(psd * f_sample / 2)`.
- `speckit.noise` and `compute_spectrum` now state the PSD conventions. Generators
  are two-sided, `compute_spectrum` is one-sided, and `Gxx = 2 * S2` for a
  real signal. Both include a round-trip example.

### Fixed

- The NumPy bin kernels correlate with `exp(-i ω n)`, the same Fourier sign
  as the Goertzel kernels. Auto-spectra already agreed. On the fallback path
  the cross-spectrum was conjugated: a 3-sample delay at 40 Hz read
  `+144.181°` instead of `-144.181°`. `compute` and `compute_single_bin` both
  follow `speckit.core._NUMBA_ENABLED`. With Numba left on, `Gxy` is unchanged.

### Packaging

- Required dependencies are NumPy, SciPy, Matplotlib, and Numba. pandas and
  py7zr are the `io` extra. `to_dataframe`, the DataFrame helpers, and `.7z`
  loading import them when called and name that extra if they are missing.
  `python-control` is no longer required; `cf_db` is `20 * log10`, the same
  conversion. `tqdm` is not required.
  `MISO_analytic_optimal_spectral_analysis` calls the numeric solver. SymPy
  is not imported, and the residual matches the previous solver.
- Flat-top window samples are unchanged and are released under the project
  BSD-3-Clause license. The coefficients are the published values from
  Heinzel, Rüdiger, and Schilling (2002). `lagrange_taps` and `timeshift`
  keep the 2022 Caltech and AEI copyright and stay available from
  `speckit.dsp`. See `NOTICE`.

## 1.0.2

Last release before this changelog was started.
