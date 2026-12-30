<p align="center">
  <img src="docs/images/logo.png" alt="SpecKit" width="200"/>
</p>

<h1 align="center">SpecKit</h1>
<p align="center">A Python toolkit for dynamic-resolution spectral analysis</p>
<p align="center">
  <a href="https://pypi.org/project/speckit/"><img src="https://img.shields.io/pypi/v/speckit" alt="PyPI"></a>
  <a href="https://anaconda.org/conda-forge/speckit"><img src="https://img.shields.io/conda/vn/conda-forge/speckit" alt="conda-forge"></a>
  <a href="https://github.com/mdovale/SpecKit/actions/workflows/tests.yml"><img src="https://github.com/mdovale/SpecKit/actions/workflows/tests.yml/badge.svg" alt="tests"></a>
  <a href="https://mdovale.github.io/SpecKit/"><img src="https://github.com/mdovale/SpecKit/actions/workflows/docs.yml/badge.svg" alt="docs"></a>
</p>

<!-- # SpecKit: Python library for dynamic-resolution spectral analysis -->
[Miguel Dovale](https://orcid.org/0000-0002-6300-5226)  
[Gerhard Heinzel](https://orcid.org/0000-0003-1661-7868)

**SpecKit** is a high-performance Python toolkit for advanced spectral analysis, designed for scientists and engineers who require high-fidelity, high-dynamic-range spectral estimates.

SpecKit varies the segment length with frequency. Long segments give
fine Fourier spacing at low frequencies. At high frequencies shorter
segments leave more periodograms to average. The default logarithmic
schedule is a compromise between these two aims.

### Choosing a measurement

What if you need 0.5 Hz spacing and 10% relative PSD scatter near 20 Hz?
With 4096 samples at 200 Hz and the default overlap, that spacing requires
at least 400 samples per segment. At most 40 segments fit. Even if they
were independent, their nominal relative scatter would be 15.8%.

```python
import speckit as sk

design = sk.design_spectrum(
    N=4096, fs=200.0, band=(18.0, 22.0),
    max_spacing=0.5, max_relative_psd_std=0.10,
    candidates=[{"Lmin": 400, "Kdes": 400}], try_N=16384,
)
print(design.reasons)
print("Longer record meets both limits:", design.extra_verified)
```

The longer record meets both limits with these settings. It gives 172
overlapping segments of 400 samples and about 8.1% relative scatter in
the white Gaussian model. Requesting 400 segments does not guarantee 400.

For existing data, `sk.SpectrumAnalyzer(x, fs).diagnose_plan(adjacent=True)`
reports the bandwidth, white-noise response, scatter and correlation
between neighboring estimates. The exact scatter and correlations assume
real Gaussian white noise. They do not bound leakage from spectral lines.

The [design guide](docs/reference/measurement-design.md) and
[worked notebook](notebooks/1.19_measurement-design.ipynb) cover the five
controls and the separate **experimental** pilot-based comparison.
`diagnose_plan()` also reports the window first-null half-width. The
scheduler default `bmin` stays 1.

---

## Key Features

- **Logarithmic Frequency Scheduling**  
  Records the frequencies, segment lengths and starts actually used.

- **High-Performance Engine**  
  Leverages [`numba`](https://numba.pydata.org/) for JIT-compiling and parallelizing performance-critical code. Provides pure NumPy fallbacks for full portability.

- **Comprehensive Spectral Quantities**  
  Calculates a full suite of auto-spectral and cross-spectral estimates, including:  
    - Power Spectral Density (PSD) and Amplitude Spectral Density (ASD)  
    - Cross Spectral Density (CSD)  
    - Transfer Functions and Coherence  
    - Conditioned spectra for MISO/SISO systems  

- **Rigorous Error Analysis**  
  Provides analytically derived **standard deviations** and **normalized random errors** for all key estimates, following Bendat & Piersol.  
  Additionally, SpecKit computes **empirical errors** directly from segment scatter using Welford-style accumulation (see below).

- **Advanced DSP Utilities**  
  Includes tools for:  
  - Multi-file data loading/resampling  
  - High-order Lagrange interpolation for fractional time shifting  
  - Optimal linear combination for noise subtraction  
  - Specialized flat-top windows with known Equivalent Noise Bandwidth (ENBW)

- **High-Quality Noise Generation**  
  Ultra-fast, numerically stable generators for white, red (Brownian), pink, and general 1/f^α colored noise.

- **Publication-Ready Plotting**  
  Built-in, user-friendly plotting interface for creating clear and professional figures.

---

## Installation

Install from PyPI:

```bash
pip install speckit
```

SpecKit uses Numba if it loads and NumPy otherwise. Call
`speckit.numba_status()` to see which path is active. To install Numba with
SpecKit:

```bash
pip install 'speckit[accel]'
```

Or from conda-forge:

```bash
conda install -c conda-forge speckit
```

Documentation: <https://mdovale.github.io/SpecKit/>.

For development:

```bash
git clone https://github.com/mdovale/speckit.git
cd speckit
pip install -e '.[dev,accel]'
```

---

## Quickstart

`speckit.compute_spectrum(x, fs, win="hann", olap=0.5, order=0)` estimates
a one-sided spectrum in one call. Use `SpectrumAnalyzer` directly to
inspect the plan behind that estimate. This example prints the plan
digest and the row nearest 10 mHz.

```python
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import welch

from speckit import SpectrumAnalyzer
from speckit.noise import white_noise

fs = 2.0
n = 10**6
x = white_noise(f_sample=fs, psd=1.0 / fs, seed=0).get_series(n)

analyzer = SpectrumAnalyzer(x, fs=fs, win="hann", olap=0.5, order=0)
plan = analyzer.spectral_plan()
row = np.argmin(np.abs(plan.f - 0.01))
print(plan.digest())
print(f"{plan.f[row]:.6g} Hz, {plan.L[row]} samples, {plan.K[row]} segments")
result = analyzer.compute()

# Welch uses one fixed length, with the same symmetric Hann and mean removal.
nperseg = n // 8
f_welch, psd_welch = welch(
    x, fs, window=np.hanning(nperseg), noverlap=nperseg // 2,
    detrend="constant", scaling="density", return_onesided=True,
)

interior = (f_welch > 0) & (f_welch < fs / 2)
fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
ax.loglog(
    f_welch[interior], np.sqrt(psd_welch[interior]),
    label="Welch", color="tomato", alpha=0.7,
)
result.plot(
    which="asd", errors=True, sigma=3, ax=ax, label="SpecKit", color="royalblue"
)
ax.set_xlabel("Frequency (Hz)")
ax.set_ylabel(r"ASD (units / $\sqrt{\rm Hz}$)")
ax.legend()
ax.grid(True, which="both", linestyle="--", linewidth=0.5)
plt.show()
```

`white_noise` takes a two-sided `psd`. Away from the endpoints, the
nominal one-sided level is `2 * psd`. In this example `fs = 2` and
`psd = 1/fs`, so `2 * psd = 2/fs = 1`. The curve is the amplitude
spectral density, `sqrt(Gxx)`, the square root of that level, which is
also 1. The estimates vary about that value, and mean removal can
suppress the lowest bins. The log plot keeps `0 < f < fs/2`.

`plan.digest()` identifies the [plan](docs/reference/spectral-contract.md#plan-hash-and-one-bins-response),
not the samples, custom-window code, or the floating-point environment.
Keep the input, software versions, and any custom functions with the plan.

![Amplitude spectral density of white noise. Welch holds one resolution. SpecKit refines the low frequencies and averages the high frequencies. The band is the analytic ±3σ.](docs/images/example.png)

---

## Command line

`speckit spectrum` reads a series and writes the one-sided spectrum.
The terminal shows two blocks on one frequency axis. The first block is
the plan: segment length `L`, and `K`, the number of segments averaged.
The second block is the one-sided amplitude spectral density,
`sqrt(Gxx)`. The archive stores the one-sided `Gxx`, and its arrays
match `compute_spectrum`.

```text
speckit spectrum series.npy --fs 10 --out spectrum.npz
```

This is the picture for `white_noise(f_sample=10, psd=4, seed=0)` with
`2**16` samples, at a width of 80 columns. The generator `psd` is
two-sided. The curve on screen is one-sided.

```text
plan: L = segment length in samples, K = segments averaged
   65536 |⠉⠉⠉⠉⠉⠉⠒⠒⠒⠒⠒⠒⠢⠤⠤⠤⠤⣀⣀⣀⣀                                                 
   10000 |                     ⠉⠉⠉⠉⠑⠒⠒⠒⠒⠢⠤⠤⠤⠤⣀⣀⣀⣀⡀                              
         |                                       ⠈⠉⠉⠉⠉⠓⠒⠒⠢⠤⢤⣀⣀⡀        ⣀⣀⣠⠤⠴⠒⠒ K
    1000 |                                                    ⣉⣉⡷⠶⠶⠶⠶⣍⣉⡁
     100 |                                        ⣀⣀⣀⣀⡠⠤⠤⠔⠒⠚⠉⠉         ⠈⠉⠙⠒⠒⠤⠤ L
         |                       ⢀⣀⣀⣀⠤⠤⠤⠤⠖⠒⠒⠒⠊⠉⠉⠉⠉                              
      10 |           ⣀⣀⣀⠤⠤⠤⠒⠒⠒⠊⠉⠉⠁                                              
       1 |⣀⣀⣀⣀⣀⡠⠔⠒⠊⠉⠉                                                           
         +--------------------------------------------------------------------  
                    0.001           0.01           0.1             1          Hz
nf=255  f=[0.000152588, 4.91313] Hz  L=[97, 65536]  K median=203
K=1 bins=2  L at bound=2  overlap=[0, 0.772287]
window=kaiser psll=200  order=0  missing=raise  scheduler=ltf
work=67811871 segment-samples  threads=30
plan sha256=3790fc4bc09c35da7a89485162b807fcaa9722df5ae92b70391e1d778293f395
one-sided ASD = sqrt(Gxx), in input units per sqrt(Hz)
    7.73 |                                                                      
         |                                                                      
         |                                                                      
         |                   ⡠⠴⣀                                                
         |               ⡰⠉⠉⠉   ⠉⡆    ⣠  ⢀⠖⢆ ⣤⣀⢀   ⡔⡄ ⢀   ⢀     ⡀
         |              ⡰⠁       ⠘⡄⢀⠎⠉ ⠣⠊⠋  ⠉ ⠈⠋⣇⠦⣴⠁⠳⠼⠛⠻⠾⡖⠏⡞⠹⠒⠛⠞⠉⠣⠛⠙⠉⠓⠛⠛⠒⠚⠛⠚⠛⠋
         |             ⡰⠁         ⠈⠉            ⠈                               
         |      ⢀⠤⠤⠤⠤⠒⠊⠁                                                        
         |⠤⠤⠤⠤⠤⠊⠁                                                               
         |                                                                      
       1 |                                                                      
   0.773 |                                                                      
         +--------------------------------------------------------------------  
                    0.001           0.01           0.1             1          Hz
elapsed=0.08 s
saved=spectrum.npz
```

The plan is drawn before the estimate returns. At the first bins `K`
is 1, so the ASD there moves farther from the white level than it does
where hundreds of segments are averaged. `--dry-run` draws the plan and
prints its SHA-256 digest without calling the kernel. The first run on
a machine compiles the kernels. `--missing zero` replaces non-finite
samples with 0, which is the 1.0.3 behavior. The default is to refuse
them.

### MCP server

`speckit-mcp` is a local server for the same estimator. The process
stays up, so the kernels stay compiled. Each tool returns a short
summary. The spectrum stays in the `.npz` file.

```text
pip install 'speckit[mcp]'
speckit-mcp
```

The tools are `plan_spectrum`, `compute_spectrum`, `probe_bin`, and
`read_spectrum`. Densities are one-sided. `Gxy` is `X * conj(Y)`.
The `mcp` package needs Python 3.10 or newer. The tool arguments and
the archive are in `docs/reference/mcp.md`.

---

## API Overview

### Top-level entry point
- **`speckit.compute_spectrum(data, fs, **kwargs)`**  
  Configures, plans, and executes a spectral analysis in one line.

### Core classes
- **`SpectrumAnalyzer`**  
  Configuration + computation object.  
  Methods:
  - `.plan()` → returns frequency/segmentation plan.
  - `.compute()` → full spectrum analysis.
  - `.compute_single_bin(freq, fres or L)` → analyze a single frequency bin.

- **`SpectrumResult`**  
  Immutable container with all results and helper methods.  
  Attributes are lazily computed and cached on demand:
  - `psd`, `asd`, `csd`, `tf`, `coh`, `ENBW`, …
  - Errors: `asd_dev`, `Gxx_dev`, `Hxy_dev`, `coh_error`, …
  - Empirical errors: `asd_emp_dev`, `XY_emp_dev`, `Gxy_emp_dev`, …
  - Utilities: `.plot()`, `.to_dataframe()`, `.get_rms()`, `.get_measurement()`.
  - Interval: `.gxx_interval()` defaults to the plan law on the measured
    mean. `method="overlap"` keeps the 1.1.0 chi-square bounds.

---

## Performance Strategies

SpecKit is designed for datasets with millions of samples. Performance comes from:

1. **Numba JIT Kernels**  
   - Core bin-by-bin statistics are computed with hand-optimized Goertzel recurrences.
   - With the default Kaiser window, one Numba call computes every bin of the plan, parallel across bins with `numba.prange`. Other windows run bin by bin, parallel across segments.

2. **Selective Detrending**  
   - Order = `-1`: windowing only. 
   - Order = `0`: mean removal.
   - Order = `1,2`: polynomial detrend via orthonormal basis (`_build_Q`).
   - The detrend mode changes which JIT kernel is dispatched.

3. **Window/Polynomial Caching**  
   - Expensive objects like windows and polynomial bases are cached per segment length.

4. **Fallback to NumPy**  
   - If Numba is missing or cannot load, the per-bin NumPy kernels run.
   - The colored-noise cascade is the same loop, compiled when Numba loads.

5. **Single-Bin Evaluation**  
   - `.compute_single_bin()` avoids planning full spectra and is highly efficient for probing specific frequencies.

---

## Error Analysis and Welford’s Algorithm

### ASD uncertainty
For a single signal, `result.asd_dev` gives the analytic one-sigma width
used by `result.plot("asd", errors=True)`. `result.asd_emp_dev` uses the
measured scatter between segments. Both have the same units as `result.asd`
(for example V/√Hz), not the units of the PSD (V²/Hz).

With only one segment, the empirical width is `NaN`, not zero. Both
widths are `None` for cross-spectra. These are first-order estimates,
not confidence intervals. See [spectrum estimation](docs/reference/spectrum-estimation.md)
for the propagation formula.

### Textbook formulas
SpecKit implements Bendat & Piersol-style analytic formulas:
- Standard deviations of PSD, CSD, and coherence estimates scale as `1/√n_d`, where `n_d = ν/2` is the equivalent number of independent averages.
- `ν` (`SpectrumResult.nu`) is the per-bin equivalent degrees of freedom from the window's overlap correlation at the actual segment starts (Percival & Walden 1993, p. 292). Without overlap `ν = 2K`. At 75% Hann overlap `ν ≈ 1.04 K`, so `Gxx_dev = Gxx·√(2/ν)` is about 1.39× the independent-segment value.
- Coherence errors scale with `(1 - γ²) / √n_d`. The transfer-function phase error `Hxy_rad_error` is `√(1 - γ²) / (|γ| √(2 n_d))` radians.

### Empirical scatter (M2)
In addition, the JIT kernels compute:
- **`MXX`, `MYY`**: mean segment powers.
- **`M2`**: mean squared deviation of per-segment cross-spectra about the mean.

This is essentially Welford’s algorithm for streaming variance, adapted to complex quantities.  

From `M2`, SpecKit derives:
- **`XY_emp_var`**: variance of the averaged cross-spectrum, `M2 / n_d` (the overlap correction above, so not `M2 / K`).
- **`XY_emp_dev`**: empirical standard deviation.
- **`Gxx_emp_dev`**, **`Gxy_emp_dev`**: empirical deviations mapped into spectral density units.

These provide **non-parametric uncertainty estimates**, complementing the analytic formulas. They are particularly useful when:
- The Gaussian assumptions of textbook theory may not hold.
- One wants to validate that statistical convergence is as expected.

`M2` measures the per-segment scatter directly. Turning it into the error of the average still needs the overlap correlation, so the empirical errors use the same `n_d = ν/2` as the analytic ones.

### Why both?  
- **Analytic errors** are fast, interpretable, and match the literature.  
- **Empirical errors** reflect actual scatter in the data.  
Together, they provide a complete picture of uncertainty.

---

## References and Acknowledgements

1. **General Spectral Analysis and Uncertainty**  
   - Bendat, Piersol. *Random Data: Analysis and Measurement Procedures*. John Wiley & Sons.  
   - Bendat, Piersol. *Engineering Applications of Correlation and Spectral Analysis*. John Wiley & Sons.  

2. **Logarithmic Frequency Scheduling**
   - Tröbs, M., Heinzel, G. *Improved spectrum estimation from digitized time series on a logarithmic frequency axis*. [doi:10.1016/j.measurement.2005.10.010](https://doi.org/10.1016/j.measurement.2005.10.010)
   - Heinzel, G., Rüdiger, A., & Schilling, R. (2002). *Spectrum and spectral density estimation by the Discrete Fourier transform (DFT), including a comprehensive list of window functions and some new flat-top windows*. Max-Planck-Institut für Gravitationsphysik.  
   - Basis for SpecKit’s `schedulers.lpsd_plan` and `schedulers.ltf_plan`, inspired by algorithms developed for LISA Pathfinder data analysis.

3. **Colored Noise Generation**  
   - Plaszczynski, S. (2007). *Generating long streams of 1/f^α noise*. Fluctuation and Noise Letters. [doi:10.1142/S0219477507003635](https://doi.org/10.1142/S0219477507003635)  
   - Provides the stable cascade-of-filters method used in SpecKit.
   - Numba-optimized version of original code by [Jan Waldmann](https://github.com/janwaldmann/pyplnoise)

4. **High-order Lagrange Interpolation**
   - [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.8429119.svg)](https://doi.org/10.5281/zenodo.8429119)
   - `lagrange.timeshift` and `lagrange.lagrange_taps` are adapted from the PyTDI project and re-exported as `dsp.timeshift` and `dsp.lagrange_taps`.
   - Credit to: [Staab, Martin](https://orcid.org/0000-0001-5036-6586), [Bayle, Jean-Baptiste](https://orcid.org/0000-0001-7629-6555), [Hartwig, Olaf](https://orcid.org/0000-0003-2670-3815). Copyright 2022, California Institute of Technology and the Max Planck Institute for Gravitational Physics. See NOTICE.

---

## License

BSD 3-Clause License. See LICENSE. Third-party copyrights are listed in NOTICE.

---

## Contributing

Contributions are welcome!  
Please open issues or PRs for bug reports, feature requests, or ideas.
