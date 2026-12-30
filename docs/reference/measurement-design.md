# Measurement design

A spectral measurement is a record length, a sampling rate, and a set of
analyzer settings. This note shows how to read the plan those settings
produce, how to search a finite set of settings against stated limits, and
how a separate pilot record can rank the same settings at fixed frequencies.

## Goal

Given `N`, `fs`, and a frequency band, report which planned frequencies meet
the requested spacing, bandwidth, white-noise scatter, delay response, and
work. Return settings that rebuild the chosen plan, or list the limits that
failed. With an independent pilot, rank feasible plans at the same physical
targets and check the choice on a hold-out record.

## Scope

In:

- `SpectrumAnalyzer.diagnose_plan` and `PlanDiagnostics`
- `design_spectrum` and the `DesignResult` it returns
- `speckit.experimental.fit_pilot` and `select_plan`

Out: changing the default estimator. `compute_spectrum` uses
`ltf_plan`, Kaiser `psll = 200`, `Jdes = 500`, `Kdes = 100`,
`bmin = 1`, `Lmin = 1`, `order = 0`, and `olap = "default"`. Pass
`scheduler="vectorized_ltf"` to keep the 1.1.0 logarithmic-grid plan.
Pilot selection is imported from `speckit.experimental`.

The three layers use different inputs.

1. Plan diagnostics read the window, the detrend, and the integer starts.
   They ignore the sample amplitudes.
2. Requirement search builds analyzer settings, diagnoses each plan, and
   keeps the feasible plan with the smallest `sum(K L)`.
3. Pilot selection scores those same candidates at fixed physical
   frequencies. The continuum and the line list come from one pilot record.
   A second record is the hold-out check.

## Behavior and conventions

Densities are one-sided, matching `compute_spectrum`. A cross-spectrum is
`X * conj(Y)`. Noise-generator `psd` arguments remain two-sided.

`Jdes` is the target number of frequencies. `Kdes` is the target number of
segments to average. The scheduler treats both as controls. The plan length
`nf` is whatever the recurrence produces.
[frequency-scheduling.md](frequency-scheduling.md) owns that recurrence.

`bmin` is the smallest fractional bin the LTF schedulers aim for. The first
frequency is `bmin * fs / N`. `lpsd_plan` ignores the caller's `bmin` and
`Lmin` and uses `1`. `Lmin` is the shortest allowed segment, in samples.
Raising `Lmin` lengthens the high-frequency segments and therefore reduces
the Fourier spacing `r = fs / L`.

The default window is Kaiser. `psll` is the peak sidelobe level in
decibels and is required for Kaiser. `olap = "default"` then uses
`kaiser_rov(kaiser_alpha(psll))`, about `0.7658` at `psll = 200`. Hann uses
overlap `0.5` when `olap = "default"`. [windows.md](windows.md) owns the
window samples and the overlap tables.

`diagnose_plan` builds one analysis tap per reported row. The tap is the
window after the chosen detrend, aimed at that row's frequency. For a tap
`a` and raw window energy `S2 = sum(w²)`, the expected white level after
the detrend, divided by the interior one-sided white level, is

```
white_gain = ||a||² / S2
```

With `order = -1` the tap is the windowed complex exponential, and
`white_gain` is 1. With `order = 0` the mean is removed first. On
`N = 4096`, `fs = 200`, `Jdes = 64`, `Kdes = 40`, the first default row is
`0.048828125` Hz and `white_gain` is `0.76124`. Mid-band rows stay at 1.

For real Gaussian white noise the covariance of two segment powers, divided
by the squared sample variance, is `|aᴴ b|² + |aᵀ b|²`. Both taps sit at
their integer starts. The relative variance of the averaged one-sided PSD
sums that quantity over every start pair, including each segment with
itself, then divides by `K² ||a||⁴`. `relative_psd_std` is the square root
of that relative variance. The second term grows near DC and Nyquist.
`nominal_relative_psd_std = sqrt(2 / nu)` is the overlap model that drops
the second term and the detrend. Both numbers describe real Gaussian white
noise. A coverage interval and a colored-noise variance are separate
calculations.

`adjacent=True` fills `adjacent_correlation` for each neighboring pair.
`PlanDiagnostics.report()` then returns `adjacent_covariance`, the
neighboring covariance in units of the squared interior white level.

`max_delay` is in seconds. Its product with `fs` must be an integer
number of samples. `delay_gain` is the
magnitude of the expected delayed cross-spectrum divided by the expected
same-channel power at that one lag.

`window_half_width` is the limiting first-null half-width of the plan
window, in bins, from `utils.window_half_width`. A row with fractional
bin `b` below that width has a main lobe that reaches 0 Hz.
`below_half_width` marks those rows. The scheduler default stays
`bmin = 1`. On `N = 4096`, `fs = 200`, and the default Kaiser window,
the half-width is `8.147489` bins and 14 of 146 rows fall below it.

Work is `sum(K L)` on the reported rows. Diagnostic arithmetic is extra
cost beyond that sum.

`design_spectrum` requires `band`. It never takes a data array. Each
candidate is a `SpectrumAnalyzer` keyword dict. The recommended candidate
is the feasible plan with the smallest work. Ties break on a deterministic
settings key. That ranking covers only the candidate set that was scored.

When `candidates` is omitted, the generator stays bounded at 48 settings.
It uses only the requested `windows`, keeps `order = 0`, and, when Kaiser
is listed, tries `psll` values 150, 200, and 250. It may raise `bmin` to 4
or 8 when those starts still reach the band, and it may raise `Lmin`,
`Jdes`, `Kdes`, or overlap from the requested limits. Generated candidates
keep `scheduler = "vectorized_ltf"`.

For fractional spacing `c`, the ideal logarithmic grid suggests starting
with `Jdes = ceil(log(N/2) / log1p(c))`. For relative PSD scatter `eps`,
`ceil(1/eps**2)` independent averages are needed in the overlap model.
Use this as a seed for `Kdes`, then check the actual effective count
`nu/2`. Neither initial guess is a guarantee. For a weak line next to
a stronger one compare the window response at their separation, not
just the Fourier spacing. Holding overlap fixed isolates the change
in window; recheck precision after changing overlap.

The search accepts `N` up to 10,000,000, `Jdes` up to 5,000 and `Kdes`
up to 10,000. It rejects `force_target_nf=True` and resolved overlaps
of 99% or more. These are search limits, not limits of the estimator.
The number of stored starts can still be large, especially with high
overlap. `max_work` limits eligible estimates, not search memory.

A candidate is feasible only when every requested limit holds on the
reported band. The named failures include `low_end_reach`, `missing_band`,
`low_edge`, `high_edge`, `max_spacing`, `relative_spacing`, `max_enbw`,
`max_relative_psd_std`, `max_white_bias`, `max_delay_attenuation`,
`max_adjacent_correlation`, and `max_work`. An empty band is a failure.
A failed finite search is reported as a failed search. `try_N` rebuilds
the same search on a longer record and stores whether that longer search
found a feasible candidate.

`select_plan` scores every candidate at the same physical targets. The
estimate at a target is the nearest reported row. The offset
`reported - target` is stored. A candidate is selectable only when it is
design-feasible and every target lies within one local Fourier spacing of
a reported row. Oracle mode takes a known continuum and optional lines.
Pilot mode takes a `PilotModel`. Provide exactly one of those two sources.

Relative risk at a target is `((mean - truth)² + variance) / truth²`.
`mean` is the predicted continuum plus line leakage. `truth` is the
continuum at the physical target. Variance uses the white
`relative_psd_std` applied to the predicted continuum.

## Algorithm

On `N = 4096` and `fs = 200`, the default plan row nearest 20 Hz sits at
`20.0018` Hz with `L = 332`, `K = 49`, and `nu` rounding to `88.50`.
Fourier spacing there is `200 / 332 ≈ 0.602` Hz. Relative PSD scatter is
about `0.150`.

A 0.5 Hz spacing limit needs `L >= 400`. At the default Kaiser overlap
that length yields `K = 40` and `nu ≈ 72.41`. A 10% relative standard
deviation needs `sqrt(2 / nu) <= 0.10`, so `nu >= 200`, which is 100
effective averages in the overlap model. On this record the two limits
conflict: the plans that reach 0.5 Hz still have relative scatter at least
`0.166`. `design_spectrum` reports that conflict and leaves
`recommended` as `None`.

```python
import numpy as np
from speckit import SpectrumAnalyzer, design_spectrum

N, fs = 4096, 200.0
analyzer = SpectrumAnalyzer(np.zeros(N), fs)
report = analyzer.diagnose_plan(adjacent=True, max_delay=4.0 / fs)
index = int(np.argmin(np.abs(report.plan.f - 20.0)))
print(int(report.plan.L[index]), int(report.plan.K[index]), round(report.nu[index], 2))
print(report.plan.digest())
print(report.report()["work"], report.white_gain[index])

failed = design_spectrum(
    N=N,
    fs=fs,
    band=(18.0, 22.0),
    max_spacing=0.5,
    max_relative_psd_std=0.10,
)
print(failed.recommended)
print(failed.reasons)
```

A milder pair of limits on 10 Hz to 40 Hz is feasible on the same record.
The generated search with `max_spacing = 2` Hz and
`max_relative_psd_std = 0.25` returns a Hann plan at `bmin = 8` and
`sum(K L) = 262726`. Replaying `SpectrumAnalyzer(data, fs, **settings)`
rebuilds the same plan digest.

Controlled comparisons pass an explicit candidate list. Each dict is one
setting of window, `psll`, overlap, `Jdes`, `Kdes`, `bmin`, and `Lmin`.
The search then ranks only those dicts.

```python
default = {
    "olap": "default",
    "bmin": 1.0,
    "Lmin": 1,
    "Jdes": 500,
    "Kdes": 100,
    "order": 0,
    "psll": 200.0,
    "win": "kaiser",
    "scheduler": "vectorized_ltf",
}
compared = design_spectrum(
    N=4096,
    fs=200.0,
    band=(10.0, 40.0),
    max_spacing=1.0,
    max_relative_psd_std=0.20,
    candidates=[
        default,
        dict(default, win="hann", psll=None),
        dict(default, Lmin=200, Kdes=200),
        dict(default, olap=0.5),
    ],
)
print(compared.recommended.settings["Lmin"], compared.recommended.digest)
```

On that list the recommended plan is Kaiser with `Lmin = 200` and
`Kdes = 200`. Hann and overlap `0.5` miss `max_spacing`.

Pilot selection uses a separate record from the hold-out check.
`fit_pilot` estimates a one-sided continuum and a heuristic line list.
`select_plan` then ranks the design candidates. Warnings restate that the
white scatter is the real-Gaussian white value, that a line makes the bin
noncentral, and that pilot lines are heuristic periodogram peaks. A block
level ratio above 2 adds a descriptive nonstationarity flag.
`sensitivity.agreement` is the fraction of pilot blocks that keep the
full-pilot winner.

The hold-out record is a second draw. Fit and selection read only the
pilot. `compute_spectrum` on the hold-out uses the recommended settings
and must rebuild the same digest.

```python
from speckit.experimental import fit_pilot, select_plan

rng = np.random.default_rng(2026122819)
pilot = fit_pilot(rng.standard_normal(4096), 200.0)
hold = rng.standard_normal(4096)
design = design_spectrum(
    N=4096,
    fs=200.0,
    band=(8.0, 40.0),
    candidates=[
        dict(default, Jdes=64, Kdes=40),
        dict(default, Jdes=64, Kdes=40, win="hann", psll=None, olap=0.5),
    ],
)
choice = select_plan(design, (12.0, 20.0, 28.0), pilot=pilot)
replay = SpectrumAnalyzer(hold, 200.0, **choice.recommended.settings)
print(replay.spectral_plan().digest() == choice.recommended.digest)
print(choice.warnings)
```

## Numerical checks

`tests/unit/test_diagnostics.py` locks the default 20 Hz row at `L = 332`,
`K = 49`, and `nu` within `0.005` of `88.50`. It also checks `white_gain`,
`relative_psd_std`, and neighboring correlation against placed-tap sums.

`tests/unit/test_design.py` locks the 20 Hz spacing and scatter conflict,
digest replay of a feasible recommendation, and the failed-search wording
that names the finite candidate set.

`tests/unit/test_experimental.py` locks nearest-row offsets, oracle line
leakage, and the absence of `select_plan` from `import speckit`.

`tests/integration/test_measurement_design.py` imports the public names,
reads `PlanDiagnostics.report()`, replays a recommended digest, scores a
pilot against a hold-out record, and checks that default
`compute_spectrum` still builds the same plan.
`tests/integration/test_gxx_plan_interval.py` checks that the default
plan matches `ltf_plan` and that `diagnose_plan` reports the Kaiser
half-width `8.147489` with `bmin = 1`.

`notebooks/1.19_measurement-design.ipynb` runs the same three layers on
`N = 4096`, `fs = 200`, with seed `2026122819`.

## Key files

- `speckit/diagnostics.py` — `diagnose_plan`, `PlanDiagnostics`
- `speckit/analysis.py` — `SpectrumAnalyzer.diagnose_plan`
- `speckit/design.py` — `design_spectrum`, `DesignResult`
- `speckit/experimental.py` — `fit_pilot`, `select_plan`
- `speckit/_pilot.py` — pilot continuum, lines, and block spectra
- `tests/unit/test_diagnostics.py`, `tests/unit/test_design.py`,
  `tests/unit/test_experimental.py`, `tests/unit/test_pilot.py`
- `tests/integration/test_measurement_design.py`
- `notebooks/1.19_measurement-design.ipynb`

## Related docs

- [frequency-scheduling.md](frequency-scheduling.md)
- [windows.md](windows.md)
- [spectrum-estimation.md](spectrum-estimation.md)
- [spectral-contract.md](spectral-contract.md)
- `docs/handoffs/20261228_measurement-design.md`
- `notebooks/1.6_bin-response.ipynb`, `notebooks/1.7_plan-risk.ipynb`

## Known limitations

`relative_psd_std` and neighboring covariance assume real Gaussian white
noise. Coverage intervals for a colored spectrum need a separate
calculation.

`delay_gain` is the gain at one lag. The worst gain on `[0, max_delay]`
can be smaller.

The generated candidate list is finite. A missing recommendation means
this search found no feasible plan.

Pilot lines are heuristic periodogram peaks. They occur even on Gaussian
white noise with no injected lines. A narrow resonance can look like a
line. A strong low-frequency tone can leak into the Hann pilot continuum
even when the line list contains the right frequency. In both cases the
predicted error can favor a worse window. Check the line list, compare
against a fixed window on a separate record, and read the offsets in
`choice.scores`: two targets can select the very same row. Agreement
among pilot blocks need not reveal a bias common to every block.
Intervals from `gxx_interval` are not calibrated for the selected
continuum at an offset target.

`lpsd` as a scheduler name ignores `bmin` and `Lmin`. Low-end reach then
uses `bmin = 1`.
