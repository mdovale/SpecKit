# BSD 3-Clause License

# Copyright (c) 2025, Miguel Dovale (University of Arizona),
# Gerhard Heinzel (Albert Einstein Institute).

# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:

# 1. Redistributions of source code must retain the above copyright notice, this
#    list of conditions and the following disclaimer.

# 2. Redistributions in binary form must reproduce the above copyright notice,
#    this list of conditions and the following disclaimer in the documentation
#    and/or other materials provided with the distribution.

# 3. Neither the name of the copyright holder nor the names of its
#    contributors may be used to endorse or promote products derived from
#    this software without specific prior written permission.

# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

# This software may be subject to U.S. export control laws. By accepting this
# software, the user agrees to comply with all applicable U.S. export laws and
# regulations. User has the responsibility to obtain export licenses, or other
# export authority as may be required before exporting such information to
# foreign countries or providing access to foreign persons.
#
"""Plan diagnostics from the projected analysis taps, without the samples.

The quantities use the analyzer window, the detrend order, and the integer
segment starts of the plan. They do not read the time series. Spectral
densities follow the one-sided convention of ``compute_spectrum``. The
cross-spectrum orientation is ``X * conj(Y)``.

For a projected tap ``a``, white Gaussian noise of sample variance
``sigma**2`` has expected segment power ``sigma**2 * ||a||**2``. The
one-sided density divides by the raw window energy ``S2``, so the expected
measured level relative to the interior white level is ``||a||**2 / S2``.
The relative standard deviation of that density uses the exact real-Gaussian
covariance ``|aᴴ b|**2 + |aᵀ b|**2`` of two segment powers, including the
second term that grows near DC and Nyquist.

The covariance walk counts overlapping start pairs by lag. It does not
build an ``N`` by ``N`` sample matrix or a dense ``K`` by ``K`` table of
every start pair.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from speckit.analysis import SpectrumAnalyzer
from speckit.core import _overlap_dof
from speckit.plan import SpectralPlan
from speckit.response import BinResponse

_DELAY_SAMPLE_ATOL = 1e-9


def _readonly(values: Any, dtype: np.dtype) -> np.ndarray:
    array = np.array(values, dtype=dtype, copy=True, order="C")
    array.setflags(write=False)
    return array


def _parse_band(band: Any) -> tuple[float, float] | None:
    if band is None:
        return None
    if isinstance(band, (str, bytes)):
        raise TypeError(
            f"band must be a pair of finite floats (f_min, f_max), got {band!r}."
        )
    try:
        n_band = len(band)
    except TypeError as exc:
        raise TypeError(
            f"band must be a pair of finite floats (f_min, f_max), got {band!r}."
        ) from exc
    if n_band != 2:
        raise ValueError(
            f"band must contain exactly two entries (f_min, f_max), got {band!r}."
        )
    try:
        fmin = float(band[0])
        fmax = float(band[1])
    except (TypeError, ValueError, IndexError) as exc:
        raise ValueError(
            f"band must be a pair of finite floats (f_min, f_max), got {band!r}."
        ) from exc
    if not (np.isfinite(fmin) and np.isfinite(fmax) and fmax >= fmin):
        raise ValueError(f"Invalid band (fmin, fmax)={band!r}.")
    return (fmin, fmax)


def _integer_delay_samples(max_delay: float, fs: float) -> int:
    if not np.isfinite(max_delay) or max_delay < 0.0:
        raise ValueError(
            f"max_delay must be a finite lag in seconds >= 0, got {max_delay!r}."
        )
    samples = float(max_delay) * float(fs)
    nearest = int(np.rint(samples))
    scale = max(1.0, abs(samples))
    if abs(samples - nearest) > _DELAY_SAMPLE_ATOL * scale:
        raise ValueError(
            "max_delay must be an integer number of samples at this fs; "
            f"got {max_delay!r} s * {fs!r} Hz = {samples!r} samples."
        )
    return nearest


def _plan_from_mask(
    plan: SpectralPlan, mask: np.ndarray, band: tuple[float, float]
) -> SpectralPlan:
    if not np.any(mask):
        raise ValueError("No frequencies found in the specified band.")
    index = np.flatnonzero(mask)
    raw = {
        "f": plan.f[mask],
        "r": plan.r[mask],
        "b": plan.b[mask],
        "L": plan.L[mask],
        "K": plan.K[mask],
        "navg": plan.navg[mask],
        "O": plan.O[mask],
        "D": [plan.D[int(i)] for i in index],
        "nf": int(index.size),
    }
    return SpectralPlan.from_dict(
        raw,
        fs=plan.fs,
        N=plan.N,
        olap=plan.olap,
        bmin=plan.bmin,
        Lmin=plan.Lmin,
        Jdes=plan.Jdes,
        Kdes=plan.Kdes,
        order=plan.order,
        scheduler=plan.scheduler,
        window=plan.window,
        missing=plan.missing,
        psll=plan.psll,
        band=band,
    )


def _tap_inners(
    tap_a: np.ndarray, tap_b: np.ndarray, lag: int
) -> tuple[complex, complex]:
    """Hermitian and transpose inner products of two taps at integer lag.

    ``lag`` is ``start_b - start_a``. The overlap is the samples that both
    segments contain. The Hermitian product is ``sum conj(a) b``. The
    transpose product is ``sum a b``.
    """
    length_a = int(tap_a.shape[0])
    length_b = int(tap_b.shape[0])
    n0 = max(lag, 0)
    n1 = min(lag + length_b, length_a)
    if n1 <= n0:
        return 0.0j, 0.0j
    slice_a = tap_a[n0:n1]
    slice_b = tap_b[n0 - lag : n1 - lag]
    herm = complex(np.vdot(slice_a, slice_b))
    trans = complex(np.dot(slice_a, slice_b))
    return herm, trans


def _moment_from_inners(herm: complex, trans: complex) -> float:
    return abs(herm) ** 2 + abs(trans) ** 2


def _same_row_moment_sum(tap: np.ndarray, starts: np.ndarray) -> float:
    """Same-bin moment sum by offset over sorted starts.

    For offset ``m = 1, 2, ...`` the separations ``starts[m:] - starts[:-m]``
    are formed in one vector. Offsets stop when no remaining pair overlaps.
    Each distinct lag is evaluated once. The walk stores ``O(K)``
    separations per offset, not a ``K`` by ``K`` table.
    """
    ordered = np.sort(np.asarray(starts, dtype=np.int64))
    k_seg = int(ordered.shape[0])
    length = int(tap.shape[0])
    herm0, trans0 = _tap_inners(tap, tap, 0)
    total = float(k_seg) * _moment_from_inners(herm0, trans0)
    if k_seg < 2:
        return total
    moment_at_lag: dict[int, float] = {0: _moment_from_inners(herm0, trans0)}
    for offset in range(1, k_seg):
        delta = ordered[offset:] - ordered[:-offset]
        near = delta[delta < length]
        if near.size == 0:
            break
        lags, counts = np.unique(near, return_counts=True)
        for lag, count in zip(lags.tolist(), counts.tolist()):
            lag_i = int(lag)
            moment = moment_at_lag.get(lag_i)
            if moment is None:
                herm, trans = _tap_inners(tap, tap, lag_i)
                moment = _moment_from_inners(herm, trans)
                moment_at_lag[lag_i] = moment
            total += 2.0 * float(count) * moment
    return total


def _cross_lag_counts(
    starts_a: np.ndarray,
    length_a: int,
    starts_b: np.ndarray,
    length_b: int,
) -> dict[int, int]:
    """Counts of overlapping lags ``start_b - start_a``.

    Starts are sorted. Each start of ``starts_a`` searches the overlapping
    slice of ``starts_b`` and updates a lag counter. The map holds one
    entry per distinct lag, not one entry per start pair.
    """
    ordered_a = np.sort(np.asarray(starts_a, dtype=np.int64))
    ordered_b = np.sort(np.asarray(starts_b, dtype=np.int64))
    counts: dict[int, int] = {}
    for start_a in ordered_a.tolist():
        lo = int(np.searchsorted(ordered_b, start_a - length_b, side="right"))
        hi = int(np.searchsorted(ordered_b, start_a + length_a, side="left"))
        if hi <= lo:
            continue
        lags = ordered_b[lo:hi] - int(start_a)
        unique, local = np.unique(lags, return_counts=True)
        for lag, count in zip(unique.tolist(), local.tolist()):
            lag_i = int(lag)
            counts[lag_i] = counts.get(lag_i, 0) + int(count)
    return counts


def _cross_moment_sum(
    tap_a: np.ndarray,
    starts_a: np.ndarray,
    tap_b: np.ndarray,
    starts_b: np.ndarray,
) -> float:
    """Sum of ``|aᴴ b|**2 + |aᵀ b|**2`` over every start pair of two bins.

    Non-overlapping pairs contribute 0. Distinct overlapping lags are
    evaluated once and multiplied by the lag count.
    """
    counts = _cross_lag_counts(
        starts_a, int(tap_a.shape[0]), starts_b, int(tap_b.shape[0])
    )
    total = 0.0
    for lag, count in counts.items():
        herm, trans = _tap_inners(tap_a, tap_b, int(lag))
        total += float(count) * _moment_from_inners(herm, trans)
    return total


def _delay_gain(tap: np.ndarray, delay_samples: int) -> float:
    """``|E C| / E U`` for ``y[n] = x[n - delay]`` and real white noise.

    ``C`` is the mean segment product ``X * conj(Y)``. ``U`` is the mean
    segment power of the same channel. The inner product uses the analysis
    tap, so a polynomial detrend is included. A delay of 0 returns 1. A
    delay of ``L`` samples or more returns 0.
    """
    length = int(tap.shape[0])
    power = float(np.vdot(tap, tap).real)
    if delay_samples <= 0:
        return 1.0
    if delay_samples >= length or power <= 0.0:
        return 0.0
    inner = complex(np.dot(tap[:-delay_samples], np.conj(tap[delay_samples:])))
    return float(abs(inner) / power)


@dataclass(frozen=True)
class PlanDiagnostics:
    """Frequency-by-frequency diagnostics of one spectral plan.

    Arrays follow the rows of ``plan``. Densities are one-sided.
    ``relative_psd_std`` is relative to the expected measured white level
    after the detrend, not to the input white level.

    Parameters
    ----------
    plan : SpectralPlan
        Plan rows that the arrays describe. A diagnostic band subsets this
        plan.
    nu : (nf,) ndarray
        Overlap degrees of freedom from ``_overlap_dof`` on the raw window
        and the actual starts.
    enbw : (nf,) ndarray
        Effective noise bandwidth of the analysis tap, in Hz.
    window_enbw : (nf,) ndarray
        Raw-window ENBW ``fs * S2 / S1**2``, in Hz.
    white_gain : (nf,) ndarray
        Expected measured white level divided by the interior one-sided
        white level, ``||a||**2 / S2``.
    relative_psd_std : (nf,) ndarray
        Exact relative standard deviation of the one-sided PSD for real
        Gaussian white noise, ``sqrt(Var(Gxx) / mu**2)``.
    delay_gain : (nf,) ndarray or None
        ``|E C| / E U`` at the requested lag, or None when no lag was
        requested.
    adjacent_correlation : (nf-1,) ndarray or None
        Correlation of neighboring PSD estimates for real Gaussian white
        noise, or None when neighboring covariance was not requested.
    work : int
        Sum of ``K * L`` over the reported rows.
    nominal_relative_psd_std : (nf,) ndarray
        ``sqrt(2 / nu)``, the overlap-model relative standard deviation
        that ignores the second covariance term and the detrend.
    near_dc : (nf,) ndarray
        True when the bin frequency is at most one effective ENBW from
        0 Hz.
    near_nyquist : (nf,) ndarray
        True when the bin frequency is at most one effective ENBW from
        ``fs / 2``.
    """

    plan: SpectralPlan
    nu: np.ndarray
    enbw: np.ndarray
    window_enbw: np.ndarray
    white_gain: np.ndarray
    relative_psd_std: np.ndarray
    delay_gain: np.ndarray | None
    adjacent_correlation: np.ndarray | None
    work: int
    nominal_relative_psd_std: np.ndarray
    near_dc: np.ndarray
    near_nyquist: np.ndarray

    def report(self) -> dict[str, Any]:
        """Adjacent covariance in units of the squared white level.

        ``adjacent_covariance[j]`` is ``Cov(Gxx[j], Gxx[j+1]) / G0**2``
        for real Gaussian white noise. ``G0`` is the interior one-sided
        white level. The value is recovered from the stored correlation,
        white gain, and relative standard deviation:

        ``corr * (std_j * gain_j) * (std_{j+1} * gain_{j+1})``.

        Returns
        -------
        dict
            ``nf``, ``work``, and ``adjacent_covariance``. The covariance
            array is None when neighboring correlation was not requested.
        """
        covariance: np.ndarray | None
        if self.adjacent_correlation is None:
            covariance = None
        else:
            scale = np.asarray(self.relative_psd_std) * np.asarray(self.white_gain)
            covariance = _readonly(
                np.asarray(self.adjacent_correlation) * scale[:-1] * scale[1:],
                np.float64,
            )
        return {
            "nf": int(self.plan.f.shape[0]),
            "work": int(self.work),
            "adjacent_covariance": covariance,
        }


def diagnose_plan(
    analyzer: SpectrumAnalyzer,
    *,
    band: tuple[float, float] | None = None,
    max_delay: float | None = None,
    adjacent: bool = False,
) -> PlanDiagnostics:
    """Calculate plan diagnostics from windows, taps, and segment starts.

    The time-series samples are unused. Each row uses the analyzer window
    at that segment length, the analyzer detrend order, and the integer
    starts stored on the plan. ``nu`` matches ``SpectrumAnalyzer.compute``.

    Parameters
    ----------
    analyzer : SpectrumAnalyzer
        Analyzer whose cached plan, window, and detrend order are diagnosed.
    band : tuple of float, optional
        Inclusive frequency limits ``(f_min, f_max)`` in Hz. Defaults to
        None, which keeps every row of the analyzer plan. A band already
        stored on the analyzer is applied first.
    max_delay : float, optional
        Lag in seconds at which to report the delayed-readout gain.
        Defaults to None, which leaves ``delay_gain`` unset. The lag must
        be an integer number of samples.
    adjacent : bool, optional
        If True, compute the white-noise correlation of each neighboring
        pair of reported frequencies. Defaults to False.

    Returns
    -------
    PlanDiagnostics
        Frozen report. ``delay_gain`` is None when ``max_delay`` is None.
        ``adjacent_correlation`` is None when ``adjacent`` is False.

    Raises
    ------
    TypeError
        If ``analyzer`` is not a ``SpectrumAnalyzer``, ``adjacent`` is
        not a bool, or ``band`` is not a pair of values.
    ValueError
        If ``band`` is invalid or empty, ``max_delay`` is negative,
        non-finite, or a fractional number of samples, a window is
        non-finite or has non-positive energy, or a tap has vanishing
        coherent gain.

    Notes
    -----
    One-sided white level in the interior of the band is ``G0``. After the
    detrend the expected measured density is ``mu = G0 * ||a||**2 / S2``.
    ``white_gain`` is that ratio.

    For real Gaussian white noise the covariance of two segment powers,
    divided by the squared sample variance, is ``|aᴴ b|**2 + |aᵀ b|**2``
    with both taps placed at their starts. The relative variance of the
    averaged PSD is that sum over all start pairs, divided by
    ``K**2 * ||a||**4``. The second term is retained at both ends of the
    band. This is not an interval and not a colored-noise variance.

    ``delay_gain`` is the magnitude of the expected cross-spectrum divided
    by the expected same-channel power at the specified lag. It is not the
    worst gain on ``[0, max_delay]``. The delayed samples are assumed to
    exist, as in the window-autocorrelation formula.

    Neighboring correlation uses the same pair covariance, including
    unequal segment lengths.

    Cost: each row builds a tap of length ``L`` and walks overlapping
    start lags. Same-row lags use vectorized offsets over the sorted
    starts and stop when no pair still overlaps. Each distinct lag costs
    ``O(L)``. Neighboring pairs count lags without storing every start
    pair. Only the current tap, and the previous tap when ``adjacent`` is
    True, are kept. Only the last resolved window is kept. The routine
    usage does not allocate an ``N`` by ``N`` or ``K`` by ``K`` matrix.
    ``work`` is ``sum(K L)`` and does not include this diagnostic
    arithmetic.
    """
    if not isinstance(analyzer, SpectrumAnalyzer):
        raise TypeError(
            f"analyzer must be a SpectrumAnalyzer, got {type(analyzer).__name__}."
        )
    if not isinstance(adjacent, bool):
        raise TypeError(f"adjacent must be a bool, got {type(adjacent).__name__}.")

    parsed_band = _parse_band(band)
    delay_samples: int | None
    if max_delay is None:
        delay_samples = None
    else:
        delay_samples = _integer_delay_samples(float(max_delay), float(analyzer.fs))

    plan = analyzer.spectral_plan()
    if parsed_band is not None:
        fmin, fmax = parsed_band
        mask = (plan.f >= fmin) & (plan.f <= fmax)
        plan = _plan_from_mask(plan, mask, parsed_band)

    nf = int(plan.f.shape[0])
    order = int(plan.order)
    fs = float(plan.fs)
    nyquist = 0.5 * fs

    nu = np.empty(nf, dtype=np.float64)
    enbw = np.empty(nf, dtype=np.float64)
    window_enbw = np.empty(nf, dtype=np.float64)
    white_gain = np.empty(nf, dtype=np.float64)
    relative_psd_std = np.empty(nf, dtype=np.float64)
    delay_gain = None if delay_samples is None else np.empty(nf, dtype=np.float64)
    nominal = np.empty(nf, dtype=np.float64)
    near_dc = np.empty(nf, dtype=bool)
    near_nyquist = np.empty(nf, dtype=bool)
    moment_sums = np.empty(nf, dtype=np.float64)
    work = 0
    last_length: int | None = None
    last_window = None
    last_s1 = 0.0
    last_s2 = 0.0
    prev_tap: np.ndarray | None = None
    prev_starts: np.ndarray | None = None
    adjacent_correlation: np.ndarray | None
    if adjacent and nf >= 2:
        adjacent_correlation = np.empty(nf - 1, dtype=np.float64)
    elif adjacent:
        adjacent_correlation = np.zeros(0, dtype=np.float64)
    else:
        adjacent_correlation = None

    for i in range(nf):
        length = int(plan.L[i])
        starts = np.asarray(plan.D[i], dtype=np.int64)
        if last_length != length:
            window, s1, s2 = analyzer._window_powers(length)
            last_length = length
            last_window = window
            last_s1 = s1
            last_s2 = s2
        else:
            window, s1, s2 = last_window, last_s1, last_s2
        if window is None or not np.all(np.isfinite(window)):
            raise ValueError(f"Window samples must be finite at L={length}.")
        if s2 <= 0.0:
            raise ValueError(f"Window energy S2 must be positive at L={length}.")
        if s1 == 0.0:
            raise ValueError(f"Window sum S1 must be nonzero at L={length}.")

        freq = float(plan.f[i])
        response = BinResponse(window, fs, freq, order=order)
        tap = np.ascontiguousarray(response._tap, dtype=np.complex128)
        power = float(np.vdot(tap, tap).real)
        gain = response.coherent_gain
        if power <= 0.0 or abs(gain) == 0.0:
            raise ValueError(
                f"Analysis tap is degenerate at f={freq:g} Hz, L={length}."
            )

        k_seg = int(starts.shape[0])
        work += k_seg * length
        nu[i] = float(_overlap_dof(window, starts))
        enbw[i] = float(response.enbw)
        window_enbw[i] = float(response.window_enbw)
        white_gain[i] = power / s2
        moment = _same_row_moment_sum(tap, starts)
        moment_sums[i] = moment
        relative_psd_std[i] = float(np.sqrt(moment) / (k_seg * power))
        if delay_gain is not None and delay_samples is not None:
            delay_gain[i] = _delay_gain(tap, delay_samples)
        if nu[i] > 0.0:
            nominal[i] = float(np.sqrt(2.0 / nu[i]))
        else:
            nominal[i] = np.inf
        near_dc[i] = freq <= enbw[i]
        near_nyquist[i] = (nyquist - freq) <= enbw[i]

        if adjacent_correlation is not None and i > 0:
            assert prev_tap is not None and prev_starts is not None
            cross = _cross_moment_sum(prev_tap, prev_starts, tap, starts)
            denom = float(np.sqrt(moment_sums[i - 1] * moment_sums[i]))
            if denom <= 0.0:
                raise ValueError(
                    f"Neighboring covariance is degenerate at bins {i - 1} and {i}."
                )
            adjacent_correlation[i - 1] = cross / denom
        if adjacent:
            prev_tap = tap
            prev_starts = starts

    if adjacent_correlation is not None:
        adjacent_correlation = _readonly(adjacent_correlation, np.float64)

    delay_out = None if delay_gain is None else _readonly(delay_gain, np.float64)
    return PlanDiagnostics(
        plan=plan,
        nu=_readonly(nu, np.float64),
        enbw=_readonly(enbw, np.float64),
        window_enbw=_readonly(window_enbw, np.float64),
        white_gain=_readonly(white_gain, np.float64),
        relative_psd_std=_readonly(relative_psd_std, np.float64),
        delay_gain=delay_out,
        adjacent_correlation=adjacent_correlation,
        work=int(work),
        nominal_relative_psd_std=_readonly(nominal, np.float64),
        near_dc=_readonly(near_dc, np.bool_),
        near_nyquist=_readonly(near_nyquist, np.bool_),
    )
