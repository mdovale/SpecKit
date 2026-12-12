# BSD 3-Clause License
#
# Copyright (c) 2025, Miguel Dovale (University of Arizona),
# Gerhard Heinzel (Albert Einstein Institute).
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
#    list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
#    this list of conditions and the following disclaimer in the documentation
#    and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its
#    contributors may be used to endorse or promote products derived from
#    this software without specific prior written permission.
#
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
#
# This software may be subject to U.S. export control laws. By accepting this
# software, the user agrees to comply with all applicable U.S. export laws and
# regulations. User has the responsibility to obtain export licenses, or other
# export authority as may be required before exporting such information to
# foreign countries or providing access to foreign persons.
#
"""Average DPSS tapers on the segments a plan already chose.

``import speckit`` leaves this module unimported. ``SpectrumAnalyzer``
returns its default WOSA mean from ``vectorized_ltf_plan``, which uses a
Kaiser window with ``psll = 200``. The recorded comparison scored the
DPSS average against a Hann WOSA mean on the frozen plans (overlap 0.5,
``order=-1``, ``Jdes = 48``, ``Kdes = 40``). On the 2–8 Hz pink band the
DPSS mean risk ``2.211e-3`` is above the Hann ``1.292e-3``. On the 8–64 Hz
white band it is ``1.946e-8`` against ``3.501e-8``. Scored with the
default Kaiser window on the same rows, the WOSA risks are ``5.474e-3``
(pink) and ``3.340e-8`` (white), so the DPSS average is lower on both
bands. The half-bin tone is lower than the Hann leakage. The comparison is
in ``docs/handoffs/20261211b_dynamic-multitaper.md`` and
``docs/handoffs/20261211m_review-findings.md``.

``multitaper_band`` averages the tapered periodograms of a measured series
on the plan ``compute_spectrum`` runs: overlap 0.7658, ``order=0``,
``Jdes = 500``, ``Kdes = 100``. Both estimates read the same segments. On
seeds 0 to 49 the mean band error ``(level - G)**2`` of the DPSS average is
1.047 times the Kaiser WOSA error on the 8–64 Hz white band and 1.009 times
on the 2–8 Hz pink band. The frozen-plan win does not carry over, so the
module stays unexported. The record is
``docs/handoffs/20261212d_multitaper-on-samples.md``.

The tapers are averaged with equal weights. This module does not claim
Thomson's harmonic F test, and no function in it tests for a line.

Each row of length ``L`` uses ``M = 3`` discrete prolate spheroidal
sequences. ``NW = 2`` is the time-bandwidth product, and
``M = floor(2*NW - 1)``. SciPy is called as
``dpss(L, NW=2, Kmax=3, sym=False, norm=2)``. ``sym=False`` is the
periodic taper. ``norm=2`` asks for an ``l2`` norm of 1. On a short
window that sum of squares is not exactly 1. Each taper keeps the
``S2`` SciPy returned.

The one-sided level of taper ``a`` is ``predicted_means`` with that
taper in place of the Hann window. The row's level is the ordinary
average of those ``M`` levels. A flat one-sided ``G`` comes back equal
to ``G``, because ``sum |H|**2 = L * S2`` for each taper. The average
has no extra factor of 2.

The variance is the locally white Gaussian model used by
``_overlap_dof``. It ignores a polynomial detrend, the slope of ``G``
across the main lobe, and the DC and Nyquist bins. With segment starts
``s_j`` and

    rho_ab(d) = sum_n v_a[n] v_b[n + d] / sqrt(S2_a * S2_b)

(``rho_ab(d) = 0`` when ``d`` falls outside the tapers),

    Var = G**2 / (M * K)**2 * sum_{a,b,j,k} |rho_ab(s_j - s_k)|**2

``G`` in that line is the predicted multitaper mean. The tapers are
real, so ``|rho|**2`` is ``rho**2``. One taper gives
``Var = 2 * G**2 / nu`` with ``nu`` from ``_overlap_dof``. Segments that
do not overlap, and tapers with ``rho_ab(0) = 1`` on the diagonal and
``0`` off it, give ``Var = G**2 / (M * K)``. Overlapped rows keep the
double sum. The expected-risk formulas are for ``order=-1``. The sample
average accepts ``order=-1`` and ``order=0``, and its detrend is the one
``segment_coefficients`` applies.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np
from scipy.signal.windows import dpss

from speckit.core import segment_coefficients
from speckit.plan_risk import BandScore, Spectrum, leaked_density, predicted_means

# Time-bandwidth product. The taper count is floor(2 * NW - 1).
NW = 2.0
N_TAPERS = 3


@dataclass(frozen=True)
class MultitaperRow:
    """Expected level, variance, and risk for one multitaper bin.

    ``mean`` is the one-sided average of the tapered blurs. ``truth``
    is the true one-sided spectrum at this frequency. ``var`` is
    ``2 * mean**2 / nu``. ``nu`` counts the overlap of the tapers and
    the segments. ``risk`` is ``(mean - truth)**2 + var``.
    """

    mean: float
    var: float
    risk: float
    nu: float
    truth: float


@dataclass(frozen=True)
class MultitaperBand:
    """DPSS average of measured segments on the plan rows of one band.

    ``f`` holds the plan frequencies inside the band, inclusive. ``level``
    is the one-sided mean of the ``M`` tapered periodograms over the
    ``K`` segments of each row, on the scale of ``Gxx``. ``segment_samples``
    sums ``K * L`` over the band and is not multiplied by ``M``.
    """

    f: np.ndarray
    level: np.ndarray
    segment_samples: int
    n_bins: int

    def squared_error(self, spectrum: Spectrum) -> float:
        """Mean of ``(level - G(f))**2`` over the band.

        Parameters
        ----------
        spectrum : callable
            True one-sided spectrum ``G(f)`` at a vector of frequencies.

        Returns
        -------
        float
            Unweighted mean over the plan frequencies in ``f``.
        """
        truth = _spectrum_at(spectrum, self.f)
        return float(np.mean((self.level - truth) ** 2))


def _require_order(order: int) -> None:
    if int(order) != -1:
        raise ValueError(
            f"Multitaper risk is implemented for order=-1. Got order={order!r}."
        )


def _as_tapers(tapers: np.ndarray) -> np.ndarray:
    samples = np.asarray(tapers, dtype=np.float64)
    if samples.ndim == 1:
        samples = samples.reshape(1, -1)
    if samples.ndim != 2 or samples.shape[0] < 1 or samples.shape[1] < 1:
        raise ValueError("tapers must have shape (M, L) or (L,).")
    energy = np.einsum("ij,ij->i", samples, samples)
    if np.any(energy <= 0.0):
        raise ValueError("each taper needs a positive sum of squares.")
    return np.ascontiguousarray(samples)


def _as_starts(starts: np.ndarray) -> np.ndarray:
    ordered = np.asarray(starts, dtype=np.int64)
    if ordered.ndim != 1:
        raise ValueError("starts must be a 1D array of segment indices.")
    return np.sort(ordered)


def _spectrum_at(spectrum: Spectrum, freq: np.ndarray) -> np.ndarray:
    values = np.asarray(spectrum(np.asarray(freq, dtype=np.float64)), dtype=np.float64)
    if values.shape != freq.shape:
        raise ValueError(
            f"spectrum must return shape {freq.shape}, got {values.shape}."
        )
    return values


def _scale(samples: np.ndarray) -> np.ndarray:
    """``1 / sqrt(S2_a * S2_b)`` for each taper pair."""
    count = int(samples.shape[0])
    energy = np.empty(count, dtype=np.float64)
    for index in range(count):
        energy[index] = float(np.dot(samples[index], samples[index]))
    return 1.0 / np.sqrt(energy[:, None] * energy[None, :])


def _rho_square_sum(samples: np.ndarray, scale: np.ndarray, lag: int) -> float:
    """Sum of ``rho_ab(lag)**2`` over tapers ``a`` and ``b``.

    ``lag`` is zero or positive and shorter than the taper. ``rho_ab``
    correlates taper ``a`` with taper ``b`` shifted by ``lag`` samples.
    """
    length = int(samples.shape[1])
    left = samples[:, : length - lag]
    right = samples[:, lag:]
    rho = (left @ right.T) * scale
    return float(np.sum(rho * rho))


def _correlation_energy(samples: np.ndarray, starts: np.ndarray) -> float:
    """Sum of ``|rho_ab(s_j - s_k)|**2`` over tapers and segments.

    ``starts`` is sorted. The diagonal of ``rho(0)`` is 1, because
    ``S2_a`` is the sum of squares of taper ``a``. A positive gap ``d``
    stands for the pair ``(j, k)`` and the pair ``(k, j)``. The second
    pair has lag ``-d``, and ``rho_ab(-d) = rho_ba(d)``, so the sum
    over ``a`` and ``b`` is the same at both signs.
    """
    count = int(starts.shape[0])
    scale = _scale(samples)
    rho0 = (samples @ samples.T) * scale
    np.fill_diagonal(rho0, 1.0)
    total = float(count) * float(np.sum(rho0 * rho0))
    length = int(samples.shape[1])
    cached: Dict[int, float] = {}
    for step in range(1, count):
        gaps = starts[step:] - starts[:-step]
        near = gaps[gaps < length]
        if near.size == 0:
            break
        lags, counts = np.unique(near, return_counts=True)
        for lag, copies in zip(lags.tolist(), counts.tolist()):
            square_sum = cached.get(lag)
            if square_sum is None:
                square_sum = _rho_square_sum(samples, scale, int(lag))
                cached[lag] = square_sum
            total += 2.0 * copies * square_sum
    return total


def dpss_tapers(length: int) -> np.ndarray:
    """Discrete prolate spheroidal sequences for one segment length.

    The call is ``dpss(L, NW=2, Kmax=3, sym=False, norm=2)``. The
    returned array has shape ``(3, L)``. Each row keeps the sum of
    squares SciPy returned. A second normalization would be a different
    window.

    Parameters
    ----------
    length : int
        Segment length ``L``. Must be long enough for ``NW = 2`` and
        three tapers.

    Returns
    -------
    (3, L) ndarray
        Real tapers, one per row.

    Raises
    ------
    ValueError
        If ``L`` is shorter than three samples, or SciPy returns a
        different shape.
    """
    length = int(length)
    if length < N_TAPERS:
        raise ValueError(f"DPSS length must be at least {N_TAPERS}, got L={length}.")
    tapers = np.asarray(
        dpss(length, NW=NW, Kmax=N_TAPERS, sym=False, norm=2),
        dtype=np.float64,
    )
    if tapers.ndim == 1:
        tapers = tapers.reshape(1, -1)
    tapers = np.ascontiguousarray(tapers)
    if tapers.shape != (N_TAPERS, length):
        raise ValueError(
            f"dpss returned shape {tapers.shape}, expected {(N_TAPERS, length)}."
        )
    return tapers


def multitaper_dof(tapers: np.ndarray, starts: np.ndarray) -> float:
    """Equivalent degrees of freedom of the unweighted taper mean.

    The variance of the mean is ``2 * G**2 / nu`` with this ``nu``.
    One taper returns the same value as ``_overlap_dof``. Segments that
    do not overlap, and tapers orthogonal at lag 0, return ``2 * M * K``.

    Parameters
    ----------
    tapers : (M, L) ndarray or (L,) ndarray
        Real tapers. A single window is one taper.
    starts : (K,) ndarray
        Segment start indices.

    Returns
    -------
    float
        Unrounded equivalent degrees of freedom.

    Raises
    ------
    ValueError
        If there are no segments, a taper has zero energy, or ``nu``
        is not positive.

    Notes
    -----
    One taper sums the same lags as ``_overlap_dof`` and returns that
    value. The sum keeps every taper pair. Identical copies of one
    window therefore keep that window's ``nu``.

    References
    ----------
    Percival and Walden, *Spectral Analysis for Physical Applications*
    (1993), eq. 292b, for one taper. Thomson, *Proceedings of the IEEE*
    70 (1982), for the tapers. Equal weights are the estimator used here.
    """
    samples = _as_tapers(tapers)
    ordered = _as_starts(starts)
    segments = int(ordered.shape[0])
    if segments == 0:
        raise ValueError("nu must be positive, got 0.0.")
    energy = _correlation_energy(samples, ordered)
    tapers_count = int(samples.shape[0])
    nu = 2.0 * float(tapers_count * segments) ** 2 / energy
    if not np.isfinite(nu) or nu <= 0.0:
        raise ValueError(f"nu must be positive, got {nu!r}.")
    return float(nu)


def multitaper_variance(tapers: np.ndarray, starts: np.ndarray, level: float) -> float:
    """Variance of the unweighted mean at one-sided level ``level``.

    ``level`` is the predicted multitaper mean, the same ``G`` that
    ``row_risk`` puts in ``2 * mean**2 / nu``. The starts and the taper
    cross-correlation set ``nu``.

    Parameters
    ----------
    tapers : (M, L) ndarray or (L,) ndarray
        Real tapers. A single window is one taper.
    starts : (K,) ndarray
        Segment start indices.
    level : float
        Predicted one-sided mean.

    Returns
    -------
    float
        ``2 * level**2 / nu``.

    Raises
    ------
    ValueError
        If ``nu`` is not positive.
    """
    nu = multitaper_dof(tapers, starts)
    value = float(level)
    return 2.0 * value * value / nu


def multitaper_means(
    tapers: np.ndarray,
    fs: float,
    freqs: np.ndarray,
    spectrum: Spectrum,
    order: int = -1,
) -> np.ndarray:
    """Average one-sided blur of each taper.

    Taper ``a`` contributes ``predicted_means`` with its own ``S2``.
    The result is the ordinary average of those blurs. A flat one-sided
    ``G`` comes back equal to ``G``.

    Parameters
    ----------
    tapers : (M, L) ndarray or (L,) ndarray
        Real tapers. A single window is one taper.
    fs : float
        Sampling frequency in Hz.
    freqs : (J,) ndarray
        Analysis frequencies in Hz.
    spectrum : callable
        True one-sided spectrum ``G(f)`` at a vector of frequencies.
    order : int, optional
        Detrend order. Only ``-1`` (window only, no polynomial) is
        available. Defaults to ``-1``.

    Returns
    -------
    (J,) ndarray
        Expected one-sided levels, one per analysis frequency.

    Raises
    ------
    ValueError
        If ``order`` is not ``-1``, or ``spectrum`` returns the wrong
        shape.
    """
    _require_order(order)
    samples = _as_tapers(tapers)
    freqs = np.asarray(freqs, dtype=np.float64).reshape(-1)
    total = np.zeros(freqs.shape, dtype=np.float64)
    count = int(samples.shape[0])
    for index in range(count):
        total += predicted_means(samples[index], fs, freqs, spectrum, order=-1)
    return total / float(count)


def multitaper_row(
    tapers: np.ndarray,
    fs: float,
    freq: float,
    starts: np.ndarray,
    spectrum: Spectrum,
    order: int = -1,
) -> MultitaperRow:
    """Expected level, variance, and risk for one multitaper bin.

    The variance is ``2 * mean**2 / nu``. The risk adds
    ``(mean - G(f))**2`` to that variance. ``mean`` is the average of
    the tapered blurs.

    Parameters
    ----------
    tapers : (M, L) ndarray or (L,) ndarray
        Real tapers. A single window is one taper.
    fs : float
        Sampling frequency in Hz.
    freq : float
        Analysis frequency in Hz.
    starts : (K,) ndarray
        Segment start indices.
    spectrum : callable
        True one-sided spectrum ``G(f)``.
    order : int, optional
        Only ``-1`` (window only, no polynomial) is available. Defaults
        to ``-1``.

    Returns
    -------
    MultitaperRow
        ``var`` is ``2 * mean**2 / nu``. ``risk`` is
        ``(mean - G(f))**2 + var``.

    Raises
    ------
    ValueError
        If ``order`` is not ``-1``, or ``nu`` is not positive.
    """
    _require_order(order)
    samples = _as_tapers(tapers)
    freq_arr = np.asarray([float(freq)], dtype=np.float64)
    mean = float(multitaper_means(samples, fs, freq_arr, spectrum, order=-1)[0])
    nu = multitaper_dof(samples, starts)
    truth = float(_spectrum_at(spectrum, freq_arr)[0])
    var = 2.0 * mean * mean / nu
    return MultitaperRow(
        mean=mean,
        var=var,
        risk=(mean - truth) ** 2 + var,
        nu=nu,
        truth=truth,
    )


def averaged_leakage(
    tapers: np.ndarray,
    fs: float,
    neighbor_freq: float,
    tone_freq: float,
    amplitude: float = 1.0,
    order: int = -1,
) -> float:
    """Mean one-sided leakage of a cosine through the tapers.

    Each taper uses ``leaked_density``, so the scale is
    ``2 * |X|**2 / (fs * S2)`` with that taper's own ``S2``. The return
    value is the ordinary average of those levels. The tone comparison
    squares this average. A cosine is not random, so the variance term
    is left out.

    Parameters
    ----------
    tapers : (M, L) ndarray or (L,) ndarray
        Real tapers. A single window is one taper.
    fs : float
        Sampling frequency in Hz.
    neighbor_freq : float
        Frequency of the quiet bin, in Hz.
    tone_freq : float
        Cosine frequency in Hz.
    amplitude : float, optional
        Cosine amplitude. Defaults to 1.
    order : int, optional
        Only ``-1`` (window only, no polynomial) is available. Defaults
        to ``-1``.

    Returns
    -------
    float
        Average leaked one-sided level.

    Raises
    ------
    ValueError
        If ``order`` is not ``-1``.
    """
    _require_order(order)
    samples = _as_tapers(tapers)
    total = 0.0
    count = int(samples.shape[0])
    for index in range(count):
        total += leaked_density(
            samples[index],
            fs,
            float(neighbor_freq),
            float(tone_freq),
            amplitude,
            order=-1,
        )
    return total / float(count)


def score_multitaper(
    plan: dict,
    fs: float,
    spectrum: Spectrum,
    f_min: float,
    f_max: float,
    order: int = -1,
) -> BandScore:
    """Average risk of the DPSS mean on one plan, inside a band.

    Every row uses ``NW = 2`` and ``M = 3``. Segment starts come from
    the plan's ``D`` rows. The sample count is ``(number of segments)
    * L``, summed over the bins in the band. The tapers reuse those
    samples. The transform count is ``M`` times the Hann WOSA count.
    ``mean_risk`` is the ordinary average of the bin risks. Neighboring
    bins share samples, so that average is not the variance of a sum
    across the band.

    Parameters
    ----------
    plan : dict
        Scheduler output with ``f``, ``L``, and ``D``.
    fs : float
        Sampling frequency in Hz.
    spectrum : callable
        True one-sided spectrum ``G(f)``.
    f_min, f_max : float
        Inclusive band in Hz.
    order : int, optional
        Only ``-1`` (window only, no polynomial) is available. Defaults
        to ``-1``.

    Returns
    -------
    BandScore
        Average of the bin risks, and the total number of samples
        touched. ``segment_samples`` is not multiplied by ``M``.

    Raises
    ------
    ValueError
        If ``order`` is not ``-1``, or the band contains no plan
        frequency.
    """
    _require_order(order)
    freqs = np.asarray(plan["f"], dtype=np.float64)
    lengths = np.asarray(plan["L"], dtype=np.int64)
    keep = np.flatnonzero((freqs >= f_min) & (freqs <= f_max))
    if keep.size == 0:
        raise ValueError(f"no plan frequency lies in [{f_min}, {f_max}].")
    risks = np.empty(keep.size, dtype=np.float64)
    kept_f = np.empty(keep.size, dtype=np.float64)
    samples = 0
    windows: Dict[int, np.ndarray] = {}
    for row, index in enumerate(keep.tolist()):
        length = int(lengths[index])
        tapers = windows.get(length)
        if tapers is None:
            tapers = dpss_tapers(length)
            windows[length] = tapers
        starts = np.asarray(plan["D"][index], dtype=np.int64)
        risks[row] = multitaper_row(
            tapers, fs, float(freqs[index]), starts, spectrum, order=-1
        ).risk
        kept_f[row] = float(freqs[index])
        samples += int(starts.size) * length
    unique = np.unique(lengths[keep])
    length_out = int(unique[0]) if unique.size == 1 else None
    olap_out = None
    if "O" in plan and length_out is not None:
        overlaps = np.asarray(plan["O"], dtype=np.float64)[keep]
        if np.allclose(overlaps, overlaps[0]):
            olap_out = float(overlaps[0])
    return BandScore(
        mean_risk=float(np.mean(risks)),
        segment_samples=int(samples),
        n_bins=int(keep.size),
        length=length_out,
        olap=olap_out,
        f=kept_f,
        risks=risks,
    )


def _require_sample_order(order: int) -> None:
    if int(order) not in (-1, 0):
        raise ValueError(
            "The DPSS average of samples is implemented for order=-1 and "
            f"order=0. Got order={order!r}."
        )


def multitaper_level(
    x: np.ndarray,
    fs: float,
    freq: float,
    starts: np.ndarray,
    length: int,
    tapers: Optional[np.ndarray] = None,
    *,
    order: int = 0,
) -> float:
    """One-sided DPSS average of one series at one frequency.

    For segment ``k`` and taper ``a``, ``segment_coefficients`` detrends
    the segment, multiplies it by the taper, and returns

        X_{k,a} = sum_n y_k[n] v_a[n] exp(-i omega n)

    with ``omega = 2 pi freq / fs``. The one-sided periodogram is
    ``p_{k,a} = 2 * |X_{k,a}|**2 / (fs * S2_a)``, with ``S2_a`` the sum
    of squares of taper ``a``. The level is the ordinary mean of
    ``p_{k,a}`` over every taper and segment. One taper equal to the
    analysis window returns ``Gxx`` of that row. The weights are equal
    and not adapted. This function does not claim Thomson's harmonic F
    test.

    Parameters
    ----------
    x : (N,) ndarray
        Real series.
    fs : float
        Sampling frequency in Hz. Must be positive.
    freq : float
        Analysis frequency in Hz. Must be finite and non-negative.
    starts : (K,) ndarray
        Segment start indices.
    length : int
        Segment length ``L``.
    tapers : (M, L) ndarray or (L,) ndarray, optional
        Real tapers. Defaults to ``dpss_tapers(length)``.
    order : int, optional
        Detrend order, ``-1`` (window only) or ``0`` (mean removal).
        Defaults to ``0``, the ``SpectrumAnalyzer`` default.

    Returns
    -------
    float
        One-sided level, on the scale of ``Gxx``.

    Raises
    ------
    ValueError
        If ``order`` is not ``-1`` or ``0``, the series or the starts are
        not 1D, ``fs`` is not positive, ``freq`` is not a finite
        non-negative value, or the tapers are not ``L`` samples long.
    """
    _require_sample_order(order)
    series = np.asarray(x, dtype=np.float64)
    if series.ndim != 1:
        raise ValueError("x must be a 1D series.")
    if not np.isfinite(fs) or float(fs) <= 0.0:
        raise ValueError(f"fs must be a positive finite float, got {fs!r}.")
    if not np.isfinite(freq) or float(freq) < 0.0:
        raise ValueError(f"freq must be a finite, non-negative float, got {freq!r}.")
    indexed = np.asarray(starts, dtype=np.int64)
    if indexed.ndim != 1 or indexed.size < 1:
        raise ValueError("starts must be a non-empty 1D array of segment indices.")
    length = int(length)
    samples = dpss_tapers(length) if tapers is None else _as_tapers(tapers)
    if samples.shape[1] != length:
        raise ValueError(
            f"tapers have {samples.shape[1]} samples, expected L={length}."
        )
    omega = 2.0 * np.pi * float(freq) / float(fs)
    total = 0.0
    for taper in samples:
        weights = np.ascontiguousarray(taper)
        coefficients, _ = segment_coefficients(
            series, None, indexed, length, weights, omega, int(order)
        )
        s2 = float(np.dot(weights, weights))
        total += float(np.mean(2.0 * np.abs(coefficients) ** 2 / (float(fs) * s2)))
    return total / float(samples.shape[0])


def multitaper_band(
    x: np.ndarray,
    fs: float,
    plan: Dict[str, Any],
    f_min: float,
    f_max: float,
    *,
    order: int = 0,
) -> MultitaperBand:
    """DPSS average of one series at each plan frequency in a band.

    The plan is used as stored. Each row keeps its ``L`` and its ``D``
    starts, so the average reuses the segments ``compute_spectrum`` reads
    on that plan. Every row uses ``dpss_tapers(L)``, ``NW = 2`` and
    ``M = 3``. Frequencies outside ``[f_min, f_max]`` are left out. This
    function does not claim Thomson's harmonic F test.

    Parameters
    ----------
    x : (N,) ndarray
        Real series.
    fs : float
        Sampling frequency in Hz.
    plan : dict
        Scheduler output with ``f``, ``L``, and ``D``.
    f_min, f_max : float
        Inclusive band in Hz.
    order : int, optional
        Detrend order, ``-1`` or ``0``. Defaults to ``0``.

    Returns
    -------
    MultitaperBand
        One-sided levels at the plan frequencies in the band, and the
        segment-sample total of those rows.

    Raises
    ------
    ValueError
        If ``order`` is not ``-1`` or ``0``, or the band contains no plan
        frequency. See also ``multitaper_level``.
    """
    _require_sample_order(order)
    freqs = np.asarray(plan["f"], dtype=np.float64)
    lengths = np.asarray(plan["L"], dtype=np.int64)
    keep = np.flatnonzero((freqs >= f_min) & (freqs <= f_max))
    if keep.size == 0:
        raise ValueError(f"no plan frequency lies in [{f_min}, {f_max}].")
    levels = np.empty(keep.size, dtype=np.float64)
    samples = 0
    windows: Dict[int, np.ndarray] = {}
    for row, index in enumerate(keep.tolist()):
        length = int(lengths[index])
        tapers = windows.get(length)
        if tapers is None:
            tapers = dpss_tapers(length)
            windows[length] = tapers
        starts = np.asarray(plan["D"][index], dtype=np.int64)
        levels[row] = multitaper_level(
            x, fs, float(freqs[index]), starts, length, tapers, order=order
        )
        samples += int(starts.size) * length
    return MultitaperBand(
        f=freqs[keep].copy(),
        level=levels,
        segment_samples=int(samples),
        n_bins=int(keep.size),
    )
