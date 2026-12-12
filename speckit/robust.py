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
"""Median of Hann group means on the segments a plan already chose.

``robust_level``, ``robust_band``, and ``RobustBand`` are imported from
``speckit.robust``. They are not on ``import speckit``, because the
public estimator is the WOSA mean in
``docs/reference/spectral-contract.md``. ``SpectrumAnalyzer`` still returns its default WOSA mean
from ``vectorized_ltf_plan``, which uses a Kaiser window with
``psll = 200``. The comparison here is against a Hann WOSA mean of the
same replicates, not against that default. On the seeded white series
with twenty impulses, the robust band error is lower than the Hann WOSA
error. On the same series without impulses it is 2.3 times higher. The
half-bin tone stays with the WOSA level of the same replicates. The
comparison is in ``docs/handoffs/20261211c_robust-replicates.md``.

For one plan row, segment ``k`` starts at ``D[k]`` and has length ``L``.
``segment_coefficients`` returns the direct coefficient

    X_k = sum_n y[n] w[n] exp(-i omega n)

after the Hann window. The one-sided replicate is

    p_k = 2 * |X_k|**2 / (fs * S2)

with ``S2 = sum(w**2)``. That is the same scale as ``SpectrumResult.Gxx``.
The Hann WOSA level is the ordinary mean of every ``p_k``. The robust
level sorts the starts, keeps the first ``16 * floor(K / 16)`` segments,
and returns ``numpy.median`` of the means of those contiguous groups.
A short last group is dropped. The level is not divided by ``ln(2)`` or
by the gamma median of a group mean.

The formulas are for an auto-spectrum at ``order=-1``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Tuple

import numpy as np

from speckit.core import segment_coefficients

# Replicates per group. The median is taken over the group means.
GROUP_LENGTH = 16


@dataclass(frozen=True)
class RobustBand:
    """Hann WOSA mean and robust level on one band.

    ``f`` holds the plan frequencies inside the band, inclusive.
    ``wosa`` is the mean of the one-sided replicates at each frequency,
    including a remainder shorter than 16. ``robust`` is the median of
    the group means, after that remainder is dropped. ``groups`` is
    ``floor(K / 16)`` at each frequency. ``segment_samples`` sums
    ``K * L`` over the band and counts the remainder segments too.
    ``group_length`` is 16.
    """

    f: np.ndarray
    wosa: np.ndarray
    robust: np.ndarray
    groups: np.ndarray
    segment_samples: int
    group_length: int

    def squared_error(self, truth: float) -> Tuple[float, float]:
        """Unweighted mean squared error of each level against ``truth``.

        The average runs over the plan frequencies in ``f``. ``truth`` is
        the one-sided spectrum those frequencies are scored against.

        Parameters
        ----------
        truth : float
            One-sided level, constant across the band.

        Returns
        -------
        wosa_error, robust_error : float
            Mean of ``(level - truth)**2`` for the WOSA mean and for the
            robust level.
        """
        level = float(truth)
        wosa_error = float(np.mean((self.wosa - level) ** 2))
        robust_error = float(np.mean((self.robust - level) ** 2))
        return wosa_error, robust_error


def _require_order(order: int) -> None:
    if int(order) != -1:
        raise ValueError(
            f"Robust replicates are implemented for order=-1. Got order={order!r}."
        )


def _as_replicates(replicates: np.ndarray) -> np.ndarray:
    values = np.asarray(replicates, dtype=np.float64)
    if values.ndim != 1 or values.size < 1:
        raise ValueError("replicates must be a non-empty 1D array.")
    if not np.all(np.isfinite(values)):
        raise ValueError("replicates must be finite.")
    return values


def group_means(replicates: np.ndarray) -> np.ndarray:
    """Means of contiguous groups of 16 one-sided replicates.

    ``replicates`` is already in start order. The number of groups is
    ``floor(K / 16)``. The first ``16`` times that many values are kept,
    and the tail is dropped. A tail would be a shorter group, and a
    shorter group has a different sampling distribution.

    Parameters
    ----------
    replicates : (K,) ndarray
        One-sided segment periodograms, sorted by segment start.

    Returns
    -------
    (g,) ndarray
        One ordinary mean per group. ``g = floor(K / 16)``.

    Raises
    ------
    ValueError
        If ``replicates`` is not a non-empty 1D array of finite values,
        or if it is shorter than one group of 16.
    """
    values = _as_replicates(replicates)
    groups = int(values.shape[0]) // GROUP_LENGTH
    if groups < 1:
        raise ValueError(
            f"need at least {GROUP_LENGTH} replicates to form one group, "
            f"got {int(values.shape[0])}."
        )
    used = values[: groups * GROUP_LENGTH]
    return used.reshape(groups, GROUP_LENGTH).mean(axis=1)


def robust_level(replicates: np.ndarray) -> float:
    """Median of the means of groups of 16 replicates.

    The replicates are in start order. ``numpy.median`` returns the
    middle group mean when the number of groups is odd, and the average
    of the two middle group means when it is even. A value that is the
    same in every replicate is returned unchanged. The result is not
    divided by ``ln(2)`` or by a gamma median.

    Parameters
    ----------
    replicates : (K,) ndarray
        One-sided segment periodograms, sorted by segment start.

    Returns
    -------
    float
        One-sided robust level.

    Raises
    ------
    ValueError
        If ``replicates`` cannot form one group of 16. See
        ``group_means``.
    """
    return float(np.median(group_means(replicates)))


def wosa_level(replicates: np.ndarray) -> float:
    """Ordinary mean of the one-sided replicates.

    This is the Hann WOSA level of the same replicates. The mean keeps
    a tail shorter than 16. The robust level drops that tail before
    taking group means.

    Parameters
    ----------
    replicates : (K,) ndarray
        One-sided segment periodograms.

    Returns
    -------
    float
        One-sided WOSA level.

    Raises
    ------
    ValueError
        If ``replicates`` is not a non-empty 1D array of finite values.
    """
    return float(np.mean(_as_replicates(replicates)))


def one_sided_replicates(coefficients: np.ndarray, fs: float, s2: float) -> np.ndarray:
    """One-sided periodogram of each direct coefficient.

    The scale is the auto-spectrum scale of ``SpectrumResult.Gxx``,

        p_k = 2 * |X_k|**2 / (fs * S2)

    with ``S2 = sum(w**2)``. No further factor is applied.

    Parameters
    ----------
    coefficients : (K,) ndarray
        Complex direct coefficients from ``segment_coefficients``.
    fs : float
        Sampling frequency in Hz. Must be positive.
    s2 : float
        Sum of squares of the window. Must be positive.

    Returns
    -------
    (K,) ndarray
        One-sided replicate of each coefficient, in the same order.

    Raises
    ------
    ValueError
        If ``fs`` or ``s2`` is not a positive finite value, or if
        ``coefficients`` is not a 1D array.
    """
    coef = np.asarray(coefficients)
    if coef.ndim != 1:
        raise ValueError("coefficients must be a 1D array.")
    scale = float(fs) * float(s2)
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"fs * S2 must be positive and finite, got {scale!r}.")
    return 2.0 * np.abs(coef) ** 2 / scale


def _order_by_starts(coefficients: np.ndarray, starts: np.ndarray) -> np.ndarray:
    order = np.argsort(starts, kind="mergesort")
    return coefficients[order]


def hann_replicates(
    x: np.ndarray,
    fs: float,
    freq: float,
    starts: np.ndarray,
    length: int,
    *,
    order: int = -1,
) -> np.ndarray:
    """One-sided Hann replicates of one series at one frequency.

    The window is ``numpy.hanning(length)``. The coefficients come from
    ``segment_coefficients``. The returned array is sorted by segment
    start, which is the order ``robust_level`` groups.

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
    order : int, optional
        Detrend order. Only ``-1`` (window only) is available. Defaults
        to ``-1``.

    Returns
    -------
    (K,) ndarray
        One-sided replicates in start order.

    Raises
    ------
    ValueError
        If ``order`` is not ``-1``, the series or the starts are not 1D,
        ``fs`` is not positive, or ``freq`` is not a finite non-negative
        value.
    """
    _require_order(order)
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
    if length < 1:
        raise ValueError(f"segment length must be positive, got L={length}.")
    weights = np.ascontiguousarray(np.hanning(length), dtype=np.float64)
    s2 = float(np.dot(weights, weights))
    omega = 2.0 * np.pi * float(freq) / float(fs)
    coefficients, _ = segment_coefficients(
        series, None, indexed, length, weights, omega, int(order)
    )
    ordered = _order_by_starts(coefficients, indexed)
    return one_sided_replicates(ordered, float(fs), s2)


def robust_band(
    x: np.ndarray,
    fs: float,
    plan: Dict[str, Any],
    f_min: float,
    f_max: float,
    *,
    order: int = -1,
) -> RobustBand:
    """Hann WOSA mean and robust level at each plan frequency in a band.

    The plan is used as stored. Segment starts are the ``D`` row of each
    frequency, and the window is Hann. Frequencies outside
    ``[f_min, f_max]`` are left out. The band is inclusive.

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
        Detrend order. Only ``-1`` is available. Defaults to ``-1``.

    Returns
    -------
    RobustBand
        WOSA and robust one-sided levels, the group count at each
        frequency, and the segment-sample total of the plan rows.

    Raises
    ------
    ValueError
        If ``order`` is not ``-1``, or if the band contains no plan
        frequency.
    """
    _require_order(order)
    freqs = np.asarray(plan["f"], dtype=np.float64)
    lengths = np.asarray(plan["L"], dtype=np.int64)
    keep = np.flatnonzero((freqs >= f_min) & (freqs <= f_max))
    if keep.size == 0:
        raise ValueError(f"no plan frequency lies in [{f_min}, {f_max}].")
    wosa = np.empty(keep.size, dtype=np.float64)
    robust = np.empty(keep.size, dtype=np.float64)
    groups = np.empty(keep.size, dtype=np.int64)
    samples = 0
    for row, index in enumerate(keep.tolist()):
        length = int(lengths[index])
        starts = np.asarray(plan["D"][index], dtype=np.int64)
        replicates = hann_replicates(
            x, fs, float(freqs[index]), starts, length, order=-1
        )
        wosa[row] = wosa_level(replicates)
        robust[row] = robust_level(replicates)
        groups[row] = int(replicates.shape[0]) // GROUP_LENGTH
        samples += int(starts.size) * length
    return RobustBand(
        f=np.ascontiguousarray(freqs[keep], dtype=np.float64),
        wosa=wosa,
        robust=robust,
        groups=groups,
        segment_samples=int(samples),
        group_length=GROUP_LENGTH,
    )
