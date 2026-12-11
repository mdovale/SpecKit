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
"""Flat-spectrum identity and the overlap variance of the DPSS average."""

from __future__ import annotations

import numpy as np
import pytest

from speckit.core import _overlap_dof
from speckit.multitaper import (
    N_TAPERS,
    NW,
    dpss_tapers,
    multitaper_dof,
    multitaper_means,
    multitaper_row,
    multitaper_variance,
)
from speckit.plan_risk import predicted_means, segment_starts
from speckit.schedulers import vectorized_ltf_plan


def _flat(level: float):
    def spectrum(freq: np.ndarray) -> np.ndarray:
        return np.full(np.shape(freq), level, dtype=np.float64)

    return spectrum


def _frozen_white_row():
    """One interior row of the white comparison plan."""
    fs = 256.0
    plan = vectorized_ltf_plan(
        N=256 * 200,
        fs=fs,
        olap=0.5,
        bmin=1.0,
        Lmin=1,
        Jdes=48,
        Kdes=40,
    )
    freqs = np.asarray(plan["f"], dtype=np.float64)
    lengths = np.asarray(plan["L"], dtype=np.int64)
    keep = np.flatnonzero((freqs >= 8.0) & (freqs <= 64.0))
    index = int(keep[keep.size // 2])
    starts = np.asarray(plan["D"][index], dtype=np.int64)
    return fs, float(freqs[index]), int(lengths[index]), starts


def test_flat_spectrum_returns_g_for_hann_and_dpss():
    """Hann window and three DPSS tapers, no detrend, one interior bin.

    The energy in the DFT of a windowed tone equals ``L * S2``. Dividing
    by ``L * S2`` therefore returns a flat one-sided ``G`` with no extra
    scale factor. For ``L = 256`` the FFT residual is near ``1e-16``.
    The test uses ``1e-12``, which is looser than that residual and
    still tight enough to catch a missing or extra factor of 2. At
    ``L = 21`` the three DPSS sums of squares are about 1.000, 0.997,
    and 0.972. Each taper keeps that ``S2``, and the average still
    returns ``G``.
    """
    fs = 256.0
    level = 2.0 / fs
    spectrum = _flat(level)
    hann = np.hanning(256)
    freqs = np.array([32.0, 32.5], dtype=np.float64)
    means = multitaper_means(hann, fs, freqs, spectrum)
    assert means == pytest.approx(level, rel=1e-12)
    direct = predicted_means(hann, fs, freqs, spectrum, order=-1)
    assert means == pytest.approx(direct, rel=1e-12)

    long = dpss_tapers(256)
    assert long.shape == (N_TAPERS, 256)
    assert NW == 2.0
    assert N_TAPERS == 3
    averaged = multitaper_means(long, fs, freqs, spectrum)
    assert averaged == pytest.approx(level, rel=1e-12)

    short = dpss_tapers(21)
    sums = np.sum(short * short, axis=1)
    assert sums[0] == pytest.approx(1.0, abs=5e-4)
    assert sums[1] == pytest.approx(0.997, abs=2e-3)
    assert sums[2] == pytest.approx(0.972, abs=2e-3)
    assert float(np.max(np.abs(sums - 1.0))) > 1e-2
    short_freq = np.array([32.0], dtype=np.float64)
    for taper in short:
        one = predicted_means(taper, fs, short_freq, spectrum, order=-1)
        assert one[0] == pytest.approx(level, rel=1e-12)
    assert multitaper_means(short, fs, short_freq, spectrum)[0] == pytest.approx(
        level, rel=1e-12
    )


def test_one_hann_taper_matches_overlap_dof():
    """One Hann taper on a frozen plan row.

    The variance is ``2 * G**2 / nu`` with ``nu`` from ``_overlap_dof``
    and that row's starts. ``G`` is the flat one-sided level.
    """
    fs, freq, length, starts = _frozen_white_row()
    window = np.hanning(length)
    level = 2.0 / fs
    nu = _overlap_dof(window, starts)
    assert multitaper_dof(window, starts) == pytest.approx(nu, rel=1e-12)
    assert multitaper_variance(window, starts, level) == pytest.approx(
        2.0 * level**2 / nu, rel=1e-12
    )
    row = multitaper_row(window, fs, freq, starts, _flat(level))
    assert row.mean == pytest.approx(level, rel=1e-12)
    assert row.nu == pytest.approx(nu, rel=1e-12)
    assert row.var == pytest.approx(2.0 * row.mean**2 / nu, rel=1e-12)


def test_orthonormal_tapers_with_no_overlap():
    """``M`` orthonormal tapers and ``K`` segments that do not overlap.

    The start gap equals ``L``, so every pair of segments falls outside
    the tapers. ``rho_ab(0)`` is 1 on the diagonal and 0 off it, and
    the variance is ``G**2 / (M * K)``.
    """
    length = 16
    segments = 4
    level = 0.25
    tapers = np.eye(length, dtype=np.float64)[:N_TAPERS]
    starts = np.arange(segments, dtype=np.int64) * length
    variance = multitaper_variance(tapers, starts, level)
    assert variance == pytest.approx(level**2 / (N_TAPERS * segments), rel=1e-12)
    assert multitaper_dof(tapers, starts) == pytest.approx(
        2.0 * N_TAPERS * segments, rel=1e-12
    )


def test_identical_tapers_keep_the_single_taper_variance():
    """Three copies of one Hann window are one estimator.

    The cross-correlation is the window autocorrelation, so the average
    does not gain a factor of ``M`` in ``nu``.
    """
    length = 64
    window = np.hanning(length)
    tapers = np.vstack([window, window, window])
    starts = segment_starts(length * 8, length, 0.5)
    level = 1.0
    single = multitaper_variance(window, starts, level)
    copied = multitaper_variance(tapers, starts, level)
    assert copied == pytest.approx(single, rel=1e-12)
    assert multitaper_dof(tapers, starts) == pytest.approx(
        _overlap_dof(window, starts), rel=1e-12
    )


def test_variance_matches_the_pairwise_sum():
    """The double sum over tapers and the actual start gaps.

    The expected value loops over every pair. The implementation groups
    those pairs by lag. Both include the positive lag and the negative
    lag.
    """
    tapers = np.array(
        [
            [1.0, 2.0, 0.0, -1.0, 0.5, 0.0, 0.0, 1.0],
            [0.0, -1.0, 1.0, 0.25, 0.0, 2.0, -0.5, 0.0],
            [1.0, 0.0, 1.0, 0.0, -1.0, 0.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    starts = np.array([0, 3, 10], dtype=np.int64)
    level = 0.5
    length = int(tapers.shape[1])
    energy = np.sum(tapers * tapers, axis=1)

    def rho(first: int, second: int, lag: int) -> float:
        if abs(lag) >= length:
            return 0.0
        if lag >= 0:
            product = np.dot(tapers[first, : length - lag], tapers[second, lag:])
        else:
            shift = -lag
            product = np.dot(tapers[first, shift:], tapers[second, : length - shift])
        return float(product / np.sqrt(energy[first] * energy[second]))

    total = 0.0
    n_tapers = int(tapers.shape[0])
    n_starts = int(starts.size)
    for first in range(n_tapers):
        for second in range(n_tapers):
            for left in range(n_starts):
                for right in range(n_starts):
                    gap = int(starts[left] - starts[right])
                    value = rho(first, second, gap)
                    total += value * value
    expected = level**2 / float(n_tapers * n_starts) ** 2 * total
    assert multitaper_variance(tapers, starts, level) == pytest.approx(
        expected, rel=1e-12
    )


def test_overlapped_dpss_row_is_not_two_mk():
    """A frozen row with overlap 0.5 keeps the double sum.

    ``nu = 2 * M * K`` is the value for segments that do not overlap.
    This row's starts share samples, so the DPSS mean returns a smaller
    ``nu``.
    """
    fs, freq, length, starts = _frozen_white_row()
    ordered = np.sort(starts)
    assert int(np.min(np.diff(ordered))) < length
    tapers = dpss_tapers(length)
    level = 2.0 / fs
    row = multitaper_row(tapers, fs, freq, starts, _flat(level))
    separate = 2.0 * N_TAPERS * int(starts.size)
    assert row.nu < separate
    assert row.nu != pytest.approx(separate)
    assert row.var == pytest.approx(2.0 * row.mean**2 / row.nu, rel=1e-12)


def test_detrend_order_is_rejected():
    window = np.hanning(32)
    freqs = np.array([4.0], dtype=np.float64)
    with pytest.raises(ValueError, match="order=-1"):
        multitaper_means(window, 32.0, freqs, _flat(1.0), order=0)
