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
"""Plan-interval coverage on the B white-noise rows."""

from __future__ import annotations

import numpy as np
import pytest

from speckit.analysis import SpectrumAnalyzer
from speckit.diagnostics import _placed_tap_eigenvalues, _row_plan_quantiles
from speckit.response import BinResponse

_N = 4096
_FS = 200.0
_N_REC = 4000
_N_MC = 400000
_SEED = 20261229
_ROWS = (0, 144, 145)
_CONF = 0.95


def _b_plan():
    analyzer = SpectrumAnalyzer(np.zeros(_N), _FS, scheduler="vectorized_ltf")
    return analyzer, analyzer.spectral_plan()


def _row_tap(analyzer, plan, index):
    length = int(plan.L[index])
    window, _s1, s2 = analyzer._window_powers(length)
    tap = np.ascontiguousarray(
        BinResponse(
            window, float(plan.fs), float(plan.f[index]), order=int(plan.order)
        )._tap,
        dtype=np.complex128,
    )
    starts = np.asarray(plan.D[index], dtype=np.int64)
    return window, s2, tap, starts


def _tap_gxx(tap, starts, s2, series):
    acc = 0.0
    length = int(tap.size)
    for start in starts.tolist():
        begin = int(start)
        coef = np.dot(tap, series[begin : begin + length])
        acc += float(coef.real * coef.real + coef.imag * coef.imag)
    xx = acc / float(starts.size)
    return 2.0 * xx / (_FS * float(s2))


def _coverage(samples, q_low, q_high, target):
    low = samples / q_high
    high = samples / q_low
    return float(np.mean((low <= target) & (target <= high)))


def _mc_quantiles(weights, n_draw, seed):
    rng = np.random.default_rng(seed)
    positive = weights[weights > 1e-15]
    chunks = []
    remaining = int(n_draw)
    batch = 20000
    while remaining > 0:
        take = min(batch, remaining)
        draws = rng.chisquare(1.0, size=(take, positive.size)) @ positive
        chunks.append(draws)
        remaining -= take
    sample = np.concatenate(chunks)
    return np.quantile(sample, [0.025, 0.975])


def test_plan_interval_covers_b_rows_and_matches_mc_quantiles():
    """Coverage of the measured mean stays within three binomial standard errors.

    The B design is ``N = 4096``, ``fs = 200`` Hz, explicit
    ``vectorized_ltf``, and otherwise default analyzer settings. Each of
    4000 records is a real standard Gaussian draw from
    ``default_rng(20261229)``. ``Gxx`` is the placed-tap density. The
    plan quantiles are those of ``Gxx`` divided by the measured mean.
    """
    analyzer, plan = _b_plan()
    rows = {}
    for index in _ROWS:
        window, s2, tap, starts = _row_tap(analyzer, plan, index)
        law = _row_plan_quantiles(
            window,
            float(plan.fs),
            float(plan.f[index]),
            int(plan.order),
            starts,
            _CONF,
        )
        exact = _row_plan_quantiles(
            window,
            float(plan.fs),
            float(plan.f[index]),
            int(plan.order),
            starts,
            _CONF,
            exact=True,
        )
        weights = _placed_tap_eigenvalues(tap, starts, s2)
        rows[index] = {
            "s2": s2,
            "tap": tap,
            "starts": starts,
            "law": law,
            "exact": exact,
            "weights": weights,
        }

    rng = np.random.default_rng(_SEED)
    samples = {index: np.empty(_N_REC, dtype=np.float64) for index in _ROWS}
    for trial in range(_N_REC):
        series = rng.standard_normal(_N)
        for index in _ROWS:
            row = rows[index]
            samples[index][trial] = _tap_gxx(
                row["tap"], row["starts"], row["s2"], series
            )

    g0 = 2.0 / _FS
    half_width = 3.0 * np.sqrt(_CONF * (1.0 - _CONF) / _N_REC)
    failures = []
    for index in _ROWS:
        row = rows[index]
        measured_mean = row["law"].g * g0
        plan_cov = _coverage(
            samples[index], row["law"].q_low, row["law"].q_high, measured_mean
        )
        exact_cov = _coverage(
            samples[index],
            row["exact"].q_low,
            row["exact"].q_high,
            measured_mean,
        )
        if abs(plan_cov - _CONF) > half_width:
            failures.append((index, plan_cov, half_width))
        assert abs(exact_cov - _CONF) <= half_width, (index, exact_cov, half_width)

        mc_g0 = _mc_quantiles(row["weights"], _N_MC, _SEED + 17 + index)
        mc_low = float(mc_g0[0] / row["exact"].g)
        mc_high = float(mc_g0[1] / row["exact"].g)
        assert row["exact"].q_low == pytest.approx(mc_low, rel=0.01, abs=1e-4)
        assert row["exact"].q_high == pytest.approx(mc_high, rel=0.01, abs=1e-4)

    assert failures == [], failures
