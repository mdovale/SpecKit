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
"""Default LTF plan, plan interval methods, and edge coverage."""

from __future__ import annotations

import inspect

import numpy as np
import pytest
from scipy.stats import chi2

from speckit import SpectrumAnalyzer, compute_spectrum
from speckit.diagnostics import _row_plan_quantiles
from speckit.response import BinResponse
from speckit.schedulers import ltf_plan

_N = 4096
_FS = 200.0
_N_REC = 4000
_SEED = 20261229
_CONF = 0.95


def _tap_gxx(tap, starts, s2, series):
    acc = 0.0
    length = int(tap.size)
    for start in starts.tolist():
        begin = int(start)
        coef = np.dot(tap, series[begin : begin + length])
        acc += float(coef.real * coef.real + coef.imag * coef.imag)
    xx = acc / float(starts.size)
    return 2.0 * xx / (_FS * float(s2))


def test_default_scheduler_matches_explicit_ltf_and_keeps_vectorized():
    """The analyzer default is ``ltf``. ``vectorized_ltf`` stays available."""
    data = np.zeros(_N)
    default = SpectrumAnalyzer(data, _FS)
    explicit = SpectrumAnalyzer(data, _FS, scheduler="ltf")
    vectorized = SpectrumAnalyzer(data, _FS, scheduler="vectorized_ltf")
    assert default.config["scheduler"] == "ltf"
    plan = default.plan()
    other = explicit.plan()
    for key in ("f", "L", "K"):
        assert np.array_equal(plan[key], other[key])
    assert all(np.array_equal(a, b) for a, b in zip(plan["D"], other["D"]))
    olap = float(default.config["final_olap"])
    expected = ltf_plan(N=_N, fs=_FS, olap=olap, bmin=1.0, Lmin=1, Jdes=500, Kdes=100)
    assert np.array_equal(plan["f"], expected["f"])
    assert not np.array_equal(plan["L"], vectorized.plan()["L"])
    signature = inspect.signature(compute_spectrum(np.ones(64), 8.0).gxx_interval)
    assert signature.parameters["method"].default == "plan"
    assert signature.parameters["target"].default == "measured"
    assert signature.parameters["method"].kind is inspect.Parameter.KEYWORD_ONLY
    assert signature.parameters["target"].kind is inspect.Parameter.KEYWORD_ONLY


def test_overlap_method_keeps_the_chi_square_bounds():
    """``method='overlap'`` is the 1.1.0 chi-square interval on ``nu``."""
    rng = np.random.default_rng(4)
    result = compute_spectrum(rng.standard_normal(2048), 64.0, Jdes=32, Kdes=16)
    low, high = result.gxx_interval(0.95, method="overlap")
    nu = np.asarray(result.nu, dtype=np.float64)
    gxx = np.asarray(result.Gxx, dtype=np.float64)
    np.testing.assert_allclose(low, nu * gxx / chi2.ppf(0.975, nu))
    np.testing.assert_allclose(high, nu * gxx / chi2.ppf(0.025, nu))
    with pytest.raises(ValueError, match="method"):
        result.gxx_interval(0.95, method="satterthwaite")
    with pytest.raises(ValueError, match="target"):
        result.gxx_interval(0.95, target="colored")


def test_plan_interval_matches_row_quantiles_and_divides_white_by_gain():
    """Plan bounds are ``Gxx / q``. White bounds divide those by ``g``."""
    rng = np.random.default_rng(7)
    analyzer = SpectrumAnalyzer(rng.standard_normal(_N), _FS)
    result = analyzer.compute()
    low, high = result.gxx_interval(_CONF)
    low_w, high_w = result.gxx_interval(_CONF, target="white")
    low_o, high_o = result.gxx_interval(_CONF, method="overlap")
    low_ow, high_ow = result.gxx_interval(_CONF, method="overlap", target="white")
    order = int(analyzer.config["order"])
    for index in (0, result.nf // 2, result.nf - 1):
        window = analyzer._window_powers(int(result.L[index]))[0]
        law = _row_plan_quantiles(
            window,
            _FS,
            float(result.f[index]),
            order,
            np.asarray(result.D[index], dtype=np.int64),
            _CONF,
        )
        gxx = float(result.Gxx[index])
        assert low[index] == pytest.approx(gxx / law.q_high, rel=1e-12)
        assert high[index] == pytest.approx(gxx / law.q_low, rel=1e-12)
        assert low_w[index] == pytest.approx(low[index] / law.g, rel=1e-12)
        assert high_w[index] == pytest.approx(high[index] / law.g, rel=1e-12)
        assert low_ow[index] == pytest.approx(low_o[index] / law.g, rel=1e-12)
        assert high_ow[index] == pytest.approx(high_o[index] / law.g, rel=1e-12)
    again_low, again_high = result.gxx_interval(_CONF)
    np.testing.assert_array_equal(again_low, low)
    np.testing.assert_array_equal(again_high, high)
    assert list(result._plan_quantile_cache) == [_CONF]


def test_plan_interval_covers_default_edge_rows():
    """Measured-mean coverage on the default-plan DC and Nyquist rows.

    ``N = 4096``, ``fs = 200`` Hz, default analyzer settings. Each of
    4000 records is a real standard Gaussian draw from
    ``default_rng(20261229)``. Rows 0, 144, and 145 are the first bin
    and the two Nyquist-edge bins. Coverage of the measured mean and of
    the interior white level must stay within three binomial standard
    errors of 0.95.
    """
    analyzer = SpectrumAnalyzer(np.zeros(_N), _FS)
    plan = analyzer.spectral_plan()
    rows = (0, plan.f.size - 2, plan.f.size - 1)
    laws = {}
    taps = {}
    starts = {}
    s2s = {}
    for index in rows:
        window, _s1, s2 = analyzer._window_powers(int(plan.L[index]))
        tap = np.ascontiguousarray(
            BinResponse(window, _FS, float(plan.f[index]), order=int(plan.order))._tap,
            dtype=np.complex128,
        )
        row_starts = np.asarray(plan.D[index], dtype=np.int64)
        laws[index] = _row_plan_quantiles(
            window, _FS, float(plan.f[index]), int(plan.order), row_starts, _CONF
        )
        taps[index] = tap
        starts[index] = row_starts
        s2s[index] = s2

    rng = np.random.default_rng(_SEED)
    samples = {index: np.empty(_N_REC, dtype=np.float64) for index in rows}
    for trial in range(_N_REC):
        series = rng.standard_normal(_N)
        for index in rows:
            samples[index][trial] = _tap_gxx(
                taps[index], starts[index], s2s[index], series
            )

    g0 = 2.0 / _FS
    half_width = 3.0 * np.sqrt(_CONF * (1.0 - _CONF) / _N_REC)
    failures = []
    for index in rows:
        measured_mean = laws[index].g * g0
        low = samples[index] / laws[index].q_high
        high = samples[index] / laws[index].q_low
        measured_cov = float(np.mean((low <= measured_mean) & (measured_mean <= high)))
        white_cov = float(
            np.mean((low / laws[index].g <= g0) & (g0 <= high / laws[index].g))
        )
        if (
            abs(measured_cov - _CONF) > half_width
            or abs(white_cov - _CONF) > half_width
        ):
            failures.append((index, measured_cov, white_cov, half_width))
    assert failures == [], failures


def test_diagnose_plan_reports_window_half_width_and_keeps_bmin():
    """The first-null diagnostic is on the default plan. ``bmin`` stays 1."""
    analyzer = SpectrumAnalyzer(np.zeros(_N), _FS)
    report = analyzer.diagnose_plan()
    assert analyzer.config["bmin"] == 1.0
    assert report.window_half_width == pytest.approx(8.147489, abs=5e-6)
    assert report.below_half_width is not None
    assert int(np.sum(report.below_half_width)) == 14
    np.testing.assert_array_equal(
        report.below_half_width, report.plan.b < report.window_half_width
    )
