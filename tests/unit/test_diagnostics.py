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
"""Plan diagnostics against a finite-record tap oracle."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import chi2

from speckit.analysis import SpectrumAnalyzer
from speckit.core import _overlap_dof
from speckit.diagnostics import (
    PlanDiagnostics,
    _exact_law_selected,
    _imhof_quantile,
    _row_plan_quantiles,
    _weighted_chi2_cdf,
    _weighted_chi2_quantile,
    diagnose_plan,
)
from speckit.response import BinResponse

_EPS = float(np.finfo(np.float64).eps)


def _analyzer(n=512, fs=256.0, **kwargs):
    rng = np.random.default_rng(20261228)
    data = rng.standard_normal(n)
    defaults = {"Jdes": 16, "Kdes": 8, "order": 0, "win": "hann", "olap": 0.5}
    defaults.update(kwargs)
    return SpectrumAnalyzer(data, fs, **defaults)


def _place(tap, start, n_record):
    placed = np.zeros(n_record, dtype=np.complex128)
    placed[start : start + tap.size] = tap
    return placed


def _oracle_moment_sum(taps_a, starts_a, taps_b, starts_b, n_record):
    total = 0.0
    placed_a = [_place(taps_a, int(start), n_record) for start in starts_a]
    placed_b = [_place(taps_b, int(start), n_record) for start in starts_b]
    for vec_a in placed_a:
        for vec_b in placed_b:
            herm = np.vdot(vec_a, vec_b)
            trans = np.dot(vec_a, vec_b)
            total += abs(herm) ** 2 + abs(trans) ** 2
    return float(total)


def _row_tap(analyzer, plan, index):
    length = int(plan.L[index])
    window, _s1, s2 = analyzer._window_powers(length)
    response = BinResponse(
        window, float(plan.fs), float(plan.f[index]), order=int(plan.order)
    )
    tap = np.ascontiguousarray(response._tap, dtype=np.complex128)
    return window, s2, response, tap


def test_default_kaiser_row_near_20hz_matches_the_handoff_fixture():
    analyzer = SpectrumAnalyzer(np.zeros(4096), 200.0)
    report = diagnose_plan(analyzer)
    freq = report.plan.f
    index = int(np.argmin(np.abs(freq - 20.0)))
    assert int(report.plan.L[index]) == 332
    assert int(report.plan.K[index]) == 49
    assert report.nu[index] == pytest.approx(88.50, abs=0.005)
    result = analyzer.compute()
    np.testing.assert_allclose(report.nu, result.nu, rtol=1e-14, atol=0.0)
    np.testing.assert_allclose(report.window_enbw, result.ENBW, rtol=1e-14, atol=0.0)


def test_nu_enbw_and_white_gain_match_analyzer_windows_and_taps():
    analyzer = _analyzer(order=0)
    report = diagnose_plan(analyzer)
    plan = report.plan
    for i in range(plan.f.size):
        window, s2, response, tap = _row_tap(analyzer, plan, i)
        starts = plan.D[i]
        assert report.nu[i] == pytest.approx(_overlap_dof(window, starts), rel=1e-14)
        assert report.enbw[i] == pytest.approx(response.enbw, rel=1e-14)
        assert report.window_enbw[i] == pytest.approx(response.window_enbw, rel=1e-14)
        power = float(np.vdot(tap, tap).real)
        assert report.white_gain[i] == pytest.approx(power / s2, rel=1e-14)
        assert report.nominal_relative_psd_std[i] == pytest.approx(
            np.sqrt(2.0 / report.nu[i]), rel=1e-14
        )


def test_relative_std_and_adjacent_correlation_match_placed_tap_oracle():
    analyzer = _analyzer(n=384, fs=128.0, Jdes=12, Kdes=6, order=0, olap=0.6)
    report = diagnose_plan(analyzer, adjacent=True, max_delay=4.0 / 128.0)
    plan = report.plan
    n_record = int(plan.N)
    moment = []
    for i in range(plan.f.size):
        _window, _s2, _response, tap = _row_tap(analyzer, plan, i)
        starts = plan.D[i]
        total = _oracle_moment_sum(tap, starts, tap, starts, n_record)
        moment.append(total)
        power = float(np.vdot(tap, tap).real)
        expected = np.sqrt(total) / (starts.size * power)
        allowance = 64.0 * _EPS * max(1.0, expected) * starts.size
        assert report.relative_psd_std[i] == pytest.approx(
            expected, rel=1e-12, abs=allowance
        )
        delay = 4
        if delay >= tap.size:
            gain = 0.0
        else:
            inner = np.dot(tap[:-delay], np.conj(tap[delay:]))
            gain = abs(inner) / power
        assert report.delay_gain[i] == pytest.approx(gain, rel=1e-12, abs=1e-14)

    assert report.adjacent_correlation is not None
    for i in range(plan.f.size - 1):
        _w0, _s0, _r0, tap_a = _row_tap(analyzer, plan, i)
        _w1, _s1, _r1, tap_b = _row_tap(analyzer, plan, i + 1)
        cross = _oracle_moment_sum(tap_a, plan.D[i], tap_b, plan.D[i + 1], n_record)
        expected = cross / np.sqrt(moment[i] * moment[i + 1])
        assert report.adjacent_correlation[i] == pytest.approx(
            expected, rel=1e-11, abs=1e-12
        )


def test_edge_rows_keep_the_second_covariance_term():
    analyzer = SpectrumAnalyzer(np.zeros(4096), 200.0)
    report = diagnose_plan(analyzer)
    first = 0
    last = report.plan.f.size - 1
    assert report.near_dc[first]
    assert report.near_nyquist[last]
    assert report.white_gain[first] == pytest.approx(0.7612, abs=5e-4)
    scatter_first = (
        report.relative_psd_std[first] / report.nominal_relative_psd_std[first]
    )
    scatter_last = report.relative_psd_std[last] / report.nominal_relative_psd_std[last]
    assert scatter_first == pytest.approx(1.156, abs=0.01)
    assert scatter_last == pytest.approx(1.390, abs=0.005)
    interior = int(np.argmin(np.abs(report.plan.f - 20.0)))
    scatter_mid = (
        report.relative_psd_std[interior] / report.nominal_relative_psd_std[interior]
    )
    assert scatter_mid == pytest.approx(1.0, abs=0.05)


def test_delay_gain_matches_window_autocorrelation_without_detrend():
    analyzer = _analyzer(
        order=-1, win=lambda length: np.ones(length), olap=0.0, Jdes=8, Kdes=4
    )
    delay_samples = 8
    fs = float(analyzer.fs)
    report = diagnose_plan(analyzer, max_delay=delay_samples / fs)
    plan = report.plan
    for i in range(plan.f.size):
        window, s2, _response, _tap = _row_tap(analyzer, plan, i)
        length = int(window.size)
        if delay_samples >= length:
            expected = 0.0
        else:
            rho = float(np.dot(window[:-delay_samples], window[delay_samples:]))
            expected = abs(rho) / s2
        assert report.delay_gain[i] == pytest.approx(expected, rel=1e-12)


def test_subset_band_filters_rows_and_work():
    analyzer = _analyzer()
    full = diagnose_plan(analyzer, adjacent=True)
    fmin = float(full.plan.f[2])
    fmax = float(full.plan.f[5])
    subset = diagnose_plan(analyzer, band=(fmin, fmax), adjacent=True)
    mask = (full.plan.f >= fmin) & (full.plan.f <= fmax)
    np.testing.assert_array_equal(subset.plan.f, full.plan.f[mask])
    np.testing.assert_allclose(subset.nu, full.nu[mask], rtol=1e-14)
    np.testing.assert_allclose(
        subset.relative_psd_std, full.relative_psd_std[mask], rtol=1e-14
    )
    assert subset.work == int(np.sum(subset.plan.K * subset.plan.L))
    assert subset.adjacent_correlation.shape == (subset.plan.f.size - 1,)
    kept = np.flatnonzero(mask)
    np.testing.assert_allclose(
        subset.adjacent_correlation,
        full.adjacent_correlation[kept[0] : kept[-1]],
        rtol=1e-12,
    )
    assert subset.delay_gain is None
    assert full.delay_gain is None
    assert subset.window_half_width == full.window_half_width
    np.testing.assert_array_equal(subset.below_half_width, full.below_half_width[mask])
    assert isinstance(subset, PlanDiagnostics)
    assert subset.nu.flags.writeable is False


def test_optional_outputs_are_none_and_work_sums_segment_samples():
    analyzer = _analyzer()
    report = diagnose_plan(analyzer)
    assert report.delay_gain is None
    assert report.adjacent_correlation is None
    assert report.work == int(np.sum(report.plan.K * report.plan.L))
    zero_delay = diagnose_plan(analyzer, max_delay=0.0)
    np.testing.assert_allclose(zero_delay.delay_gain, 1.0, rtol=0.0, atol=1e-15)


@pytest.mark.parametrize("order", [-1, 0, 1, 2])
def test_orders_match_the_oracle_on_a_short_plan(order):
    analyzer = _analyzer(n=256, fs=64.0, Jdes=8, Kdes=4, order=order, olap=0.25)
    report = diagnose_plan(analyzer, adjacent=True, max_delay=2.0 / 64.0)
    plan = report.plan
    i = min(2, plan.f.size - 1)
    _window, s2, response, tap = _row_tap(analyzer, plan, i)
    total = _oracle_moment_sum(tap, plan.D[i], tap, plan.D[i], plan.N)
    power = float(np.vdot(tap, tap).real)
    expected = np.sqrt(total) / (plan.D[i].size * power)
    assert report.relative_psd_std[i] == pytest.approx(expected, rel=1e-12)
    assert report.white_gain[i] == pytest.approx(power / s2, rel=1e-14)
    assert report.enbw[i] == pytest.approx(response.enbw, rel=1e-14)


def test_invalid_inputs_raise():
    analyzer = _analyzer()
    with pytest.raises(TypeError, match="SpectrumAnalyzer"):
        diagnose_plan(object())
    with pytest.raises(TypeError, match="adjacent"):
        diagnose_plan(analyzer, adjacent=1)
    with pytest.raises(ValueError, match="band"):
        diagnose_plan(analyzer, band=(10.0, 1.0))
    with pytest.raises(ValueError, match="No frequencies"):
        diagnose_plan(analyzer, band=(1.0e6, 2.0e6))
    with pytest.raises(ValueError, match="max_delay"):
        diagnose_plan(analyzer, max_delay=-0.1)
    with pytest.raises(ValueError, match="integer number of samples"):
        diagnose_plan(analyzer, max_delay=0.3 / float(analyzer.fs))
    with pytest.raises(ValueError, match="finite"):
        diagnose_plan(analyzer, max_delay=np.nan)
    with pytest.raises(ValueError, match="two entries"):
        diagnose_plan(analyzer, band=(1.0, 10.0, 20.0))
    with pytest.raises(ValueError, match="finite"):
        diagnose_plan(_analyzer(win=lambda length: np.full(length, np.nan), olap=0.5))


def test_report_adjacent_covariance_from_correlation_gain_and_scatter():
    analyzer = _analyzer(n=384, fs=128.0, Jdes=12, Kdes=6, order=0, olap=0.6)
    report = diagnose_plan(analyzer, adjacent=True)
    facts = report.report()
    scale = report.relative_psd_std * report.white_gain
    expected = report.adjacent_correlation * scale[:-1] * scale[1:]
    np.testing.assert_allclose(facts["adjacent_covariance"], expected, rtol=1e-14)
    assert facts["nf"] == int(report.plan.f.size)
    assert facts["work"] == report.work
    silent = diagnose_plan(analyzer)
    assert silent.report()["adjacent_covariance"] is None


def test_adjacent_covariance_matches_seeded_white_monte_carlo():
    n_record = 256
    fs = 64.0
    kwargs = {"Jdes": 8, "Kdes": 5, "order": 0, "win": "hann", "olap": 0.5}
    plan_analyzer = SpectrumAnalyzer(np.zeros(n_record), fs, **kwargs)
    diagnostics = diagnose_plan(plan_analyzer, adjacent=True)
    predicted = diagnostics.report()["adjacent_covariance"]
    g0 = 2.0 / fs
    n_trials = 240
    rng = np.random.default_rng(20261228)
    spectra = np.empty((n_trials, diagnostics.plan.f.size), dtype=np.float64)
    for trial in range(n_trials):
        series = rng.standard_normal(n_record)
        spectra[trial] = SpectrumAnalyzer(series, fs, **kwargs).compute().Gxx
    n_se = 5.0
    for i in range(diagnostics.plan.f.size - 1):
        left = spectra[:, i]
        right = spectra[:, i + 1]
        products = (left - left.mean()) * (right - right.mean())
        sample_cov = float(products.mean())
        stderr = float(products.std(ddof=1) / np.sqrt(n_trials))
        target = float(predicted[i]) * g0 * g0
        assert abs(sample_cov - target) <= n_se * stderr + 1e-15


def _b_analyzer():
    return SpectrumAnalyzer(np.zeros(4096), 200.0, scheduler="vectorized_ltf")


def _b_row_args(analyzer, index):
    plan = analyzer.spectral_plan()
    length = int(plan.L[index])
    window, _s1, _s2 = analyzer._window_powers(length)
    return (
        window,
        float(plan.fs),
        float(plan.f[index]),
        int(plan.order),
        np.asarray(plan.D[index], dtype=np.int64),
    )


def test_b_plan_rows_match_handoff_gain_and_moment_dof():
    analyzer = _b_analyzer()
    plan = analyzer.spectral_plan()
    expected = {
        0: (1, 2.0, 1.50, 0.76124219),
        144: (128, 229.97, 181.40, 1.0),
        145: (130, 233.55, 120.93, 1.0),
        12: (9, 16.04, 16.04, 1.0),
        64: (49, 88.50, 88.50, 1.0),
        128: (100, 179.75, 179.75, 1.0),
    }
    for index, (k_seg, nu, nu_star, gain) in expected.items():
        window, fs, freq, order, starts = _b_row_args(analyzer, index)
        law = _row_plan_quantiles(window, fs, freq, order, starts, 0.95)
        assert int(plan.K[index]) == k_seg
        assert law.g == pytest.approx(gain, rel=1e-6, abs=5e-5)
        assert law.nu_star == pytest.approx(nu_star, rel=5e-4, abs=0.01)
        report = diagnose_plan(analyzer)
        assert report.nu[index] == pytest.approx(nu, rel=5e-4, abs=0.01)
        moment_nu = 2.0 / float(report.relative_psd_std[index]) ** 2
        assert law.nu_star == pytest.approx(moment_nu, rel=1e-12)


def test_exact_law_is_selected_on_short_and_edge_rows():
    analyzer = _b_analyzer()
    plan = analyzer.spectral_plan()
    auto = {}
    for index in (0, 12, 64, 128, 144, 145):
        window, fs, freq, order, starts = _b_row_args(analyzer, index)
        auto[index] = _row_plan_quantiles(window, fs, freq, order, starts, 0.95)
        forced_nu = _row_plan_quantiles(
            window, fs, freq, order, starts, 0.95, exact=False
        )
        forced_exact = _row_plan_quantiles(
            window, fs, freq, order, starts, 0.95, exact=True
        )
        assert forced_nu.exact is False
        assert forced_exact.exact is True
        assert auto[index].g == pytest.approx(forced_exact.g, rel=1e-14)
        assert auto[index].nu_star == pytest.approx(forced_exact.nu_star, rel=1e-12)
    assert auto[0].exact is True
    assert auto[144].exact is True
    assert auto[145].exact is True
    assert auto[12].exact is False
    assert auto[64].exact is False
    assert auto[128].exact is False
    assert _exact_law_selected(1, 2.0, 1.50) is True
    assert _exact_law_selected(49, 88.50, 88.50) is False
    assert _exact_law_selected(130, 233.55, 120.93) is True
    assert _exact_law_selected(300, 600.0, 100.0) is False
    # The first B row, at 0.048828 Hz, needs the exact lower quantile.
    window, fs, freq, order, starts = _b_row_args(analyzer, 0)
    exact = _row_plan_quantiles(window, fs, freq, order, starts, 0.95, exact=True)
    moment = _row_plan_quantiles(window, fs, freq, order, starts, 0.95, exact=False)
    assert exact.q_low > 2.0 * moment.q_low
    assert auto[0].q_low == pytest.approx(exact.q_low, rel=1e-12)
    window64, fs64, freq64, order64, starts64 = _b_row_args(analyzer, 64)
    moment64 = _row_plan_quantiles(
        window64, fs64, freq64, order64, starts64, 0.95, exact=False
    )
    assert auto[64].q_low == pytest.approx(moment64.q_low, rel=1e-14)
    assert auto[64].q_high == pytest.approx(moment64.q_high, rel=1e-14)
    assert int(plan.K[0]) == 1


def _independent_rank2_cdf(x, lam, n_panel=20000):
    """Composite Simpson angular integral, independent of the Gauss path."""
    if x <= 0.0:
        return 0.0
    theta = np.linspace(0.0, 0.5 * np.pi, n_panel + 1)
    weight = lam[0] * np.cos(theta) ** 2 + lam[1] * np.sin(theta) ** 2
    integrand = 1.0 - np.exp(-0.5 * float(x) / weight)
    step = theta[1] - theta[0]
    integral = (step / 3.0) * (
        integrand[0]
        + integrand[-1]
        + 4.0 * np.sum(integrand[1:-1:2])
        + 2.0 * np.sum(integrand[2:-1:2])
    )
    return float((2.0 / np.pi) * integral)


def test_rank1_quantile_matches_chi_square():
    weights = np.array([1.7])
    for probability in (0.025, 0.5, 0.975):
        measured = _weighted_chi2_quantile(probability, weights)
        expected = 1.7 * float(chi2.ppf(probability, 1))
        assert measured == pytest.approx(expected, rel=1e-14)
        cdf = _weighted_chi2_cdf(expected, weights)
        assert cdf == pytest.approx(probability, rel=0.0, abs=1e-14)


def test_rank2_matches_independent_angular_integral():
    cases = (
        np.array([0.5, 0.5]),
        np.array([0.5, 0.5000001]),
        np.array([1.0e-4, 1.0]),
        np.array([0.16019441, 0.60104778]),
        np.array([1.0e-8, 2.0]),
    )
    for weights in cases:
        for probability in (0.025, 0.5, 0.975):
            quantile = _weighted_chi2_quantile(probability, weights)
            independent = _independent_rank2_cdf(quantile, weights)
            assert independent == pytest.approx(probability, rel=0.0, abs=2e-8)
            production = _weighted_chi2_cdf(quantile, weights)
            assert production == pytest.approx(independent, rel=0.0, abs=2e-10)
        if weights[0] == weights[1]:
            for probability in (0.025, 0.975):
                expected = float(weights[0] * chi2.ppf(probability, 2))
                measured = _weighted_chi2_quantile(probability, weights)
                assert measured == pytest.approx(expected, rel=1e-12)


def test_imhof_quantile_matches_chi_square_for_equal_weights():
    weights = np.full(10, 0.1)
    for probability in (0.025, 0.5, 0.975):
        measured = _imhof_quantile(probability, weights)
        expected = 0.1 * float(chi2.ppf(probability, 10))
        assert measured == pytest.approx(expected, rel=1e-8)


def test_unequal_rank3_imhof_cdf_converges():
    weights = np.array([0.2, 0.3, 0.5])
    quantile = _weighted_chi2_quantile(0.975, weights)
    cdf = _weighted_chi2_cdf(quantile, weights)
    assert cdf == pytest.approx(0.975, rel=0.0, abs=1e-8)


def test_kaiser_half_width_flags_the_handoff_rows():
    analyzer = _b_analyzer()
    report = diagnose_plan(analyzer)
    assert report.window_half_width == pytest.approx(8.147489, abs=5e-6)
    assert report.below_half_width is not None
    assert int(np.sum(report.below_half_width)) == 14
    assert report.below_half_width.shape == (report.plan.f.size,)
    flagged = np.flatnonzero(report.below_half_width)
    assert float(report.plan.f[flagged[-1]]) == pytest.approx(1.178078, abs=5e-6)
    assert float(report.plan.f[flagged[-1] + 1]) == pytest.approx(1.324383, abs=5e-6)
    np.testing.assert_array_equal(
        report.below_half_width, report.plan.b < report.window_half_width
    )
    hann = diagnose_plan(
        SpectrumAnalyzer(np.zeros(512), 256.0, win="hann", olap=0.5, Jdes=16, Kdes=8)
    )
    assert hann.window_half_width == pytest.approx(2.0)
    custom = diagnose_plan(
        SpectrumAnalyzer(
            np.zeros(512),
            256.0,
            win=lambda length: np.ones(length),
            olap=0.5,
            Jdes=16,
            Kdes=8,
        )
    )
    assert custom.window_half_width is None
    assert custom.below_half_width is None


def test_row_plan_quantiles_reject_invalid_inputs():
    analyzer = _b_analyzer()
    window, fs, freq, order, starts = _b_row_args(analyzer, 64)
    with pytest.raises(ValueError, match="conf"):
        _row_plan_quantiles(window, fs, freq, order, starts, 0.0)
    with pytest.raises(TypeError, match="exact"):
        _row_plan_quantiles(window, fs, freq, order, starts, 0.95, exact=1)
    with pytest.raises(ValueError, match="starts"):
        _row_plan_quantiles(window, fs, freq, order, starts[:0], 0.95)
