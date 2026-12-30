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
"""Compare the power-law reconstruction with the default plan's WOSA risk."""

from __future__ import annotations

import numpy as np
import pytest

import speckit.debias
from speckit import compute_spectrum
from speckit.debias import (
    DebiasFit,
    ToneLeakage,
    fit_band,
    fit_measured_band,
    tone_continuum_leakage,
)
from speckit.plan_risk import score_band
from speckit.schedulers import vectorized_ltf_plan

_SCHEDULER = {
    "olap": 0.5,
    "bmin": 1.0,
    "Lmin": 1,
    "Jdes": 48,
    "Kdes": 40,
}


def _flat(level: float):
    def spectrum(freq: np.ndarray) -> np.ndarray:
        return np.full(np.shape(freq), level, dtype=np.float64)

    return spectrum


def _pink(freq: np.ndarray) -> np.ndarray:
    """One-sided pink spectrum, ``2/f``, floored at 0.2 Hz."""
    floor = np.maximum(np.asarray(freq, dtype=np.float64), 0.2)
    return 2.0 / floor


def _bump(freq: np.ndarray) -> np.ndarray:
    """One-sided flat level 0.1 plus a Gaussian at 5 Hz, height 0.5, width 0.3 Hz."""
    values = np.asarray(freq, dtype=np.float64)
    return 0.1 + 0.5 * np.exp(-0.5 * ((values - 5.0) / 0.3) ** 2)


def _gaussian_series(spectrum, n: int, fs: float, seed: int) -> np.ndarray:
    """Gaussian series whose one-sided spectrum is ``spectrum`` on the N-point grid.

    Seeded white noise of unit variance has the two-sided level ``1/fs``.
    Each DFT coefficient is multiplied by ``sqrt(fs * G(|f_k|) / 2)``, so
    the two-sided level becomes ``G / 2`` and the one-sided level ``G``.
    The gain is even in ``f_k``, so the series is real. For white
    ``G = 2/fs`` the gain is 1.
    """
    white = np.random.default_rng(seed).standard_normal(n)
    grid = np.abs(np.fft.fftfreq(n, d=1.0 / fs))
    gain = np.sqrt(fs * spectrum(grid) / 2.0)
    return np.fft.ifft(np.fft.fft(white) * gain).real


def _measure(series: np.ndarray, fs: float) -> tuple:
    """Hann ``Gxx`` on the frozen plan, and that plan."""
    result = compute_spectrum(
        series, fs, win="hann", order=-1, scheduler="vectorized_ltf", **_SCHEDULER
    )
    plan = vectorized_ltf_plan(N=series.size, fs=fs, **_SCHEDULER)
    assert np.array_equal(result.f, plan["f"])
    return result, plan


def _band_errors(series: np.ndarray, fs: float, f_min, f_max, truth) -> tuple:
    """Mean of ``(level - G)**2`` over the band for the fit and the WOSA mean."""
    result, plan = _measure(series, fs)
    fit = fit_measured_band(plan, fs, f_min, f_max, result.Gxx, result.nu)
    g = truth(fit.f)
    fit_error = float(np.mean((fit.g_hat - g) ** 2))
    wosa_error = float(np.mean((fit.gxx - g) ** 2))
    return fit, fit_error, wosa_error


def test_white_risk_is_below_the_wosa_mean():
    """White band 8–64 Hz, ``fs = 256``, ``N = 256 * 200``.

    The recorded WOSA mean risk is ``3.501491e-8`` at 921067
    segment-samples. The fit uses those same rows. Its mean risk is
    lower under the independent-bin variance.
    """
    fs = 256.0
    level = 2.0 / fs
    plan = vectorized_ltf_plan(N=256 * 200, fs=fs, **_SCHEDULER)
    baseline = score_band(plan, fs, _flat(level), 8.0, 64.0)
    fit = fit_band(plan, fs, 8.0, 64.0, _flat(level))
    assert baseline.mean_risk == pytest.approx(3.501491000342374e-8, rel=1e-9)
    assert baseline.segment_samples == 921067
    assert fit.segment_samples == baseline.segment_samples
    assert fit.mean_risk < baseline.mean_risk
    assert fit.mean_risk == pytest.approx(1.2006830395690292e-8, rel=1e-6)


def test_pink_risk_is_below_the_wosa_mean():
    """Pink band 2–8 Hz, ``fs = 256``, ``N = 2**16``.

    The recorded WOSA mean risk is ``1.291507e-3`` at 784599
    segment-samples. A higher fit risk would keep ``fit_band``
    unexported. This run is lower.
    """
    fs = 256.0
    plan = vectorized_ltf_plan(N=2**16, fs=fs, **_SCHEDULER)
    baseline = score_band(plan, fs, _pink, 2.0, 8.0)
    fit = fit_band(plan, fs, 2.0, 8.0, _pink)
    assert baseline.mean_risk == pytest.approx(1.2915073838791725e-3, rel=1e-9)
    assert baseline.segment_samples == 784599
    assert fit.segment_samples == baseline.segment_samples
    assert fit.mean_risk < baseline.mean_risk
    assert fit.mean_risk == pytest.approx(4.999880614940223e-4, rel=1e-6)


def test_spectrum_outside_the_basis_loses_to_the_wosa_mean():
    """Flat level plus a Gaussian bump at 5 Hz, width 0.3 Hz, on 2–8 Hz.

    ``fs = 256`` and ``N = 2**16``, the pink plan. The bump is not in the
    span of the three power laws, so the fit keeps a bias the Hann WOSA
    mean does not have. Its mean risk is 7.43 times the WOSA mean risk.
    This records a loss, not a pass.
    """
    fs = 256.0
    plan = vectorized_ltf_plan(N=2**16, fs=fs, **_SCHEDULER)

    def bump(freq: np.ndarray) -> np.ndarray:
        values = np.asarray(freq, dtype=np.float64)
        return 0.1 + 0.5 * np.exp(-0.5 * ((values - 5.0) / 0.3) ** 2)

    baseline = score_band(plan, fs, bump, 2.0, 8.0)
    fit = fit_band(plan, fs, 2.0, 8.0, bump)
    ratio = fit.mean_risk / baseline.mean_risk
    print(f"bump risk ratio fit / WOSA {ratio:.4g}")
    assert ratio > 1.0
    assert ratio == pytest.approx(7.43, rel=5e-3)


def test_tone_continuum_is_below_the_raw_leakage():
    """Half-bin cosine, ``fs = 64``, ``N = 64 * 32``, target 8 Hz.

    The raw squared leakage through the analysis Hann window is
    ``1.786329e-2``. The squared power-law level at that neighbor is
    smaller. The window leakage itself is unchanged.
    """
    fs = 64.0
    plan = vectorized_ltf_plan(
        N=64 * 32,
        fs=fs,
        olap=0.5,
        bmin=1.0,
        Lmin=1,
        Jdes=32,
        Kdes=20,
    )
    tone = tone_continuum_leakage(plan, fs, 8.0)
    freqs = np.asarray(plan["f"], dtype=np.float64)
    index = int(np.argmin(np.abs(freqs - 8.0)))
    assert isinstance(tone, ToneLeakage)
    assert tone.neighbor_hz == pytest.approx(float(freqs[index + 1]), rel=1e-9)
    assert tone.raw_squared == pytest.approx(1.7863286043113564e-2, rel=1e-9)
    assert tone.continuum_squared < tone.raw_squared
    assert tone.continuum_squared == pytest.approx(5.332514417180854e-4, rel=1e-6)
    assert tone.raw_squared <= 1.79e-2


def test_measured_white_coefficients_lie_inside_the_scatter():
    """One white series, ``fs = 256``, ``N = 256 * 200``, 8–64 Hz, seed 20261212.

    The tolerance is 3 standard deviations of each coefficient over seeds
    0 to 99 of the same construction: ``2.707e-4``, ``1.186e-2``, and
    ``9.860e-2``. Over those seeds the mean of ``c0`` is 0.75% below
    ``2/fs``, because the weights ``nu / (2 * Gxx**2)`` favor rows that
    are low by chance. That offset is 0.22 of one standard deviation.
    """
    fs = 256.0
    level = 2.0 / fs
    series = _gaussian_series(_flat(level), 256 * 200, fs, 20261212)
    fit, fit_error, wosa_error = _band_errors(series, fs, 8.0, 64.0, _flat(level))
    scatter = np.array([2.707e-4, 1.186e-2, 9.860e-2])
    assert fit.n_bins == 9
    assert fit.segment_samples == 921067
    assert np.all(np.abs(fit.coefficients - [level, 0.0, 0.0]) <= 3.0 * scatter)
    assert fit.minimum > 0.0
    assert fit_error == pytest.approx(1.6072280606078702e-8, rel=1e-9)
    assert wosa_error == pytest.approx(4.3598906164296514e-8, rel=1e-9)


def test_measured_pink_coefficients_lie_inside_the_scatter():
    """One pink series, ``G = 2/max(f, 0.2)``, ``N = 2**16``, 2–8 Hz.

    Seed 20261212. The tolerance is 3 standard deviations over seeds 0 to
    99: ``8.613e-2``, ``7.095e-1``, and ``1.268``. Over those seeds the
    mean coefficients are within 1.1 standard errors of ``(0, 2, 0)``.
    """
    fs = 256.0
    series = _gaussian_series(_pink, 2**16, fs, 20261212)
    fit, fit_error, wosa_error = _band_errors(series, fs, 2.0, 8.0, _pink)
    scatter = np.array([8.613e-2, 7.095e-1, 1.268])
    assert fit.n_bins == 6
    assert fit.segment_samples == 784599
    assert np.all(np.abs(fit.coefficients - [0.0, 2.0, 0.0]) <= 3.0 * scatter)
    assert fit.minimum > 0.0
    assert fit_error == pytest.approx(2.109683182023168e-5, rel=1e-9)
    assert wosa_error == pytest.approx(2.110012818241256e-4, rel=1e-9)


def test_measured_fit_loses_to_the_wosa_mean_on_the_bump():
    """The export gate: flat level plus a Gaussian bump on 2–8 Hz.

    One series, seed 20261212, ``fs = 256``, ``N = 2**16``. The fit reads
    only ``Gxx`` and ``nu``. The bump is used afterwards to score both
    levels on the same 6 rows. The fit's band error is 2.24 times the
    error of the measured WOSA mean. The fit stays off the package.
    """
    fs = 256.0
    series = _gaussian_series(_bump, 2**16, fs, 20261212)
    fit, fit_error, wosa_error = _band_errors(series, fs, 2.0, 8.0, _bump)
    assert fit.n_bins == 6
    assert fit.segment_samples == 784599
    assert fit_error > wosa_error
    assert fit_error == pytest.approx(1.5072825399761581e-2, rel=1e-9)
    assert wosa_error == pytest.approx(6.722101202527468e-3, rel=1e-9)
    assert "fit_measured_band" not in speckit.__all__
    assert not hasattr(speckit, "fit_measured_band")


def test_measured_fit_loses_on_every_bump_seed():
    """Seeds 0 to 99 of the bump series. The fit's band error is higher on all.

    The ratio of the mean errors is 2.11. A single seed is therefore not
    the reason for the loss.
    """
    fs = 256.0
    fit_errors = np.empty(100)
    wosa_errors = np.empty(100)
    for seed in range(100):
        series = _gaussian_series(_bump, 2**16, fs, seed)
        _, fit_errors[seed], wosa_errors[seed] = _band_errors(
            series, fs, 2.0, 8.0, _bump
        )
    assert np.all(fit_errors > wosa_errors)
    assert np.mean(fit_errors) / np.mean(wosa_errors) == pytest.approx(2.108, rel=1e-3)


def test_package_exports_the_fit():
    """``fit_band`` needs the true spectrum, so it stays off the package.

    The name is importable from ``speckit.debias``. The fit to a measured
    ``Gxx`` was built in ``docs/handoffs/20261212c_debias-from-data.md``
    and lost to the WOSA mean on the bump, so neither fit is re-exported.
    """
    for name in ("fit_band", "DebiasFit"):
        assert name not in speckit.__all__
        assert not hasattr(speckit, name)
    assert speckit.debias.fit_band is fit_band
    assert speckit.debias.DebiasFit is DebiasFit
