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
from speckit.debias import DebiasFit, ToneLeakage, fit_band, tone_continuum_leakage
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


def test_package_exports_the_fit():
    """``fit_band`` needs the true spectrum, so it stays off the package.

    The name is importable from ``speckit.debias``. Re-export waits on
    ``docs/handoffs/20261212c_debias-from-data.md``.
    """
    for name in ("fit_band", "DebiasFit"):
        assert name not in speckit.__all__
        assert not hasattr(speckit, name)
    assert speckit.debias.fit_band is fit_band
    assert speckit.debias.DebiasFit is DebiasFit
