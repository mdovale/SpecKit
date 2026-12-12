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
"""Compare the DPSS average with the WOSA mean on frozen and default plans.

The first three tests score expected risks from a known spectrum. The plan
is ``vectorized_ltf_plan``. The baseline is ``score_band`` with a Hann
window and ``order=-1``. ``compute_spectrum`` defaults to a Kaiser window
with ``psll = 200``, so the default-window risks on the same rows are
recorded too. On those frozen plans the DPSS average loses to the Hann mean
on the pink band and beats the default Kaiser mean on both bands.

The sample tests run ``multitaper_band`` and ``compute_spectrum`` on the
same seeded series and the default plan. Over seeds 0 to 49 the DPSS band
error is higher than the Kaiser error on average, on white and on pink.
The module stays unexported.
"""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

import speckit
from speckit import compute_spectrum
from speckit.multitaper import (
    N_TAPERS,
    NW,
    averaged_leakage,
    dpss_tapers,
    multitaper_band,
    score_multitaper,
)
from speckit.plan_risk import leaked_density, score_band
from speckit.schedulers import vectorized_ltf_plan
from speckit.utils import kaiser_alpha, kaiser_rov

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


def _default_kaiser(length: int) -> np.ndarray:
    """The window ``SpectrumAnalyzer`` resolves by default, ``psll = 200``."""
    return np.kaiser(length + 1, kaiser_alpha(200.0) * np.pi)[:-1]


def _default_plan(n: int, fs: float) -> dict:
    """The plan ``compute_spectrum`` uses with no options.

    ``vectorized_ltf_plan`` at ``Jdes = 500``, ``Kdes = 100``, ``bmin = 1``,
    ``Lmin = 1``, and overlap ``kaiser_rov(kaiser_alpha(200))``, about 0.7658.
    """
    olap = kaiser_rov(kaiser_alpha(200))
    return vectorized_ltf_plan(
        N=n, fs=fs, olap=olap, bmin=1.0, Lmin=1, Jdes=500, Kdes=100
    )


def _gaussian_series(spectrum, n: int, fs: float, seed: int) -> np.ndarray:
    """Gaussian series whose one-sided spectrum is ``spectrum`` on the N-point grid.

    Seeded white noise of unit variance has the two-sided level ``1/fs``.
    Each DFT coefficient is multiplied by ``sqrt(fs * G(|f_k|) / 2)``, so
    the one-sided level becomes ``G``.
    """
    white = np.random.default_rng(seed).standard_normal(n)
    grid = np.abs(np.fft.fftfreq(n, d=1.0 / fs))
    gain = np.sqrt(fs * spectrum(grid) / 2.0)
    return np.fft.ifft(np.fft.fft(white) * gain).real


def _sample_errors(series: np.ndarray, fs: float, spectrum, f_min, f_max) -> tuple:
    """Band errors of the DPSS average and of ``compute_spectrum``, same rows.

    Each error is the mean of ``(level - G)**2`` over the default-plan
    frequencies in the band. ``compute_spectrum`` runs with no options:
    Kaiser ``psll = 200``, ``order = 0``.
    """
    plan = _default_plan(series.size, fs)
    result = compute_spectrum(series, fs)
    assert np.array_equal(result.f, plan["f"])
    assert np.array_equal(result.K, plan["K"])
    band = multitaper_band(series, fs, plan, f_min, f_max, order=0)
    keep = (result.f >= f_min) & (result.f <= f_max)
    assert np.array_equal(result.f[keep], band.f)
    wosa_error = float(np.mean((result.Gxx[keep] - spectrum(band.f)) ** 2))
    return band, band.squared_error(spectrum), wosa_error


def test_white_multitaper_risk_on_the_frozen_plan():
    """White band 8–64 Hz, ``fs = 256``, ``N = 256 * 200``.

    The recorded Hann WOSA mean risk is ``3.501491e-8`` at 921067
    segment-samples. The default Kaiser WOSA mean risk on the same rows
    is ``3.340398e-8``. The DPSS average uses those same rows and the
    same sample count. ``M = 3``.
    """
    fs = 256.0
    level = 2.0 / fs
    plan = vectorized_ltf_plan(N=256 * 200, fs=fs, **_SCHEDULER)
    baseline = score_band(plan, fs, _flat(level), 8.0, 64.0)
    kaiser = score_band(plan, fs, _flat(level), 8.0, 64.0, window_fn=_default_kaiser)
    multitaper = score_multitaper(plan, fs, _flat(level), 8.0, 64.0)
    assert NW == 2.0
    assert N_TAPERS == 3
    assert baseline.mean_risk == pytest.approx(3.501491000342374e-8, rel=1e-9)
    assert kaiser.mean_risk == pytest.approx(3.340398158715195e-8, rel=1e-9)
    assert multitaper.mean_risk < kaiser.mean_risk
    assert baseline.segment_samples == 921067
    assert multitaper.segment_samples == baseline.segment_samples
    assert multitaper.n_bins == baseline.n_bins
    assert multitaper.mean_risk == pytest.approx(1.9459973595119537e-8, rel=1e-9)
    print(f"white multitaper mean risk {multitaper.mean_risk:.6e}")
    print(f"white segment-samples {multitaper.segment_samples}")
    print(f"M = {N_TAPERS}")


def test_pink_multitaper_risk_is_higher_than_the_wosa_mean():
    """Pink band 2–8 Hz, ``fs = 256``, ``N = 2**16``.

    The recorded Hann WOSA mean risk is ``1.291507e-3`` at 784599
    segment-samples. The DPSS mean risk is higher, with the same
    ``NW``, taper count, and variance formula as the white case. A
    higher risk stays a higher risk. The default Kaiser WOSA mean risk on
    the same rows is ``5.473608e-3``, 4.24 times the Hann risk and above
    the DPSS risk. Almost all of that excess is bias: on these rows the
    Kaiser main lobe reaches down to 0 Hz, where the floored ``2/f`` is
    largest.
    """
    fs = 256.0
    plan = vectorized_ltf_plan(N=2**16, fs=fs, **_SCHEDULER)
    baseline = score_band(plan, fs, _pink, 2.0, 8.0)
    kaiser = score_band(plan, fs, _pink, 2.0, 8.0, window_fn=_default_kaiser)
    multitaper = score_multitaper(plan, fs, _pink, 2.0, 8.0)
    assert NW == 2.0
    assert N_TAPERS == 3
    assert baseline.mean_risk == pytest.approx(1.2915073838791725e-3, rel=1e-9)
    assert kaiser.mean_risk == pytest.approx(5.473608328892967e-3, rel=1e-9)
    assert baseline.mean_risk < multitaper.mean_risk < kaiser.mean_risk
    assert baseline.segment_samples == 784599
    assert multitaper.segment_samples == baseline.segment_samples
    assert multitaper.n_bins == baseline.n_bins
    assert multitaper.mean_risk > baseline.mean_risk
    assert multitaper.mean_risk == pytest.approx(2.210904624637305e-3, rel=1e-9)
    print(f"pink WOSA mean risk {baseline.mean_risk:.6e}")
    print(f"pink multitaper mean risk {multitaper.mean_risk:.6e}")
    print(f"pink segment-samples {multitaper.segment_samples}")
    print(f"NW {NW}")
    print(f"M = {N_TAPERS}")
    print(f"transform multiplier {N_TAPERS}")


def test_half_bin_tone_reports_the_averaged_taper_level():
    """Half-bin cosine, ``fs = 64``, ``N = 64 * 32``, target 8 Hz.

    The analysis bin nearest 8 Hz has length 36. The neighbor is one
    resolution step ``fs/L`` higher. The Hann squared leakage remains
    ``1.786329e-2``. The multitaper number is the square of the averaged
    DPSS level in that neighbor. A cosine has no variance term here.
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
    freqs = np.asarray(plan["f"], dtype=np.float64)
    lengths = np.asarray(plan["L"], dtype=np.int64)
    index = int(np.argmin(np.abs(freqs - 8.0)))
    analysis = float(freqs[index])
    length = int(lengths[index])
    resolution = fs / length
    neighbor = analysis + resolution
    tone = analysis + 0.5 * resolution
    assert length == 36
    assert float(freqs[index + 1]) == pytest.approx(neighbor, rel=1e-9)
    hann = leaked_density(np.hanning(length), fs, neighbor, tone)
    level = averaged_leakage(dpss_tapers(length), fs, neighbor, tone)
    assert hann**2 == pytest.approx(1.7863286043113564e-2, rel=1e-9)
    assert hann**2 <= 1.79e-2
    assert level**2 <= hann**2
    assert level**2 == pytest.approx(6.4910595043025e-3, rel=1e-9)
    print(f"hann squared leakage {hann**2:.6e}")
    print(f"multitaper squared level {level**2:.6e}")
    print(f"NW {NW}")
    print(f"M = {N_TAPERS}")


def test_default_plan_white_samples():
    """White band 8–64 Hz, ``fs = 256``, ``N = 256 * 200``, seed 20261212.

    Unit-variance Gaussian noise, so ``G = 2/fs``. The default plan has
    overlap 0.7658, ``order = 0``, ``Jdes = 500``, and ``Kdes = 100``.
    Both levels read the same 102 rows and 22088401 segment-samples. The
    DPSS band error is ``2.713e-7``, above the Kaiser ``2.373e-7``.
    """
    fs = 256.0
    level = 2.0 / fs
    series = np.random.default_rng(20261212).standard_normal(256 * 200)
    band, dpss_error, kaiser_error = _sample_errors(series, fs, _flat(level), 8.0, 64.0)
    assert band.n_bins == 102
    assert band.segment_samples == 22088401
    assert dpss_error > kaiser_error
    assert dpss_error == pytest.approx(2.7131633931620214e-7, rel=1e-9)
    assert kaiser_error == pytest.approx(2.372941155611531e-7, rel=1e-9)


def test_default_plan_pink_samples():
    """Pink band 2–8 Hz, ``fs = 256``, ``N = 2**16``, ``G = 2/max(f, 0.2)``.

    Seed 20261212, the default plan, 60 rows, 16259307 segment-samples.
    On this seed the DPSS band error ``5.222e-3`` is below the Kaiser
    ``5.948e-3``. Over seeds 0 to 49 it is lower on 24 seeds and higher
    on average, so this seed is not a win.
    """
    fs = 256.0
    series = _gaussian_series(_pink, 2**16, fs, 20261212)
    band, dpss_error, kaiser_error = _sample_errors(series, fs, _pink, 2.0, 8.0)
    assert band.n_bins == 60
    assert band.segment_samples == 16259307
    assert dpss_error < kaiser_error
    assert dpss_error == pytest.approx(5.221768602067284e-3, rel=1e-9)
    assert kaiser_error == pytest.approx(5.947872993467955e-3, rel=1e-9)


@pytest.mark.slow
def test_default_plan_errors_over_fifty_seeds():
    """Seeds 0 to 49 of the white and pink series on the default plan.

    The white mean band errors are ``2.141e-7`` (DPSS) and ``2.046e-7``
    (Kaiser), a ratio of 1.047, and DPSS is lower on 12 seeds. The pink
    means are ``4.564e-3`` and ``4.522e-3``, a ratio of 1.009, and DPSS is
    lower on 24 seeds. The Kaiser white mean is near the predicted
    default-plan risk ``2.057e-7`` in ``test_response_scheduler.py``.
    """
    fs = 256.0
    cases = (
        ("white", 256 * 200, 8.0, 64.0, _flat(2.0 / fs)),
        ("pink", 2**16, 2.0, 8.0, _pink),
    )
    expected = {
        "white": (2.141459625947106e-7, 2.0460139676576869e-7, 12),
        "pink": (4.564114806922732e-3, 4.521621051497184e-3, 24),
    }
    for name, n, f_min, f_max, spectrum in cases:
        dpss_errors = np.empty(50)
        kaiser_errors = np.empty(50)
        for seed in range(50):
            if name == "white":
                series = np.random.default_rng(seed).standard_normal(n)
            else:
                series = _gaussian_series(_pink, n, fs, seed)
            _, dpss_errors[seed], kaiser_errors[seed] = _sample_errors(
                series, fs, spectrum, f_min, f_max
            )
        dpss_mean, kaiser_mean, wins = expected[name]
        assert np.mean(dpss_errors) > np.mean(kaiser_errors)
        assert np.mean(dpss_errors) == pytest.approx(dpss_mean, rel=1e-9)
        assert np.mean(kaiser_errors) == pytest.approx(kaiser_mean, rel=1e-9)
        assert int(np.sum(dpss_errors < kaiser_errors)) == wins


def test_default_plan_half_bin_tone_samples():
    """A unit cosine halfway between two default-plan bins near 8 Hz.

    ``fs = 64``, ``N = 64 * 32``. The bin nearest 8 Hz has ``L = 221``.
    The cosine sits half of ``fs / 221`` above it. The next plan row has
    its own length, ``L = 217``, and 37 segments, 8029 segment-samples.
    On that row the squared Kaiser ``Gxx`` is ``0.289`` and the squared
    DPSS level is ``0.223``. The predicted ``0.298`` in
    ``test_response_scheduler.py`` uses the ``L = 221`` window at the
    neighbor frequency, so the two numbers are not the same quantity.
    """
    fs = 64.0
    n = 64 * 32
    plan = _default_plan(n, fs)
    freqs = np.asarray(plan["f"], dtype=np.float64)
    lengths = np.asarray(plan["L"], dtype=np.int64)
    index = int(np.argmin(np.abs(freqs - 8.0)))
    resolution = fs / int(lengths[index])
    assert int(lengths[index]) == 221
    assert float(freqs[index + 1]) == pytest.approx(freqs[index] + resolution, rel=1e-9)
    tone = float(freqs[index]) + 0.5 * resolution
    series = np.cos(2.0 * np.pi * tone * np.arange(n) / fs)
    result = compute_spectrum(series, fs)
    assert np.array_equal(result.f, plan["f"])
    neighbor = float(freqs[index + 1])
    band = multitaper_band(series, fs, plan, neighbor, neighbor, order=0)
    assert band.n_bins == 1
    assert int(lengths[index + 1]) == 217
    assert len(plan["D"][index + 1]) == 37
    assert band.segment_samples == 8029
    kaiser = float(result.Gxx[index + 1])
    assert kaiser**2 == pytest.approx(0.2894609875910895, rel=1e-9)
    assert float(band.level[0]) ** 2 == pytest.approx(0.22339715971674912, rel=1e-9)


def test_package_leaves_the_multitaper_unexported():
    """The maintainer keeps the DPSS average out of ``speckit``.

    It beats the default Kaiser mean on both frozen bands (overlap 0.5,
    ``order=-1``, ``Jdes = 48``, ``Kdes = 40``). On measured segments of
    the default plan (overlap 0.7658, ``order=0``, ``Jdes = 500``,
    ``Kdes = 100``) its band error is higher on average over 50 seeds on
    both bands. The module also does not claim Thomson's line test. A
    fresh interpreter that runs ``import speckit`` does not load
    ``speckit.multitaper``.
    """
    assert speckit.compute_spectrum.__name__ == "compute_spectrum"
    for name in (
        "score_multitaper",
        "dpss_tapers",
        "MultitaperRow",
        "multitaper_level",
        "multitaper_band",
        "MultitaperBand",
    ):
        assert name not in speckit.__all__
        assert not hasattr(speckit, name)
    loaded = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, speckit; print('speckit.multitaper' in sys.modules)",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert loaded.stdout.strip() == "False"
