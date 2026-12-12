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
"""Compare the DPSS average with the Hann WOSA mean on frozen plans.

The plan is ``vectorized_ltf_plan``. The baseline is ``score_band``
with a Hann window and ``order=-1``. ``compute_spectrum`` defaults to a
Kaiser window with ``psll = 200``, so the default-window risks on the same
rows are recorded too. The DPSS average loses to the Hann mean on the pink
band and beats the default Kaiser mean on both bands. The module stays
unexported because the frozen plan is not the default plan.
"""

from __future__ import annotations

import numpy as np
import pytest

import speckit
from speckit.multitaper import (
    N_TAPERS,
    NW,
    averaged_leakage,
    dpss_tapers,
    score_multitaper,
)
from speckit.plan_risk import leaked_density, score_band
from speckit.schedulers import vectorized_ltf_plan
from speckit.utils import kaiser_alpha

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


def test_package_leaves_the_multitaper_unexported():
    """The maintainer keeps the DPSS average out of ``speckit``.

    It beats the default Kaiser mean on both frozen bands, but those bands
    use overlap 0.5, ``order=-1``, ``Jdes = 48``, and ``Kdes = 40``. The
    default call uses overlap 0.7658, ``order=0``, ``Jdes = 500``, and
    ``Kdes = 100``, which no recorded comparison has scored.
    """
    assert speckit.compute_spectrum.__name__ == "compute_spectrum"
    assert not hasattr(speckit, "score_multitaper")
    assert not hasattr(speckit, "dpss_tapers")
    assert not hasattr(speckit, "MultitaperRow")
