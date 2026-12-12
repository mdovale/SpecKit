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
"""Compare the median of Hann group means with the WOSA mean.

The plan is ``vectorized_ltf_plan``. The baseline is the mean of the
same one-sided Hann replicates, ``order=-1``. The contaminated error is
lower and the half-bin tone stays put. The clean error is 2.3 times
higher, so the reduction is importable from ``speckit.robust`` and is
not on the package. ``compute_spectrum`` still returns its default WOSA
mean, which uses a Kaiser window with ``psll = 200``. That mean is not
the baseline here.
"""

from __future__ import annotations

import numpy as np
import pytest

import speckit.robust
from speckit.noise import white_noise
from speckit.plan_risk import leaked_density
from speckit.robust import (
    GROUP_LENGTH,
    hann_replicates,
    robust_band,
    robust_level,
    wosa_level,
)
from speckit.schedulers import vectorized_ltf_plan

_SCHEDULER = {
    "olap": 0.5,
    "bmin": 1.0,
    "Lmin": 1,
    "Jdes": 48,
    "Kdes": 40,
}
_GROUPS = [56, 70, 86, 106, 133, 164, 199, 246, 304]


def _white_series(contaminated: bool) -> np.ndarray:
    """Seeded white series, with the twenty impulses when requested.

    The generator ``psd`` is two-sided, so ``psd=1/fs`` has variance 1
    and one-sided level ``2/fs``. The impulses are added after the draw.
    """
    fs = 256.0
    series = white_noise(f_sample=fs, psd=1.0 / fs, seed=20261211).get_series(256 * 200)
    if contaminated:
        series = series.copy()
        series[1000 + 2500 * np.arange(20)] += 50.0
    return series


def test_clean_white_band_errors():
    """White band 8–64 Hz, ``fs = 256``, ``N = 256 * 200``, seed 20261211.

    The error is the unweighted mean, over the plan frequencies in the
    band, of ``(estimate - 2/fs)**2``. The plan rows in the band touch
    921067 segment-samples. The robust level is not rescaled onto
    ``2/fs``, so this clean error is not required to beat the WOSA error.
    """
    fs = 256.0
    plan = vectorized_ltf_plan(N=256 * 200, fs=fs, **_SCHEDULER)
    band = robust_band(_white_series(False), fs, plan, 8.0, 64.0, order=-1)
    wosa_error, robust_error = band.squared_error(2.0 / fs)
    assert band.group_length == GROUP_LENGTH == 16
    assert band.segment_samples == 921067
    assert band.groups.tolist() == _GROUPS
    assert wosa_error == pytest.approx(2.6761025362224192e-08, rel=1e-9)
    assert robust_error == pytest.approx(6.22246004611715e-08, rel=1e-9)
    print(f"clean WOSA error {wosa_error:.6e}")
    print(f"clean robust error {robust_error:.6e}")
    print(f"group length {band.group_length}")
    print(f"groups {band.groups.tolist()}")
    print(f"segment-samples {band.segment_samples}")


def test_contaminated_white_band_error_is_lower():
    """The same series plus twenty impulses of amplitude 50.

    The indices are ``1000 + 2500 * arange(20)``. The robust error is
    lower than the WOSA error, which is why the reduction is exported.
    A higher robust error would keep the names out of ``speckit``.
    """
    fs = 256.0
    plan = vectorized_ltf_plan(N=256 * 200, fs=fs, **_SCHEDULER)
    band = robust_band(_white_series(True), fs, plan, 8.0, 64.0, order=-1)
    wosa_error, robust_error = band.squared_error(2.0 / fs)
    assert band.segment_samples == 921067
    assert band.group_length == 16
    assert robust_error < wosa_error
    assert wosa_error == pytest.approx(5.797675746522964e-05, rel=1e-9)
    assert robust_error == pytest.approx(5.529663952622031e-07, rel=1e-9)
    print(f"contaminated WOSA error {wosa_error:.6e}")
    print(f"contaminated robust error {robust_error:.6e}")
    print(f"group length {band.group_length}")
    print(f"groups {band.groups.tolist()}")


def test_half_bin_tone_stays_with_the_wosa_level():
    """Half-bin cosine, ``fs = 64``, ``N = 64 * 32``, target 8 Hz.

    The analysis bin nearest 8 Hz has length 36. The neighbor is one
    resolution step ``fs/L`` higher. The cosine sits halfway between
    them and runs through the whole record, so each segment keeps the
    phase of its own start. The ratio ``r`` is the robust neighbor
    level divided by the Hann WOSA level of those same replicates.
    ``r`` lies above the midpoint of 1 and ``ln(2)``. Dividing the
    robust level by ``ln(2)`` puts ``r`` past the midpoint of 1 and
    ``1/ln(2)``, and that ratio fails the same bounds. The Hann squared
    leakage remains ``1.79e-2``.
    """
    fs = 64.0
    n = 64 * 32
    plan = vectorized_ltf_plan(
        N=n,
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
    window = np.hanning(length)
    hann = leaked_density(window, fs, neighbor, tone)
    series = np.cos(2.0 * np.pi * tone * np.arange(n) / fs)
    starts = np.asarray(plan["D"][index], dtype=np.int64)
    replicates = hann_replicates(series, fs, neighbor, starts, length, order=-1)
    ratio = robust_level(replicates) / wosa_level(replicates)
    ln2 = float(np.log(2.0))
    lower = 0.5 * (1.0 + ln2)
    upper = 0.5 * (1.0 + 1.0 / ln2)
    assert hann**2 == pytest.approx(1.7863286043113564e-2, rel=1e-9)
    assert hann**2 <= 1.79e-2
    assert lower < ratio < upper
    assert not (lower < ratio / ln2 < upper)
    assert ratio == pytest.approx(1.0000036327222803, rel=1e-9)
    print(f"hann squared leakage {hann**2:.6e}")
    print(f"tone ratio {ratio:.6f}")
    print(f"midpoint of 1 and ln(2) {lower:.6f}")


def test_package_exports_the_robust_level():
    """The robust names stay off the package; ``compute_spectrum`` is unchanged.

    The names are importable from ``speckit.robust``. The public estimator
    is the Kaiser WOSA mean in ``docs/reference/spectral-contract.md``.
    """
    assert speckit.compute_spectrum.__module__ == "speckit.analysis"
    for name in ("robust_level", "robust_band", "RobustBand"):
        assert name not in speckit.__all__
        assert not hasattr(speckit, name)
    assert speckit.robust.robust_level is robust_level
    assert speckit.robust.robust_band is robust_band
    assert speckit.robust.RobustBand.__name__ == "RobustBand"
