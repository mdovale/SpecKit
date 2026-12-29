# BSD 3-Clause License

# Copyright (c) 2025, Miguel Dovale (University of Arizona),
# Gerhard Heinzel (Albert Einstein Institute).

# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:

# 1. Redistributions of source code must retain the above copyright notice, this
#    list of conditions and the following disclaimer.

# 2. Redistributions in binary form must reproduce the above copyright notice,
#    this list of conditions and the following disclaimer in the documentation
#    and/or other materials provided with the distribution.

# 3. Neither the name of the copyright holder nor the names of its
#    contributors may be used to endorse or promote products derived from
#    this software without specific prior written permission.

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

# This software may be subject to U.S. export control laws. By accepting this
# software, the user agrees to comply with all applicable U.S. export laws and
# regulations. User has the responsibility to obtain export licenses, or other
# export authority as may be required before exporting such information to
# foreign countries or providing access to foreign persons.
#
import math

import numpy as np
import pytest
from scipy.optimize import minimize_scalar

from speckit import flattop, schedulers, utils

# Known values from reference implementations or calculations
# PSLL values and their corresponding alpha (beta)
PSLL_ALPHA_PAIRS = [
    (50, 2.163),
    (100, 4.228),
    (200, 8.086),
]

# Alpha values and their recommended overlap
ALPHA_OLAP_PAIRS = [
    (1, 0.303),
    (5, 0.707),
    (10, 0.796),
]


@pytest.mark.parametrize("psll, expected_alpha", PSLL_ALPHA_PAIRS)
def test_kaiser_alpha(psll, expected_alpha):
    """Tests the Kaiser window alpha calculation against known values."""
    assert utils.kaiser_alpha(psll) == pytest.approx(expected_alpha, rel=1e-3)


@pytest.mark.parametrize("alpha, expected_olap", ALPHA_OLAP_PAIRS)
def test_kaiser_rov(alpha, expected_olap):
    """Tests the recommended overlap calculation for Kaiser windows."""
    assert utils.kaiser_rov(alpha) == pytest.approx(expected_olap, rel=1e-3)


@pytest.mark.parametrize(
    "val, expected", [(3.5, 4), (3.49, 3), (3.0, 3), (-2.5, -2), (-2.51, -3)]
)
def test_round_half_up(val, expected):
    """Tests the custom rounding function."""
    assert utils.round_half_up(val) == expected


def test_chunker():
    """Tests the list chunking utility."""
    data = list(range(10))
    assert utils.chunker(data, 3) == [[0, 1, 2], [3, 4, 5], [6, 7, 8], [9]]
    assert utils.chunker(data, 10) == [list(range(10))]
    assert utils.chunker(data, 11) == [list(range(10))]
    with pytest.raises(ValueError):
        utils.chunker(data, 0)


def test_find_jdes_binary_search():
    """
    Tests the binary search utility for finding a Jdes that produces a target
    number of frequencies. This is a key part of the `force_target_nf` feature.
    """
    # Mock analysis setup
    N, fs, olap, bmin, Lmin, Kdes = int(1e6), 1.0, 0.5, 1.0, 100, 100
    target_nf = 1000

    # Common kwargs for schedulers (**args style)
    kwargs = {"N": N, "fs": fs, "olap": olap, "bmin": bmin, "Lmin": Lmin, "Kdes": Kdes}

    found_jdes = utils.find_Jdes_binary_search(schedulers.ltf_plan, target_nf, **kwargs)
    assert found_jdes is not None

    # Verify that the found Jdes actually produces the target nf
    final_plan = schedulers.ltf_plan(**kwargs, Jdes=int(found_jdes))
    assert final_plan["nf"] == target_nf


# Heinzel, Rüdiger, and Schilling (2002) first-zero half-widths, in bins.
# FTSRS is tabulated as 4.72; the cosine-sum null is 4.71886.
_TABULATED_HALF_WIDTH = {
    "hann": 2.0,
    "hanning": 2.0,
    "SFT3F": 3.0,
    "SFT3M": 3.0,
    "FTNI": 3.0,
    "SFT4F": 4.0,
    "SFT4M": 4.0,
    "FTHP": 4.0,
    "HFT70": 4.0,
    "FTSRS": 4.72,
    "SFT5F": 5.0,
    "SFT5M": 5.0,
    "HFT90D": 5.0,
    "HFT95": 5.0,
    "HFT116D": 6.0,
    "HFT144D": 7.0,
    "HFT169D": 8.0,
    "HFT196D": 9.0,
    "HFT223D": 10.0,
    "HFT248D": 11.0,
}


def _window_transform_mag(samples, k_bins):
    """Magnitude of the length-L DTFT at fractional bin ``k_bins``."""
    n = np.arange(samples.size, dtype=np.float64)
    phase = np.exp(-2j * np.pi * k_bins * n / samples.size)
    return float(np.abs(np.dot(samples, phase)))


def _first_null_bins(samples, k_max, oversample=64):
    """Locate the first DTFT magnitude minimum of ``samples``, in DFT bins.

    The search uses a zero-padded FFT, then a bounded magnitude minimum
    around the first local dip after the main lobe.
    """
    samples = np.asarray(samples, dtype=np.float64)
    length = int(samples.size)
    nfft = 1
    while nfft < length * oversample:
        nfft *= 2
    mag = np.abs(np.fft.rfft(samples, n=nfft))
    k = np.arange(mag.size, dtype=np.float64) * (length / float(nfft))
    start = int(np.searchsorted(k, 0.5))
    stop = int(np.searchsorted(k, k_max))
    dip = None
    for i in range(max(start, 1), min(stop, mag.size - 1)):
        if mag[i] <= mag[i - 1] and mag[i] <= mag[i + 1]:
            dip = i
            break
    if dip is None:
        raise AssertionError("no first-null candidate in the scanned bins")
    left = float(k[dip - 1])
    right = float(k[dip + 1])
    refined = minimize_scalar(
        lambda freq: _window_transform_mag(samples, freq),
        bounds=(left, right),
        method="bounded",
        options={"xatol": 1e-12},
    )
    k_null = float(refined.x)
    return k_null, _window_transform_mag(samples, k_null)


def _analyzer_kaiser(length, psll):
    """Kaiser samples built by ``SpectrumAnalyzer._window_powers``."""
    beta = utils.kaiser_alpha(psll) * np.pi
    return np.kaiser(length + 1, beta)[:-1]


def test_window_half_width_kaiser_psll_200():
    """Kaiser psll=200 uses beta = pi * kaiser_alpha and sqrt(1+(beta/pi)^2)."""
    alpha = utils.kaiser_alpha(200)
    beta = math.pi * alpha
    width = utils.window_half_width("kaiser", psll=200)
    assert alpha == pytest.approx(8.0858879, rel=0, abs=1e-12)
    assert beta == pytest.approx(25.402566, rel=0, abs=5e-7)
    assert width == pytest.approx(math.sqrt(1.0 + (beta / math.pi) ** 2))
    assert width == pytest.approx(8.147489, rel=0, abs=5e-7)
    assert utils.window_half_width("kaiser") == pytest.approx(width)
    assert utils.window_half_width("KAISER", psll=None) == pytest.approx(width)


@pytest.mark.parametrize("psll", [50.0, 100.0, 150.0, 200.0, 250.0])
def test_window_half_width_kaiser_formula(psll):
    """Kaiser half-width follows sqrt(1 + kaiser_alpha(psll)**2)."""
    alpha = utils.kaiser_alpha(psll)
    expected = math.sqrt(1.0 + alpha * alpha)
    assert utils.window_half_width("kaiser", psll=psll) == pytest.approx(expected)


@pytest.mark.parametrize("name, expected", sorted(_TABULATED_HALF_WIDTH.items()))
def test_window_half_width_tabulated_names(name, expected):
    """Named non-Kaiser windows return the tabulated limiting half-width."""
    assert utils.window_half_width(name, psll=None) == pytest.approx(expected)
    assert utils.window_half_width(name.lower(), psll=200) == pytest.approx(expected)


def test_window_half_width_analyzer_variants_and_unsupported():
    """Analyzer win_name variants resolve; custom and unknown names return None."""
    assert utils.window_half_width("hann", psll=None) == 2.0
    assert utils.window_half_width("hanning", psll=None) == 2.0
    assert utils.window_half_width("sft3f", psll=None) == 3.0
    assert utils.window_half_width("SFT3F", psll=None) == 3.0
    assert utils.window_half_width("ftsrs", psll=None) == 4.72
    assert utils.window_half_width("FTSR", psll=None) == 4.72
    assert utils.window_half_width("hft248d", psll=None) == 11.0
    for name in ("custom_win", "hamming", "rectangular", "Matlab", "", None, 1):
        assert utils.window_half_width(name, psll=None) is None


def test_hann_finite_null_approaches_limiting_two():
    """numpy.hanning(L) first null is 2 L/(L-1) and tends to the limit 2."""
    limit = utils.window_half_width("hann", psll=None)
    assert limit == 2.0
    short = np.hanning(64)
    long = np.hanning(4096)
    k_short, mag_short = _first_null_bins(short, k_max=4.0)
    k_long, mag_long = _first_null_bins(long, k_max=4.0)
    assert mag_short / float(np.sum(short)) < 1e-8
    assert mag_long / float(np.sum(long)) < 1e-8
    assert k_short == pytest.approx(2.0 * 64 / 63, rel=0, abs=2e-4)
    assert abs(k_short - limit) > 0.03
    assert k_long == pytest.approx(2.0 * 4096 / 4095, rel=0, abs=2e-4)
    assert k_long == pytest.approx(limit, rel=0, abs=6e-4)


@pytest.mark.parametrize("psll", [100.0, 200.0])
def test_kaiser_finite_null_approaches_limiting_width(psll):
    """Analyzer Kaiser samples approach sqrt(1+(beta/pi)**2) as L grows."""
    limit = utils.window_half_width("kaiser", psll=psll)
    k_short, mag_short = _first_null_bins(_analyzer_kaiser(64, psll), k_max=limit + 3.0)
    k_long, mag_long = _first_null_bins(_analyzer_kaiser(4096, psll), k_max=limit + 3.0)
    dc_short = float(np.sum(_analyzer_kaiser(64, psll)))
    dc_long = float(np.sum(_analyzer_kaiser(4096, psll)))
    # Finite Kaiser samples have a deep first minimum, not always a
    # machine-precision zero. The long window sits closer to the limit.
    assert mag_short / dc_short < 1e-4
    assert mag_long / dc_long < 1e-6
    assert abs(k_short - limit) > 5e-4
    assert abs(k_long - limit) < abs(k_short - limit)
    assert k_long == pytest.approx(limit, rel=0, abs=2e-5)


@pytest.mark.parametrize(
    "name",
    [key for key in _TABULATED_HALF_WIDTH if key not in ("hann", "hanning")],
)
def test_flattop_null_matches_tabulated_half_width(name):
    """Periodic flat-top samples place the first null on the tabulated bin."""
    samples = flattop.win_dict[name](1024)
    tabulated = utils.window_half_width(name, psll=None)
    k_null, mag = _first_null_bins(samples, k_max=tabulated + 3.0)
    dc = float(np.sum(samples))
    assert mag / dc < 1e-8
    # FTSRS is published as 4.72; the transform null is 4.71886 bins.
    tol = 2e-3 if name == "FTSRS" else 2e-4
    assert k_null == pytest.approx(tabulated, rel=0, abs=tol)
    if name == "FTSRS":
        assert k_null == pytest.approx(4.71886, rel=0, abs=2e-4)
