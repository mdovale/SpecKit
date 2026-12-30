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
from fractions import Fraction

import numpy as np
import pytest

from speckit import core
from speckit.core import _overlap_dof
from speckit.utils import kaiser_alpha, kaiser_rov

_needs_plan_kernel = pytest.mark.skipif(
    not core._NUMBA_ENABLED or core._I0_TABLES is None,
    reason="plan-wide Kaiser helpers need Numba and NumPy's i0 tables",
)
_WINDOW_LENGTHS = [*range(1, 301), 4095, 4096, 4097, 100003]


def _even_hop_dof(w, hop, K):
    """Percival & Walden (1993) eq. 292b for evenly spaced starts."""
    w = w / np.sqrt(np.sum(w**2))
    sm = 0.0
    for m in range(1, K):
        d = m * hop
        if d >= w.size:
            break
        sm += (1 - m / K) * np.dot(w[: w.size - d], w[d:]) ** 2
    return 2 * K / (1 + 2 * sm)


@pytest.mark.parametrize("hop", [512, 513, 600])
def test_no_overlap_gives_two_per_segment(hop):
    L, K = 512, 50
    starts = np.arange(K) * hop
    for w in (np.hanning(L), np.ones(L), np.kaiser(L, 10.0)):
        assert _overlap_dof(w, starts) == 2.0 * K


def test_single_segment_and_identical_segments():
    w = np.hanning(256)
    assert _overlap_dof(w, np.array([10])) == 2.0
    # K copies of one segment carry the information of one segment.
    assert _overlap_dof(w, np.full(8, 10)) == pytest.approx(2.0, rel=1e-14)


def test_hann_half_overlap_matches_percival_walden():
    """
    Percival & Walden (1993), p. 294: Hann (periodic) at 50% overlap gives
    nu ~ 36 K / 19 for large K, since rho(L/2) = 1/6. The finite-K term
    (1 - 1/K) moves the ratio by ~2.6e-5 at K = 2000, hence rtol = 1e-4.
    """
    L, K = 4096, 2000
    w = np.hanning(L + 1)[:-1]
    starts = np.arange(K) * (L // 2)
    assert _overlap_dof(w, starts) / (2 * K) == pytest.approx(18 / 19, rel=1e-4)


def test_pairwise_form_equals_even_hop_form_for_default_kaiser():
    """The actual-start formula reduces to eq. 292b when starts are even."""
    alpha = kaiser_alpha(200)
    olap = kaiser_rov(alpha)
    L, K = 1000, 300
    hop = round(L * (1 - olap))
    w = np.kaiser(L + 1, alpha * np.pi)[:-1]
    starts = np.arange(K) * hop
    nu = _overlap_dof(w, starts)
    assert nu == pytest.approx(_even_hop_dof(w, hop, K), rel=1e-12)
    assert 2.0 < nu < 2.0 * K


def test_order_of_starts_does_not_matter():
    rng = np.random.default_rng(0)
    w = np.hanning(300)
    starts = np.sort(rng.choice(5000, size=60, replace=False))
    assert _overlap_dof(w, starts[::-1]) == pytest.approx(
        _overlap_dof(w, starts), rel=1e-14
    )


@_needs_plan_kernel
@pytest.mark.parametrize("psll", [200, 60])
def test_kernel_window_and_sums_equal_numpy(psll):
    """The kernel's window, S1, and S2 equal NumPy's bytes.

    ``psll = 60`` gives ``beta = 8.13``, so nearly every sample takes the
    ``x <= 8`` branch of ``i0``. ``psll = 200`` gives ``beta = 25.4``.
    """
    beta = kaiser_alpha(psll) * np.pi
    a_coef, b_coef = core._I0_TABLES
    for L in _WINDOW_LENGTHS:
        expected = np.kaiser(L + 1, beta)[:-1]
        w = np.empty(L)
        core._kaiser_fill(w, beta, a_coef, b_coef)
        s1, s2 = core._window_sums(w)
        assert np.array_equal(w, expected), L
        assert s1 == float(np.sum(expected)), L
        assert s2 == float(np.sum(expected * expected)), L


@_needs_plan_kernel
@pytest.mark.parametrize("n", [1, 7, 8, 127, 128, 129, 1000, 65537, 1_000_003])
def test_pairwise_sum_follows_numpy_order(n):
    """The explicit-stack pairwise sum equals ``np.sum`` on random samples."""
    a = np.random.default_rng(n).standard_normal(n)
    assert 0.0 + core._pairwise_sum(a, 0, n, False) == float(np.sum(a))
    assert 0.0 + core._pairwise_sum(a, 0, n, True) == float(np.sum(a * a))


@_needs_plan_kernel
def test_numba_lag_walk_matches_numpy_body(monkeypatch):
    """``_overlap_dof`` gives the same nu with and without Numba.

    Both paths call ``np.dot`` on the same window, whose last bit can depend
    on the window's address, so the comparison allows 1e-14 relative.
    """
    alpha = kaiser_alpha(200)
    rng = np.random.default_rng(3)
    cases = [
        (np.kaiser(1001, alpha * np.pi)[:-1], np.arange(300) * 234),
        (np.hanning(300), np.sort(rng.choice(5000, size=60, replace=False))),
        (np.ones(64), np.full(8, 10)),
        (np.ones(64), np.array([5])),
        (np.ones(64), np.array([], dtype=np.int64)),
        (np.zeros(64), np.arange(4) * 10),
    ]
    with_numba = [_overlap_dof(w, s) for w, s in cases]
    monkeypatch.setattr(core, "_NUMBA_ENABLED", False)
    without = [_overlap_dof(w, s) for w, s in cases]
    assert with_numba == pytest.approx(without, rel=1e-14, abs=0.0)


@pytest.mark.parametrize(
    "omega",
    [0.05, 0.4, 1.2, np.pi - 0.08, np.pi - 0.01],
)
def test_reinsch_matches_direct_sum_on_both_branches(omega):
    """Both Reinsch branches recover the direct DFT after the Goertzel phase.

    ``omega = 0.05`` and ``0.4`` have ``cos(omega) > 0``. The last three
    values have ``cos(omega) <= 0``, and the last two sit within two bins
    of Nyquist for this length.
    """
    rng = np.random.default_rng(11)
    y = rng.standard_normal(256)
    cosw = float(np.cos(omega))
    sinw = float(np.sin(omega))
    real, imag = core._goertzel_real_imag(
        np.ascontiguousarray(y, dtype=np.float64), cosw, sinw, 2.0 * cosw
    )
    phase = np.exp(-1j * omega * (y.size - 1))
    got = complex(real, imag) * phase
    tone = np.exp(-1j * omega * np.arange(y.size, dtype=np.float64))
    ref = np.dot(y, tone)
    atol = 8.0 * y.size * np.finfo(np.float64).eps * float(np.sum(np.abs(y)))
    assert abs(got - ref) <= atol
    if omega < 0.5 * np.pi:
        assert cosw > 0.0
    else:
        assert cosw <= 0.0


def _accurate_direct_tone(length, omega):
    """Use exact rational products independent of the floating-point split."""
    frequency = Fraction.from_float(float(omega))
    tone = np.empty(length, dtype=np.complex128)
    for index in range(length):
        exact = frequency * index
        high = float(exact)
        low = float(exact - Fraction.from_float(high))
        tone[index] = np.exp(-1j * high) * np.exp(-1j * low)
    return tone


def test_direct_dft_tone_matches_accurate_twiddles_under_cancellation():
    """A cancelled bin follows the accurate-twiddle direct sum.

    The series length and frequency match the GRACE Kaiser median bin.
    Subtracting the accurate-twiddle coefficient leaves a remainder whose
    DFT is small compared with ``sum(|v|)``. The NumPy tone and the
    window-only fallback recover that remainder. The rounded product
    ``omega * n`` misses the cancelled coefficient by more than ``1e-13``.
    """
    length = 598
    omega = 2.0 * np.pi * 1.7341151830711352 / 9.664
    rng = np.random.default_rng(20261229)
    samples = rng.normal(size=length)
    reference_tone = _accurate_direct_tone(length, omega)
    basis = np.column_stack((reference_tone.real, -reference_tone.imag))
    harmonic, _, _, _ = np.linalg.lstsq(basis, samples, rcond=None)
    cancelled = samples - basis @ harmonic
    scale = float(np.sum(np.abs(cancelled)))
    eps = float(np.finfo(np.float64).eps)

    production_tone = core._direct_dft_tone(length, omega)
    assert np.max(np.abs(production_tone - reference_tone)) <= 4.0 * eps

    accurate = np.dot(cancelled, reference_tone)
    produced = np.dot(cancelled, production_tone)
    naive_tone = np.exp(-1j * omega * np.arange(length, dtype=np.float64))
    naive = np.dot(cancelled, naive_tone)
    assert abs(accurate) < 1.0e-10 * scale
    assert abs(produced - accurate) <= 8.0 * length * eps * scale
    assert abs(naive - accurate) > 1.0e-13

    starts = np.array([0], dtype=np.int64)
    window = np.ones(length, dtype=np.float64)
    mxx, _, _, _, _ = core._stats_win_only_auto_np(
        cancelled, starts, length, window, omega
    )
    power = float(accurate.real**2 + accurate.imag**2)
    assert mxx == pytest.approx(power, rel=1e-12, abs=0.0)
