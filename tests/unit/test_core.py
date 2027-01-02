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
from __future__ import annotations

import warnings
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


def _reference_poly_Q(L: int, order: int) -> np.ndarray:
    """Reduced QR polynomial basis supporting arbitrary orders (including 3)."""
    if order in (1, 2):
        return core._build_Q(L, order)
    t = np.linspace(-1.0, 1.0, L, dtype=np.float64)
    cols = [t**p for p in range(order + 1)]
    Q, _ = np.linalg.qr(np.stack(cols, axis=1), mode="reduced")
    return np.ascontiguousarray(Q, dtype=np.float64)


def _reference_stats_np(
    x1: np.ndarray,
    x2: np.ndarray | None,
    starts: np.ndarray,
    L: int,
    w: np.ndarray,
    omega: float,
    order: int,
    Q: np.ndarray | None,
) -> tuple[float, float, float, float, float]:
    """Explicit original NumPy reference formula for parity testing."""
    K = len(starts)
    if K == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    x1 = np.asarray(x1, dtype=np.float64, order="C")
    starts = np.asarray(starts, dtype=np.int64, order="C")
    w = np.asarray(w, dtype=np.float64, order="C")
    idx = starts[:, None] + np.arange(L, dtype=np.int64)[None, :]
    e = core._direct_dft_tone(L, omega)

    def _transform(arr: np.ndarray) -> np.ndarray:
        segs = arr[idx].copy()
        if order == 0:
            segs -= segs.mean(axis=1, keepdims=True)
        elif order >= 1:
            assert Q is not None
            segs = segs - (segs @ Q) @ Q.T
        return (segs * w) @ e

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        X = _transform(x1)
        p1 = X.real**2 + X.imag**2
        if x2 is None:
            MXX = float(p1.mean())
            M2 = float(np.mean((p1 - MXX) ** 2)) if K >= 2 else 0.0
            return MXX, MXX, MXX, 0.0, M2
        x2 = np.asarray(x2, dtype=np.float64, order="C")
        Y = _transform(x2)
        Z = X * np.conj(Y)
        p2 = Y.real**2 + Y.imag**2
        zr, zi = Z.real, Z.imag
        MXX = float(p1.mean())
        MYY = float(p2.mean())
        mu_r = float(zr.mean())
        mu_i = float(zi.mean())
        M2 = float(np.mean((zr - mu_r) ** 2 + (zi - mu_i) ** 2)) if K >= 2 else 0.0
        return MXX, MYY, mu_r, mu_i, M2


def test_gather_segments_uniform_view_and_edge_cases():
    """Uniform starts return read-only zero-copy views; non-uniform & bounds safe."""
    rng = np.random.default_rng(123)
    base = rng.standard_normal(500)

    for arr in (base, base[::2], base[::-1]):
        N = arr.shape[0]
        L = 32
        uniform_cases = [
            np.array([7], dtype=np.int64),
            np.array([5, 21], dtype=np.int64),
            np.arange(0, N - L + 1, L, dtype=np.int64),
            np.arange(3, N - L + 1, L // 2, dtype=np.int64),
            np.arange(1, N - L + 1, 19, dtype=np.int64),
            np.full(6, 12, dtype=np.int64),
            np.array([100, 70, 40, 10], dtype=np.int64),
        ]
        for starts in uniform_cases:
            segs = core._gather_segments(arr, starts, L)
            expected = arr[starts[:, None] + np.arange(L, dtype=np.int64)[None, :]]
            np.testing.assert_array_equal(segs, expected)
            assert np.shares_memory(segs, arr)
            assert not segs.flags.writeable
            with pytest.raises(ValueError):
                segs[0, 0] = 0.0

        # Non-uniform LPSD-like rounded hops
        non_uniform = np.round(np.linspace(0, N - L, 11)).astype(np.int64)
        segs_nu = core._gather_segments(arr, non_uniform, L)
        expected_nu = arr[non_uniform[:, None] + np.arange(L, dtype=np.int64)[None, :]]
        np.testing.assert_array_equal(segs_nu, expected_nu)

    # Empty K and empty/unit L
    empty_k = core._gather_segments(base, np.empty(0, dtype=np.int64), 16)
    assert empty_k.shape == (0, 16) and empty_k.dtype == base.dtype
    empty_l = core._gather_segments(base, np.array([0, 10], dtype=np.int64), 0)
    assert empty_l.shape == (2, 0) and empty_l.dtype == base.dtype
    unit_l = core._gather_segments(base, np.array([4, 9, 14], dtype=np.int64), 1)
    np.testing.assert_array_equal(unit_l, base[[4, 9, 14]][:, None])

    # Bounds guards
    with pytest.raises(ValueError):
        core._gather_segments(base, np.array([-1, 5], dtype=np.int64), 10)
    with pytest.raises(ValueError):
        core._gather_segments(base, np.array([0, 495], dtype=np.int64), 10)
    with pytest.raises(ValueError):
        core._gather_segments(base, np.array([10, 5, 0, -5], dtype=np.int64), 10)
    with pytest.raises(ValueError):
        core._gather_segments(base, np.array([0, 10], dtype=np.int64), -1)


@pytest.mark.parametrize("order", [-1, 0, 1, 2, 3])
@pytest.mark.parametrize("is_csd", [False, True])
def test_numpy_bin_stats_parity_against_reference(order, is_csd):
    """NumPy fast paths match explicit detrend/DFT reference across layouts & sizes."""
    rng = np.random.default_rng(2026 + order * 10 + int(is_csd))
    N = 4096
    x1 = rng.standard_normal(N)
    x2 = np.roll(x1, 5) + 0.4 * rng.standard_normal(N)

    layouts = [
        ("empty", 32, np.empty(0, dtype=np.int64), 16),
        ("K1", 64, np.array([17], dtype=np.int64), 16),
        ("K2_uniform", 64, np.array([5, 37], dtype=np.int64), 16),
        ("L1", 1, np.arange(0, 40, 2, dtype=np.int64), 7),
        ("L2", 2, np.arange(0, 80, 1, dtype=np.int64), 7),
        ("step0_identical", 64, np.full(12, 50, dtype=np.int64), 7),
        ("no_overlap", 64, np.arange(0, N - 64 + 1, 64, dtype=np.int64), 11),
        ("half_overlap", 64, np.arange(0, N - 64 + 1, 32, dtype=np.int64), 11),
        ("quarter_hop", 64, np.arange(0, N - 64 + 1, 16, dtype=np.int64), 13),
        ("non_dividing_step", 64, np.arange(3, N - 64 + 1, 19, dtype=np.int64), 13),
        ("gapped_step", 64, np.arange(2, N - 64 + 1, 83, dtype=np.int64), 13),
        ("descending", 64, np.arange(2000, 100, -45, dtype=np.int64), 9),
        (
            "non_uniform_smallK",
            257,
            np.round(np.linspace(0, N - 257, 9)).astype(np.int64),
            16,
        ),
        (
            "non_uniform_largeK",
            67,
            np.round(np.linspace(0, N - 67, 120)).astype(np.int64),
            17,
        ),
    ]

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for name, L, starts, chunk in layouts:
            if order >= 1 and L <= order:
                # Reduced QR has fewer columns than order+1 when L <= order, still valid
                Q = _reference_poly_Q(L, order)
            elif order >= 1:
                Q = _reference_poly_Q(L, order)
            else:
                Q = None
            w = np.ones(L, dtype=np.float64) if L <= 2 else np.hanning(L)
            omega = 0.73 if L > 1 else 0.0

            ref = _reference_stats_np(
                x1, x2 if is_csd else None, starts, L, w, omega, order, Q
            )
            if not is_csd:
                if order == -1:
                    got = core._stats_win_only_auto_np(
                        x1, starts, L, w, omega, _chunk=chunk
                    )
                elif order == 0:
                    got = core._stats_detrend0_auto_np(
                        x1, starts, L, w, omega, _chunk=chunk
                    )
                else:
                    got = core._stats_poly_auto_np(
                        x1, starts, L, w, omega, Q, _chunk=chunk
                    )
            else:
                if order == -1:
                    got = core._stats_win_only_csd_np(
                        x1, x2, starts, L, w, omega, _chunk=chunk
                    )
                elif order == 0:
                    got = core._stats_detrend0_csd_np(
                        x1, x2, starts, L, w, omega, _chunk=chunk
                    )
                else:
                    got = core._stats_poly_csd_np(
                        x1, x2, starts, L, w, omega, Q, _chunk=chunk
                    )

            scale_xy = float(np.sqrt(max(ref[0], 0.0) * max(ref[1], 0.0)))
            field_scales = (
                max(abs(ref[0]), 1e-30),
                max(abs(ref[1]), 1e-30),
                max(abs(ref[2]), scale_xy, 1e-30),
                max(abs(ref[3]), scale_xy, 1e-30),
                max(abs(ref[4]), scale_xy * scale_xy, 1e-30),
            )
            for field_idx, (g, r, scale) in enumerate(zip(got, ref, field_scales)):
                if order >= 0 and L <= order + 1 and abs(r) < 1e-24:
                    assert abs(g - r) <= 1e-24, (name, order, is_csd, field_idx, g, r)
                else:
                    assert abs(g - r) <= 1e-12 * scale, (
                        name,
                        order,
                        is_csd,
                        field_idx,
                        g,
                        r,
                    )


@pytest.mark.parametrize("order", [-1, 0, 1, 2])
def test_numpy_bin_stats_high_dynamic_range_and_nonfinite(order):
    """Cancellation guard keeps <=1e-12 parity on huge trends and propagates NaN/Inf."""
    rng = np.random.default_rng(77)
    N, L = 8000, 256
    fs = 9.664
    t = np.arange(N, dtype=np.float64) / fs
    w = np.kaiser(L + 1, 25.4)[:-1]
    omega = 2.0 * np.pi * 1.7341151830711352 / fs
    Q = core._build_Q(L, order) if order >= 1 else None
    starts = np.round(np.linspace(0, N - L, 40)).astype(np.int64)

    signals = [
        ("huge_dc", 1e8 + rng.standard_normal(N)),
        ("grace_ramp", 1e6 + 1e4 * t + 1e-10 * rng.standard_normal(N)),
        ("grace_quad", 1e5 + 1e3 * t + 10.0 * t**2 + 1e-10 * rng.standard_normal(N)),
        ("zeros", np.zeros(N, dtype=np.float64)),
    ]

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for label, x1 in signals:
            x2 = (
                x1 + 1e-10 * rng.standard_normal(N)
                if "grace" in label
                else np.roll(x1, 3)
            )
            for is_csd in (False, True):
                ref = _reference_stats_np(
                    x1, x2 if is_csd else None, starts, L, w, omega, order, Q
                )
                if not is_csd:
                    if order == -1:
                        got = core._stats_win_only_auto_np(x1, starts, L, w, omega)
                    elif order == 0:
                        got = core._stats_detrend0_auto_np(x1, starts, L, w, omega)
                    else:
                        got = core._stats_poly_auto_np(x1, starts, L, w, omega, Q)
                else:
                    if order == -1:
                        got = core._stats_win_only_csd_np(x1, x2, starts, L, w, omega)
                    elif order == 0:
                        got = core._stats_detrend0_csd_np(x1, x2, starts, L, w, omega)
                    else:
                        got = core._stats_poly_csd_np(x1, x2, starts, L, w, omega, Q)
                for field_idx, (g, r) in enumerate(zip(got, ref)):
                    if r == 0.0:
                        assert g == 0.0, (label, order, is_csd, field_idx, g, r)
                    else:
                        assert abs(g - r) <= 1e-12 * abs(r), (
                            label,
                            order,
                            is_csd,
                            field_idx,
                            g,
                            r,
                        )

        # Non-finite propagation without RuntimeWarnings (including at zero window edge)
        w_hann = np.hanning(32)
        q_small = core._build_Q(32, order) if order >= 1 else None
        for bad_val in (np.nan, np.inf):
            for bad_pos in (0, 7):
                x_bad = np.ones(64, dtype=np.float64)
                x_bad[bad_pos] = bad_val
                s_bad = np.array([0, 16], dtype=np.int64)
                if order == -1:
                    st = core._stats_win_only_auto_np(x_bad, s_bad, 32, w_hann, 0.3)
                elif order == 0:
                    st = core._stats_detrend0_auto_np(x_bad, s_bad, 32, w_hann, 0.3)
                else:
                    st = core._stats_poly_auto_np(
                        x_bad, s_bad, 32, w_hann, 0.3, q_small
                    )
                assert not np.isfinite(st[0]), (order, bad_val, bad_pos, st)


def test_numpy_bin_stats_sound_cancellation_guard_and_negative_L():
    """Block-max guard catches off-node glitches/polynomials and rejects L < 0."""
    # Repro A: localized dipole away from fixed probe nodes on high-PSLL Kaiser
    L = 256
    beta = kaiser_alpha(400) * np.pi
    w_k400 = np.kaiser(L + 1, beta)[:-1]
    omega_a = 2.0 * np.pi / L
    x_a = np.cos(omega_a * np.arange(L, dtype=np.float64) + 0.2)
    x_a[1] = 2.0**60
    x_a[9] = -(2.0**60)
    starts_1 = np.array([0], dtype=np.int64)
    ref_a = _reference_stats_np(x_a, None, starts_1, L, w_k400, omega_a, 0, None)
    got_a = core._stats_detrend0_auto_np(x_a, starts_1, L, w_k400, omega_a)
    assert abs(got_a[0] - ref_a[0]) <= 1e-12 * abs(ref_a[0])

    # Repro B: gated Hann window with zeros at [0, 64, 128, 192, 255]
    w_gate = np.zeros(L, dtype=np.float64)
    w_gate[16:48] = np.hanning(32)
    omega_b = 2.0 * np.pi * 3.0 / 32.0
    x_b = 1e9 + 1e-5 * np.cos(omega_b * np.arange(L, dtype=np.float64) + 0.3)
    x_b[[0, 64, 128, 192, 255]] = 0.0
    x_b[[1, 65, 129, 193, 254]] = 2e9
    ref_b = _reference_stats_np(x_b, None, starts_1, L, w_gate, omega_b, 0, None)
    got_b = core._stats_detrend0_auto_np(x_b, starts_1, L, w_gate, omega_b)
    assert abs(got_b[0] - ref_b[0]) <= 1e-12 * abs(ref_b[0])

    # Repro C: degree-5 polynomial vanishing at [0, 64, 128, 192, 255], multi-segment
    N_c = 2048
    n_idx = np.arange(N_c, dtype=np.float64)
    poly5 = np.ones(L, dtype=np.float64)
    for p in (0, 64, 128, 192, 255):
        poly5 *= (np.arange(L, dtype=np.float64) - p) / 128.0
    x_c = np.tile(1e8 * poly5, N_c // L) + 1e-4 * np.cos(0.41 * n_idx + 0.1)
    w_k25 = np.kaiser(L + 1, 25.4)[:-1]
    starts_c = np.arange(0, N_c - L + 1, L // 2, dtype=np.int64)
    for order in (-1, 0, 1, 2, 3):
        Q = _reference_poly_Q(L, order) if order >= 1 else None
        ref_c = _reference_stats_np(x_c, None, starts_c, L, w_k25, 0.41, order, Q)
        if order == -1:
            got_c = core._stats_win_only_auto_np(x_c, starts_c, L, w_k25, 0.41)
        elif order == 0:
            got_c = core._stats_detrend0_auto_np(x_c, starts_c, L, w_k25, 0.41)
        else:
            got_c = core._stats_poly_auto_np(x_c, starts_c, L, w_k25, 0.41, Q)
        assert abs(got_c[0] - ref_c[0]) <= 1e-12 * abs(ref_c[0]), order

    # Negative L must raise ValueError cleanly (both K > 0 and K == 0)
    with pytest.raises(ValueError, match="L must be >= 0"):
        core._stats_win_only_auto_np(np.ones(32), np.arange(20), -1, np.empty(0), 0.1)
    with pytest.raises(ValueError, match="L must be >= 0"):
        core._stats_win_only_auto_np(
            np.ones(32), np.empty(0, dtype=np.int64), -1, np.empty(0), 0.1
        )
    with pytest.raises(ValueError, match="L must be >= 0"):
        core._stats_win_only_csd_np(
            np.ones(32), np.ones(32), np.empty(0, dtype=np.int64), -1, np.empty(0), 0.1
        )
