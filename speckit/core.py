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
"""High-performance single-bin spectral kernels with optional Numba.

Design notes:

- SciPy-compatible CSD convention: Pxy = X * conj(Y).
  Re{Pxy} = r1*r2 + i1*i2, and Im{Pxy} = i1*r2 - r1*i2.
- Hot JIT kernels avoid per-segment temporaries by streaming windowing and
  detrending inside the Goertzel recurrence. Pure-NumPy fallbacks are provided.
- Both families use the DFT kernel exp(-i omega n). The Goertzel output carries
  an extra common phase exp(i omega (L-1)) per segment, which cancels in |X|^2
  and X * conj(Y), so the two families return the same statistics.
- `_bin_stats` is the single dispatcher; it reads `_NUMBA_ENABLED` at call time.
- Returns follow the sufficient-statistics 5-tuple
  (MXX, MYY, mu_r, mu_i, M2), where M2 is the mean squared distance of XY
  from its mean across segments.
"""

from __future__ import annotations

__all__ = [
    "_NUMBA_ENABLED",
    "BinStats",
    "_build_Q",
    # helpers
    "_goertzel_real_imag",
    "_reduce_stats",
    # jitted helpers
    "_reduce_stats_nb",
    "_apply_detrend0_inplace_nb_mean",
    "_apply_detrend0_inplace_nb_val",
    "_apply_poly_detrend_inplace_nb_alpha",
    "_apply_poly_detrend_inplace_nb_rowdot",
    # jitted kernels
    "_stats_win_only_auto",
    "_stats_win_only_csd",
    "_stats_detrend0_auto",
    "_stats_detrend0_csd",
    "_stats_poly_auto",
    "_stats_poly_csd",
    # numpy fallbacks
    "_stats_win_only_auto_np",
    "_stats_win_only_csd_np",
    "_stats_detrend0_auto_np",
    "_stats_detrend0_csd_np",
    "_stats_poly_auto_np",
    "_stats_poly_csd_np",
    # dispatch and segment-layout statistics
    "_bin_stats",
    "segment_coefficients",
    "_overlap_dof",
    "_overlap_dof_nb",
    # plan-wide Kaiser kernel
    "_kaiser_fill",
    "_window_sums",
]

import math
from typing import Any, Callable, NamedTuple

import numpy as np
from numpy.typing import ArrayLike

try:
    from numpy.lib._function_base_impl import _i0A, _i0B
except ImportError:  # pragma: no cover - NumPy < 2
    try:
        from numpy.lib.function_base import _i0A, _i0B
    except ImportError:
        _i0A = _i0B = None

# Optional Numba integration ---------------------------------------------------

try:
    from numba import njit as _njit, prange as _prange

    _NUMBA_ENABLED = True
except Exception:  # pragma: no cover
    _NUMBA_ENABLED = False

    def _njit(
        *args: Any, **kwargs: Any
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def _decorator(f):
            return f

        return _decorator

    def _prange(*args: Any, **kwargs: Any) -> range:
        return range(*args)


# Typed container for readability (not used inside nopython regions) ----------


class BinStats(NamedTuple):
    """
    Sufficient statistics for a single (frequency, set of segments).

    MXX : float
        Mean auto-power of X across segments.
    MYY : float
        Mean auto-power of Y across segments (for auto == MXX).
    mu_r : float
        Mean real{X * conj(Y)} across segments.
    mu_i : float
        Mean imag{X * conj(Y)} across segments.
    M2 : float
        Mean squared distance of XY from its mean across segments.
    """

    MXX: float
    MYY: float
    mu_r: float
    mu_i: float
    M2: float


# Public helper: orthonormal polynomial detrend basis --------------------------


def _build_Q(L: int, order: int) -> np.ndarray:
    """
    Build an orthonormal polynomial detrend basis Q for segments of length L.

    Constructs a centered Vandermonde with t ∈ [-1, 1] and performs a reduced QR
    to obtain an orthonormal basis Q with p+1 columns, where order ∈ {1, 2}.

    Parameters
    ----------
    L : int
        Segment length.
    order : int
        Detrend order: 1 (constant+linear) or 2 (constant+linear+quadratic).

    Returns
    -------
    Q : (L, order+1) ndarray
        Orthonormal columns spanning the chosen polynomial subspace.

    Raises
    ------
    ValueError
        If ``order`` is not 1 or 2.

    Notes
    -----
    Use as: y_detr = y - Q @ (Q.T @ y).
    """
    if order not in (1, 2):
        raise ValueError("order must be 1 or 2 for polynomial detrend")
    t = np.linspace(-1.0, 1.0, L, dtype=np.float64)
    if order == 1:
        V = np.stack([np.ones(L, dtype=np.float64), t], axis=1)
    else:
        V = np.stack([np.ones(L, dtype=np.float64), t, t * t], axis=1)
    # QR with economic mode gives orthonormal columns
    Q, _ = np.linalg.qr(V, mode="reduced")
    # ensure float64 contiguous
    return np.ascontiguousarray(Q, dtype=np.float64)


# Reference Goertzel (optional helper; not used in hot JIT code) ---------------


@_njit(cache=True, fastmath=True)
def _goertzel_real_imag(
    y: np.ndarray, cosw: float, sinw: float, coeff: float
) -> tuple[float, float]:
    """
    Goertzel recurrence for a single DFT bin on an in-memory segment y.

    Parameters
    ----------
    y : (L,) ndarray
        Segment samples (already windowed/detrended).
    cosw : float
        cos(omega).
    sinw : float
        sin(omega).
    coeff : float
        2*cos(omega).

    Returns
    -------
    r, i : float
        Real and imaginary parts of the bin value.
    """
    s0 = 0.0
    s1 = 0.0
    s2 = 0.0
    for n in range(y.shape[0]):
        s0 = y[n] + coeff * s1 - s2
        s2 = s1
        s1 = s0
    r = s1 - s2 * cosw
    i = s2 * sinw
    return r, i


# Pure-Python reducer (handy in fallbacks & tests) -----------------------------


def _reduce_stats(
    xx: np.ndarray, yy: np.ndarray, xyr: np.ndarray, xyi: np.ndarray
) -> BinStats:
    """Reduce per-segment arrays into (MXX, MYY, mu_r, mu_i, M2).

    Parameters
    ----------
    xx, yy, xyr, xyi : (K,) ndarray
        Per-segment auto-powers and the real and imaginary parts of
        ``X * conj(Y)``.

    Returns
    -------
    BinStats
        ``MXX``, ``MYY``, ``mu_r``, ``mu_i``, and ``M2``. ``M2`` is 0 when
        fewer than two segments are present.
    """
    K = xx.size
    if K == 0:
        return BinStats(0.0, 0.0, 0.0, 0.0, 0.0)
    MXX = float(xx.mean())
    MYY = float(yy.mean())
    mu_r = float(xyr.mean())
    mu_i = float(xyi.mean())
    if K >= 2:
        dr = xyr - mu_r
        di = xyi - mu_i
        M2 = float(np.mean(dr * dr + di * di))
    else:
        M2 = 0.0
    return BinStats(MXX, MYY, mu_r, mu_i, M2)


# Numba-compatible helpers -----------------------------------------------------


@_njit(cache=True, fastmath=True)
def _reduce_stats_nb(
    xx: np.ndarray, yy: np.ndarray, xyr: np.ndarray, xyi: np.ndarray
) -> tuple[float, float, float, float, float]:
    """Numba version of ``_reduce_stats``, returning five floats.

    The NumPy reducer computes the same ``MXX``, ``MYY``, ``mu_r``, ``mu_i``,
    and ``M2``.

    Parameters
    ----------
    xx, yy, xyr, xyi : (K,) ndarray
        Per-segment auto-powers and the real and imaginary parts of
        ``X * conj(Y)``.

    Returns
    -------
    MXX, MYY, mu_r, mu_i, M2 : float
        Sufficient statistics. ``M2`` is 0 when fewer than two segments
        are present.
    """
    K = xx.shape[0]
    if K == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    MXX = np.mean(xx)
    MYY = np.mean(yy)
    mu_r = np.mean(xyr)
    mu_i = np.mean(xyi)
    if K >= 2:
        dr = xyr - mu_r
        di = xyi - mu_i
        M2 = np.mean(dr * dr + di * di)
    else:
        M2 = 0.0
    return MXX, MYY, mu_r, mu_i, M2


@_njit(cache=True, fastmath=True)
def _apply_detrend0_inplace_nb_mean(x: np.ndarray, s: int, L: int) -> float:
    """Compute the per-segment mean used by order-0 detrending.

    Parameters
    ----------
    x : (N,) ndarray
        Input series.
    s : int
        Start index of the segment.
    L : int
        Segment length.

    Returns
    -------
    float
        Mean of ``x[s:s + L]``.
    """
    m = 0.0
    for n in range(L):
        m += x[s + n]
    return m / float(L)


@_njit(cache=True, fastmath=True)
def _apply_detrend0_inplace_nb_val(xn: float, m: float) -> float:
    """Subtract a segment mean from one sample.

    Parameters
    ----------
    xn : float
        Sample.
    m : float
        Segment mean.

    Returns
    -------
    float
        ``xn - m``.
    """
    return xn - m


@_njit(cache=True, fastmath=True)
def _apply_poly_detrend_inplace_nb_alpha(
    x: np.ndarray, Q: np.ndarray, s: int, L: int
) -> np.ndarray:
    """Compute ``alpha = Q.T @ segment`` for a streaming polynomial detrend.

    Parameters
    ----------
    x : (N,) ndarray
        Input series.
    Q : (L, p) ndarray
        Orthonormal basis from ``_build_Q``. ``p`` is 2 or 3.
    s : int
        Start index of the segment.
    L : int
        Segment length.

    Returns
    -------
    alpha : (p,) ndarray
        Projection of the segment onto the columns of ``Q``.
    """
    p1 = Q.shape[1]
    alpha = np.zeros(p1, np.float64)
    for k in range(p1):
        acc = 0.0
        for n in range(L):
            acc += Q[n, k] * x[s + n]
        alpha[k] = acc
    return alpha


@_njit(cache=True, fastmath=True)
def _apply_poly_detrend_inplace_nb_rowdot(
    Q: np.ndarray, n: int, alpha: np.ndarray
) -> float:
    """Compute one row of ``Q @ alpha`` for a streaming polynomial detrend.

    Parameters
    ----------
    Q : (L, p) ndarray
        Orthonormal basis from ``_build_Q``.
    n : int
        Row index inside the segment.
    alpha : (p,) ndarray
        Projection from ``_apply_poly_detrend_inplace_nb_alpha``.

    Returns
    -------
    float
        ``Q[n, :] @ alpha``.
    """
    p1 = Q.shape[1]
    acc = 0.0
    for k in range(p1):
        acc += Q[n, k] * alpha[k]
    return acc


# JIT kernels (streaming window/detrend; SciPy CSD sign) -----------------------


@_njit(parallel=True, fastmath=True, cache=True)
def _stats_win_only_auto(
    x: np.ndarray,
    starts: np.ndarray,
    L: int,
    w: np.ndarray,
    omega: float,
) -> tuple[float, float, float, float, float]:
    """
    Single-bin auto-spectral sufficient statistics using windowing only.

    Parameters
    ----------
    x : (N,) ndarray
        Input time series (float64).
    starts : (K,) ndarray
        Segment start indices.
    L : int
        Segment length.
    w : (L,) ndarray
        Window weights.
    omega : float
        Digital radian frequency (can be fractional).

    Returns
    -------
    MXX, MYY, mu_r, mu_i, M2 : float
        Sufficient statistics. For an auto-spectrum, ``MYY == MXX`` and
        ``mu_i == 0``.

    Notes
    -----
    ``_stats_win_only_auto_np`` computes the same statistic.
    """
    K = starts.shape[0]
    cosw = np.cos(omega)
    sinw = np.sin(omega)
    coeff = 2.0 * cosw

    # Per-segment arrays kept (fast & simple); can switch to online if desired.
    xx = np.empty(K, np.float64)
    yy = np.empty(K, np.float64)
    xyr = np.empty(K, np.float64)
    xyi = np.empty(K, np.float64)

    for j in _prange(K):
        s = int(starts[j])
        s0 = 0.0
        s1 = 0.0
        s2 = 0.0
        for n in range(L):
            v = x[s + n] * w[n]
            s0 = v + coeff * s1 - s2
            s2 = s1
            s1 = s0
        r = s1 - s2 * cosw
        i = s2 * sinw
        p = r * r + i * i
        xx[j] = p
        yy[j] = p
        xyr[j] = p
        xyi[j] = 0.0

    return _reduce_stats_nb(xx, yy, xyr, xyi)


@_njit(parallel=True, fastmath=True, cache=True)
def _stats_win_only_csd(
    x1: np.ndarray,
    x2: np.ndarray,
    starts: np.ndarray,
    L: int,
    w: np.ndarray,
    omega: float,
) -> tuple[float, float, float, float, float]:
    """Single-bin cross-spectral statistics using windowing only.

    CSD sign is ``Pxy = X * conj(Y)``. ``_stats_win_only_csd_np`` computes
    the same ``MXX``, ``MYY``, ``mu_r``, ``mu_i``, and ``M2``.

    Parameters
    ----------
    x1, x2 : (N,) ndarray
        The two input series.
    starts : (K,) ndarray
        Segment start indices.
    L : int
        Segment length.
    w : (L,) ndarray
        Window weights.
    omega : float
        Digital radian frequency.

    Returns
    -------
    MXX, MYY, mu_r, mu_i, M2 : float
        Sufficient statistics. ``mu_r`` and ``mu_i`` are the mean real and
        imaginary parts of ``X * conj(Y)``.
    """
    K = starts.shape[0]
    cosw = np.cos(omega)
    sinw = np.sin(omega)
    coeff = 2.0 * cosw

    xx = np.empty(K, np.float64)
    yy = np.empty(K, np.float64)
    xyr = np.empty(K, np.float64)
    xyi = np.empty(K, np.float64)

    for j in _prange(K):
        s = int(starts[j])

        # X
        s0 = 0.0
        s1 = 0.0
        s2 = 0.0
        for n in range(L):
            v = x1[s + n] * w[n]
            s0 = v + coeff * s1 - s2
            s2 = s1
            s1 = s0
        r1 = s1 - s2 * cosw
        i1 = s2 * sinw

        # Y
        s0 = 0.0
        s1 = 0.0
        s2 = 0.0
        for n in range(L):
            v = x2[s + n] * w[n]
            s0 = v + coeff * s1 - s2
            s2 = s1
            s1 = s0
        r2 = s1 - s2 * cosw
        i2 = s2 * sinw

        xx[j] = r1 * r1 + i1 * i1
        yy[j] = r2 * r2 + i2 * i2
        xyr[j] = r1 * r2 + i1 * i2  # Re{X * conj(Y)}
        xyi[j] = i1 * r2 - r1 * i2  # Im{X * conj(Y)}

    return _reduce_stats_nb(xx, yy, xyr, xyi)


@_njit(parallel=True, fastmath=True, cache=True)
def _stats_detrend0_auto(
    x: np.ndarray,
    starts: np.ndarray,
    L: int,
    w: np.ndarray,
    omega: float,
) -> tuple[float, float, float, float, float]:
    """Single-bin auto-spectral statistics with mean removal.

    ``_stats_detrend0_auto_np`` computes the same statistic. For an
    auto-spectrum, ``MYY == MXX`` and ``mu_i == 0``.

    Parameters
    ----------
    x : (N,) ndarray
        Input series.
    starts : (K,) ndarray
        Segment start indices.
    L : int
        Segment length.
    w : (L,) ndarray
        Window weights.
    omega : float
        Digital radian frequency.

    Returns
    -------
    MXX, MYY, mu_r, mu_i, M2 : float
        Sufficient statistics after subtracting each segment mean.
    """
    K = starts.shape[0]
    cosw = np.cos(omega)
    sinw = np.sin(omega)
    coeff = 2.0 * cosw

    xx = np.empty(K, np.float64)
    yy = np.empty(K, np.float64)
    xyr = np.empty(K, np.float64)
    xyi = np.empty(K, np.float64)

    for j in _prange(K):
        s = int(starts[j])

        # mean of segment
        m = _apply_detrend0_inplace_nb_mean(x, s, L)

        # Goertzel on (x - m) * w
        s0 = 0.0
        s1 = 0.0
        s2 = 0.0
        for n in range(L):
            v = _apply_detrend0_inplace_nb_val(x[s + n], m) * w[n]
            s0 = v + coeff * s1 - s2
            s2 = s1
            s1 = s0
        r = s1 - s2 * cosw
        i = s2 * sinw

        p = r * r + i * i
        xx[j] = p
        yy[j] = p
        xyr[j] = p
        xyi[j] = 0.0

    return _reduce_stats_nb(xx, yy, xyr, xyi)


@_njit(parallel=True, fastmath=True, cache=True)
def _stats_detrend0_csd(
    x1: np.ndarray,
    x2: np.ndarray,
    starts: np.ndarray,
    L: int,
    w: np.ndarray,
    omega: float,
) -> tuple[float, float, float, float, float]:
    """Single-bin cross-spectral statistics with mean removal.

    CSD sign is ``Pxy = X * conj(Y)``. ``_stats_detrend0_csd_np`` computes
    the same statistic.

    Parameters
    ----------
    x1, x2 : (N,) ndarray
        The two input series.
    starts : (K,) ndarray
        Segment start indices.
    L : int
        Segment length.
    w : (L,) ndarray
        Window weights.
    omega : float
        Digital radian frequency.

    Returns
    -------
    MXX, MYY, mu_r, mu_i, M2 : float
        Sufficient statistics after subtracting each channel's segment mean.
    """
    K = starts.shape[0]
    cosw = np.cos(omega)
    sinw = np.sin(omega)
    coeff = 2.0 * cosw

    xx = np.empty(K, np.float64)
    yy = np.empty(K, np.float64)
    xyr = np.empty(K, np.float64)
    xyi = np.empty(K, np.float64)

    for j in _prange(K):
        s = int(starts[j])

        # means
        m1 = _apply_detrend0_inplace_nb_mean(x1, s, L)
        m2 = _apply_detrend0_inplace_nb_mean(x2, s, L)

        # X
        s0 = 0.0
        s1 = 0.0
        s2 = 0.0
        for n in range(L):
            v = _apply_detrend0_inplace_nb_val(x1[s + n], m1) * w[n]
            s0 = v + coeff * s1 - s2
            s2 = s1
            s1 = s0
        r1 = s1 - s2 * cosw
        i1 = s2 * sinw

        # Y
        s0 = 0.0
        s1 = 0.0
        s2 = 0.0
        for n in range(L):
            v = _apply_detrend0_inplace_nb_val(x2[s + n], m2) * w[n]
            s0 = v + coeff * s1 - s2
            s2 = s1
            s1 = s0
        r2 = s1 - s2 * cosw
        i2 = s2 * sinw

        xx[j] = r1 * r1 + i1 * i1
        yy[j] = r2 * r2 + i2 * i2
        xyr[j] = r1 * r2 + i1 * i2
        xyi[j] = i1 * r2 - r1 * i2

    return _reduce_stats_nb(xx, yy, xyr, xyi)


@_njit(parallel=True, fastmath=True, cache=True)
def _stats_poly_auto(
    x: np.ndarray,
    starts: np.ndarray,
    L: int,
    w: np.ndarray,
    omega: float,
    Q: np.ndarray,
) -> tuple[float, float, float, float, float]:
    """Single-bin auto-spectral statistics with polynomial detrending.

    ``Q`` is the orthonormal basis from ``_build_Q``, shape ``(L, p + 1)``
    with ``p`` in ``{1, 2}``. ``_stats_poly_auto_np`` computes the same
    statistic. For an auto-spectrum, ``MYY == MXX`` and ``mu_i == 0``.

    Parameters
    ----------
    x : (N,) ndarray
        Input series.
    starts : (K,) ndarray
        Segment start indices.
    L : int
        Segment length.
    w : (L,) ndarray
        Window weights.
    omega : float
        Digital radian frequency.
    Q : (L, order + 1) ndarray
        Orthonormal polynomial basis.

    Returns
    -------
    MXX, MYY, mu_r, mu_i, M2 : float
        Sufficient statistics after removing the polynomial trend.
    """
    K = starts.shape[0]
    cosw = np.cos(omega)
    sinw = np.sin(omega)
    coeff = 2.0 * cosw

    xx = np.empty(K, np.float64)
    yy = np.empty(K, np.float64)
    xyr = np.empty(K, np.float64)
    xyi = np.empty(K, np.float64)

    for j in _prange(K):
        s = int(starts[j])

        # alpha = Q.T @ x_seg  (tiny vector)
        alpha = _apply_poly_detrend_inplace_nb_alpha(x, Q, s, L)

        # Goertzel on (x - Q[:, :] @ alpha) * w, streamed
        s0 = 0.0
        s1 = 0.0
        s2 = 0.0
        for n in range(L):
            qdot = _apply_poly_detrend_inplace_nb_rowdot(Q, n, alpha)
            v = (x[s + n] - qdot) * w[n]
            s0 = v + coeff * s1 - s2
            s2 = s1
            s1 = s0
        r = s1 - s2 * cosw
        i = s2 * sinw

        p = r * r + i * i
        xx[j] = p
        yy[j] = p
        xyr[j] = p
        xyi[j] = 0.0

    return _reduce_stats_nb(xx, yy, xyr, xyi)


@_njit(parallel=True, fastmath=True, cache=True)
def _stats_poly_csd(
    x1: np.ndarray,
    x2: np.ndarray,
    starts: np.ndarray,
    L: int,
    w: np.ndarray,
    omega: float,
    Q: np.ndarray,
) -> tuple[float, float, float, float, float]:
    """Single-bin cross-spectral statistics with polynomial detrending.

    CSD sign is ``Pxy = X * conj(Y)``. The same ``Q`` is applied to both
    channels. ``_stats_poly_csd_np`` computes the same statistic.

    Parameters
    ----------
    x1, x2 : (N,) ndarray
        The two input series.
    starts : (K,) ndarray
        Segment start indices.
    L : int
        Segment length.
    w : (L,) ndarray
        Window weights.
    omega : float
        Digital radian frequency.
    Q : (L, order + 1) ndarray
        Orthonormal polynomial basis from ``_build_Q``.

    Returns
    -------
    MXX, MYY, mu_r, mu_i, M2 : float
        Sufficient statistics after removing the polynomial trend.
    """
    K = starts.shape[0]
    cosw = np.cos(omega)
    sinw = np.sin(omega)
    coeff = 2.0 * cosw

    xx = np.empty(K, np.float64)
    yy = np.empty(K, np.float64)
    xyr = np.empty(K, np.float64)
    xyi = np.empty(K, np.float64)

    for j in _prange(K):
        s = int(starts[j])

        alpha1 = _apply_poly_detrend_inplace_nb_alpha(x1, Q, s, L)
        alpha2 = _apply_poly_detrend_inplace_nb_alpha(x2, Q, s, L)

        # X
        s0 = 0.0
        s1 = 0.0
        s2 = 0.0
        for n in range(L):
            qdot = _apply_poly_detrend_inplace_nb_rowdot(Q, n, alpha1)
            v = (x1[s + n] - qdot) * w[n]
            s0 = v + coeff * s1 - s2
            s2 = s1
            s1 = s0
        r1 = s1 - s2 * cosw
        i1 = s2 * sinw

        # Y
        s0 = 0.0
        s1 = 0.0
        s2 = 0.0
        for n in range(L):
            qdot = _apply_poly_detrend_inplace_nb_rowdot(Q, n, alpha2)
            v = (x2[s + n] - qdot) * w[n]
            s0 = v + coeff * s1 - s2
            s2 = s1
            s1 = s0
        r2 = s1 - s2 * cosw
        i2 = s2 * sinw

        xx[j] = r1 * r1 + i1 * i1
        yy[j] = r2 * r2 + i2 * i2
        xyr[j] = r1 * r2 + i1 * i2
        xyi[j] = i1 * r2 - r1 * i2

    return _reduce_stats_nb(xx, yy, xyr, xyi)


# Pure-NumPy fallbacks (readable, no Numba dependency) -------------------------

# ----------------------------------------------------------------------
# Utilities
# ----------------------------------------------------------------------


def _check_starts_bounds(N: int, starts: np.ndarray, L: int) -> None:
    """Raise if any start index would overrun the signal.

    Parameters
    ----------
    N : int
        Length of the series.
    starts : ndarray
        Segment start indices.
    L : int
        Segment length.

    Raises
    ------
    ValueError
        If a start is negative or ``start + L`` exceeds ``N``.
    """
    if starts.size == 0:
        return
    smin = int(starts.min())
    smax = int(starts.max())
    if smin < 0 or (smax + L) > N:
        raise ValueError(
            f"Segment starts out of bounds: min={smin}, max+L={smax + L}, N={N}, L={L}"
        )


def _gather_segments(x: np.ndarray, starts: np.ndarray, L: int) -> np.ndarray:
    """Gather segments into an array of shape ``(K, L)``.

    Parameters
    ----------
    x : (N,) ndarray
        Input series.
    starts : (K,) ndarray
        Segment start indices.
    L : int
        Segment length.

    Returns
    -------
    segs : (K, L) ndarray
        One segment per row.
    """
    idx = starts[:, None] + np.arange(L, dtype=np.int64)[None, :]
    return x[idx]  # (K, L); advanced indexing copies


# ----------------------------------------------------------------------
# NumPy fallbacks
# ----------------------------------------------------------------------


def _stats_win_only_auto_np(
    x: np.ndarray,
    starts: np.ndarray,
    L: int,
    w: np.ndarray,
    omega: float,
    *,
    _chunk: int = 32768,
) -> tuple[float, float, float, float, float]:
    """Auto-spectral statistics with windowing only (NumPy).

    Same statistic as ``_stats_win_only_auto``: ``MXX``, ``MYY``, ``mu_r``,
    ``mu_i``, and ``M2``. For an auto-spectrum, ``MYY == MXX`` and
    ``mu_i == 0``.

    Parameters
    ----------
    x : (N,) ndarray
        Input series.
    starts : (K,) ndarray
        Segment start indices.
    L : int
        Segment length.
    w : (L,) ndarray
        Window weights.
    omega : float
        Digital radian frequency.
    _chunk : int, optional
        Segments gathered at a time. Defaults to 32768.

    Returns
    -------
    MXX, MYY, mu_r, mu_i, M2 : float
        Sufficient statistics of the windowed segments.

    Raises
    ------
    ValueError
        If a segment start overruns the series.
    """
    K = int(len(starts))
    if K == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0

    x = np.asarray(x, dtype=np.float64, order="C")
    starts = np.asarray(starts, dtype=np.int64, order="C")
    w = np.asarray(w, dtype=np.float64, order="C")
    _check_starts_bounds(x.shape[0], starts, L)

    n = np.arange(L, dtype=np.float64)
    e = np.exp(-1j * omega * n)

    p_all = np.empty(K, dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for j0 in range(0, K, _chunk):
            j1 = min(j0 + _chunk, K)
            segs = _gather_segments(x, starts[j0:j1], L)
            X = (segs * w) @ e
            p_all[j0:j1] = X.real**2 + X.imag**2

    MXX = float(p_all.mean())
    mu_r = float(MXX)
    mu_i = 0.0
    M2 = float(np.mean((p_all - mu_r) ** 2)) if K >= 2 else 0.0
    return MXX, MXX, mu_r, mu_i, M2


def _stats_win_only_csd_np(
    x1: np.ndarray,
    x2: np.ndarray,
    starts: np.ndarray,
    L: int,
    w: np.ndarray,
    omega: float,
    *,
    _chunk: int = 32768,
) -> tuple[float, float, float, float, float]:
    """Cross-spectral statistics with windowing only (NumPy).

    Same statistic as ``_stats_win_only_csd``. CSD sign is
    ``Pxy = X * conj(Y)``.

    Parameters
    ----------
    x1, x2 : (N,) ndarray
        The two input series.
    starts : (K,) ndarray
        Segment start indices.
    L : int
        Segment length.
    w : (L,) ndarray
        Window weights.
    omega : float
        Digital radian frequency.
    _chunk : int, optional
        Segments gathered at a time. Defaults to 32768.

    Returns
    -------
    MXX, MYY, mu_r, mu_i, M2 : float
        Sufficient statistics. ``mu_r`` and ``mu_i`` are the mean real and
        imaginary parts of ``X * conj(Y)``.

    Raises
    ------
    ValueError
        If a segment start overruns either series.
    """
    K = int(len(starts))
    if K == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0

    x1 = np.asarray(x1, dtype=np.float64, order="C")
    x2 = np.asarray(x2, dtype=np.float64, order="C")
    starts = np.asarray(starts, dtype=np.int64, order="C")
    w = np.asarray(w, dtype=np.float64, order="C")
    _check_starts_bounds(x1.shape[0], starts, L)
    _check_starts_bounds(x2.shape[0], starts, L)

    n = np.arange(L, dtype=np.float64)
    e = np.exp(-1j * omega * n)

    p1 = np.empty(K, dtype=np.float64)
    p2 = np.empty(K, dtype=np.float64)
    zr = np.empty(K, dtype=np.float64)
    zi = np.empty(K, dtype=np.float64)

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for j0 in range(0, K, _chunk):
            j1 = min(j0 + _chunk, K)
            segs1 = _gather_segments(x1, starts[j0:j1], L)
            segs2 = _gather_segments(x2, starts[j0:j1], L)
            X = (segs1 * w) @ e
            Y = (segs2 * w) @ e
            Z = X * np.conj(Y)
            p1[j0:j1] = X.real**2 + X.imag**2
            p2[j0:j1] = Y.real**2 + Y.imag**2
            zr[j0:j1] = Z.real
            zi[j0:j1] = Z.imag

    MXX = float(p1.mean())
    MYY = float(p2.mean())
    mu_r = float(zr.mean())
    mu_i = float(zi.mean())
    M2 = float(np.mean((zr - mu_r) ** 2 + (zi - mu_i) ** 2)) if K >= 2 else 0.0
    return MXX, MYY, mu_r, mu_i, M2


def _stats_detrend0_auto_np(
    x: np.ndarray,
    starts: np.ndarray,
    L: int,
    w: np.ndarray,
    omega: float,
    *,
    _chunk: int = 32768,
) -> tuple[float, float, float, float, float]:
    """Auto-spectral statistics with mean removal (NumPy).

    Same statistic as ``_stats_detrend0_auto``. For an auto-spectrum,
    ``MYY == MXX`` and ``mu_i == 0``.

    Parameters
    ----------
    x : (N,) ndarray
        Input series.
    starts : (K,) ndarray
        Segment start indices.
    L : int
        Segment length.
    w : (L,) ndarray
        Window weights.
    omega : float
        Digital radian frequency.
    _chunk : int, optional
        Segments gathered at a time. Defaults to 32768.

    Returns
    -------
    MXX, MYY, mu_r, mu_i, M2 : float
        Sufficient statistics after subtracting each segment mean.

    Raises
    ------
    ValueError
        If a segment start overruns the series.
    """
    K = int(len(starts))
    if K == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0

    x = np.asarray(x, dtype=np.float64, order="C")
    starts = np.asarray(starts, dtype=np.int64, order="C")
    w = np.asarray(w, dtype=np.float64, order="C")
    _check_starts_bounds(x.shape[0], starts, L)

    n = np.arange(L, dtype=np.float64)
    e = np.exp(-1j * omega * n)

    p_all = np.empty(K, dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for j0 in range(0, K, _chunk):
            j1 = min(j0 + _chunk, K)
            segs = _gather_segments(x, starts[j0:j1], L)
            segs -= segs.mean(axis=1, keepdims=True)
            X = (segs * w) @ e
            p_all[j0:j1] = X.real**2 + X.imag**2

    MXX = float(p_all.mean())
    mu_r = float(MXX)
    mu_i = 0.0
    M2 = float(np.mean((p_all - mu_r) ** 2)) if K >= 2 else 0.0
    return MXX, MXX, mu_r, mu_i, M2


def _stats_detrend0_csd_np(
    x1: np.ndarray,
    x2: np.ndarray,
    starts: np.ndarray,
    L: int,
    w: np.ndarray,
    omega: float,
    *,
    _chunk: int = 32768,
) -> tuple[float, float, float, float, float]:
    """Cross-spectral statistics with mean removal (NumPy).

    Same statistic as ``_stats_detrend0_csd``. CSD sign is
    ``Pxy = X * conj(Y)``.

    Parameters
    ----------
    x1, x2 : (N,) ndarray
        The two input series.
    starts : (K,) ndarray
        Segment start indices.
    L : int
        Segment length.
    w : (L,) ndarray
        Window weights.
    omega : float
        Digital radian frequency.
    _chunk : int, optional
        Segments gathered at a time. Defaults to 32768.

    Returns
    -------
    MXX, MYY, mu_r, mu_i, M2 : float
        Sufficient statistics after subtracting each channel's segment mean.

    Raises
    ------
    ValueError
        If a segment start overruns either series.
    """
    K = int(len(starts))
    if K == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0

    x1 = np.asarray(x1, dtype=np.float64, order="C")
    x2 = np.asarray(x2, dtype=np.float64, order="C")
    starts = np.asarray(starts, dtype=np.int64, order="C")
    w = np.asarray(w, dtype=np.float64, order="C")
    _check_starts_bounds(x1.shape[0], starts, L)
    _check_starts_bounds(x2.shape[0], starts, L)

    n = np.arange(L, dtype=np.float64)
    e = np.exp(-1j * omega * n)

    p1 = np.empty(K, dtype=np.float64)
    p2 = np.empty(K, dtype=np.float64)
    zr = np.empty(K, dtype=np.float64)
    zi = np.empty(K, dtype=np.float64)

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for j0 in range(0, K, _chunk):
            j1 = min(j0 + _chunk, K)
            segs1 = _gather_segments(x1, starts[j0:j1], L)
            segs2 = _gather_segments(x2, starts[j0:j1], L)
            segs1 -= segs1.mean(axis=1, keepdims=True)
            segs2 -= segs2.mean(axis=1, keepdims=True)
            X = (segs1 * w) @ e
            Y = (segs2 * w) @ e
            Z = X * np.conj(Y)
            p1[j0:j1] = X.real**2 + X.imag**2
            p2[j0:j1] = Y.real**2 + Y.imag**2
            zr[j0:j1] = Z.real
            zi[j0:j1] = Z.imag

    MXX = float(p1.mean())
    MYY = float(p2.mean())
    mu_r = float(zr.mean())
    mu_i = float(zi.mean())
    M2 = float(np.mean((zr - mu_r) ** 2 + (zi - mu_i) ** 2)) if K >= 2 else 0.0
    return MXX, MYY, mu_r, mu_i, M2


def _stats_poly_auto_np(
    x: np.ndarray,
    starts: np.ndarray,
    L: int,
    w: np.ndarray,
    omega: float,
    Q: np.ndarray,
    *,
    _chunk: int = 16384,
) -> tuple[float, float, float, float, float]:
    """Auto-spectral statistics with polynomial detrending (NumPy).

    Same statistic as ``_stats_poly_auto``. For an auto-spectrum,
    ``MYY == MXX`` and ``mu_i == 0``.

    Parameters
    ----------
    x : (N,) ndarray
        Input series.
    starts : (K,) ndarray
        Segment start indices.
    L : int
        Segment length.
    w : (L,) ndarray
        Window weights.
    omega : float
        Digital radian frequency.
    Q : (L, order + 1) ndarray
        Orthonormal polynomial basis from ``_build_Q``.
    _chunk : int, optional
        Segments gathered at a time. Defaults to 16384.

    Returns
    -------
    MXX, MYY, mu_r, mu_i, M2 : float
        Sufficient statistics after removing the polynomial trend.

    Raises
    ------
    ValueError
        If ``Q`` does not have ``L`` rows, or a segment start overruns
        the series.
    """
    K = int(len(starts))
    if K == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0

    x = np.asarray(x, dtype=np.float64, order="C")
    starts = np.asarray(starts, dtype=np.int64, order="C")
    w = np.asarray(w, dtype=np.float64, order="C")
    Q = np.asarray(Q, dtype=np.float64, order="C")
    if Q.shape[0] != L:
        raise ValueError("Q.shape mismatch with L")
    _check_starts_bounds(x.shape[0], starts, L)

    n = np.arange(L, dtype=np.float64)
    e = np.exp(-1j * omega * n)

    p_all = np.empty(K, dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for j0 in range(0, K, _chunk):
            j1 = min(j0 + _chunk, K)
            segs = _gather_segments(x, starts[j0:j1], L)
            alpha = segs @ Q
            segs_dt = segs - alpha @ Q.T
            X = (segs_dt * w) @ e
            p_all[j0:j1] = X.real**2 + X.imag**2

    MXX = float(p_all.mean())
    mu_r = float(MXX)
    mu_i = 0.0
    M2 = float(np.mean((p_all - mu_r) ** 2)) if K >= 2 else 0.0
    return MXX, MXX, mu_r, mu_i, M2


def _stats_poly_csd_np(
    x1: np.ndarray,
    x2: np.ndarray,
    starts: np.ndarray,
    L: int,
    w: np.ndarray,
    omega: float,
    Q: np.ndarray,
    *,
    _chunk: int = 8192,
) -> tuple[float, float, float, float, float]:
    """Cross-spectral statistics with polynomial detrending (NumPy).

    Same statistic as ``_stats_poly_csd``. CSD sign is ``Pxy = X * conj(Y)``.

    Parameters
    ----------
    x1, x2 : (N,) ndarray
        The two input series.
    starts : (K,) ndarray
        Segment start indices.
    L : int
        Segment length.
    w : (L,) ndarray
        Window weights.
    omega : float
        Digital radian frequency.
    Q : (L, order + 1) ndarray
        Orthonormal polynomial basis from ``_build_Q``.
    _chunk : int, optional
        Segments gathered at a time. Defaults to 8192.

    Returns
    -------
    MXX, MYY, mu_r, mu_i, M2 : float
        Sufficient statistics after removing the polynomial trend.

    Raises
    ------
    ValueError
        If ``Q`` does not have ``L`` rows, or a segment start overruns
        either series.
    """
    K = int(len(starts))
    if K == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0

    x1 = np.asarray(x1, dtype=np.float64, order="C")
    x2 = np.asarray(x2, dtype=np.float64, order="C")
    starts = np.asarray(starts, dtype=np.int64, order="C")
    w = np.asarray(w, dtype=np.float64, order="C")
    Q = np.asarray(Q, dtype=np.float64, order="C")
    if Q.shape[0] != L:
        raise ValueError("Q.shape mismatch with L")
    _check_starts_bounds(x1.shape[0], starts, L)
    _check_starts_bounds(x2.shape[0], starts, L)

    n = np.arange(L, dtype=np.float64)
    e = np.exp(-1j * omega * n)

    p1 = np.empty(K, dtype=np.float64)
    p2 = np.empty(K, dtype=np.float64)
    zr = np.empty(K, dtype=np.float64)
    zi = np.empty(K, dtype=np.float64)

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for j0 in range(0, K, _chunk):
            j1 = min(j0 + _chunk, K)
            segs1 = _gather_segments(x1, starts[j0:j1], L)
            segs2 = _gather_segments(x2, starts[j0:j1], L)
            a1 = segs1 @ Q
            a2 = segs2 @ Q
            segs1_dt = segs1 - a1 @ Q.T
            segs2_dt = segs2 - a2 @ Q.T
            X = (segs1_dt * w) @ e
            Y = (segs2_dt * w) @ e
            Z = X * np.conj(Y)
            p1[j0:j1] = X.real**2 + X.imag**2
            p2[j0:j1] = Y.real**2 + Y.imag**2
            zr[j0:j1] = Z.real
            zi[j0:j1] = Z.imag

    MXX = float(p1.mean())
    MYY = float(p2.mean())
    mu_r = float(zr.mean())
    mu_i = float(zi.mean())
    M2 = float(np.mean((zr - mu_r) ** 2 + (zi - mu_i) ** 2)) if K >= 2 else 0.0
    return MXX, MYY, mu_r, mu_i, M2


# ----------------------------------------------------------------------
# Dispatch
# ----------------------------------------------------------------------


def _bin_stats(
    x1: np.ndarray,
    x2: np.ndarray | None,
    starts: np.ndarray,
    L: int,
    w: np.ndarray,
    omega: float,
    order: int,
    Q: np.ndarray | None = None,
) -> tuple[float, float, float, float, float]:
    """
    Run the kernel for detrend `order` on one bin and return `BinStats` fields.

    `x2 is None` selects the auto-spectral kernel. `order` is -1 (window
    only), 0 (mean removal), or 1/2 (polynomial; `Q` from `_build_Q`).

    The module-level `_NUMBA_ENABLED` is read on every call, so assigning
    `speckit.core._NUMBA_ENABLED = False` switches every caller to the NumPy
    fallbacks. Both paths return the same ``MXX``, ``MYY``, ``mu_r``,
    ``mu_i``, and ``M2``. Cross-spectra use ``Pxy = X * conj(Y)``.

    Parameters
    ----------
    x1 : (N,) ndarray
        First series.
    x2 : (N,) ndarray or None
        Second series. ``None`` selects the auto-spectral kernel.
    starts : (K,) ndarray
        Segment start indices.
    L : int
        Segment length.
    w : (L,) ndarray
        Window weights.
    omega : float
        Digital radian frequency.
    order : int
        Detrend order: -1 window only, 0 mean removal, 1 or 2 polynomial.
    Q : (L, order + 1) ndarray or None, optional
        Basis from ``_build_Q``. Required when ``order`` is 1 or 2.
        Defaults to None.

    Returns
    -------
    MXX, MYY, mu_r, mu_i, M2 : float
        Sufficient statistics for this bin.

    Raises
    ------
    ValueError
        If ``order`` is not -1, 0, 1, or 2, or if a polynomial order is
        requested without ``Q``.
    """
    nb = _NUMBA_ENABLED
    if order == -1:
        if x2 is None:
            fn = _stats_win_only_auto if nb else _stats_win_only_auto_np
            return fn(x1, starts, L, w, omega)
        fn = _stats_win_only_csd if nb else _stats_win_only_csd_np
        return fn(x1, x2, starts, L, w, omega)
    if order == 0:
        if x2 is None:
            fn = _stats_detrend0_auto if nb else _stats_detrend0_auto_np
            return fn(x1, starts, L, w, omega)
        fn = _stats_detrend0_csd if nb else _stats_detrend0_csd_np
        return fn(x1, x2, starts, L, w, omega)
    if order in (1, 2):
        if Q is None:
            raise ValueError("Polynomial detrend needs Q from _build_Q.")
        if x2 is None:
            fn = _stats_poly_auto if nb else _stats_poly_auto_np
            return fn(x1, starts, L, w, omega, Q)
        fn = _stats_poly_csd if nb else _stats_poly_csd_np
        return fn(x1, x2, starts, L, w, omega, Q)
    raise ValueError(f"Unsupported detrend order: {order}.")


def _detrend_rows(segs: np.ndarray, order: int, Q: np.ndarray | None) -> np.ndarray:
    """Detrend each row the way the NumPy bin kernels do.

    ``order=-1`` returns ``segs``. ``order=0`` subtracts the row mean.
    ``order=1`` or ``2`` subtracts ``(segs @ Q) @ Q.T``.
    """
    if order == -1:
        return segs
    if order == 0:
        return segs - segs.mean(axis=1, keepdims=True)
    if order in (1, 2):
        if Q is None:
            raise ValueError("Polynomial detrend needs Q from _build_Q.")
        basis = np.asarray(Q, dtype=np.float64, order="C")
        if basis.shape[0] != segs.shape[1]:
            raise ValueError("Q.shape mismatch with L")
        return segs - (segs @ basis) @ basis.T
    raise ValueError(f"Unsupported detrend order: {order}.")


def _direct_coefficients_np(
    rows: np.ndarray, w: np.ndarray, omega: float
) -> np.ndarray:
    """Direct sum ``(rows * w) @ exp(-i omega n)``, one coefficient per row."""
    length = rows.shape[1]
    tone = np.exp(-1j * omega * np.arange(length, dtype=np.float64))
    return (rows * w) @ tone


def _direct_coefficients_nb(
    rows: np.ndarray, w: np.ndarray, omega: float
) -> np.ndarray:
    """Goertzel on each row, rotated onto the direct-sum coefficient.

    Uses ``_goertzel_real_imag``. The recurrence equals the direct sum
    times ``exp(i omega (L-1))``, so the returned value is multiplied by
    ``exp(-i omega (L-1))``.
    """
    length = int(rows.shape[1])
    count = int(rows.shape[0])
    cosw = float(np.cos(omega))
    sinw = float(np.sin(omega))
    coeff = 2.0 * cosw
    phase = np.exp(-1j * omega * (length - 1))
    out = np.empty(count, dtype=np.complex128)
    for j in range(count):
        windowed = np.ascontiguousarray(rows[j] * w, dtype=np.float64)
        real, imag = _goertzel_real_imag(windowed, cosw, sinw, coeff)
        out[j] = complex(real, imag) * phase
    return out


def segment_coefficients(
    x1: np.ndarray,
    x2: np.ndarray | None,
    starts: np.ndarray,
    L: int,
    w: np.ndarray,
    omega: float,
    order: int,
    Q: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Per-segment direct DFT coefficients for one bin.

    The NumPy path is the matrix product the NumPy bin kernels reduce.
    The Numba path evaluates ``_goertzel_real_imag`` on the same windowed
    segment and removes the Goertzel phase, so both families return
    ``sum y[n] exp(-i omega n)``. ``|X|**2`` and ``X * conj(Y)`` match
    the ``MXX`` and cross-spectrum mean from ``_bin_stats``.

    One-sided scaling is not applied. Retaining these replicates does not
    change ``nu``.

    Parameters
    ----------
    x1 : (N,) ndarray
        First series.
    x2 : (N,) ndarray or None
        Second series. ``None`` selects an auto bin and the second return
        value is ``None``.
    starts : (K,) ndarray
        Segment start indices.
    L : int
        Segment length.
    w : (L,) ndarray
        Window weights.
    omega : float
        Digital radian frequency of the bin.
    order : int
        Detrend order: -1 window only, 0 mean removal, 1 or 2 polynomial.
    Q : (L, order + 1) ndarray or None, optional
        Basis from ``_build_Q``. Required when ``order`` is 1 or 2.
        Defaults to None.

    Returns
    -------
    X : (K,) ndarray
        Complex direct coefficients of ``x1``.
    Y : (K,) ndarray or None
        Complex direct coefficients of ``x2`` when ``x2`` is given.

    Raises
    ------
    ValueError
        If ``order`` is not supported, a polynomial order is missing ``Q``,
        or a segment start overruns the series.
    """
    if order not in (-1, 0, 1, 2):
        raise ValueError(f"Unsupported detrend order: {order}.")
    if order in (1, 2) and Q is None:
        raise ValueError("Polynomial detrend needs Q from _build_Q.")

    x1 = np.asarray(x1, dtype=np.float64, order="C")
    starts = np.asarray(starts, dtype=np.int64, order="C")
    w = np.asarray(w, dtype=np.float64, order="C")
    _check_starts_bounds(x1.shape[0], starts, L)
    rows = _detrend_rows(_gather_segments(x1, starts, L), order, Q)
    direct = _direct_coefficients_np if not _NUMBA_ENABLED else _direct_coefficients_nb
    x_coef = direct(rows, w, float(omega))
    if x2 is None:
        return x_coef, None

    x2 = np.asarray(x2, dtype=np.float64, order="C")
    _check_starts_bounds(x2.shape[0], starts, L)
    rows2 = _detrend_rows(_gather_segments(x2, starts, L), order, Q)
    return x_coef, direct(rows2, w, float(omega))


# ----------------------------------------------------------------------
# Segment-layout statistics
# ----------------------------------------------------------------------


def _overlap_dof(w: ArrayLike, starts: ArrayLike) -> float:
    """
    Equivalent degrees of freedom of a segment-averaged periodogram.

    For K segments with starts ``s_j`` and window ``w`` of length L,

        nu = 2 K**2 / sum_{j,k} rho(|s_j - s_k|)**2
        rho(d) = sum_n w[n] w[n + d] / sum_n w[n]**2,  rho(d) = 0 for d >= L

    so that ``std(G) = G * sqrt(2 / nu)``. With an even hop ``D`` this is
    Percival & Walden (1993), eq. 292b,
    ``nu = 2 K / (1 + 2 sum_{m=1}^{K-1} (1 - m/K) rho(m D)**2)``.
    Segments that do not overlap give ``nu = 2 K``. Using the actual starts
    keeps the per-start rounding of the schedulers.

    The covariance model is a Gaussian process whose spectrum is flat across
    the window bandwidth, away from DC and Nyquist. Detrending is ignored.
    The result is not rounded.

    With ``_NUMBA_ENABLED`` the lag walk runs in ``_overlap_dof_nb``, the
    function the plan-wide kernel calls. Both paths compute each ``rho(d)``
    with ``np.dot`` and add the lags in the same order. ``np.dot`` is the
    BLAS ``ddot``, whose last bit can depend on where ``w`` sits in memory,
    so ``nu`` is reproducible to about ``1e-16`` relative, not to the bit,
    across different copies of the same window.

    Parameters
    ----------
    w : array-like
        Window of length ``L``.
    starts : array-like
        Segment start indices.

    Returns
    -------
    nu : float
        Equivalent degrees of freedom. Zero when there are no segments.
    """
    if _NUMBA_ENABLED:
        return float(
            _overlap_dof_nb(
                np.ascontiguousarray(w, dtype=np.float64),
                np.ascontiguousarray(starts, dtype=np.int64),
            )
        )
    starts = np.sort(np.asarray(starts, dtype=np.int64))
    K = int(starts.shape[0])
    if K == 0:
        return 0.0
    w = np.asarray(w, dtype=np.float64)
    L = int(w.shape[0])
    S2 = float(np.dot(w, w))
    if K == 1 or S2 <= 0.0:
        return 2.0 * K

    rho2: dict = {}
    total = float(K)  # j == k terms, rho(0) = 1
    for m in range(1, K):
        d = starts[m:] - starts[:-m]
        near = d[d < L]
        if near.size == 0:
            break
        lags, counts = np.unique(near, return_counts=True)
        for lag, count in zip(lags.tolist(), counts.tolist()):
            r2 = rho2.get(lag)
            if r2 is None:
                r = float(np.dot(w[: L - lag], w[lag:])) / S2
                r2 = rho2[lag] = r * r
            total += 2.0 * count * r2
    return 2.0 * K * K / total


@_njit(cache=True, fastmath=False)
def _overlap_dof_nb(w: np.ndarray, starts: np.ndarray) -> float:
    """Numba lag walk of ``_overlap_dof``.

    Sorts the starts, then for ``m = 1, 2, ...`` forms the separations
    ``starts[m:] - starts[:-m]``, keeps those below ``L``, and stops when
    none is left. Each distinct lag, in ascending order, adds
    ``2 * count * rho(lag)**2`` with ``rho(lag) = np.dot(w[:L - lag],
    w[lag:]) / np.dot(w, w)``. That is the order of ``np.unique`` in the
    NumPy body, so both paths add the same terms in the same order.

    ``fastmath`` is off so the sums are not reordered.

    Parameters
    ----------
    w : (L,) ndarray
        Contiguous float64 window.
    starts : (K,) ndarray
        int64 segment start indices, in any order.

    Returns
    -------
    float
        ``2 K**2 / sum_{j,k} rho(|s_j - s_k|)**2``. Zero when ``K == 0``,
        and ``2 K`` when ``K == 1`` or ``sum(w**2) <= 0``.
    """
    ordered = np.sort(starts)
    K = ordered.shape[0]
    if K == 0:
        return 0.0
    L = w.shape[0]
    S2 = np.dot(w, w)
    if K == 1 or S2 <= 0.0:
        return 2.0 * K
    total = float(K)
    for m in range(1, K):
        d = ordered[m:] - ordered[: K - m]
        near = np.sort(d[d < L])
        n_near = near.shape[0]
        if n_near == 0:
            break
        i = 0
        while i < n_near:
            lag = near[i]
            j = i + 1
            while j < n_near and near[j] == lag:
                j += 1
            r = np.dot(w[: L - lag], w[lag:]) / S2
            total += 2.0 * (j - i) * (r * r)
            i = j
    return 2.0 * K * K / total


# ----------------------------------------------------------------------
# Plan-wide Kaiser kernel
# ----------------------------------------------------------------------
#
# Helpers for a plan-wide Kaiser kernel. The window and the sums repeat
# NumPy's operations in NumPy's order, so they equal
# np.kaiser(L + 1, beta)[:-1], np.sum(w), and np.sum(w * w) bit for bit.
# They are compiled with fastmath off.

if _i0A is None or _i0B is None:  # pragma: no cover
    _I0_TABLES = None
else:
    _I0_TABLES = (
        np.ascontiguousarray(_i0A, dtype=np.float64),
        np.ascontiguousarray(_i0B, dtype=np.float64),
    )


@_njit(cache=True, fastmath=False)
def _i0_numpy(x: float, a_coef: np.ndarray, b_coef: np.ndarray) -> float:
    """Modified Bessel function ``I0(x)`` by NumPy's Chebyshev sums.

    Repeats ``numpy.i0`` for one ``x >= 0``: ``_i0_1`` below 8 and
    ``_i0_2`` above, each evaluated by ``_chbevl`` one operation at a time.

    Parameters
    ----------
    x : float
        Argument, not negative.
    a_coef, b_coef : ndarray
        NumPy's coefficient tables ``_i0A`` (30 values) and ``_i0B``
        (25 values).

    Returns
    -------
    float
        ``I0(x)``, equal to ``numpy.i0(x)``.
    """
    if x <= 8.0:
        y = x / 2.0 - 2
        b0 = a_coef[0]
        b1 = 0.0
        b2 = 0.0
        for i in range(1, a_coef.shape[0]):
            b2 = b1
            b1 = b0
            b0 = y * b1 - b2 + a_coef[i]
        return math.exp(x) * (0.5 * (b0 - b2))
    y = 32.0 / x - 2.0
    b0 = b_coef[0]
    b1 = 0.0
    b2 = 0.0
    for i in range(1, b_coef.shape[0]):
        b2 = b1
        b1 = b0
        b0 = y * b1 - b2 + b_coef[i]
    return math.exp(x) * (0.5 * (b0 - b2)) / math.sqrt(x)


@_njit(cache=True, fastmath=False)
def _kaiser_fill(
    w: np.ndarray, beta: float, a_coef: np.ndarray, b_coef: np.ndarray
) -> None:
    """Fill ``w`` with ``np.kaiser(L + 1, beta)[:-1]``, ``L = len(w)``.

    NumPy evaluates ``i0(beta * sqrt(1 - ((n - a) / a)**2)) / i0(beta)``
    with ``a = L / 2``. The window is symmetric, ``w[n] == w[L - n]``, so
    ``i0`` runs on the first ``L // 2 + 1`` samples and the rest are copied.

    Parameters
    ----------
    w : (L,) ndarray
        Output, overwritten.
    beta : float
        Kaiser shape parameter, ``alpha * pi``.
    a_coef, b_coef : ndarray
        NumPy's ``_i0A`` and ``_i0B`` tables.
    """
    L = w.shape[0]
    alpha = L / 2.0
    den = _i0_numpy(beta, a_coef, b_coef)
    half = L // 2
    for n in range(half + 1):
        t = (n - alpha) / alpha
        w[n] = _i0_numpy(beta * math.sqrt(1 - t * t), a_coef, b_coef) / den
    for n in range(half + 1, L):
        w[n] = w[L - n]


@_njit(cache=True, fastmath=False)
def _pairwise_block(a: np.ndarray, lo: int, n: int) -> float:
    """Sum ``a[lo:lo + n]``, ``n <= 128``, in NumPy's block order.

    Below 8 samples the loop starts from ``-0.0``. Otherwise eight running
    sums advance together and are combined as
    ``((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7))``, then the rest is
    added one at a time. This is the leaf of NumPy's ``pairwise_sum``.

    Parameters
    ----------
    a : ndarray
        Samples.
    lo : int
        First index.
    n : int
        Number of samples, at most 128.

    Returns
    -------
    float
        The block sum.
    """
    if n < 8:
        res = -0.0
        for i in range(n):
            res += a[lo + i]
        return res
    r0 = a[lo]
    r1 = a[lo + 1]
    r2 = a[lo + 2]
    r3 = a[lo + 3]
    r4 = a[lo + 4]
    r5 = a[lo + 5]
    r6 = a[lo + 6]
    r7 = a[lo + 7]
    i = 8
    stop = n - (n % 8)
    while i < stop:
        r0 += a[lo + i]
        r1 += a[lo + i + 1]
        r2 += a[lo + i + 2]
        r3 += a[lo + i + 3]
        r4 += a[lo + i + 4]
        r5 += a[lo + i + 5]
        r6 += a[lo + i + 6]
        r7 += a[lo + i + 7]
        i += 8
    res = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7))
    while i < n:
        res += a[lo + i]
        i += 1
    return res


@_njit(cache=True, fastmath=False)
def _pairwise_block_sq(a: np.ndarray, lo: int, n: int) -> float:
    """Sum ``a[lo:lo + n]**2``, ``n <= 128``, in NumPy's block order.

    Same order as ``_pairwise_block``, with ``a[i] * a[i]`` in place of each
    ``a[i]``.

    Parameters
    ----------
    a : ndarray
        Samples.
    lo : int
        First index.
    n : int
        Number of samples, at most 128.

    Returns
    -------
    float
        The block sum of squares.
    """
    if n < 8:
        res = -0.0
        for i in range(n):
            res += a[lo + i] * a[lo + i]
        return res
    r0 = a[lo] * a[lo]
    r1 = a[lo + 1] * a[lo + 1]
    r2 = a[lo + 2] * a[lo + 2]
    r3 = a[lo + 3] * a[lo + 3]
    r4 = a[lo + 4] * a[lo + 4]
    r5 = a[lo + 5] * a[lo + 5]
    r6 = a[lo + 6] * a[lo + 6]
    r7 = a[lo + 7] * a[lo + 7]
    i = 8
    stop = n - (n % 8)
    while i < stop:
        r0 += a[lo + i] * a[lo + i]
        r1 += a[lo + i + 1] * a[lo + i + 1]
        r2 += a[lo + i + 2] * a[lo + i + 2]
        r3 += a[lo + i + 3] * a[lo + i + 3]
        r4 += a[lo + i + 4] * a[lo + i + 4]
        r5 += a[lo + i + 5] * a[lo + i + 5]
        r6 += a[lo + i + 6] * a[lo + i + 6]
        r7 += a[lo + i + 7] * a[lo + i + 7]
        i += 8
    res = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7))
    while i < n:
        res += a[lo + i] * a[lo + i]
        i += 1
    return res


@_njit(cache=True, fastmath=False)
def _pairwise_leaf(a: np.ndarray, lo: int, n: int, square: bool) -> float:
    """Return ``_pairwise_block_sq`` if ``square`` else ``_pairwise_block``."""
    if square:
        return _pairwise_block_sq(a, lo, n)
    return _pairwise_block(a, lo, n)


@_njit(cache=True, fastmath=False)
def _pairwise_sum(a: np.ndarray, lo: int, n: int, square: bool) -> float:
    """Sum ``a[lo:lo + n]``, or its squares, in NumPy's pairwise order.

    NumPy's ``pairwise_sum`` sums runs of at most 128 samples with
    ``_pairwise_block``. A longer run splits at ``n // 2`` rounded down to a
    multiple of 8 and returns ``sum(left) + sum(right)``. This function walks
    the same tree with an explicit stack, because a cached Numba function
    that calls a recursive one can crash when it is loaded from the cache.

    Parameters
    ----------
    a : ndarray
        Samples.
    lo : int
        First index.
    n : int
        Number of samples.
    square : bool
        Sum ``a[i] * a[i]`` in place of ``a[i]``.

    Returns
    -------
    float
        The pairwise sum. ``np.sum(a)`` is ``0.0`` plus this value.
    """
    if n <= 128:
        return _pairwise_leaf(a, lo, n, square)
    # Each split at least halves n, so 64 frames cover any int64 length.
    starts = np.empty(64, np.int64)
    sizes = np.empty(64, np.int64)
    stage = np.zeros(64, np.int64)
    left = np.empty(64, np.float64)
    d = 0
    starts[0] = lo
    sizes[0] = n
    stage[0] = 0
    while True:
        m = sizes[d]
        if m > 128:
            # Descend into the left half; the parent waits in stage 1.
            half = m // 2
            half -= half % 8
            stage[d] = 1
            starts[d + 1] = starts[d]
            sizes[d + 1] = half
            stage[d + 1] = 0
            d += 1
            continue
        ret = _pairwise_leaf(a, starts[d], m, square)
        d -= 1
        while True:
            if stage[d] == 1:
                # Left half done: keep it and descend into the right half.
                left[d] = ret
                stage[d] = 2
                half = sizes[d] // 2
                half -= half % 8
                starts[d + 1] = starts[d] + half
                sizes[d + 1] = sizes[d] - half
                stage[d + 1] = 0
                d += 1
                break
            ret = left[d] + ret
            if d == 0:
                return ret
            d -= 1


@_njit(cache=True, fastmath=False)
def _window_sums(w: np.ndarray) -> tuple[float, float]:
    """Return ``(np.sum(w), np.sum(w * w))`` with NumPy's bytes.

    NumPy's ``add.reduce`` starts from the identity ``0.0`` and adds one
    pairwise sum over the whole array.

    Parameters
    ----------
    w : (L,) ndarray
        Window.

    Returns
    -------
    S1, S2 : float
        Sum of ``w`` and sum of ``w**2``.
    """
    L = w.shape[0]
    return 0.0 + _pairwise_sum(w, 0, L, False), 0.0 + _pairwise_sum(w, 0, L, True)
