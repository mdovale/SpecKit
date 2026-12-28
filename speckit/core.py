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

- Pxy = X * conj(Y), the conjugate of SciPy's product conj(X) * Y.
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
    "NumbaStatus",
    "numba_status",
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
    "_plan_stats_kaiser_nb",
    "_plan_kernel_enabled",
    "_plan_kaiser_stats",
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
    _NUMBA_ERROR: str | None = None
except Exception as error:  # pragma: no cover
    _NUMBA_ENABLED = False
    _NUMBA_ERROR = f"{type(error).__name__}: {error}"

    def _njit(
        *args: Any, **kwargs: Any
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def _decorator(f):
            return f

        return _decorator

    def _prange(*args: Any, **kwargs: Any) -> range:
        return range(*args)


class NumbaStatus(NamedTuple):
    """
    Whether SpecKit uses its Numba kernels.

    enabled : bool
        True when ``_NUMBA_ENABLED`` is true, so the Numba kernels run.
    reason : str or None
        Why the NumPy kernels run. ``None`` when ``enabled`` is true.
    """

    enabled: bool
    reason: str | None


def numba_status() -> NumbaStatus:
    """
    Report whether the Numba kernels run.

    The result follows ``_NUMBA_ENABLED`` at call time. Assigning
    ``speckit.core._NUMBA_ENABLED = False`` therefore makes ``enabled``
    false.

    Returns
    -------
    NumbaStatus
        ``enabled`` is true when the Numba kernels run, and ``reason`` is
        then ``None``. When the kernels do not run, ``reason`` holds the
        type and text of the Numba import error, or a sentence saying that
        Numba was switched off in this process.

    Examples
    --------
    >>> import speckit
    >>> speckit.numba_status().enabled in (True, False)
    True
    """
    if _NUMBA_ENABLED:
        return NumbaStatus(True, None)
    reason = _NUMBA_ERROR or "Numba loaded, but it was switched off in this process"
    return NumbaStatus(False, reason)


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


# JIT kernels (streaming window/detrend; X * conj(Y), conjugate of SciPy's product)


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
# One Numba call computes every bin of a plan for the default Kaiser window.
# Each bin builds its window, the sums S1 and S2, and nu, then runs the
# Goertzel recurrence. The window and the sums repeat NumPy's operations in
# NumPy's order, so they equal np.kaiser(L + 1, beta)[:-1], np.sum(w), and
# np.sum(w * w) bit for bit. Those helpers are compiled with fastmath off.
# The Goertzel helpers keep fastmath on and repeat the expressions of the
# per-bin kernels above, so MXX, MYY, mu_r, mu_i, and M2 match those kernels.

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


@_njit(cache=True, fastmath=True)
def _goertzel8_shift_auto(
    x: np.ndarray,
    starts: np.ndarray,
    j: int,
    L: int,
    w: np.ndarray,
    cosw: float,
    sinw: float,
    coeff: float,
    shift: np.ndarray,
    xx: np.ndarray,
) -> None:
    """Auto powers of segments ``j`` to ``j + 7`` of ``(x - shift[k]) * w``.

    Eight independent recurrences advance together, so a step does not
    wait on the previous one. Each is the per-bin kernel's
    ``s0 = v + coeff * s1 - s2``. ``shift`` holds the segment means for
    ``order = 0`` and zeros for ``order = -1``. Subtracting ``+0.0``
    returns the sample unchanged. The power ``r * r + i * i`` is formed
    here, next to the recurrence, as in the per-bin kernel. Forming it
    from stored ``r`` and ``i`` lets LLVM fuse a different multiply-add
    and moves the last bit.

    Parameters
    ----------
    x : (N,) ndarray
        Series.
    starts : (K,) ndarray
        Segment starts of the bin.
    j : int
        First of the eight segments.
    L : int
        Segment length.
    w : (L,) ndarray
        Window.
    cosw, sinw, coeff : float
        ``cos(omega)``, ``sin(omega)``, and ``2 cos(omega)``.
    shift : (8,) ndarray
        Value subtracted from every sample of each segment.
    xx : (K,) ndarray
        Output. Entries ``j`` to ``j + 7`` receive ``|X|**2``.
    """
    p0 = starts[j]
    p1 = starts[j + 1]
    p2 = starts[j + 2]
    p3 = starts[j + 3]
    p4 = starts[j + 4]
    p5 = starts[j + 5]
    p6 = starts[j + 6]
    p7 = starts[j + 7]
    m0 = shift[0]
    m1 = shift[1]
    m2 = shift[2]
    m3 = shift[3]
    m4 = shift[4]
    m5 = shift[5]
    m6 = shift[6]
    m7 = shift[7]
    a0 = a1 = a2 = a3 = a4 = a5 = a6 = a7 = 0.0
    c0 = c1 = c2 = c3 = c4 = c5 = c6 = c7 = 0.0
    for n in range(L):
        wn = w[n]
        z0 = (x[p0 + n] - m0) * wn + coeff * a0 - c0
        z1 = (x[p1 + n] - m1) * wn + coeff * a1 - c1
        z2 = (x[p2 + n] - m2) * wn + coeff * a2 - c2
        z3 = (x[p3 + n] - m3) * wn + coeff * a3 - c3
        z4 = (x[p4 + n] - m4) * wn + coeff * a4 - c4
        z5 = (x[p5 + n] - m5) * wn + coeff * a5 - c5
        z6 = (x[p6 + n] - m6) * wn + coeff * a6 - c6
        z7 = (x[p7 + n] - m7) * wn + coeff * a7 - c7
        c0, a0 = a0, z0
        c1, a1 = a1, z1
        c2, a2 = a2, z2
        c3, a3 = a3, z3
        c4, a4 = a4, z4
        c5, a5 = a5, z5
        c6, a6 = a6, z6
        c7, a7 = a7, z7
    r = a0 - c0 * cosw
    i = c0 * sinw
    xx[j] = r * r + i * i
    r = a1 - c1 * cosw
    i = c1 * sinw
    xx[j + 1] = r * r + i * i
    r = a2 - c2 * cosw
    i = c2 * sinw
    xx[j + 2] = r * r + i * i
    r = a3 - c3 * cosw
    i = c3 * sinw
    xx[j + 3] = r * r + i * i
    r = a4 - c4 * cosw
    i = c4 * sinw
    xx[j + 4] = r * r + i * i
    r = a5 - c5 * cosw
    i = c5 * sinw
    xx[j + 5] = r * r + i * i
    r = a6 - c6 * cosw
    i = c6 * sinw
    xx[j + 6] = r * r + i * i
    r = a7 - c7 * cosw
    i = c7 * sinw
    xx[j + 7] = r * r + i * i


@_njit(cache=True, fastmath=True)
def _goertzel8_poly_auto(
    x: np.ndarray,
    starts: np.ndarray,
    j: int,
    L: int,
    w: np.ndarray,
    cosw: float,
    sinw: float,
    coeff: float,
    Q: np.ndarray,
    xx: np.ndarray,
) -> None:
    """Auto powers of segments ``j`` to ``j + 7`` after a polynomial detrend.

    Each segment subtracts ``Q @ (Q.T @ segment)`` one row at a time, with
    the helpers of ``_stats_poly_auto``. Eight recurrences advance
    together, and each power is formed next to its recurrence.

    Parameters
    ----------
    x : (N,) ndarray
        Series.
    starts : (K,) ndarray
        Segment starts of the bin.
    j : int
        First of the eight segments.
    L : int
        Segment length.
    w : (L,) ndarray
        Window.
    cosw, sinw, coeff : float
        ``cos(omega)``, ``sin(omega)``, and ``2 cos(omega)``.
    Q : (L, order + 1) ndarray
        Orthonormal basis from ``_build_Q``.
    xx : (K,) ndarray
        Output. Entries ``j`` to ``j + 7`` receive ``|X|**2``.
    """
    p0 = starts[j]
    p1 = starts[j + 1]
    p2 = starts[j + 2]
    p3 = starts[j + 3]
    p4 = starts[j + 4]
    p5 = starts[j + 5]
    p6 = starts[j + 6]
    p7 = starts[j + 7]
    g0 = _apply_poly_detrend_inplace_nb_alpha(x, Q, p0, L)
    g1 = _apply_poly_detrend_inplace_nb_alpha(x, Q, p1, L)
    g2 = _apply_poly_detrend_inplace_nb_alpha(x, Q, p2, L)
    g3 = _apply_poly_detrend_inplace_nb_alpha(x, Q, p3, L)
    g4 = _apply_poly_detrend_inplace_nb_alpha(x, Q, p4, L)
    g5 = _apply_poly_detrend_inplace_nb_alpha(x, Q, p5, L)
    g6 = _apply_poly_detrend_inplace_nb_alpha(x, Q, p6, L)
    g7 = _apply_poly_detrend_inplace_nb_alpha(x, Q, p7, L)
    a0 = a1 = a2 = a3 = a4 = a5 = a6 = a7 = 0.0
    c0 = c1 = c2 = c3 = c4 = c5 = c6 = c7 = 0.0
    for n in range(L):
        wn = w[n]
        q0 = _apply_poly_detrend_inplace_nb_rowdot(Q, n, g0)
        q1 = _apply_poly_detrend_inplace_nb_rowdot(Q, n, g1)
        q2 = _apply_poly_detrend_inplace_nb_rowdot(Q, n, g2)
        q3 = _apply_poly_detrend_inplace_nb_rowdot(Q, n, g3)
        q4 = _apply_poly_detrend_inplace_nb_rowdot(Q, n, g4)
        q5 = _apply_poly_detrend_inplace_nb_rowdot(Q, n, g5)
        q6 = _apply_poly_detrend_inplace_nb_rowdot(Q, n, g6)
        q7 = _apply_poly_detrend_inplace_nb_rowdot(Q, n, g7)
        z0 = (x[p0 + n] - q0) * wn + coeff * a0 - c0
        z1 = (x[p1 + n] - q1) * wn + coeff * a1 - c1
        z2 = (x[p2 + n] - q2) * wn + coeff * a2 - c2
        z3 = (x[p3 + n] - q3) * wn + coeff * a3 - c3
        z4 = (x[p4 + n] - q4) * wn + coeff * a4 - c4
        z5 = (x[p5 + n] - q5) * wn + coeff * a5 - c5
        z6 = (x[p6 + n] - q6) * wn + coeff * a6 - c6
        z7 = (x[p7 + n] - q7) * wn + coeff * a7 - c7
        c0, a0 = a0, z0
        c1, a1 = a1, z1
        c2, a2 = a2, z2
        c3, a3 = a3, z3
        c4, a4 = a4, z4
        c5, a5 = a5, z5
        c6, a6 = a6, z6
        c7, a7 = a7, z7
    r = a0 - c0 * cosw
    i = c0 * sinw
    xx[j] = r * r + i * i
    r = a1 - c1 * cosw
    i = c1 * sinw
    xx[j + 1] = r * r + i * i
    r = a2 - c2 * cosw
    i = c2 * sinw
    xx[j + 2] = r * r + i * i
    r = a3 - c3 * cosw
    i = c3 * sinw
    xx[j + 3] = r * r + i * i
    r = a4 - c4 * cosw
    i = c4 * sinw
    xx[j + 4] = r * r + i * i
    r = a5 - c5 * cosw
    i = c5 * sinw
    xx[j + 5] = r * r + i * i
    r = a6 - c6 * cosw
    i = c6 * sinw
    xx[j + 6] = r * r + i * i
    r = a7 - c7 * cosw
    i = c7 * sinw
    xx[j + 7] = r * r + i * i


@_njit(cache=True, fastmath=True)
def _goertzel4_shift_csd(
    x1: np.ndarray,
    x2: np.ndarray,
    starts: np.ndarray,
    j: int,
    L: int,
    w: np.ndarray,
    cosw: float,
    sinw: float,
    coeff: float,
    shift1: np.ndarray,
    shift2: np.ndarray,
    xx: np.ndarray,
    yy: np.ndarray,
    xyr: np.ndarray,
    xyi: np.ndarray,
) -> None:
    """Cross products of segments ``j`` to ``j + 3`` of two shifted series.

    Four segments of each channel advance together, eight recurrences in
    all. ``shift1`` and ``shift2`` hold the segment means for
    ``order = 0`` and zeros for ``order = -1``. The products are those of
    ``_stats_win_only_csd``, formed next to the recurrences. The sign is
    ``Pxy = X * conj(Y)``.

    Parameters
    ----------
    x1, x2 : (N,) ndarray
        The two series.
    starts : (K,) ndarray
        Segment starts of the bin.
    j : int
        First of the four segments.
    L : int
        Segment length.
    w : (L,) ndarray
        Window.
    cosw, sinw, coeff : float
        ``cos(omega)``, ``sin(omega)``, and ``2 cos(omega)``.
    shift1, shift2 : (4,) ndarray
        Values subtracted from each segment of ``x1`` and ``x2``.
    xx, yy, xyr, xyi : (K,) ndarray
        Output. Entries ``j`` to ``j + 3`` receive ``|X|**2``, ``|Y|**2``,
        and the real and imaginary parts of ``X * conj(Y)``.
    """
    p0 = starts[j]
    p1 = starts[j + 1]
    p2 = starts[j + 2]
    p3 = starts[j + 3]
    m0 = shift1[0]
    h0 = shift2[0]
    m1 = shift1[1]
    h1 = shift2[1]
    m2 = shift1[2]
    h2 = shift2[2]
    m3 = shift1[3]
    h3 = shift2[3]
    a0 = a1 = a2 = a3 = 0.0
    c0 = c1 = c2 = c3 = 0.0
    b0 = b1 = b2 = b3 = 0.0
    d0 = d1 = d2 = d3 = 0.0
    for n in range(L):
        wn = w[n]
        z0 = (x1[p0 + n] - m0) * wn + coeff * a0 - c0
        y0 = (x2[p0 + n] - h0) * wn + coeff * b0 - d0
        z1 = (x1[p1 + n] - m1) * wn + coeff * a1 - c1
        y1 = (x2[p1 + n] - h1) * wn + coeff * b1 - d1
        z2 = (x1[p2 + n] - m2) * wn + coeff * a2 - c2
        y2 = (x2[p2 + n] - h2) * wn + coeff * b2 - d2
        z3 = (x1[p3 + n] - m3) * wn + coeff * a3 - c3
        y3 = (x2[p3 + n] - h3) * wn + coeff * b3 - d3
        c0, a0 = a0, z0
        d0, b0 = b0, y0
        c1, a1 = a1, z1
        d1, b1 = b1, y1
        c2, a2 = a2, z2
        d2, b2 = b2, y2
        c3, a3 = a3, z3
        d3, b3 = b3, y3
    r1 = a0 - c0 * cosw
    i1 = c0 * sinw
    r2 = b0 - d0 * cosw
    i2 = d0 * sinw
    xx[j] = r1 * r1 + i1 * i1
    yy[j] = r2 * r2 + i2 * i2
    xyr[j] = r1 * r2 + i1 * i2
    xyi[j] = i1 * r2 - r1 * i2
    r1 = a1 - c1 * cosw
    i1 = c1 * sinw
    r2 = b1 - d1 * cosw
    i2 = d1 * sinw
    xx[j + 1] = r1 * r1 + i1 * i1
    yy[j + 1] = r2 * r2 + i2 * i2
    xyr[j + 1] = r1 * r2 + i1 * i2
    xyi[j + 1] = i1 * r2 - r1 * i2
    r1 = a2 - c2 * cosw
    i1 = c2 * sinw
    r2 = b2 - d2 * cosw
    i2 = d2 * sinw
    xx[j + 2] = r1 * r1 + i1 * i1
    yy[j + 2] = r2 * r2 + i2 * i2
    xyr[j + 2] = r1 * r2 + i1 * i2
    xyi[j + 2] = i1 * r2 - r1 * i2
    r1 = a3 - c3 * cosw
    i1 = c3 * sinw
    r2 = b3 - d3 * cosw
    i2 = d3 * sinw
    xx[j + 3] = r1 * r1 + i1 * i1
    yy[j + 3] = r2 * r2 + i2 * i2
    xyr[j + 3] = r1 * r2 + i1 * i2
    xyi[j + 3] = i1 * r2 - r1 * i2


@_njit(cache=True, fastmath=True)
def _goertzel4_poly_csd(
    x1: np.ndarray,
    x2: np.ndarray,
    starts: np.ndarray,
    j: int,
    L: int,
    w: np.ndarray,
    cosw: float,
    sinw: float,
    coeff: float,
    Q: np.ndarray,
    xx: np.ndarray,
    yy: np.ndarray,
    xyr: np.ndarray,
    xyi: np.ndarray,
) -> None:
    """Cross products of segments ``j`` to ``j + 3`` after a polynomial detrend.

    The same ``Q`` detrends both channels, with the helpers of
    ``_stats_poly_csd``. Four segments of each channel advance together.
    The sign is ``Pxy = X * conj(Y)``.

    Parameters
    ----------
    x1, x2 : (N,) ndarray
        The two series.
    starts : (K,) ndarray
        Segment starts of the bin.
    j : int
        First of the four segments.
    L : int
        Segment length.
    w : (L,) ndarray
        Window.
    cosw, sinw, coeff : float
        ``cos(omega)``, ``sin(omega)``, and ``2 cos(omega)``.
    Q : (L, order + 1) ndarray
        Orthonormal basis from ``_build_Q``.
    xx, yy, xyr, xyi : (K,) ndarray
        Output. Entries ``j`` to ``j + 3`` receive ``|X|**2``, ``|Y|**2``,
        and the real and imaginary parts of ``X * conj(Y)``.
    """
    p0 = starts[j]
    p1 = starts[j + 1]
    p2 = starts[j + 2]
    p3 = starts[j + 3]
    g0 = _apply_poly_detrend_inplace_nb_alpha(x1, Q, p0, L)
    f0 = _apply_poly_detrend_inplace_nb_alpha(x2, Q, p0, L)
    g1 = _apply_poly_detrend_inplace_nb_alpha(x1, Q, p1, L)
    f1 = _apply_poly_detrend_inplace_nb_alpha(x2, Q, p1, L)
    g2 = _apply_poly_detrend_inplace_nb_alpha(x1, Q, p2, L)
    f2 = _apply_poly_detrend_inplace_nb_alpha(x2, Q, p2, L)
    g3 = _apply_poly_detrend_inplace_nb_alpha(x1, Q, p3, L)
    f3 = _apply_poly_detrend_inplace_nb_alpha(x2, Q, p3, L)
    a0 = a1 = a2 = a3 = 0.0
    c0 = c1 = c2 = c3 = 0.0
    b0 = b1 = b2 = b3 = 0.0
    d0 = d1 = d2 = d3 = 0.0
    for n in range(L):
        wn = w[n]
        q0 = _apply_poly_detrend_inplace_nb_rowdot(Q, n, g0)
        u0 = _apply_poly_detrend_inplace_nb_rowdot(Q, n, f0)
        q1 = _apply_poly_detrend_inplace_nb_rowdot(Q, n, g1)
        u1 = _apply_poly_detrend_inplace_nb_rowdot(Q, n, f1)
        q2 = _apply_poly_detrend_inplace_nb_rowdot(Q, n, g2)
        u2 = _apply_poly_detrend_inplace_nb_rowdot(Q, n, f2)
        q3 = _apply_poly_detrend_inplace_nb_rowdot(Q, n, g3)
        u3 = _apply_poly_detrend_inplace_nb_rowdot(Q, n, f3)
        z0 = (x1[p0 + n] - q0) * wn + coeff * a0 - c0
        y0 = (x2[p0 + n] - u0) * wn + coeff * b0 - d0
        z1 = (x1[p1 + n] - q1) * wn + coeff * a1 - c1
        y1 = (x2[p1 + n] - u1) * wn + coeff * b1 - d1
        z2 = (x1[p2 + n] - q2) * wn + coeff * a2 - c2
        y2 = (x2[p2 + n] - u2) * wn + coeff * b2 - d2
        z3 = (x1[p3 + n] - q3) * wn + coeff * a3 - c3
        y3 = (x2[p3 + n] - u3) * wn + coeff * b3 - d3
        c0, a0 = a0, z0
        d0, b0 = b0, y0
        c1, a1 = a1, z1
        d1, b1 = b1, y1
        c2, a2 = a2, z2
        d2, b2 = b2, y2
        c3, a3 = a3, z3
        d3, b3 = b3, y3
    r1 = a0 - c0 * cosw
    i1 = c0 * sinw
    r2 = b0 - d0 * cosw
    i2 = d0 * sinw
    xx[j] = r1 * r1 + i1 * i1
    yy[j] = r2 * r2 + i2 * i2
    xyr[j] = r1 * r2 + i1 * i2
    xyi[j] = i1 * r2 - r1 * i2
    r1 = a1 - c1 * cosw
    i1 = c1 * sinw
    r2 = b1 - d1 * cosw
    i2 = d1 * sinw
    xx[j + 1] = r1 * r1 + i1 * i1
    yy[j + 1] = r2 * r2 + i2 * i2
    xyr[j + 1] = r1 * r2 + i1 * i2
    xyi[j + 1] = i1 * r2 - r1 * i2
    r1 = a2 - c2 * cosw
    i1 = c2 * sinw
    r2 = b2 - d2 * cosw
    i2 = d2 * sinw
    xx[j + 2] = r1 * r1 + i1 * i1
    yy[j + 2] = r2 * r2 + i2 * i2
    xyr[j + 2] = r1 * r2 + i1 * i2
    xyi[j + 2] = i1 * r2 - r1 * i2
    r1 = a3 - c3 * cosw
    i1 = c3 * sinw
    r2 = b3 - d3 * cosw
    i2 = d3 * sinw
    xx[j + 3] = r1 * r1 + i1 * i1
    yy[j + 3] = r2 * r2 + i2 * i2
    xyr[j + 3] = r1 * r2 + i1 * i2
    xyi[j + 3] = i1 * r2 - r1 * i2


@_njit(cache=True, fastmath=True)
def _goertzel1_shift_auto(
    x: np.ndarray,
    p: int,
    L: int,
    w: np.ndarray,
    cosw: float,
    sinw: float,
    coeff: float,
    m: float,
) -> float:
    """Auto power of one segment of ``(x - m) * w`` starting at ``p``.

    Parameters
    ----------
    x : (N,) ndarray
        Series.
    p : int
        Segment start.
    L : int
        Segment length.
    w : (L,) ndarray
        Window.
    cosw, sinw, coeff : float
        ``cos(omega)``, ``sin(omega)``, and ``2 cos(omega)``.
    m : float
        Segment mean for ``order = 0``, or ``0.0``.

    Returns
    -------
    float
        ``|X|**2``.
    """
    s0 = 0.0
    s1 = 0.0
    s2 = 0.0
    for n in range(L):
        v = (x[p + n] - m) * w[n]
        s0 = v + coeff * s1 - s2
        s2 = s1
        s1 = s0
    r = s1 - s2 * cosw
    i = s2 * sinw
    return r * r + i * i


@_njit(cache=True, fastmath=True)
def _goertzel1_poly_auto(
    x: np.ndarray,
    p: int,
    L: int,
    w: np.ndarray,
    cosw: float,
    sinw: float,
    coeff: float,
    Q: np.ndarray,
) -> float:
    """Auto power of one segment starting at ``p`` after a polynomial detrend.

    Parameters
    ----------
    x : (N,) ndarray
        Series.
    p : int
        Segment start.
    L : int
        Segment length.
    w : (L,) ndarray
        Window.
    cosw, sinw, coeff : float
        ``cos(omega)``, ``sin(omega)``, and ``2 cos(omega)``.
    Q : (L, order + 1) ndarray
        Orthonormal basis from ``_build_Q``.

    Returns
    -------
    float
        ``|X|**2``.
    """
    g = _apply_poly_detrend_inplace_nb_alpha(x, Q, p, L)
    s0 = 0.0
    s1 = 0.0
    s2 = 0.0
    for n in range(L):
        qdot = _apply_poly_detrend_inplace_nb_rowdot(Q, n, g)
        v = (x[p + n] - qdot) * w[n]
        s0 = v + coeff * s1 - s2
        s2 = s1
        s1 = s0
    r = s1 - s2 * cosw
    i = s2 * sinw
    return r * r + i * i


@_njit(cache=True, fastmath=True)
def _goertzel1_shift_csd(
    x1: np.ndarray,
    x2: np.ndarray,
    p: int,
    L: int,
    w: np.ndarray,
    cosw: float,
    sinw: float,
    coeff: float,
    m1: float,
    m2: float,
) -> tuple[float, float, float, float]:
    """Cross products of one segment of two shifted series starting at ``p``.

    Parameters
    ----------
    x1, x2 : (N,) ndarray
        The two series.
    p : int
        Segment start.
    L : int
        Segment length.
    w : (L,) ndarray
        Window.
    cosw, sinw, coeff : float
        ``cos(omega)``, ``sin(omega)``, and ``2 cos(omega)``.
    m1, m2 : float
        Segment means for ``order = 0``, or ``0.0``.

    Returns
    -------
    xx, yy, xyr, xyi : float
        ``|X|**2``, ``|Y|**2``, and the real and imaginary parts of
        ``X * conj(Y)``.
    """
    s0 = 0.0
    s1 = 0.0
    s2 = 0.0
    for n in range(L):
        v = (x1[p + n] - m1) * w[n]
        s0 = v + coeff * s1 - s2
        s2 = s1
        s1 = s0
    r1 = s1 - s2 * cosw
    i1 = s2 * sinw

    s0 = 0.0
    s1 = 0.0
    s2 = 0.0
    for n in range(L):
        v = (x2[p + n] - m2) * w[n]
        s0 = v + coeff * s1 - s2
        s2 = s1
        s1 = s0
    r2 = s1 - s2 * cosw
    i2 = s2 * sinw

    return (
        r1 * r1 + i1 * i1,
        r2 * r2 + i2 * i2,
        r1 * r2 + i1 * i2,
        i1 * r2 - r1 * i2,
    )


@_njit(cache=True, fastmath=True)
def _goertzel1_poly_csd(
    x1: np.ndarray,
    x2: np.ndarray,
    p: int,
    L: int,
    w: np.ndarray,
    cosw: float,
    sinw: float,
    coeff: float,
    Q: np.ndarray,
) -> tuple[float, float, float, float]:
    """Cross products of one segment starting at ``p`` after a polynomial detrend.

    Parameters
    ----------
    x1, x2 : (N,) ndarray
        The two series.
    p : int
        Segment start.
    L : int
        Segment length.
    w : (L,) ndarray
        Window.
    cosw, sinw, coeff : float
        ``cos(omega)``, ``sin(omega)``, and ``2 cos(omega)``.
    Q : (L, order + 1) ndarray
        Orthonormal basis from ``_build_Q``.

    Returns
    -------
    xx, yy, xyr, xyi : float
        ``|X|**2``, ``|Y|**2``, and the real and imaginary parts of
        ``X * conj(Y)``.
    """
    g1 = _apply_poly_detrend_inplace_nb_alpha(x1, Q, p, L)
    g2 = _apply_poly_detrend_inplace_nb_alpha(x2, Q, p, L)

    s0 = 0.0
    s1 = 0.0
    s2 = 0.0
    for n in range(L):
        qdot = _apply_poly_detrend_inplace_nb_rowdot(Q, n, g1)
        v = (x1[p + n] - qdot) * w[n]
        s0 = v + coeff * s1 - s2
        s2 = s1
        s1 = s0
    r1 = s1 - s2 * cosw
    i1 = s2 * sinw

    s0 = 0.0
    s1 = 0.0
    s2 = 0.0
    for n in range(L):
        qdot = _apply_poly_detrend_inplace_nb_rowdot(Q, n, g2)
        v = (x2[p + n] - qdot) * w[n]
        s0 = v + coeff * s1 - s2
        s2 = s1
        s1 = s0
    r2 = s1 - s2 * cosw
    i2 = s2 * sinw

    return (
        r1 * r1 + i1 * i1,
        r2 * r2 + i2 * i2,
        r1 * r2 + i1 * i2,
        i1 * r2 - r1 * i2,
    )


@_njit(cache=True, fastmath=True)
def _goertzel_auto_bin(
    x: np.ndarray,
    starts: np.ndarray,
    L: int,
    w: np.ndarray,
    omega: float,
    order: int,
    Q: np.ndarray,
    xx: np.ndarray,
) -> None:
    """Auto power of every segment of one bin, in the order of ``starts``.

    Segments go eight at a time through ``_goertzel8_shift_auto`` or
    ``_goertzel8_poly_auto``. The last ``K % 8`` go one at a time.

    Parameters
    ----------
    x : (N,) ndarray
        Series.
    starts : (K,) ndarray
        Segment starts.
    L : int
        Segment length.
    w : (L,) ndarray
        Window.
    omega : float
        Digital radian frequency, ``2 pi f / fs``.
    order : int
        Detrend order: -1, 0, 1, or 2.
    Q : (L, order + 1) ndarray
        Basis from ``_build_Q`` for orders 1 and 2. Not read otherwise.
    xx : (K,) ndarray
        Output ``|X|**2`` per segment.
    """
    cosw = np.cos(omega)
    sinw = np.sin(omega)
    coeff = 2.0 * cosw
    K = starts.shape[0]
    shift = np.zeros(8, np.float64)
    j = 0
    while j + 8 <= K:
        if order >= 1:
            _goertzel8_poly_auto(x, starts, j, L, w, cosw, sinw, coeff, Q, xx)
        else:
            if order == 0:
                for k in range(8):
                    shift[k] = _apply_detrend0_inplace_nb_mean(x, starts[j + k], L)
            _goertzel8_shift_auto(x, starts, j, L, w, cosw, sinw, coeff, shift, xx)
        j += 8
    while j < K:
        p = starts[j]
        if order >= 1:
            xx[j] = _goertzel1_poly_auto(x, p, L, w, cosw, sinw, coeff, Q)
        else:
            m = 0.0
            if order == 0:
                m = _apply_detrend0_inplace_nb_mean(x, p, L)
            xx[j] = _goertzel1_shift_auto(x, p, L, w, cosw, sinw, coeff, m)
        j += 1


@_njit(cache=True, fastmath=True)
def _goertzel_csd_bin(
    x1: np.ndarray,
    x2: np.ndarray,
    starts: np.ndarray,
    L: int,
    w: np.ndarray,
    omega: float,
    order: int,
    Q: np.ndarray,
    xx: np.ndarray,
    yy: np.ndarray,
    xyr: np.ndarray,
    xyi: np.ndarray,
) -> None:
    """Cross products of every segment of one bin, in the order of ``starts``.

    Segments go four at a time through ``_goertzel4_shift_csd`` or
    ``_goertzel4_poly_csd``. The last ``K % 4`` go one at a time.

    Parameters
    ----------
    x1, x2 : (N,) ndarray
        The two series.
    starts : (K,) ndarray
        Segment starts.
    L : int
        Segment length.
    w : (L,) ndarray
        Window.
    omega : float
        Digital radian frequency, ``2 pi f / fs``.
    order : int
        Detrend order: -1, 0, 1, or 2.
    Q : (L, order + 1) ndarray
        Basis from ``_build_Q`` for orders 1 and 2. Not read otherwise.
    xx, yy, xyr, xyi : (K,) ndarray
        Output ``|X|**2``, ``|Y|**2``, and the real and imaginary parts of
        ``X * conj(Y)`` per segment.
    """
    cosw = np.cos(omega)
    sinw = np.sin(omega)
    coeff = 2.0 * cosw
    K = starts.shape[0]
    shift1 = np.zeros(4, np.float64)
    shift2 = np.zeros(4, np.float64)
    j = 0
    while j + 4 <= K:
        if order >= 1:
            _goertzel4_poly_csd(
                x1, x2, starts, j, L, w, cosw, sinw, coeff, Q, xx, yy, xyr, xyi
            )
        else:
            if order == 0:
                for k in range(4):
                    shift1[k] = _apply_detrend0_inplace_nb_mean(x1, starts[j + k], L)
                    shift2[k] = _apply_detrend0_inplace_nb_mean(x2, starts[j + k], L)
            _goertzel4_shift_csd(
                x1,
                x2,
                starts,
                j,
                L,
                w,
                cosw,
                sinw,
                coeff,
                shift1,
                shift2,
                xx,
                yy,
                xyr,
                xyi,
            )
        j += 4
    while j < K:
        p = starts[j]
        if order >= 1:
            a, b, c, d = _goertzel1_poly_csd(x1, x2, p, L, w, cosw, sinw, coeff, Q)
        else:
            m1 = 0.0
            m2 = 0.0
            if order == 0:
                m1 = _apply_detrend0_inplace_nb_mean(x1, p, L)
                m2 = _apply_detrend0_inplace_nb_mean(x2, p, L)
            a, b, c, d = _goertzel1_shift_csd(
                x1, x2, p, L, w, cosw, sinw, coeff, m1, m2
            )
        xx[j] = a
        yy[j] = b
        xyr[j] = c
        xyi[j] = d
        j += 1


@_njit(parallel=True, fastmath=True, cache=True)
def _plan_stats_kaiser_nb(
    x1: np.ndarray,
    x2: np.ndarray,
    cross: bool,
    lengths: np.ndarray,
    omegas: np.ndarray,
    starts_flat: np.ndarray,
    offsets: np.ndarray,
    order: int,
    q_flat: np.ndarray,
    q_offsets: np.ndarray,
    n_basis: int,
    beta: float,
    a_coef: np.ndarray,
    b_coef: np.ndarray,
    deal: np.ndarray,
    stats: np.ndarray,
    s1: np.ndarray,
    s2: np.ndarray,
    nu: np.ndarray,
) -> None:
    """Window, sums, ``nu``, and bin statistics for every bin of a plan.

    ``prange`` runs over ``deal``, a permutation of the bins. The workqueue
    layer gives each thread one contiguous run of that range, and ``deal``
    spreads the long windows across those runs. Results are written by bin
    index, so the permutation does not change them.

    Parameters
    ----------
    x1, x2 : (N,) ndarray
        Series. ``x2`` is read only when ``cross`` is True.
    cross : bool
        Whether to compute the cross-spectrum of ``x1`` and ``x2``.
    lengths : (nf,) ndarray
        Segment length of each bin.
    omegas : (nf,) ndarray
        Digital radian frequency of each bin.
    starts_flat : ndarray
        Segment starts of every bin, concatenated.
    offsets : (nf + 1,) ndarray
        Bin ``b`` owns ``starts_flat[offsets[b]:offsets[b + 1]]``.
    order : int
        Detrend order: -1, 0, 1, or 2.
    q_flat : ndarray
        ``_build_Q`` bases for orders 1 and 2, each raveled, concatenated.
    q_offsets : (nf + 1,) ndarray
        Bin ``b`` owns ``L * n_basis`` values from ``q_offsets[b]``.
    n_basis : int
        Columns of each basis, ``order + 1``, or 0 when ``order < 1``.
    beta : float
        Kaiser shape parameter.
    a_coef, b_coef : ndarray
        NumPy's ``_i0A`` and ``_i0B`` tables.
    deal : (nf,) ndarray
        Order in which ``prange`` visits the bins.
    stats : (nf, 5) ndarray
        Output ``MXX``, ``MYY``, ``mu_r``, ``mu_i``, ``M2`` per bin.
    s1, s2, nu : (nf,) ndarray
        Output window sums and degrees of freedom per bin.
    """
    for t in _prange(deal.shape[0]):
        b = deal[t]
        L = lengths[b]
        lo = offsets[b]
        hi = offsets[b + 1]
        K = hi - lo
        starts = starts_flat[lo:hi]

        w = np.empty(L, np.float64)
        _kaiser_fill(w, beta, a_coef, b_coef)
        sum1, sum2 = _window_sums(w)
        s1[b] = sum1
        s2[b] = sum2
        nu[b] = _overlap_dof_nb(w, starts)

        q0 = q_offsets[b]
        Q = q_flat[q0 : q0 + L * n_basis].reshape((L, n_basis))

        xx = np.empty(K, np.float64)
        if cross:
            yy = np.empty(K, np.float64)
            xyr = np.empty(K, np.float64)
            xyi = np.empty(K, np.float64)
            _goertzel_csd_bin(
                x1, x2, starts, L, w, omegas[b], order, Q, xx, yy, xyr, xyi
            )
            mxx, myy, mu_r, mu_i, m2 = _reduce_stats_nb(xx, yy, xyr, xyi)
        else:
            # An auto bin's MYY and Re{XY} are its MXX, as in _stats_*_auto.
            _goertzel_auto_bin(x1, starts, L, w, omegas[b], order, Q, xx)
            zeros = np.zeros(K, np.float64)
            mxx, myy, mu_r, mu_i, m2 = _reduce_stats_nb(xx, xx, xx, zeros)
        stats[b, 0] = mxx
        stats[b, 1] = myy
        stats[b, 2] = mu_r
        stats[b, 3] = mu_i
        stats[b, 4] = m2


def _plan_kernel_enabled() -> bool:
    """Return whether ``_plan_kaiser_stats`` can run.

    It needs Numba, read from ``_NUMBA_ENABLED`` at call time, and NumPy's
    ``i0`` coefficient tables.

    Returns
    -------
    bool
        True when the plan-wide Kaiser kernel is available.
    """
    return bool(_NUMBA_ENABLED) and _I0_TABLES is not None


def _deal_bins(lengths: np.ndarray, n_runs: int) -> np.ndarray:
    """Order the bins so each contiguous run gets a mix of lengths.

    The bins are ranked by ``L``, longest first. Rank ``r`` goes to run
    ``r % n_runs``, like dealing cards, and the runs are concatenated.

    Parameters
    ----------
    lengths : (nf,) ndarray
        Segment length of each bin.
    n_runs : int
        Number of runs, normally the Numba thread count.

    Returns
    -------
    (nf,) ndarray
        A permutation of ``range(nf)``.
    """
    nf = int(lengths.shape[0])
    runs = max(1, min(int(n_runs), nf))
    ranked = np.argsort(-lengths, kind="stable")
    return np.ascontiguousarray(
        np.concatenate([ranked[r::runs] for r in range(runs)]), dtype=np.int64
    )


def _plan_kaiser_stats(
    x1: np.ndarray,
    x2: np.ndarray | None,
    lengths: ArrayLike,
    freqs: ArrayLike,
    starts: list,
    fs: float,
    order: int,
    beta: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Bin statistics of a whole plan with the Kaiser window, in one call.

    Each bin uses ``np.kaiser(L + 1, beta)[:-1]`` and the frequency
    ``omega = 2 pi f / fs``. The returned values equal, bin by bin, those of
    ``np.kaiser``, ``np.sum``, ``_bin_stats``, and ``_overlap_dof`` with
    Numba on. One-sided scaling is not applied. Cross-spectra use
    ``Pxy = X * conj(Y)``.

    Parameters
    ----------
    x1 : (N,) ndarray
        First series.
    x2 : (N,) ndarray or None
        Second series. ``None`` computes auto-spectra of ``x1``.
    lengths : (nf,) array-like
        Segment length ``L`` of each bin.
    freqs : (nf,) array-like
        Frequency of each bin in Hz.
    starts : list of ndarray
        Segment starts of each bin.
    fs : float
        Sampling frequency in Hz.
    order : int
        Detrend order: -1 window only, 0 mean removal, 1 or 2 polynomial.
    beta : float
        Kaiser shape parameter, ``alpha * pi``.

    Returns
    -------
    stats : (nf, 5) ndarray
        ``MXX``, ``MYY``, ``mu_r``, ``mu_i``, ``M2`` per bin.
    S1, S2 : (nf,) ndarray
        Sum of ``w`` and sum of ``w**2`` per bin.
    nu : (nf,) ndarray
        Equivalent degrees of freedom per bin.

    Raises
    ------
    RuntimeError
        If Numba or NumPy's ``i0`` tables are unavailable.
    ValueError
        If ``order`` is unsupported, the inputs disagree in length, or a
        segment start is outside ``0 <= start <= N - L``.
    """
    if not _plan_kernel_enabled():
        raise RuntimeError("The plan-wide Kaiser kernel needs Numba and NumPy's i0.")
    if order not in (-1, 0, 1, 2):
        raise ValueError(f"Unsupported detrend order: {order}.")

    from numba import get_num_threads

    x1 = np.ascontiguousarray(x1, dtype=np.float64)
    N = int(x1.shape[0])
    cross = x2 is not None
    x2 = np.ascontiguousarray(x2, dtype=np.float64) if cross else x1
    if x2.shape[0] != N:
        raise ValueError("x1 and x2 must have the same length.")

    lengths = np.ascontiguousarray(lengths, dtype=np.int64)
    nf = int(lengths.shape[0])
    stats = np.empty((nf, 5), dtype=np.float64)
    s1 = np.empty(nf, dtype=np.float64)
    s2 = np.empty(nf, dtype=np.float64)
    nu = np.empty(nf, dtype=np.float64)
    if nf == 0:
        return stats, s1, s2, nu
    if len(starts) != nf:
        raise ValueError("starts must hold one array per bin.")

    per_bin = [np.asarray(d, dtype=np.int64).ravel() for d in starts]
    counts = np.array([d.shape[0] for d in per_bin], dtype=np.int64)
    offsets = np.zeros(nf + 1, dtype=np.int64)
    np.cumsum(counts, out=offsets[1:])
    starts_flat = np.ascontiguousarray(np.concatenate(per_bin), dtype=np.int64)
    if (lengths < 1).any():
        raise ValueError("Every segment length must be at least 1.")
    bad = (starts_flat < 0) | (starts_flat > np.repeat(N - lengths, counts))
    if bad.any():
        b = int(np.searchsorted(offsets, int(np.argmax(bad)), side="right") - 1)
        raise ValueError(
            f"D[{b}] contains out-of-bounds starts for L={int(lengths[b])}, N={N}."
        )

    omegas = 2.0 * np.pi * np.asarray(freqs, dtype=np.float64) / float(fs)
    omegas = np.ascontiguousarray(omegas)

    q_offsets = np.zeros(nf + 1, dtype=np.int64)
    if order in (1, 2):
        n_basis = order + 1
        np.cumsum(lengths * n_basis, out=q_offsets[1:])
        q_flat = np.empty(int(q_offsets[-1]), dtype=np.float64)
        first: dict = {}
        for b in range(nf):
            L = int(lengths[b])
            lo, hi = int(q_offsets[b]), int(q_offsets[b + 1])
            src = first.get(L)
            if src is None:
                q_flat[lo:hi] = _build_Q(L, order).ravel()
                first[L] = lo
            else:
                q_flat[lo:hi] = q_flat[src : src + hi - lo]
    else:
        n_basis = 0
        q_flat = np.empty(0, dtype=np.float64)

    a_coef, b_coef = _I0_TABLES
    deal = _deal_bins(lengths, get_num_threads())
    _plan_stats_kaiser_nb(
        x1,
        x2,
        cross,
        lengths,
        omegas,
        starts_flat,
        offsets,
        int(order),
        q_flat,
        q_offsets,
        int(n_basis),
        float(beta),
        a_coef,
        b_coef,
        deal,
        stats,
        s1,
        s2,
        nu,
    )
    return stats, s1, s2, nu
