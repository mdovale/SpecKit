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
- Every Goertzel kernel uses Reinsch's recurrence. The low-frequency branch
  runs when cos(omega) > 0; the high-frequency branch runs otherwise. The
  NumPy fallbacks keep the direct sum. Their tone is ``exp(-i omega n)``
  from an error-free product of ``omega`` and ``n``.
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
    "_apply_detrend0_inplace_nb_mean",
    "_apply_detrend0_inplace_nb_val",
    "_apply_poly_detrend_inplace_nb_alpha",
    "_apply_poly_detrend_inplace_nb_rowdot",
    # dispatch and segment-layout statistics
    "_bin_stats",
    "_build_Q",
    # helpers
    "_goertzel_real_imag",
    # plan-wide Kaiser kernel
    "_kaiser_fill",
    "_overlap_dof",
    "_overlap_dof_nb",
    "_plan_kaiser_stats",
    "_plan_kernel_enabled",
    "_plan_stats_kaiser_nb",
    "_reduce_stats",
    # jitted helpers
    "_reduce_stats_nb",
    "_stats_detrend0_auto",
    "_stats_detrend0_auto_np",
    "_stats_detrend0_csd",
    "_stats_detrend0_csd_np",
    "_stats_poly_auto",
    "_stats_poly_auto_np",
    "_stats_poly_csd",
    "_stats_poly_csd_np",
    # jitted kernels
    "_stats_win_only_auto",
    # numpy fallbacks
    "_stats_win_only_auto_np",
    "_stats_win_only_csd",
    "_stats_win_only_csd_np",
    "_window_sums",
    "numba_status",
    "segment_coefficients",
]

import logging
import math
from typing import Any, Callable, NamedTuple

import numpy as np
from numpy.lib.stride_tricks import as_strided, sliding_window_view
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
    from numba import njit as _njit
    from numba import prange as _prange

    _NUMBA_ENABLED = True
    _NUMBA_ERROR: str | None = None
except Exception as error:  # pragma: no cover
    logging.getLogger(__name__).debug(
        "Numba import failed; using the NumPy direct sum.", exc_info=True
    )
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


# Reinsch form of the Goertzel recurrence ------------------------------------
#
# s_prev = d_prev = 0. When cos(omega) > 0 the state is the increment
# d = s - s_prev; otherwise it is the sum d = s + s_prev. Both branches
# return the same (re, im) as the classical recurrence, including the
# common phase exp(i omega (L-1)). Half-angle squares stay accurate when
# omega is near 0 or near pi, where 2 cos(omega) is near +/- 2.


@_njit(cache=True, fastmath=True)
def _reinsch_terms(omega: float, cosw: float) -> tuple[bool, float, float]:
    """Return the Reinsch branch flag and the two half-angle coefficients.

    Parameters
    ----------
    omega : float
        Digital radian frequency.
    cosw : float
        ``cos(omega)``. The low-frequency branch is ``cosw > 0``.

    Returns
    -------
    low : bool
        True for the ``cos(omega) > 0`` branch.
    rec : float
        ``4 sin(omega/2)**2`` on the low branch, otherwise
        ``4 cos(omega/2)**2``.
    out : float
        ``2 sin(omega/2)**2`` on the low branch, otherwise
        ``2 cos(omega/2)**2``.
    """
    half = 0.5 * omega
    if cosw > 0.0:
        sq = np.sin(half)
        sq = sq * sq
        return True, 4.0 * sq, 2.0 * sq
    sq = np.cos(half)
    sq = sq * sq
    return False, 4.0 * sq, 2.0 * sq


@_njit(cache=True, fastmath=True)
def _goertzel_real_imag(
    y: np.ndarray, cosw: float, sinw: float, coeff: float
) -> tuple[float, float]:
    """
    Reinsch form of the Goertzel recurrence for one DFT bin on a segment y.

    The returned pair is the classical Goertzel bin, including the common
    phase ``exp(i omega (L-1))``. ``coeff`` is unused; callers still pass
    ``2 cos(omega)``.

    Parameters
    ----------
    y : (L,) ndarray
        Segment samples (already windowed/detrended).
    cosw : float
        cos(omega).
    sinw : float
        sin(omega).
    coeff : float
        2*cos(omega). Kept for the existing call signature.

    Returns
    -------
    r, i : float
        Real and imaginary parts of the bin value.
    """
    omega = math.atan2(sinw, cosw)
    low, rec, out = _reinsch_terms(omega, cosw)
    s_prev = 0.0
    d_prev = 0.0
    if low:
        for n in range(y.shape[0]):
            d_prev = y[n] - rec * s_prev + d_prev
            s_prev = s_prev + d_prev
        s_penultimate = s_prev - d_prev
        r = d_prev + out * s_penultimate
    else:
        for n in range(y.shape[0]):
            d_prev = y[n] + rec * s_prev - d_prev
            s_prev = d_prev - s_prev
        s_penultimate = d_prev - s_prev
        r = d_prev - out * s_penultimate
    i = sinw * s_penultimate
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
#
# Each kernel fills the per-segment powers with the same Reinsch helpers the
# plan-wide Kaiser kernel calls, then reduces. Sharing those helpers keeps the
# last bit of MXX, MYY, mu_r, mu_i, and M2 equal on both compiled paths.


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
    xx = np.empty(K, np.float64)
    _goertzel_auto_bin(x, starts, L, w, omega, -1, np.empty((L, 0), np.float64), xx)
    zeros = np.zeros(K, np.float64)
    return _reduce_stats_nb(xx, xx, xx, zeros)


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
    xx = np.empty(K, np.float64)
    yy = np.empty(K, np.float64)
    xyr = np.empty(K, np.float64)
    xyi = np.empty(K, np.float64)
    _goertzel_csd_bin(
        x1, x2, starts, L, w, omega, -1, np.empty((L, 0), np.float64), xx, yy, xyr, xyi
    )
    return _reduce_stats_nb(xx, yy, xyr, xyi)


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
    xx = np.empty(K, np.float64)
    _goertzel_auto_bin(x, starts, L, w, omega, 0, np.empty((L, 0), np.float64), xx)
    zeros = np.zeros(K, np.float64)
    return _reduce_stats_nb(xx, xx, xx, zeros)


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
    xx = np.empty(K, np.float64)
    yy = np.empty(K, np.float64)
    xyr = np.empty(K, np.float64)
    xyi = np.empty(K, np.float64)
    _goertzel_csd_bin(
        x1, x2, starts, L, w, omega, 0, np.empty((L, 0), np.float64), xx, yy, xyr, xyi
    )
    return _reduce_stats_nb(xx, yy, xyr, xyi)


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
    xx = np.empty(K, np.float64)
    order = Q.shape[1] - 1
    _goertzel_auto_bin(x, starts, L, w, omega, order, Q, xx)
    zeros = np.zeros(K, np.float64)
    return _reduce_stats_nb(xx, xx, xx, zeros)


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
    xx = np.empty(K, np.float64)
    yy = np.empty(K, np.float64)
    xyr = np.empty(K, np.float64)
    xyi = np.empty(K, np.float64)
    order = Q.shape[1] - 1
    _goertzel_csd_bin(x1, x2, starts, L, w, omega, order, Q, xx, yy, xyr, xyi)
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
    if L < 0:
        raise ValueError(f"Segment length L must be >= 0; got {L}")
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

    Returns a read-only zero-copy strided view when ``x`` is 1D and ``starts``
    is uniformly spaced and within bounds. Otherwise gathers contiguous rows
    via ``sliding_window_view`` (or advanced indexing for non-1D inputs).
    Callers must not mutate the returned array in place.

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
    starts = np.asarray(starts, dtype=np.int64)
    K = int(starts.shape[0])
    L = int(L)
    if L < 0:
        raise ValueError(f"Segment length L must be >= 0; got {L}")
    if K == 0:
        return np.empty((0, L), dtype=x.dtype)
    if x.ndim == 1 and starts.ndim == 1:
        N = x.shape[0]
        if L == 0:
            _check_starts_bounds(N, starts, 0)
            return np.empty((K, 0), dtype=x.dtype)
        if K == 1:
            s0 = int(starts[0])
            if s0 < 0 or s0 + L > N:
                raise ValueError(
                    f"Segment starts out of bounds: min={s0}, max+L={s0 + L}, "
                    f"N={N}, L={L}"
                )
            return as_strided(
                x[s0:], shape=(1, L), strides=(0, x.strides[0]), writeable=False
            )
        step = int(starts[1] - starts[0])
        if K == 2 or bool(np.all(np.diff(starts) == step)):
            s0 = int(starts[0])
            s_last = s0 + (K - 1) * step
            smin = min(s0, s_last)
            smax = max(s0, s_last)
            if smin < 0 or smax + L > N:
                raise ValueError(
                    f"Segment starts out of bounds: min={smin}, max+L={smax + L}, "
                    f"N={N}, L={L}"
                )
            return as_strided(
                x[s0:],
                shape=(K, L),
                strides=(step * x.strides[0], x.strides[0]),
                writeable=False,
            )
        _check_starts_bounds(N, starts, L)
        return sliding_window_view(x, L)[starts]
    idx = starts[:, None] + np.arange(L, dtype=np.int64)[None, :]
    return x[idx]  # (K, L); advanced indexing copies


# ----------------------------------------------------------------------
# NumPy fallbacks
# ----------------------------------------------------------------------

# Veltkamp/Dekker split constant for float64: 2**27 + 1.
_DEKKER_SPLIT = 134217729.0
# Target buffer size (~2 MB of float64) for L2-cache-friendly chunked gathers.
_L2_CHUNK_ELEMS = 262144
# Relative cancellation guard threshold: refine any segment whose dot product
# could lose precision below ~1e-12 relative due to a large DC/polynomial trend.
_CANCELLATION_GUARD = 3.2e-4


def _dekker_tone_for_indices(
    indices: np.ndarray, omega: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(cos(-omega * indices), sin(-omega * indices))`` via Dekker split."""
    high = omega * indices
    omega_split = _DEKKER_SPLIT * omega
    omega_hi = omega_split - (omega_split - omega)
    omega_lo = omega - omega_hi
    n_split = _DEKKER_SPLIT * indices
    n_hi = n_split - (n_split - indices)
    n_lo = indices - n_hi
    low = ((omega_hi * n_hi - high) + omega_hi * n_lo + omega_lo * n_hi) + (
        omega_lo * n_lo
    )
    ch = np.cos(high)
    sh = np.sin(high)
    if indices.size == 0:
        return ch, -sh
    # For |low| < 1e-8, cos(low) == 1.0 in float64 and sin(low) == low.
    max_angle = abs(omega) * float(indices[-1])
    if math.isfinite(max_angle) and max_angle < 1.0e7:
        return ch - sh * low, -(sh + ch * low)
    max_low = float(np.max(np.abs(low)))
    if max_low < 1.0e-8:
        return ch - sh * low, -(sh + ch * low)
    if max_low < 1.0e-4:
        cl = 1.0 - 0.5 * low * low
        sl = low
    else:
        cl = np.cos(low)
        sl = np.sin(low)
    return ch * cl - sh * sl, -(sh * cl + ch * sl)


def _direct_dft_tone_ri(length: int, omega: float) -> tuple[np.ndarray, np.ndarray]:
    """Real and imaginary parts of ``exp(-i omega n)`` for ``n = 0 .. length-1``.

    Uses Dekker's TwoProduct to split ``omega * n = high + low`` exactly and
    evaluates ``cos(high), sin(high)`` once while approximating
    ``exp(-i low)`` via its Taylor polynomial whenever ``|low| < 1e-4``
    (error ``< 1e-18``), matching ``exp(-i high) * exp(-i low)`` bit-for-bit
    at half the transcendental cost.
    """
    L = int(length)
    omega = float(omega)
    if L <= 0:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty.copy()
    return _dekker_tone_for_indices(np.arange(L, dtype=np.float64), omega)


def _direct_dft_tone(length: int, omega: float) -> np.ndarray:
    """Direct-sum kernel ``exp(-i omega n)`` for ``n = 0 .. length-1``.

    The product ``omega * n`` is formed by Dekker's TwoProduct. Each factor
    is split into a high half and a low half with ``2**27 + 1``. The rounded
    product ``high`` and the remainder ``low`` satisfy
    ``high + low`` equals the exact product ``omega * n`` when the split
    does not overflow. The returned tone is
    ``exp(-i high) * exp(-i low)``, so a long segment does not evaluate
    the exponential at a rounded angle ``omega * n``.

    Parameters
    ----------
    length : int
        Segment length ``L``.
    omega : float
        Digital radian frequency.

    Returns
    -------
    tone : (length,) ndarray
        Complex kernel ``exp(-i omega n)``.
    """
    re, im = _direct_dft_tone_ri(length, omega)
    return re + 1j * im


def _segment_abs_max_bound(x: np.ndarray, starts: np.ndarray, L: int) -> np.ndarray:
    """Sound upper bound ``m[k] >= max_{0 <= n < L} |x[starts[k] + n]|``.

    Uses a vectorized ``O(N_active + K)`` block-max over ``x[smin : smax + L]``
    with block size ``B = ceil(L / 4)`` so every length-``L`` segment spans at
    most 5 consecutive blocks (zero false negatives for any ``x in R^N``). For
    sparse or tiny-``K`` layouts (``K <= 16`` or ``N_active > 2 * K * L``),
    computes the exact per-segment max directly in ``O(K * L)``.
    """
    K = int(starts.shape[0])
    smin = int(starts.min())
    smax = int(starts.max())
    n_act = (smax + L) - smin

    if K <= 16 or n_act > 2 * K * L:
        m = np.empty(K, dtype=np.float64)
        for k in range(K):
            s_i = int(starts[k])
            m[k] = float(np.max(np.abs(x[s_i : s_i + L])))
        return m

    active = np.abs(x[smin : smax + L])
    block = max(1, (L + 3) >> 2)
    n_full = n_act // block
    rem = n_act - n_full * block
    n_blks = n_full + (1 if rem else 0)
    block_max = np.empty(n_blks, dtype=np.float64)
    if n_full > 0:
        np.max(
            active[: n_full * block].reshape(n_full, block),
            axis=1,
            out=block_max[:n_full],
        )
    if rem > 0:
        block_max[n_full] = float(np.max(active[n_full * block :]))

    b0 = (starts - smin) // block
    m = block_max[b0].copy()
    max_span = (L + block - 2) // block
    last_blk = n_blks - 1
    for delta in range(1, max_span + 1):
        np.maximum(m, block_max[np.minimum(b0 + delta, last_blk)], out=m)
    return m


def _project_segments_np(
    x: np.ndarray,
    starts: np.ndarray,
    L: int,
    u_r: np.ndarray,
    u_i: np.ndarray,
    w: np.ndarray,
    e_r: np.ndarray,
    e_i: np.ndarray,
    order: int,
    Q: np.ndarray | None,
    _chunk: int,
    *,
    is_uniform: bool,
    step: int,
    u_norm: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate per-segment DFT projections via real BLAS ``dgemv``.

    Computes ``X_k = (detrend(x[s_k:s_k+L]) * w) @ exp(-i omega n)`` using the
    collapsed real projection vectors ``(u_r, u_i)``. Any segment whose
    magnitude falls below the cancellation guard (e.g. a huge DC/polynomial
    trend or cancelled harmonic) is recomputed via explicit detrending and
    windowing so high-dynamic-range signals retain full precision.
    """
    K = int(starts.shape[0])
    if K == 0:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty.copy()
    if L == 0:
        return np.zeros(K, dtype=np.float64), np.zeros(K, dtype=np.float64)

    if K == 1:
        s0 = int(starts[0])
        seg = x[s0 : s0 + L]
        xr = np.array([float(np.dot(seg, u_r))], dtype=np.float64)
        xi = np.array([float(np.dot(seg, u_i))], dtype=np.float64)
    elif is_uniform and step == 0:
        s0 = int(starts[0])
        seg = x[s0 : s0 + L]
        r0 = float(np.dot(seg, u_r))
        i0 = float(np.dot(seg, u_i))
        xr = np.full(K, r0, dtype=np.float64)
        xi = np.full(K, i0, dtype=np.float64)
    elif (
        is_uniform
        and step > 0
        and L % step == 0
        and (L // step) <= 16
        and K >= 2 * (L // step)
    ):
        # Dividing stride (0%, 50%, 75%, ... overlap): zero-copy C-contiguous blocks.
        s0 = int(starts[0])
        m_groups = L // step
        if m_groups == 1:
            sub = x[s0 : s0 + K * L].reshape(K, L)
            xr = sub @ u_r
            xi = sub @ u_i
        else:
            xr = np.empty(K, dtype=np.float64)
            xi = np.empty(K, dtype=np.float64)
            for r in range(m_groups):
                kr = (K - r + m_groups - 1) // m_groups
                start = s0 + r * step
                sub = x[start : start + kr * L].reshape(kr, L)
                xr[r::m_groups] = sub @ u_r
                xi[r::m_groups] = sub @ u_i
    elif K <= 16:
        xr = np.empty(K, dtype=np.float64)
        xi = np.empty(K, dtype=np.float64)
        for k in range(K):
            s_i = int(starts[k])
            seg = x[s_i : s_i + L]
            xr[k] = np.dot(seg, u_r)
            xi[k] = np.dot(seg, u_i)
    else:
        chunk = max(1, min(int(_chunk), _L2_CHUNK_ELEMS // L))
        xr = np.empty(K, dtype=np.float64)
        xi = np.empty(K, dtype=np.float64)
        if is_uniform:
            s0 = int(starts[0])
            view = as_strided(
                x[s0:],
                shape=(K, L),
                strides=(step * x.strides[0], x.strides[0]),
                writeable=False,
            )
            for j0 in range(0, K, chunk):
                j1 = min(j0 + chunk, K)
                buf = np.ascontiguousarray(view[j0:j1])
                xr[j0:j1] = buf @ u_r
                xi[j0:j1] = buf @ u_i
        else:
            swv = sliding_window_view(x, L)
            for j0 in range(0, K, chunk):
                j1 = min(j0 + chunk, K)
                buf = swv[starts[j0:j1]]
                xr[j0:j1] = buf @ u_r
                xi[j0:j1] = buf @ u_i

    # Guard against catastrophic cancellation when a large DC/polynomial trend,
    # localized glitch, or cancelled harmonic makes the collapsed dot product
    # ill-conditioned. Uses a sound upper bound m[k] >= ||seg_k||_inf.
    scale_guard = _CANCELLATION_GUARD * math.sqrt(float(L)) * u_norm
    if is_uniform and step == 0:
        s0 = int(starts[0])
        m0 = float(np.max(np.abs(x[s0 : s0 + L])))
        mag0 = max(abs(float(xr[0])), abs(float(xi[0])))
        if not (mag0 >= scale_guard * m0) and (m0 != 0.0 or mag0 != 0.0):
            seg_dt = np.array(x[s0 : s0 + L], dtype=np.float64, copy=True)
            if order == 0:
                seg_dt -= seg_dt.mean()
            elif Q is not None:
                seg_dt -= Q @ (Q.T @ seg_dt)
            e = e_r + 1j * e_i
            val = complex((seg_dt * w) @ e)
            xr.fill(val.real)
            xi.fill(val.imag)
    else:
        m = _segment_abs_max_bound(x, starts, L)
        mag = np.maximum(np.abs(xr), np.abs(xi))
        bad = ~(mag >= scale_guard * m) & ((m != 0.0) | (mag != 0.0))
        if np.any(bad):
            bad_idx = np.nonzero(bad)[0]
            e = e_r + 1j * e_i
            swv = sliding_window_view(x, L)
            chunk = max(1, min(int(_chunk), _L2_CHUNK_ELEMS // L))
            for b0 in range(0, bad_idx.size, chunk):
                sub_idx = bad_idx[b0 : b0 + chunk]
                segs_bad = np.array(swv[starts[sub_idx]], dtype=np.float64, copy=True)
                if order == 0:
                    segs_bad -= segs_bad.mean(axis=1, keepdims=True)
                elif Q is not None:
                    segs_bad -= (segs_bad @ Q) @ Q.T
                X_bad = (segs_bad * w) @ e
                xr[sub_idx] = X_bad.real
                xi[sub_idx] = X_bad.imag

    return xr, xi


def _prepare_starts_layout(starts: np.ndarray) -> tuple[bool, int]:
    """Return ``(is_uniform, step)`` for a non-empty 1D ``starts`` array."""
    K = int(starts.shape[0])
    if K <= 1:
        return True, 0
    step = int(starts[1] - starts[0])
    if K == 2:
        return True, step
    return bool(np.all(np.diff(starts) == step)), step


def _prepare_projection_weights(
    L: int, w: np.ndarray, omega: float, order: int, Q: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Build real/imag tone and collapsed projection vectors ``(u_r, u_i)``."""
    e_r, e_i = _direct_dft_tone_ri(L, omega)
    we_r = w * e_r
    we_i = w * e_i
    if order == -1:
        u_r = np.ascontiguousarray(we_r, dtype=np.float64)
        u_i = np.ascontiguousarray(we_i, dtype=np.float64)
    elif order == 0:
        if L > 0:
            u_r = np.ascontiguousarray(we_r - we_r.mean(), dtype=np.float64)
            u_i = np.ascontiguousarray(we_i - we_i.mean(), dtype=np.float64)
        else:
            u_r = np.ascontiguousarray(we_r, dtype=np.float64)
            u_i = np.ascontiguousarray(we_i, dtype=np.float64)
    else:
        assert Q is not None
        u_r = np.ascontiguousarray(we_r - Q @ (Q.T @ we_r), dtype=np.float64)
        u_i = np.ascontiguousarray(we_i - Q @ (Q.T @ we_i), dtype=np.float64)
    u_norm = math.sqrt(float(np.dot(u_r, u_r) + np.dot(u_i, u_i)))
    return e_r, e_i, u_r, u_i, u_norm


def _stats_auto_np_impl(
    x: np.ndarray,
    starts: np.ndarray,
    L: int,
    w: np.ndarray,
    omega: float,
    order: int,
    Q: np.ndarray | None,
    _chunk: int,
) -> tuple[float, float, float, float, float]:
    if L < 0:
        raise ValueError(f"Segment length L must be >= 0; got {L}")
    K = len(starts)
    if K == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0

    x = np.asarray(x, dtype=np.float64, order="C")
    starts = np.asarray(starts, dtype=np.int64, order="C")
    w = np.asarray(w, dtype=np.float64, order="C")
    if Q is not None:
        Q = np.asarray(Q, dtype=np.float64, order="C")
        if Q.shape[0] != L:
            raise ValueError("Q.shape mismatch with L")
    _check_starts_bounds(x.shape[0], starts, L)

    is_uniform, step = _prepare_starts_layout(starts)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        e_r, e_i, u_r, u_i, u_norm = _prepare_projection_weights(L, w, omega, order, Q)
        xr, xi = _project_segments_np(
            x,
            starts,
            L,
            u_r,
            u_i,
            w,
            e_r,
            e_i,
            order,
            Q,
            _chunk,
            is_uniform=is_uniform,
            step=step,
            u_norm=u_norm,
        )
        p_all = xr * xr + xi * xi
        MXX = float(p_all.mean())
        mu_r = float(MXX)
        mu_i = 0.0
        M2 = float(np.mean((p_all - mu_r) ** 2)) if K >= 2 else 0.0
    return MXX, MXX, mu_r, mu_i, M2


def _stats_csd_np_impl(
    x1: np.ndarray,
    x2: np.ndarray,
    starts: np.ndarray,
    L: int,
    w: np.ndarray,
    omega: float,
    order: int,
    Q: np.ndarray | None,
    _chunk: int,
) -> tuple[float, float, float, float, float]:
    if L < 0:
        raise ValueError(f"Segment length L must be >= 0; got {L}")
    K = len(starts)
    if K == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0

    x1 = np.asarray(x1, dtype=np.float64, order="C")
    x2 = np.asarray(x2, dtype=np.float64, order="C")
    starts = np.asarray(starts, dtype=np.int64, order="C")
    w = np.asarray(w, dtype=np.float64, order="C")
    if Q is not None:
        Q = np.asarray(Q, dtype=np.float64, order="C")
        if Q.shape[0] != L:
            raise ValueError("Q.shape mismatch with L")
    _check_starts_bounds(x1.shape[0], starts, L)
    _check_starts_bounds(x2.shape[0], starts, L)

    is_uniform, step = _prepare_starts_layout(starts)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        e_r, e_i, u_r, u_i, u_norm = _prepare_projection_weights(L, w, omega, order, Q)
        xr, xi = _project_segments_np(
            x1,
            starts,
            L,
            u_r,
            u_i,
            w,
            e_r,
            e_i,
            order,
            Q,
            _chunk,
            is_uniform=is_uniform,
            step=step,
            u_norm=u_norm,
        )
        yr, yi = _project_segments_np(
            x2,
            starts,
            L,
            u_r,
            u_i,
            w,
            e_r,
            e_i,
            order,
            Q,
            _chunk,
            is_uniform=is_uniform,
            step=step,
            u_norm=u_norm,
        )
        p1 = xr * xr + xi * xi
        p2 = yr * yr + yi * yi
        zr = xr * yr + xi * yi
        zi = xi * yr - xr * yi
        MXX = float(p1.mean())
        MYY = float(p2.mean())
        mu_r = float(zr.mean())
        mu_i = float(zi.mean())
        M2 = float(np.mean((zr - mu_r) ** 2 + (zi - mu_i) ** 2)) if K >= 2 else 0.0
    return MXX, MYY, mu_r, mu_i, M2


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
    return _stats_auto_np_impl(x, starts, L, w, omega, -1, None, _chunk)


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
    return _stats_csd_np_impl(x1, x2, starts, L, w, omega, -1, None, _chunk)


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
    return _stats_auto_np_impl(x, starts, L, w, omega, 0, None, _chunk)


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
    return _stats_csd_np_impl(x1, x2, starts, L, w, omega, 0, None, _chunk)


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
    return _stats_auto_np_impl(x, starts, L, w, omega, 1, Q, _chunk)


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
    return _stats_csd_np_impl(x1, x2, starts, L, w, omega, 1, Q, _chunk)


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
        return segs - np.dot(segs, basis) @ basis.T
    raise ValueError(f"Unsupported detrend order: {order}.")


def _direct_coefficients_np(
    rows: np.ndarray, w: np.ndarray, omega: float
) -> np.ndarray:
    """Direct sum ``(rows * w) @ exp(-i omega n)``, one coefficient per row."""
    length = rows.shape[1]
    tone = _direct_dft_tone(length, omega)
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
# The Goertzel helpers keep fastmath on and repeat the Reinsch expressions of
# the per-bin compiled path, so MXX, MYY, mu_r, mu_i, and M2 match those kernels.
# Low-frequency and high-frequency branches are separate helpers.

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
def _goertzel8_shift_auto_low(
    x: np.ndarray,
    starts: np.ndarray,
    j: int,
    L: int,
    w: np.ndarray,
    rec: float,
    out: float,
    sinw: float,
    shift: np.ndarray,
    xx: np.ndarray,
) -> None:
    """Low-frequency Reinsch branch of ``_goertzel8_shift_auto``."""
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
    s0 = s1 = s2 = s3 = s4 = s5 = s6 = s7 = 0.0
    d0 = d1 = d2 = d3 = d4 = d5 = d6 = d7 = 0.0
    for n in range(L):
        wn = w[n]
        d0 = (x[p0 + n] - m0) * wn - rec * s0 + d0
        d1 = (x[p1 + n] - m1) * wn - rec * s1 + d1
        d2 = (x[p2 + n] - m2) * wn - rec * s2 + d2
        d3 = (x[p3 + n] - m3) * wn - rec * s3 + d3
        d4 = (x[p4 + n] - m4) * wn - rec * s4 + d4
        d5 = (x[p5 + n] - m5) * wn - rec * s5 + d5
        d6 = (x[p6 + n] - m6) * wn - rec * s6 + d6
        d7 = (x[p7 + n] - m7) * wn - rec * s7 + d7
        s0 = s0 + d0
        s1 = s1 + d1
        s2 = s2 + d2
        s3 = s3 + d3
        s4 = s4 + d4
        s5 = s5 + d5
        s6 = s6 + d6
        s7 = s7 + d7
    s_penultimate = s0 - d0
    r = d0 + out * s_penultimate
    i = sinw * s_penultimate
    xx[j] = r * r + i * i
    s_penultimate = s1 - d1
    r = d1 + out * s_penultimate
    i = sinw * s_penultimate
    xx[j + 1] = r * r + i * i
    s_penultimate = s2 - d2
    r = d2 + out * s_penultimate
    i = sinw * s_penultimate
    xx[j + 2] = r * r + i * i
    s_penultimate = s3 - d3
    r = d3 + out * s_penultimate
    i = sinw * s_penultimate
    xx[j + 3] = r * r + i * i
    s_penultimate = s4 - d4
    r = d4 + out * s_penultimate
    i = sinw * s_penultimate
    xx[j + 4] = r * r + i * i
    s_penultimate = s5 - d5
    r = d5 + out * s_penultimate
    i = sinw * s_penultimate
    xx[j + 5] = r * r + i * i
    s_penultimate = s6 - d6
    r = d6 + out * s_penultimate
    i = sinw * s_penultimate
    xx[j + 6] = r * r + i * i
    s_penultimate = s7 - d7
    r = d7 + out * s_penultimate
    i = sinw * s_penultimate
    xx[j + 7] = r * r + i * i


@_njit(cache=True, fastmath=True)
def _goertzel8_shift_auto_high(
    x: np.ndarray,
    starts: np.ndarray,
    j: int,
    L: int,
    w: np.ndarray,
    rec: float,
    out: float,
    sinw: float,
    shift: np.ndarray,
    xx: np.ndarray,
) -> None:
    """High-frequency Reinsch branch of ``_goertzel8_shift_auto``."""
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
    s0 = s1 = s2 = s3 = s4 = s5 = s6 = s7 = 0.0
    d0 = d1 = d2 = d3 = d4 = d5 = d6 = d7 = 0.0
    for n in range(L):
        wn = w[n]
        d0 = (x[p0 + n] - m0) * wn + rec * s0 - d0
        d1 = (x[p1 + n] - m1) * wn + rec * s1 - d1
        d2 = (x[p2 + n] - m2) * wn + rec * s2 - d2
        d3 = (x[p3 + n] - m3) * wn + rec * s3 - d3
        d4 = (x[p4 + n] - m4) * wn + rec * s4 - d4
        d5 = (x[p5 + n] - m5) * wn + rec * s5 - d5
        d6 = (x[p6 + n] - m6) * wn + rec * s6 - d6
        d7 = (x[p7 + n] - m7) * wn + rec * s7 - d7
        s0 = d0 - s0
        s1 = d1 - s1
        s2 = d2 - s2
        s3 = d3 - s3
        s4 = d4 - s4
        s5 = d5 - s5
        s6 = d6 - s6
        s7 = d7 - s7
    s_penultimate = d0 - s0
    r = d0 - out * s_penultimate
    i = sinw * s_penultimate
    xx[j] = r * r + i * i
    s_penultimate = d1 - s1
    r = d1 - out * s_penultimate
    i = sinw * s_penultimate
    xx[j + 1] = r * r + i * i
    s_penultimate = d2 - s2
    r = d2 - out * s_penultimate
    i = sinw * s_penultimate
    xx[j + 2] = r * r + i * i
    s_penultimate = d3 - s3
    r = d3 - out * s_penultimate
    i = sinw * s_penultimate
    xx[j + 3] = r * r + i * i
    s_penultimate = d4 - s4
    r = d4 - out * s_penultimate
    i = sinw * s_penultimate
    xx[j + 4] = r * r + i * i
    s_penultimate = d5 - s5
    r = d5 - out * s_penultimate
    i = sinw * s_penultimate
    xx[j + 5] = r * r + i * i
    s_penultimate = d6 - s6
    r = d6 - out * s_penultimate
    i = sinw * s_penultimate
    xx[j + 6] = r * r + i * i
    s_penultimate = d7 - s7
    r = d7 - out * s_penultimate
    i = sinw * s_penultimate
    xx[j + 7] = r * r + i * i


@_njit(cache=True, fastmath=True)
def _goertzel8_shift_auto(
    x: np.ndarray,
    starts: np.ndarray,
    j: int,
    L: int,
    w: np.ndarray,
    omega: float,
    cosw: float,
    sinw: float,
    shift: np.ndarray,
    xx: np.ndarray,
) -> None:
    """Auto powers of segments ``j`` to ``j + 7`` of ``(x - shift[k]) * w``.

    Eight independent Reinsch recurrences advance together, so a step does
    not wait on the previous one. Each is the per-bin kernel's branch.
    ``shift`` holds the segment means for ``order = 0`` and zeros for
    ``order = -1``. Subtracting ``+0.0`` returns the sample unchanged.
    The power ``r * r + i * i`` is formed here, next to the recurrence,
    as in the per-bin kernel. Forming it from stored ``r`` and ``i`` lets
    LLVM fuse a different multiply-add and moves the last bit.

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
    omega : float
        Digital radian frequency.
    cosw, sinw : float
        ``cos(omega)`` and ``sin(omega)``.
    shift : (8,) ndarray
        Value subtracted from every sample of each segment.
    xx : (K,) ndarray
        Output. Entries ``j`` to ``j + 7`` receive ``|X|**2``.
    """
    low, rec, out = _reinsch_terms(omega, cosw)
    if low:
        _goertzel8_shift_auto_low(x, starts, j, L, w, rec, out, sinw, shift, xx)
    else:
        _goertzel8_shift_auto_high(x, starts, j, L, w, rec, out, sinw, shift, xx)


@_njit(cache=True, fastmath=True)
def _goertzel8_poly_auto(
    x: np.ndarray,
    starts: np.ndarray,
    j: int,
    L: int,
    w: np.ndarray,
    omega: float,
    cosw: float,
    sinw: float,
    Q: np.ndarray,
    xx: np.ndarray,
) -> None:
    """Auto powers of segments ``j`` to ``j + 7`` after a polynomial detrend.

    Each segment subtracts ``Q @ (Q.T @ segment)`` one row at a time, with
    the helpers of ``_stats_poly_auto``. Eight Reinsch recurrences advance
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
    omega : float
        Digital radian frequency.
    cosw, sinw : float
        ``cos(omega)`` and ``sin(omega)``.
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
    low, rec, out = _reinsch_terms(omega, cosw)
    s0 = s1 = s2 = s3 = s4 = s5 = s6 = s7 = 0.0
    d0 = d1 = d2 = d3 = d4 = d5 = d6 = d7 = 0.0
    if low:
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
            z0 = (x[p0 + n] - q0) * wn
            z1 = (x[p1 + n] - q1) * wn
            z2 = (x[p2 + n] - q2) * wn
            z3 = (x[p3 + n] - q3) * wn
            z4 = (x[p4 + n] - q4) * wn
            z5 = (x[p5 + n] - q5) * wn
            z6 = (x[p6 + n] - q6) * wn
            z7 = (x[p7 + n] - q7) * wn
            d0 = z0 - rec * s0 + d0
            d1 = z1 - rec * s1 + d1
            d2 = z2 - rec * s2 + d2
            d3 = z3 - rec * s3 + d3
            d4 = z4 - rec * s4 + d4
            d5 = z5 - rec * s5 + d5
            d6 = z6 - rec * s6 + d6
            d7 = z7 - rec * s7 + d7
            s0 = s0 + d0
            s1 = s1 + d1
            s2 = s2 + d2
            s3 = s3 + d3
            s4 = s4 + d4
            s5 = s5 + d5
            s6 = s6 + d6
            s7 = s7 + d7
        s_penultimate = s0 - d0
        r = d0 + out * s_penultimate
        i = sinw * s_penultimate
        xx[j] = r * r + i * i
        s_penultimate = s1 - d1
        r = d1 + out * s_penultimate
        i = sinw * s_penultimate
        xx[j + 1] = r * r + i * i
        s_penultimate = s2 - d2
        r = d2 + out * s_penultimate
        i = sinw * s_penultimate
        xx[j + 2] = r * r + i * i
        s_penultimate = s3 - d3
        r = d3 + out * s_penultimate
        i = sinw * s_penultimate
        xx[j + 3] = r * r + i * i
        s_penultimate = s4 - d4
        r = d4 + out * s_penultimate
        i = sinw * s_penultimate
        xx[j + 4] = r * r + i * i
        s_penultimate = s5 - d5
        r = d5 + out * s_penultimate
        i = sinw * s_penultimate
        xx[j + 5] = r * r + i * i
        s_penultimate = s6 - d6
        r = d6 + out * s_penultimate
        i = sinw * s_penultimate
        xx[j + 6] = r * r + i * i
        s_penultimate = s7 - d7
        r = d7 + out * s_penultimate
        i = sinw * s_penultimate
        xx[j + 7] = r * r + i * i
    else:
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
            z0 = (x[p0 + n] - q0) * wn
            z1 = (x[p1 + n] - q1) * wn
            z2 = (x[p2 + n] - q2) * wn
            z3 = (x[p3 + n] - q3) * wn
            z4 = (x[p4 + n] - q4) * wn
            z5 = (x[p5 + n] - q5) * wn
            z6 = (x[p6 + n] - q6) * wn
            z7 = (x[p7 + n] - q7) * wn
            d0 = z0 + rec * s0 - d0
            d1 = z1 + rec * s1 - d1
            d2 = z2 + rec * s2 - d2
            d3 = z3 + rec * s3 - d3
            d4 = z4 + rec * s4 - d4
            d5 = z5 + rec * s5 - d5
            d6 = z6 + rec * s6 - d6
            d7 = z7 + rec * s7 - d7
            s0 = d0 - s0
            s1 = d1 - s1
            s2 = d2 - s2
            s3 = d3 - s3
            s4 = d4 - s4
            s5 = d5 - s5
            s6 = d6 - s6
            s7 = d7 - s7
        s_penultimate = d0 - s0
        r = d0 - out * s_penultimate
        i = sinw * s_penultimate
        xx[j] = r * r + i * i
        s_penultimate = d1 - s1
        r = d1 - out * s_penultimate
        i = sinw * s_penultimate
        xx[j + 1] = r * r + i * i
        s_penultimate = d2 - s2
        r = d2 - out * s_penultimate
        i = sinw * s_penultimate
        xx[j + 2] = r * r + i * i
        s_penultimate = d3 - s3
        r = d3 - out * s_penultimate
        i = sinw * s_penultimate
        xx[j + 3] = r * r + i * i
        s_penultimate = d4 - s4
        r = d4 - out * s_penultimate
        i = sinw * s_penultimate
        xx[j + 4] = r * r + i * i
        s_penultimate = d5 - s5
        r = d5 - out * s_penultimate
        i = sinw * s_penultimate
        xx[j + 5] = r * r + i * i
        s_penultimate = d6 - s6
        r = d6 - out * s_penultimate
        i = sinw * s_penultimate
        xx[j + 6] = r * r + i * i
        s_penultimate = d7 - s7
        r = d7 - out * s_penultimate
        i = sinw * s_penultimate
        xx[j + 7] = r * r + i * i


@_njit(cache=True, fastmath=True)
def _goertzel4_shift_csd(
    x1: np.ndarray,
    x2: np.ndarray,
    starts: np.ndarray,
    j: int,
    L: int,
    w: np.ndarray,
    omega: float,
    cosw: float,
    sinw: float,
    shift1: np.ndarray,
    shift2: np.ndarray,
    xx: np.ndarray,
    yy: np.ndarray,
    xyr: np.ndarray,
    xyi: np.ndarray,
) -> None:
    """Cross products of segments ``j`` to ``j + 3`` of two shifted series.

    Four segments of each channel advance together, eight Reinsch
    recurrences in all. ``shift1`` and ``shift2`` hold the segment means
    for ``order = 0`` and zeros for ``order = -1``. The products are those
    of ``_stats_win_only_csd``, formed next to the recurrences. The sign
    is ``Pxy = X * conj(Y)``.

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
    omega : float
        Digital radian frequency.
    cosw, sinw : float
        ``cos(omega)`` and ``sin(omega)``.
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
    low, rec, out = _reinsch_terms(omega, cosw)
    sx0 = sx1 = sx2 = sx3 = 0.0
    dx0 = dx1 = dx2 = dx3 = 0.0
    sy0 = sy1 = sy2 = sy3 = 0.0
    dy0 = dy1 = dy2 = dy3 = 0.0
    if low:
        for n in range(L):
            wn = w[n]
            zx0 = (x1[p0 + n] - m0) * wn
            zy0 = (x2[p0 + n] - h0) * wn
            zx1 = (x1[p1 + n] - m1) * wn
            zy1 = (x2[p1 + n] - h1) * wn
            zx2 = (x1[p2 + n] - m2) * wn
            zy2 = (x2[p2 + n] - h2) * wn
            zx3 = (x1[p3 + n] - m3) * wn
            zy3 = (x2[p3 + n] - h3) * wn
            dx0 = zx0 - rec * sx0 + dx0
            dy0 = zy0 - rec * sy0 + dy0
            dx1 = zx1 - rec * sx1 + dx1
            dy1 = zy1 - rec * sy1 + dy1
            dx2 = zx2 - rec * sx2 + dx2
            dy2 = zy2 - rec * sy2 + dy2
            dx3 = zx3 - rec * sx3 + dx3
            dy3 = zy3 - rec * sy3 + dy3
            sx0 = sx0 + dx0
            sy0 = sy0 + dy0
            sx1 = sx1 + dx1
            sy1 = sy1 + dy1
            sx2 = sx2 + dx2
            sy2 = sy2 + dy2
            sx3 = sx3 + dx3
            sy3 = sy3 + dy3
        r1 = dx0 + out * (sx0 - dx0)
        i1 = sinw * (sx0 - dx0)
        r2 = dy0 + out * (sy0 - dy0)
        i2 = sinw * (sy0 - dy0)
        xx[j] = r1 * r1 + i1 * i1
        yy[j] = r2 * r2 + i2 * i2
        xyr[j] = r1 * r2 + i1 * i2
        xyi[j] = i1 * r2 - r1 * i2
        r1 = dx1 + out * (sx1 - dx1)
        i1 = sinw * (sx1 - dx1)
        r2 = dy1 + out * (sy1 - dy1)
        i2 = sinw * (sy1 - dy1)
        xx[j + 1] = r1 * r1 + i1 * i1
        yy[j + 1] = r2 * r2 + i2 * i2
        xyr[j + 1] = r1 * r2 + i1 * i2
        xyi[j + 1] = i1 * r2 - r1 * i2
        r1 = dx2 + out * (sx2 - dx2)
        i1 = sinw * (sx2 - dx2)
        r2 = dy2 + out * (sy2 - dy2)
        i2 = sinw * (sy2 - dy2)
        xx[j + 2] = r1 * r1 + i1 * i1
        yy[j + 2] = r2 * r2 + i2 * i2
        xyr[j + 2] = r1 * r2 + i1 * i2
        xyi[j + 2] = i1 * r2 - r1 * i2
        r1 = dx3 + out * (sx3 - dx3)
        i1 = sinw * (sx3 - dx3)
        r2 = dy3 + out * (sy3 - dy3)
        i2 = sinw * (sy3 - dy3)
        xx[j + 3] = r1 * r1 + i1 * i1
        yy[j + 3] = r2 * r2 + i2 * i2
        xyr[j + 3] = r1 * r2 + i1 * i2
        xyi[j + 3] = i1 * r2 - r1 * i2
    else:
        for n in range(L):
            wn = w[n]
            zx0 = (x1[p0 + n] - m0) * wn
            zy0 = (x2[p0 + n] - h0) * wn
            zx1 = (x1[p1 + n] - m1) * wn
            zy1 = (x2[p1 + n] - h1) * wn
            zx2 = (x1[p2 + n] - m2) * wn
            zy2 = (x2[p2 + n] - h2) * wn
            zx3 = (x1[p3 + n] - m3) * wn
            zy3 = (x2[p3 + n] - h3) * wn
            dx0 = zx0 + rec * sx0 - dx0
            dy0 = zy0 + rec * sy0 - dy0
            dx1 = zx1 + rec * sx1 - dx1
            dy1 = zy1 + rec * sy1 - dy1
            dx2 = zx2 + rec * sx2 - dx2
            dy2 = zy2 + rec * sy2 - dy2
            dx3 = zx3 + rec * sx3 - dx3
            dy3 = zy3 + rec * sy3 - dy3
            sx0 = dx0 - sx0
            sy0 = dy0 - sy0
            sx1 = dx1 - sx1
            sy1 = dy1 - sy1
            sx2 = dx2 - sx2
            sy2 = dy2 - sy2
            sx3 = dx3 - sx3
            sy3 = dy3 - sy3
        r1 = dx0 - out * (dx0 - sx0)
        i1 = sinw * (dx0 - sx0)
        r2 = dy0 - out * (dy0 - sy0)
        i2 = sinw * (dy0 - sy0)
        xx[j] = r1 * r1 + i1 * i1
        yy[j] = r2 * r2 + i2 * i2
        xyr[j] = r1 * r2 + i1 * i2
        xyi[j] = i1 * r2 - r1 * i2
        r1 = dx1 - out * (dx1 - sx1)
        i1 = sinw * (dx1 - sx1)
        r2 = dy1 - out * (dy1 - sy1)
        i2 = sinw * (dy1 - sy1)
        xx[j + 1] = r1 * r1 + i1 * i1
        yy[j + 1] = r2 * r2 + i2 * i2
        xyr[j + 1] = r1 * r2 + i1 * i2
        xyi[j + 1] = i1 * r2 - r1 * i2
        r1 = dx2 - out * (dx2 - sx2)
        i1 = sinw * (dx2 - sx2)
        r2 = dy2 - out * (dy2 - sy2)
        i2 = sinw * (dy2 - sy2)
        xx[j + 2] = r1 * r1 + i1 * i1
        yy[j + 2] = r2 * r2 + i2 * i2
        xyr[j + 2] = r1 * r2 + i1 * i2
        xyi[j + 2] = i1 * r2 - r1 * i2
        r1 = dx3 - out * (dx3 - sx3)
        i1 = sinw * (dx3 - sx3)
        r2 = dy3 - out * (dy3 - sy3)
        i2 = sinw * (dy3 - sy3)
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
    omega: float,
    cosw: float,
    sinw: float,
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
    omega : float
        Digital radian frequency.
    cosw, sinw : float
        ``cos(omega)`` and ``sin(omega)``.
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
    low, rec, out = _reinsch_terms(omega, cosw)
    sx0 = sx1 = sx2 = sx3 = 0.0
    dx0 = dx1 = dx2 = dx3 = 0.0
    sy0 = sy1 = sy2 = sy3 = 0.0
    dy0 = dy1 = dy2 = dy3 = 0.0
    if low:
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
            zx0 = (x1[p0 + n] - q0) * wn
            zy0 = (x2[p0 + n] - u0) * wn
            zx1 = (x1[p1 + n] - q1) * wn
            zy1 = (x2[p1 + n] - u1) * wn
            zx2 = (x1[p2 + n] - q2) * wn
            zy2 = (x2[p2 + n] - u2) * wn
            zx3 = (x1[p3 + n] - q3) * wn
            zy3 = (x2[p3 + n] - u3) * wn
            dx0 = zx0 - rec * sx0 + dx0
            dy0 = zy0 - rec * sy0 + dy0
            dx1 = zx1 - rec * sx1 + dx1
            dy1 = zy1 - rec * sy1 + dy1
            dx2 = zx2 - rec * sx2 + dx2
            dy2 = zy2 - rec * sy2 + dy2
            dx3 = zx3 - rec * sx3 + dx3
            dy3 = zy3 - rec * sy3 + dy3
            sx0 = sx0 + dx0
            sy0 = sy0 + dy0
            sx1 = sx1 + dx1
            sy1 = sy1 + dy1
            sx2 = sx2 + dx2
            sy2 = sy2 + dy2
            sx3 = sx3 + dx3
            sy3 = sy3 + dy3
        r1 = dx0 + out * (sx0 - dx0)
        i1 = sinw * (sx0 - dx0)
        r2 = dy0 + out * (sy0 - dy0)
        i2 = sinw * (sy0 - dy0)
        xx[j] = r1 * r1 + i1 * i1
        yy[j] = r2 * r2 + i2 * i2
        xyr[j] = r1 * r2 + i1 * i2
        xyi[j] = i1 * r2 - r1 * i2
        r1 = dx1 + out * (sx1 - dx1)
        i1 = sinw * (sx1 - dx1)
        r2 = dy1 + out * (sy1 - dy1)
        i2 = sinw * (sy1 - dy1)
        xx[j + 1] = r1 * r1 + i1 * i1
        yy[j + 1] = r2 * r2 + i2 * i2
        xyr[j + 1] = r1 * r2 + i1 * i2
        xyi[j + 1] = i1 * r2 - r1 * i2
        r1 = dx2 + out * (sx2 - dx2)
        i1 = sinw * (sx2 - dx2)
        r2 = dy2 + out * (sy2 - dy2)
        i2 = sinw * (sy2 - dy2)
        xx[j + 2] = r1 * r1 + i1 * i1
        yy[j + 2] = r2 * r2 + i2 * i2
        xyr[j + 2] = r1 * r2 + i1 * i2
        xyi[j + 2] = i1 * r2 - r1 * i2
        r1 = dx3 + out * (sx3 - dx3)
        i1 = sinw * (sx3 - dx3)
        r2 = dy3 + out * (sy3 - dy3)
        i2 = sinw * (sy3 - dy3)
        xx[j + 3] = r1 * r1 + i1 * i1
        yy[j + 3] = r2 * r2 + i2 * i2
        xyr[j + 3] = r1 * r2 + i1 * i2
        xyi[j + 3] = i1 * r2 - r1 * i2
    else:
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
            zx0 = (x1[p0 + n] - q0) * wn
            zy0 = (x2[p0 + n] - u0) * wn
            zx1 = (x1[p1 + n] - q1) * wn
            zy1 = (x2[p1 + n] - u1) * wn
            zx2 = (x1[p2 + n] - q2) * wn
            zy2 = (x2[p2 + n] - u2) * wn
            zx3 = (x1[p3 + n] - q3) * wn
            zy3 = (x2[p3 + n] - u3) * wn
            dx0 = zx0 + rec * sx0 - dx0
            dy0 = zy0 + rec * sy0 - dy0
            dx1 = zx1 + rec * sx1 - dx1
            dy1 = zy1 + rec * sy1 - dy1
            dx2 = zx2 + rec * sx2 - dx2
            dy2 = zy2 + rec * sy2 - dy2
            dx3 = zx3 + rec * sx3 - dx3
            dy3 = zy3 + rec * sy3 - dy3
            sx0 = dx0 - sx0
            sy0 = dy0 - sy0
            sx1 = dx1 - sx1
            sy1 = dy1 - sy1
            sx2 = dx2 - sx2
            sy2 = dy2 - sy2
            sx3 = dx3 - sx3
            sy3 = dy3 - sy3
        r1 = dx0 - out * (dx0 - sx0)
        i1 = sinw * (dx0 - sx0)
        r2 = dy0 - out * (dy0 - sy0)
        i2 = sinw * (dy0 - sy0)
        xx[j] = r1 * r1 + i1 * i1
        yy[j] = r2 * r2 + i2 * i2
        xyr[j] = r1 * r2 + i1 * i2
        xyi[j] = i1 * r2 - r1 * i2
        r1 = dx1 - out * (dx1 - sx1)
        i1 = sinw * (dx1 - sx1)
        r2 = dy1 - out * (dy1 - sy1)
        i2 = sinw * (dy1 - sy1)
        xx[j + 1] = r1 * r1 + i1 * i1
        yy[j + 1] = r2 * r2 + i2 * i2
        xyr[j + 1] = r1 * r2 + i1 * i2
        xyi[j + 1] = i1 * r2 - r1 * i2
        r1 = dx2 - out * (dx2 - sx2)
        i1 = sinw * (dx2 - sx2)
        r2 = dy2 - out * (dy2 - sy2)
        i2 = sinw * (dy2 - sy2)
        xx[j + 2] = r1 * r1 + i1 * i1
        yy[j + 2] = r2 * r2 + i2 * i2
        xyr[j + 2] = r1 * r2 + i1 * i2
        xyi[j + 2] = i1 * r2 - r1 * i2
        r1 = dx3 - out * (dx3 - sx3)
        i1 = sinw * (dx3 - sx3)
        r2 = dy3 - out * (dy3 - sy3)
        i2 = sinw * (dy3 - sy3)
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
    omega: float,
    cosw: float,
    sinw: float,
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
    omega : float
        Digital radian frequency.
    cosw, sinw : float
        ``cos(omega)`` and ``sin(omega)``.
    m : float
        Segment mean for ``order = 0``, or ``0.0``.

    Returns
    -------
    float
        ``|X|**2``.
    """
    low, rec, out = _reinsch_terms(omega, cosw)
    if low:
        return _goertzel1_shift_auto_low(x, p, L, w, rec, out, sinw, m)
    return _goertzel1_shift_auto_high(x, p, L, w, rec, out, sinw, m)


@_njit(cache=True, fastmath=True)
def _goertzel1_shift_auto_low(
    x: np.ndarray,
    p: int,
    L: int,
    w: np.ndarray,
    rec: float,
    out: float,
    sinw: float,
    m: float,
) -> float:
    """Low-frequency Reinsch branch of ``_goertzel1_shift_auto``."""
    s_prev = 0.0
    d_prev = 0.0
    for n in range(L):
        d_prev = (x[p + n] - m) * w[n] - rec * s_prev + d_prev
        s_prev = s_prev + d_prev
    s_penultimate = s_prev - d_prev
    r = d_prev + out * s_penultimate
    i = sinw * s_penultimate
    return r * r + i * i


@_njit(cache=True, fastmath=True)
def _goertzel1_shift_auto_high(
    x: np.ndarray,
    p: int,
    L: int,
    w: np.ndarray,
    rec: float,
    out: float,
    sinw: float,
    m: float,
) -> float:
    """High-frequency Reinsch branch of ``_goertzel1_shift_auto``."""
    s_prev = 0.0
    d_prev = 0.0
    for n in range(L):
        d_prev = (x[p + n] - m) * w[n] + rec * s_prev - d_prev
        s_prev = d_prev - s_prev
    s_penultimate = d_prev - s_prev
    r = d_prev - out * s_penultimate
    i = sinw * s_penultimate
    return r * r + i * i


@_njit(cache=True, fastmath=True)
def _goertzel1_poly_auto(
    x: np.ndarray,
    p: int,
    L: int,
    w: np.ndarray,
    omega: float,
    cosw: float,
    sinw: float,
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
    omega : float
        Digital radian frequency.
    cosw, sinw : float
        ``cos(omega)`` and ``sin(omega)``.
    Q : (L, order + 1) ndarray
        Orthonormal basis from ``_build_Q``.

    Returns
    -------
    float
        ``|X|**2``.
    """
    g = _apply_poly_detrend_inplace_nb_alpha(x, Q, p, L)
    low, rec, out = _reinsch_terms(omega, cosw)
    s_prev = 0.0
    d_prev = 0.0
    if low:
        for n in range(L):
            qdot = _apply_poly_detrend_inplace_nb_rowdot(Q, n, g)
            v = (x[p + n] - qdot) * w[n]
            d_prev = v - rec * s_prev + d_prev
            s_prev = s_prev + d_prev
    else:
        for n in range(L):
            qdot = _apply_poly_detrend_inplace_nb_rowdot(Q, n, g)
            v = (x[p + n] - qdot) * w[n]
            d_prev = v + rec * s_prev - d_prev
            s_prev = d_prev - s_prev
    if low:
        s_penultimate = s_prev - d_prev
        r = d_prev + out * s_penultimate
    else:
        s_penultimate = d_prev - s_prev
        r = d_prev - out * s_penultimate
    i = sinw * s_penultimate
    return r * r + i * i


@_njit(cache=True, fastmath=True)
def _goertzel1_shift_csd(
    x1: np.ndarray,
    x2: np.ndarray,
    p: int,
    L: int,
    w: np.ndarray,
    omega: float,
    cosw: float,
    sinw: float,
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
    omega : float
        Digital radian frequency.
    cosw, sinw : float
        ``cos(omega)`` and ``sin(omega)``.
    m1, m2 : float
        Segment means for ``order = 0``, or ``0.0``.

    Returns
    -------
    xx, yy, xyr, xyi : float
        ``|X|**2``, ``|Y|**2``, and the real and imaginary parts of
        ``X * conj(Y)``.
    """
    low, rec, out = _reinsch_terms(omega, cosw)
    s1 = 0.0
    d1 = 0.0
    if low:
        for n in range(L):
            v = (x1[p + n] - m1) * w[n]
            d1 = v - rec * s1 + d1
            s1 = s1 + d1
    else:
        for n in range(L):
            v = (x1[p + n] - m1) * w[n]
            d1 = v + rec * s1 - d1
            s1 = d1 - s1

    s2 = 0.0
    d2 = 0.0
    if low:
        for n in range(L):
            v = (x2[p + n] - m2) * w[n]
            d2 = v - rec * s2 + d2
            s2 = s2 + d2
    else:
        for n in range(L):
            v = (x2[p + n] - m2) * w[n]
            d2 = v + rec * s2 - d2
            s2 = d2 - s2
    if low:
        s_penultimate = s1 - d1
        r1 = d1 + out * s_penultimate
        i1 = sinw * s_penultimate
        s_penultimate = s2 - d2
        r2 = d2 + out * s_penultimate
        i2 = sinw * s_penultimate
    else:
        s_penultimate = d1 - s1
        r1 = d1 - out * s_penultimate
        i1 = sinw * s_penultimate
        s_penultimate = d2 - s2
        r2 = d2 - out * s_penultimate
        i2 = sinw * s_penultimate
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
    omega: float,
    cosw: float,
    sinw: float,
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
    omega : float
        Digital radian frequency.
    cosw, sinw : float
        ``cos(omega)`` and ``sin(omega)``.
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
    low, rec, out = _reinsch_terms(omega, cosw)

    s1 = 0.0
    d1 = 0.0
    if low:
        for n in range(L):
            qdot = _apply_poly_detrend_inplace_nb_rowdot(Q, n, g1)
            v = (x1[p + n] - qdot) * w[n]
            d1 = v - rec * s1 + d1
            s1 = s1 + d1
    else:
        for n in range(L):
            qdot = _apply_poly_detrend_inplace_nb_rowdot(Q, n, g1)
            v = (x1[p + n] - qdot) * w[n]
            d1 = v + rec * s1 - d1
            s1 = d1 - s1

    s2 = 0.0
    d2 = 0.0
    if low:
        for n in range(L):
            qdot = _apply_poly_detrend_inplace_nb_rowdot(Q, n, g2)
            v = (x2[p + n] - qdot) * w[n]
            d2 = v - rec * s2 + d2
            s2 = s2 + d2
    else:
        for n in range(L):
            qdot = _apply_poly_detrend_inplace_nb_rowdot(Q, n, g2)
            v = (x2[p + n] - qdot) * w[n]
            d2 = v + rec * s2 - d2
            s2 = d2 - s2
    if low:
        s_penultimate = s1 - d1
        r1 = d1 + out * s_penultimate
        i1 = sinw * s_penultimate
        s_penultimate = s2 - d2
        r2 = d2 + out * s_penultimate
        i2 = sinw * s_penultimate
    else:
        s_penultimate = d1 - s1
        r1 = d1 - out * s_penultimate
        i1 = sinw * s_penultimate
        s_penultimate = d2 - s2
        r2 = d2 - out * s_penultimate
        i2 = sinw * s_penultimate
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

    Segments go eight at a time through the 8-wide shift helpers or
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
    low, rec, out = _reinsch_terms(omega, cosw)
    K = starts.shape[0]
    shift = np.zeros(8, np.float64)
    j = 0
    while j + 8 <= K:
        if order >= 1:
            _goertzel8_poly_auto(x, starts, j, L, w, omega, cosw, sinw, Q, xx)
        else:
            if order == 0:
                for k in range(8):
                    shift[k] = _apply_detrend0_inplace_nb_mean(x, starts[j + k], L)
            if low:
                _goertzel8_shift_auto_low(x, starts, j, L, w, rec, out, sinw, shift, xx)
            else:
                _goertzel8_shift_auto_high(
                    x, starts, j, L, w, rec, out, sinw, shift, xx
                )
        j += 8
    while j < K:
        p = starts[j]
        if order >= 1:
            xx[j] = _goertzel1_poly_auto(x, p, L, w, omega, cosw, sinw, Q)
        else:
            m = 0.0
            if order == 0:
                m = _apply_detrend0_inplace_nb_mean(x, p, L)
            if low:
                xx[j] = _goertzel1_shift_auto_low(x, p, L, w, rec, out, sinw, m)
            else:
                xx[j] = _goertzel1_shift_auto_high(x, p, L, w, rec, out, sinw, m)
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
    K = starts.shape[0]
    shift1 = np.zeros(4, np.float64)
    shift2 = np.zeros(4, np.float64)
    j = 0
    while j + 4 <= K:
        if order >= 1:
            _goertzel4_poly_csd(
                x1, x2, starts, j, L, w, omega, cosw, sinw, Q, xx, yy, xyr, xyi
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
                omega,
                cosw,
                sinw,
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
            a, b, c, d = _goertzel1_poly_csd(x1, x2, p, L, w, omega, cosw, sinw, Q)
        else:
            m1 = 0.0
            m2 = 0.0
            if order == 0:
                m1 = _apply_detrend0_inplace_nb_mean(x1, p, L)
                m2 = _apply_detrend0_inplace_nb_mean(x2, p, L)
            a, b, c, d = _goertzel1_shift_csd(
                x1, x2, p, L, w, omega, cosw, sinw, m1, m2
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
