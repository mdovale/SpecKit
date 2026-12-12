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
"""One-sided spectral matrix from one set of channel coefficients.

``import speckit`` exports ``spectral_matrix``. ``compute_spectrum``
stores the matrix on ``SpectrumResult.spectral_matrix``. For one
channel the entry is the ``Gxx`` of that call. For two channels the
off-diagonal is the ``Gxy`` of that call, ``X * conj(Y)``. Those two
cases are filled from the bin statistics the call already reduced, so
the 1.0.3 hashes stay the bytes of ``Gxx`` and ``Gxy``. Three or more
channels use ``segment_coefficients`` and the mean written below.
``SpectrumResult.G`` is unchanged.

At frequency ``f_j``, segment ``k`` contributes the direct coefficient
``z_a[k]`` of channel ``a`` from ``segment_coefficients``. The one-sided
matrix is

    G[j, a, b] = 2 * mean_k(z_a[k] * conj(z_b[k])) / (fs * S2)

with ``S2 = sum(w**2)``. The factor 2 is the factor ``Gxx`` uses,
including at DC and Nyquist. ``G[j, b, a] = conj(G[j, a, b])``. The
comparison is in ``docs/handoffs/20261211d_shared-spectral-matrix.md``.

``residual_spectrum`` reduces that matrix to the one-sided spectrum of
the last channel after the linear prediction from the earlier channels
is removed. On two channels it is ``GyyRx``. The checks are in
``docs/handoffs/20261211e_miso-residual.md``.

``whitening_matrix`` is the Hermitian positive-definite inverse square
root of the same matrix. On a row it accepts, ``W @ G @ W`` is the
identity. The checks are in
``docs/handoffs/20261211f_matrix-whitening.md``.

``shrunk_matrix`` loads the same matrix toward a multiple of the
identity. The intensity is the Hilbert-Schmidt plug-in. Whitening is
not changed. The checks are in
``docs/handoffs/20261211h_spectral-shrinkage.md``.

``partial_coherence`` reads partial coherence from the QLP precision
``alpha * inv(S) + beta * I``. On a row with ``alpha <= 0`` the
off-diagonal partial coherence is 0. It does not call ``shrunk_matrix``.
The checks are in ``docs/handoffs/20261211i_partial-coherence.md`` and
``docs/handoffs/20261211m_review-findings.md``.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np

from speckit.core import _build_Q, segment_coefficients


def _as_channels(channels: np.ndarray) -> np.ndarray:
    samples = np.asarray(channels, dtype=np.float64)
    if samples.ndim != 2 or samples.shape[0] < 1 or samples.shape[1] < 1:
        raise ValueError("channels must have shape (n_chan, N).")
    return np.ascontiguousarray(samples)


def _require_order(order: int) -> None:
    if int(order) not in (-1, 0, 1, 2):
        raise ValueError(f"order must be one of {{-1, 0, 1, 2}}, got {order!r}.")


def one_sided_outer(coefficients: np.ndarray, fs: float, s2: float) -> np.ndarray:
    """One-sided mean of ``z z.H`` for one frequency.

    ``coefficients`` has shape ``(K, n_chan)``. Entry ``(a, b)`` is
    ``2 * mean(z_a * conj(z_b)) / (fs * S2)``. That is ``Gxx`` on the
    diagonal and ``Gxy = X * conj(Y)`` off it.

    Parameters
    ----------
    coefficients : (K, n_chan) ndarray
        Direct coefficients, one column per channel.
    fs : float
        Sampling frequency in Hz. Must be positive.
    s2 : float
        Sum of squares of the window. Must be positive.

    Returns
    -------
    (n_chan, n_chan) ndarray
        One-sided spectral matrix at this frequency.

    Raises
    ------
    ValueError
        If ``coefficients`` is not 2-D, or ``fs * S2`` is not a positive
        finite value.
    """
    coef = np.asarray(coefficients)
    if coef.ndim != 2 or coef.shape[0] < 1 or coef.shape[1] < 1:
        raise ValueError("coefficients must have shape (K, n_chan).")
    scale = float(fs) * float(s2)
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"fs * S2 must be positive and finite, got {scale!r}.")
    products = coef[:, :, None] * np.conj(coef[:, None, :])
    return np.mean(products, axis=0) * (2.0 / scale)


def pair_matrix(
    xx: np.ndarray,
    s2: np.ndarray,
    fs: float,
    yy: Optional[np.ndarray] = None,
    xy: Optional[np.ndarray] = None,
) -> np.ndarray:
    """One- or two-channel matrix from the bin statistics of this call.

    ``Gxx = 2 * XX / (fs * S2)`` with the same ``numpy.divide`` as
    ``SpectrumResult.Gxx``. A second channel adds ``Gyy`` and ``Gxy``,
    and sets ``G[j, 1, 0] = conj(Gxy)``. ``Pxy = X * conj(Y)``.

    Parameters
    ----------
    xx : (nf,) ndarray
        Mean of ``|X|**2`` for channel 0.
    s2 : (nf,) ndarray
        Sum of squares of the window at each frequency.
    fs : float
        Sampling frequency in Hz.
    yy : (nf,) ndarray, optional
        Mean of ``|Y|**2``. Required together with ``xy`` for two
        channels. Defaults to None.
    xy : (nf,) ndarray, optional
        Mean of ``X * conj(Y)``. Defaults to None.

    Returns
    -------
    (nf, n_chan, n_chan) ndarray
        One-sided matrix. ``n_chan`` is 1 when ``yy`` is omitted.

    Raises
    ------
    ValueError
        If one of ``yy`` and ``xy`` is given without the other.
    """
    if (yy is None) != (xy is None):
        raise ValueError("yy and xy are both required for a second channel.")
    power = np.asarray(xx, dtype=np.float64)
    weight = np.asarray(s2, dtype=np.float64)
    gxx = np.divide(
        2.0 * power,
        float(fs) * weight,
        out=np.zeros_like(power),
        where=(weight != 0),
    )
    diagonal = np.zeros(gxx.shape, dtype=np.complex128)
    diagonal.real = gxx
    if yy is None:
        return diagonal.reshape(-1, 1, 1)
    cross_power = np.asarray(yy, dtype=np.float64)
    gyy = np.divide(
        2.0 * cross_power,
        float(fs) * weight,
        out=np.zeros_like(cross_power),
        where=(weight != 0),
    )
    cross = np.asarray(xy, dtype=np.complex128)
    gxy = np.divide(
        2.0 * cross,
        float(fs) * weight,
        out=np.zeros_like(cross),
        where=(weight != 0),
    )
    other = np.zeros(gyy.shape, dtype=np.complex128)
    other.real = gyy
    out = np.empty((int(gxx.size), 2, 2), dtype=np.complex128)
    out[:, 0, 0] = diagonal
    out[:, 1, 1] = other
    out[:, 0, 1] = gxy
    out[:, 1, 0] = np.conj(gxy)
    return out


def spectral_matrix(
    channels: np.ndarray,
    fs: float,
    plan: Dict[str, Any],
    windows: Dict[int, np.ndarray],
    order: int = 0,
) -> np.ndarray:
    """One-sided spectral matrix on every row of one plan.

    Every channel uses the starts ``D``, the length ``L``, and the window
    stored for that row. The detrend is the per-channel projection of
    ``order``, applied before the window. The matrix is not detrended
    again after the average.

    Parameters
    ----------
    channels : (n_chan, N) ndarray
        Real series, one channel per row.
    fs : float
        Sampling frequency in Hz. Must be positive.
    plan : dict
        Scheduler output with ``f``, ``L``, and ``D``. One plan for every
        channel.
    windows : dict
        Maps a segment length to the window samples the analyzer uses
        for that length.
    order : int, optional
        Detrend order: ``-1`` window only, ``0`` mean removal, ``1`` or
        ``2`` polynomial. Defaults to 0.

    Returns
    -------
    (nf, n_chan, n_chan) ndarray
        One-sided matrix. ``G[:, 0, 0]`` is the auto-spectrum of channel
        0. ``G[:, 0, 1]`` is ``X * conj(Y)`` scaled like ``Gxy``.

    Raises
    ------
    ValueError
        If ``order`` is not supported, ``fs`` is not positive, the plan
        has no frequencies, or a row's length has no window.
    """
    _require_order(order)
    if not np.isfinite(fs) or float(fs) <= 0.0:
        raise ValueError(f"fs must be a positive finite float, got {fs!r}.")
    samples = _as_channels(channels)
    freqs = np.asarray(plan["f"], dtype=np.float64)
    lengths = np.asarray(plan["L"], dtype=np.int64)
    if freqs.shape != lengths.shape or freqs.ndim != 1 or freqs.size < 1:
        raise ValueError("plan f and L must be non-empty 1D arrays of equal length.")
    n_chan = int(samples.shape[0])
    out = np.empty((int(freqs.size), n_chan, n_chan), dtype=np.complex128)
    bases: Dict[int, Optional[np.ndarray]] = {}
    for index in range(int(freqs.size)):
        length = int(lengths[index])
        weights = windows.get(length)
        if weights is None:
            raise ValueError(f"no window for segment length L={length}.")
        window = np.ascontiguousarray(weights, dtype=np.float64)
        if window.shape != (length,):
            raise ValueError(f"window length {window.shape[0]} != L {length}.")
        s2 = float(np.dot(window, window))
        starts = np.asarray(plan["D"][index], dtype=np.int64)
        omega = 2.0 * np.pi * float(freqs[index]) / float(fs)
        basis = bases.get(length)
        if order in (1, 2) and basis is None:
            basis = _build_Q(length, int(order))
            bases[length] = basis
        columns = np.empty((int(starts.shape[0]), n_chan), dtype=np.complex128)
        for channel in range(n_chan):
            coef, _ = segment_coefficients(
                samples[channel],
                None,
                starts,
                length,
                window,
                omega,
                int(order),
                basis,
            )
            columns[:, channel] = coef
        out[index] = one_sided_outer(columns, float(fs), s2)
    return out


def residual_spectrum(matrix: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """One-sided residual of the last channel after the earlier channels.

    Channels ``0`` through ``q - 1`` are the inputs and channel ``q`` is
    the output, with ``n_chan = q + 1``. At frequency ``j`` let
    ``A = G[j, :q, :q]``, ``c = G[j, :q, q]``, and ``d = G[j, q, q]``.
    The residual is the Schur complement of the input block,

        max(real(d - conj(c) @ solve(A, c)), 0)

    with ``solve`` the linear solve ``numpy.linalg.solve``. The floor at 0
    is the floor ``GyyRx`` applies to ``1 - coh``. On two channels the
    complement is ``Gyy - |Gxy|**2 / Gxx``, so the result is ``GyyRx``.
    ``G`` follows ``Pxy = X * conj(Y)`` and is one-sided, so the residual
    is a one-sided spectral density.

    Parameters
    ----------
    matrix : (nf, n_chan, n_chan) ndarray
        One-sided spectral matrix, as stored on
        ``SpectrumResult.spectral_matrix``. ``n_chan`` must be at least 2.
    counts : (nf,) ndarray
        Segment count ``K`` on each row of the plan that produced
        ``matrix``, as stored on ``SpectrumResult.K``.

    Returns
    -------
    (nf,) ndarray
        One-sided residual spectrum of channel ``q``. Rows with
        ``K <= q`` are NaN. A mean of ``K`` outer products has rank at
        most ``K``, so on those rows the inputs predict the output
        exactly and no residual is left to estimate.

    Raises
    ------
    ValueError
        If ``matrix`` is not ``(nf, n_chan, n_chan)`` with ``n_chan >= 2``,
        if ``counts`` is not ``(nf,)`` with every entry at least 1, or if a
        row with ``K > q`` has a singular input block. The block is
        singular when ``trace <= 0`` or
        ``lambda_min < sqrt(eps) * trace``. ``lambda_min`` is the smallest
        eigenvalue of ``A``, ``trace`` is the real part of ``trace(A)``,
        and ``eps`` is the float64 unit roundoff. That block is not
        replaced with a pseudoinverse.
    """
    blocks = np.asarray(matrix, dtype=np.complex128)
    if blocks.ndim != 3 or blocks.shape[1] != blocks.shape[2] or blocks.shape[1] < 2:
        raise ValueError("matrix must have shape (nf, n_chan, n_chan), n_chan >= 2.")
    segments = np.asarray(counts)
    if segments.shape != (int(blocks.shape[0]),):
        raise ValueError(
            f"counts must have shape ({blocks.shape[0]},), got {segments.shape}."
        )
    if np.any(segments < 1):
        raise ValueError("every segment count must be at least 1.")
    q = int(blocks.shape[1]) - 1
    cutoff = float(np.sqrt(np.finfo(np.float64).eps))
    out = np.full(int(blocks.shape[0]), np.nan, dtype=np.float64)
    for index in range(int(blocks.shape[0])):
        if int(segments[index]) <= q:
            continue
        inputs = blocks[index, :q, :q]
        cross = blocks[index, :q, q]
        trace = float(np.real(np.trace(inputs)))
        if not trace > 0.0:
            raise ValueError(f"input block at row {index} has trace {trace!r} <= 0.")
        ratio = float(np.linalg.eigvalsh(inputs)[0]) / trace
        if ratio < cutoff:
            raise ValueError(
                f"input block at row {index} is singular: lambda_min / trace = "
                f"{ratio:.3e} < sqrt(eps) = {cutoff:.3e}."
            )
        complement = blocks[index, q, q] - np.conj(cross) @ np.linalg.solve(
            inputs, cross
        )
        out[index] = max(float(np.real(complement)), 0.0)
    return out


def whitening_matrix(matrix: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Hermitian inverse square root of a one-sided spectral matrix.

    At frequency ``j`` let the columns of ``U`` be the orthonormal
    eigenvectors of ``G[j]`` from ``numpy.linalg.eigh``, and let
    ``lambda_i`` be the matching eigenvalues. The whitening matrix is

        W = U @ diag(1 / sqrt(lambda_i)) @ U.H

    ``W`` is Hermitian and positive definite, and ``W @ G @ W`` is the
    identity. That identity is dimensionless. It is not the one-sided
    white level ``2 / fs``. The Cholesky factor is a different square
    root and is not used.

    Parameters
    ----------
    matrix : (nf, n_chan, n_chan) ndarray
        One-sided spectral matrix, as stored on
        ``SpectrumResult.spectral_matrix``.
    counts : (nf,) ndarray
        Segment count ``K`` on each row of the plan that produced
        ``matrix``, as stored on ``SpectrumResult.K``.

    Returns
    -------
    (nf, n_chan, n_chan) ndarray
        ``W[j]`` on rows with ``K >= n_chan`` that pass the eigenvalue
        test. A mean of ``K`` outer products has rank at most ``K``, so
        rows with ``K < n_chan`` are NaN matrices of shape
        ``(n_chan, n_chan)``.

    Raises
    ------
    ValueError
        If ``matrix`` is not ``(nf, n_chan, n_chan)`` with
        ``n_chan >= 1``, if ``counts`` is not ``(nf,)`` with every entry
        at least 1, or if a row with ``K >= n_chan`` is singular. The
        row is singular when ``trace <= 0`` or
        ``lambda_min < sqrt(eps) * trace``. ``lambda_min`` is the
        smallest eigenvalue of ``G[j]``, ``trace`` is the real part of
        ``trace(G[j])``, and ``eps`` is the float64 unit roundoff. That
        row is not replaced with a pseudoinverse.
    """
    blocks = np.asarray(matrix, dtype=np.complex128)
    if blocks.ndim != 3 or blocks.shape[1] != blocks.shape[2] or blocks.shape[1] < 1:
        raise ValueError("matrix must have shape (nf, n_chan, n_chan), n_chan >= 1.")
    segments = np.asarray(counts)
    if segments.shape != (int(blocks.shape[0]),):
        raise ValueError(
            f"counts must have shape ({blocks.shape[0]},), got {segments.shape}."
        )
    if np.any(segments < 1):
        raise ValueError("every segment count must be at least 1.")
    n_chan = int(blocks.shape[1])
    cutoff = float(np.sqrt(np.finfo(np.float64).eps))
    out = np.full(blocks.shape, np.nan, dtype=np.complex128)
    for index in range(int(blocks.shape[0])):
        if int(segments[index]) < n_chan:
            continue
        gram = blocks[index]
        trace = float(np.real(np.trace(gram)))
        if not trace > 0.0:
            raise ValueError(
                f"spectral matrix at row {index} has trace {trace!r} <= 0."
            )
        eigenvalues, vectors = np.linalg.eigh(gram)
        ratio = float(eigenvalues[0]) / trace
        if ratio < cutoff:
            raise ValueError(
                f"spectral matrix at row {index} is singular: "
                f"lambda_min / trace = {ratio:.3e} < sqrt(eps) = {cutoff:.3e}."
            )
        scales = 1.0 / np.sqrt(eigenvalues)
        out[index] = (vectors * scales) @ vectors.conj().T
    return out


def shrunk_matrix(
    matrix: np.ndarray, counts: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Hilbert-Schmidt shrinkage of a one-sided spectral matrix.

    On one row let ``S`` be the block and ``p`` the channel count. The
    plug-in of Schneider-Luftman and Walden (2016), equations (7) and
    (8), uses that sample block and the segment count ``K``:

        t1 = real(trace(S))
        t2 = real(trace(S @ S))
        excess = (p * t2 - t1**2) / (p * t1**2)
        rho = 1 / (1 + K * excess)
        S_star = (1 - rho) S + rho * (t1 / p) I

    That ``rho`` is the paper's ``1 / (1 - K/p + K * t2 / t1**2)``.
    ``S_star`` stays one-sided, in the same units as ``S``. ``rho`` is
    not clipped. The paper's ``K`` counts independent replicates. Here
    ``K`` is the segment count, including overlapped segments.

    For a Hermitian block ``excess >= 0``, with equality on a multiple of
    ``I``. ``t1`` sums ``p`` terms and ``t2`` sums ``p**2`` products, so on
    a block close to ``c * I`` the rounded ``excess`` is within about
    ``4 * eps`` of its exact value. A value in ``[-4 * p * eps, 0)`` is set
    to 0, so a scaled identity returns ``rho = 1``. A value below
    ``-4 * p * eps`` raises.

    Equation (8) is the oracle intensity, written for the true matrix.
    This function puts the sample ``S`` in its place. ``tr(S @ S)``
    overestimates the true ``tr(Sigma @ Sigma)`` by about
    ``tr(Sigma)**2 / K``, so the plug-in ``rho`` is low. When the true
    matrix is a multiple of ``I`` the oracle intensity is 1. Over 4000
    complex Gaussian draws the plug-in averages ``0.56`` at 3 channels and
    ``0.51`` at 10 channels, for ``K`` from 10 to 500. This function does
    not claim the oracle Hilbert-Schmidt risk.

    Parameters
    ----------
    matrix : (nf, n_chan, n_chan) ndarray
        One-sided spectral matrix, as stored on
        ``SpectrumResult.spectral_matrix``.
    counts : (nf,) ndarray
        Segment count ``K`` on each row of the plan that produced
        ``matrix``, as stored on ``SpectrumResult.K``.

    Returns
    -------
    shrunk : (nf, n_chan, n_chan) ndarray
        ``S_star`` on rows with ``K >= n_chan``. Rows with ``K < n_chan``
        are NaN. A mean of ``K`` outer products has rank at most ``K``,
        and shrinkage is not used to invent segments.
    rho : (nf,) ndarray
        Shrinkage intensity on each row. NaN where ``K < n_chan``.

    Raises
    ------
    ValueError
        If ``matrix`` is not ``(nf, n_chan, n_chan)`` with
        ``n_chan >= 1``, if ``counts`` is not ``(nf,)`` with every entry
        at least 1, or if a row with ``K >= n_chan`` has ``trace <= 0``,
        ``excess < -4 * p * eps``, or an intensity outside ``(0, 1]``.
    """
    blocks = np.asarray(matrix, dtype=np.complex128)
    if blocks.ndim != 3 or blocks.shape[1] != blocks.shape[2] or blocks.shape[1] < 1:
        raise ValueError("matrix must have shape (nf, n_chan, n_chan), n_chan >= 1.")
    segments = np.asarray(counts)
    if segments.shape != (int(blocks.shape[0]),):
        raise ValueError(
            f"counts must have shape ({blocks.shape[0]},), got {segments.shape}."
        )
    if np.any(segments < 1):
        raise ValueError("every segment count must be at least 1.")
    n_chan = int(blocks.shape[1])
    out = np.full(blocks.shape, np.nan, dtype=np.complex128)
    rho = np.full(int(blocks.shape[0]), np.nan, dtype=np.float64)
    eye = np.eye(n_chan, dtype=np.complex128)
    tol = 4.0 * n_chan * float(np.finfo(np.float64).eps)
    for index in range(int(blocks.shape[0])):
        if int(segments[index]) < n_chan:
            continue
        gram = blocks[index]
        t1 = float(np.real(np.trace(gram)))
        if not t1 > 0.0:
            raise ValueError(f"spectral matrix at row {index} has trace {t1!r} <= 0.")
        t2 = float(np.real(np.trace(gram @ gram)))
        excess = (n_chan * t2 - t1**2) / (n_chan * t1**2)
        if excess < 0.0:
            if not excess >= -tol:
                raise ValueError(
                    f"shrinkage excess at row {index} is {excess!r} < -{tol!r}; "
                    "the block is not Hermitian."
                )
            excess = 0.0
        denom = 1.0 + float(segments[index]) * excess
        intensity = 1.0 / denom
        if not 0.0 < intensity <= 1.0:
            raise ValueError(
                f"shrinkage intensity at row {index} is {intensity!r}, outside (0, 1]."
            )
        out[index] = (1.0 - intensity) * gram + intensity * (t1 / n_chan) * eye
        rho[index] = intensity
    return out, rho


def _gamma_from_precision(precision: np.ndarray) -> np.ndarray:
    """Partial coherence of one Hermitian precision matrix.

    Off-diagonal entry ``(a, b)`` is ``|C[a, b]|**2 / (C[a, a] C[b, b])``.
    The diagonal is 1. The caller passes a positive-definite matrix, so every
    off-diagonal value lies in ``[0, 1]``.
    """
    diag = np.real(np.diag(precision))
    size = int(precision.shape[0])
    gamma = np.eye(size, dtype=np.float64)
    for row in range(size):
        for col in range(row + 1, size):
            value = float(abs(precision[row, col]) ** 2 / (diag[row] * diag[col]))
            gamma[row, col] = value
            gamma[col, row] = value
    return gamma


def partial_coherence(
    matrix: np.ndarray, counts: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Partial coherence of the QLP precision of a spectral matrix.

    On one row let ``S`` be the block, ``p`` the channel count, and
    ``K`` the segment count. Schneider-Luftman and Walden (2016),
    equation (15), estimate the precision as ``alpha * inv(S) + beta * I``.
    ``alpha`` and ``beta`` are their equations (18) and (19), with the
    section VII trace estimator:

        t1 = real(trace(S))
        t2 = real(trace(S @ S)) - t1**2 / K
        r = t2 / t1**2
        c0 = K**2 / ((K - p)**2 - 1)
        q = K / (K - p)
        D = c0 * p * r - q
        alpha = (p * r - 1) / D
        beta = (p / (D * t1)) * (c0 - q)

    The partial coherence is ``|C[a, b]|**2 / (C[a, a] C[b, b])``, and
    the diagonal is 1. The moments need ``K > p + 1``. Rows with fewer
    segments are NaN.

    The paper's model requires ``alpha > 0``. With the true traces that
    holds, but the section VII trace estimator can push ``p * r - 1``
    below 0. On independent unit-variance channels ``alpha < 0`` on 55% to
    79% of blocks, from 10 channels down to 2, at any ``K``. A negative
    ``alpha`` makes ``C = beta * I - |alpha| * inv(S)``, which need not be
    positive definite, and the ratio above can then exceed 1. On a row
    with ``alpha <= 0`` this function sets every off-diagonal partial
    coherence to 0, the value of ``C`` at ``alpha = 0``. Remark 2 of the
    paper reads ``p * r - 1`` as a sphericity statistic, so a negative
    value says the block is consistent with a multiple of ``I``. On a row
    with ``alpha > 0``, ``beta > 0`` as well, so ``C`` is positive definite
    and every off-diagonal value lies in ``[0, 1]``. ``alpha`` and ``beta``
    are returned as computed.

    ``alpha`` and ``beta`` minimize the expected precision loss
    ``tr((C_hat @ S - I)**2)`` (Lemma 5), not the squared error of the
    partial coherence. Adding ``beta * I`` shrinks every partial coherence
    toward 0. That helps when the true value is small, or when ``K`` is
    close to ``p``, and hurts at strong coupling with many segments. With
    one coupled pair at true partial coherence 0.64 and 4000 complex
    Gaussian trials per cell, the squared error summed over channel pairs
    is:

    - 3 channels: QLP ``0.174``, ``0.056``, ``0.011`` against the raw
      inverse ``0.063``, ``0.019``, ``0.005`` at ``K = 10``, ``20``, ``50``
    - 10 channels: QLP ``0.41``, ``0.38``, ``0.24`` against ``4.45``,
      ``1.27``, ``0.088`` at ``K = 12``, ``16``, ``40``

    At true 0 and 0.09 QLP has the lower error in every one of those cells.
    The paper's ``K`` counts independent replicates. Here ``K`` is the
    segment count, including overlapped segments. On overlapped plans
    ``nu / 2`` is about 10% below ``K``.

    Parameters
    ----------
    matrix : (nf, n_chan, n_chan) ndarray
        One-sided spectral matrix, as stored on
        ``SpectrumResult.spectral_matrix``.
    counts : (nf,) ndarray
        Segment count ``K`` on each row of the plan that produced
        ``matrix``, as stored on ``SpectrumResult.K``.

    Returns
    -------
    gamma : (nf, n_chan, n_chan) ndarray
        Partial coherence, in ``[0, 1]``. Rows with ``K <= n_chan + 1`` are
        NaN. Rows with ``alpha <= 0`` are the identity.
    alpha, beta : (nf,) ndarray
        QLP coefficients. NaN on the same rows. They are not clipped.

    Raises
    ------
    ValueError
        If ``matrix`` is not ``(nf, n_chan, n_chan)`` with
        ``n_chan >= 1``, if ``counts`` is not ``(nf,)`` with every entry
        at least 1, or if a row with ``K > n_chan + 1`` is singular or has
        ``D <= 0``. The singular test is ``trace <= 0`` or
        ``lambda_min < sqrt(eps) * trace``. That row is not replaced
        with a pseudoinverse.
    """
    blocks = np.asarray(matrix, dtype=np.complex128)
    if blocks.ndim != 3 or blocks.shape[1] != blocks.shape[2] or blocks.shape[1] < 1:
        raise ValueError("matrix must have shape (nf, n_chan, n_chan), n_chan >= 1.")
    segments = np.asarray(counts)
    if segments.shape != (int(blocks.shape[0]),):
        raise ValueError(
            f"counts must have shape ({blocks.shape[0]},), got {segments.shape}."
        )
    if np.any(segments < 1):
        raise ValueError("every segment count must be at least 1.")
    n_chan = int(blocks.shape[1])
    gamma = np.full(blocks.shape, np.nan, dtype=np.float64)
    alpha = np.full(int(blocks.shape[0]), np.nan, dtype=np.float64)
    beta = np.full(int(blocks.shape[0]), np.nan, dtype=np.float64)
    cutoff = float(np.sqrt(np.finfo(np.float64).eps))
    eye = np.eye(n_chan, dtype=np.complex128)
    for index in range(int(blocks.shape[0])):
        count = int(segments[index])
        if count <= n_chan + 1:
            continue
        gram = blocks[index]
        t1 = float(np.real(np.trace(gram)))
        if not t1 > 0.0:
            raise ValueError(f"spectral matrix at row {index} has trace {t1!r} <= 0.")
        smallest = float(np.linalg.eigvalsh(gram)[0])
        if smallest / t1 < cutoff:
            raise ValueError(
                f"spectral matrix at row {index} is singular: "
                f"lambda_min / trace = {smallest / t1:.3e} < sqrt(eps) = {cutoff:.3e}."
            )
        t2 = float(np.real(np.trace(gram @ gram))) - t1**2 / count
        ratio = t2 / t1**2
        level = count / (count - n_chan)
        weight = count**2 / ((count - n_chan) ** 2 - 1.0)
        denom = weight * n_chan * ratio - level
        if not denom > 0.0:
            raise ValueError(f"QLP denominator at row {index} is {denom!r} <= 0.")
        scale = (n_chan * ratio - 1.0) / denom
        offset = (n_chan / (denom * t1)) * (weight - level)
        if scale > 0.0:
            precision = scale * np.linalg.inv(gram) + offset * eye
            gamma[index] = _gamma_from_precision(precision)
        else:
            gamma[index] = np.eye(n_chan, dtype=np.float64)
        alpha[index] = scale
        beta[index] = offset
    return gamma, alpha, beta
