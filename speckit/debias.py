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
"""Unblur a fixed frequency plan with three one-sided power laws.

``fit_band`` and ``DebiasFit`` are imported from ``speckit.debias``.
They are not on ``import speckit``, because the public estimator is the
WOSA mean in ``docs/reference/spectral-contract.md``. ``SpectrumAnalyzer``
still returns its default WOSA mean from
``vectorized_ltf_plan``, which uses a Kaiser window with ``psll = 200``.
The formulas below are for ``order=-1`` and a Hann window, and the
recorded comparisons are against the Hann WOSA mean that ``score_band``
scores by default.

``fit_band`` is a model check, not an estimator. It needs the true
one-sided spectrum as a callable, because both the target and the weights
come from it. It cannot be applied to a measured ``Gxx``. It answers one
question: if the true spectrum were this function, how close would three
blurred power laws come to it on this plan?

The one-sided shapes, with the same 0.2 Hz floor as the pink comparison,
are

    B0(f) = 1
    B1(f) = 1 / max(f, 0.2)
    B2(f) = 1 / max(f, 0.2)**2

Column ``m`` of the design matrix is ``predicted_means`` of ``B_m`` at one
plan frequency. Each row keeps that frequency's own segment length, so each
row has its own blur. The weights are ``nu / (2 * mu**2)``, where ``mu`` is
``predicted_means`` of the true one-sided spectrum and ``nu`` is
``_overlap_dof``. The reconstructed spectrum is ``c0*B0 + c1*B1 + c2*B2``.

The variance treats the scored bins as independent. Neighboring bins share
samples, so this variance is a lower bound on the variance of a sum across
the band. It is the same approximation ``row_risk`` uses. It is not a
coverage claim.

``fit_measured_band`` is the estimate from data. It takes the measured
Hann ``Gxx`` and ``nu`` of the same plan and uses them as the target and
the weights ``nu / (2 * Gxx**2)``. It does not receive the true spectrum.
On the frozen 2–8 Hz bump, its band error against the true bump is 2.24
times the error of the measured WOSA mean on one seeded series, and
higher on every one of seeds 0 to 99. It is imported from this module and
is not on ``import speckit``. The comparison is in
``docs/handoffs/20261212c_debias-from-data.md``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
from numpy.typing import ArrayLike

from speckit.core import _overlap_dof
from speckit.plan_risk import Spectrum, leaked_density, predicted_means

FLOOR_HZ = 0.2
N_BASIS = 3
SCALED_CONDITION_LIMIT = 1.0 / float(np.sqrt(np.finfo(np.float64).eps))


@dataclass(frozen=True)
class DebiasFit:
    """Power-law coefficients and the pointwise risk on one band.

    ``coefficients`` is ``(c0, c1, c2)`` in the original basis. ``condition``
    is the condition number of ``A.T @ W @ A`` before any column scaling.
    ``g_hat`` is the unblurred reconstruction at ``f``. ``risks`` add the
    squared error of ``g_hat`` to the independent-bin variance. ``mean_risk``
    is the ordinary average of ``risks``. ``minimum`` is the smallest value
    of ``g_hat`` on the band, with no floor applied.
    """

    coefficients: np.ndarray
    condition: float
    rank: int
    mean_risk: float
    segment_samples: int
    n_bins: int
    minimum: float
    f: np.ndarray
    g_hat: np.ndarray
    risks: np.ndarray


@dataclass(frozen=True)
class MeasuredFit:
    """Power-law coefficients fitted to a measured one-sided spectrum.

    ``coefficients`` is ``(c0, c1, c2)`` in the original basis.
    ``covariance`` is the inverse of ``A.T @ W @ A`` with the measured
    weights ``nu / (2 * Gxx**2)``. It treats the scored bins as
    independent, so it is a lower bound on the scatter of the
    coefficients. ``condition`` is ``cond(A.T @ W @ A)`` before column
    scaling. ``g_hat`` is the unblurred reconstruction at ``f``.
    ``gxx`` and ``nu`` are the measured values on those rows. ``minimum``
    is the smallest value of ``g_hat``, with no floor applied.
    """

    coefficients: np.ndarray
    covariance: np.ndarray
    condition: float
    rank: int
    segment_samples: int
    n_bins: int
    minimum: float
    f: np.ndarray
    g_hat: np.ndarray
    gxx: np.ndarray
    nu: np.ndarray


@dataclass(frozen=True)
class ToneLeakage:
    """Continuum level a half-bin cosine leaves in the next bin.

    ``raw_squared`` is the squared one-sided leakage of the cosine through
    the analysis bin's Hann window. ``continuum_squared`` is the square of
    the unblurred power-law reconstruction at that same neighbor. The fit
    that produces the reconstruction uses equal weights, because a cosine
    has no ``2 * mu**2 / nu`` term.
    """

    analysis_hz: float
    neighbor_hz: float
    tone_hz: float
    raw_squared: float
    continuum_squared: float
    coefficients: np.ndarray


def _require_order(order: int) -> None:
    if int(order) != -1:
        raise ValueError(f"Debiasing is implemented for order=-1. Got order={order!r}.")


def basis_samples(freq: np.ndarray) -> np.ndarray:
    """Evaluate ``B0``, ``B1``, and ``B2`` at one frequency grid.

    Parameters
    ----------
    freq : array-like
        Frequencies in Hz.

    Returns
    -------
    ndarray
        Shape ``freq.shape + (3,)``. Column 0 is 1. Columns 1 and 2 divide
        by ``max(f, 0.2)`` and its square. The value at 0 Hz is finite.
    """
    values = np.asarray(freq, dtype=np.float64)
    floor = np.maximum(values, FLOOR_HZ)
    columns = (
        np.ones(values.shape, dtype=np.float64),
        1.0 / floor,
        1.0 / np.square(floor),
    )
    return np.stack(columns, axis=-1)


def _basis_callables() -> Tuple[Spectrum, Spectrum, Spectrum]:
    def spectrum(column: int) -> Spectrum:
        def _at(freq: np.ndarray) -> np.ndarray:
            return basis_samples(freq)[..., column]

        return _at

    return spectrum(0), spectrum(1), spectrum(2)


def _band_rows(
    plan: dict,
    f_min: float,
    f_max: float,
) -> Tuple[np.ndarray, np.ndarray, Dict[int, np.ndarray], np.ndarray, int]:
    if not np.isfinite(f_min) or not np.isfinite(f_max) or f_min > f_max:
        raise ValueError(f"band [{f_min}, {f_max}] is empty or not finite.")
    freqs = np.asarray(plan["f"], dtype=np.float64)
    lengths = np.asarray(plan["L"], dtype=np.int64)
    keep = np.flatnonzero((freqs >= f_min) & (freqs <= f_max))
    if keep.size == 0:
        raise ValueError(f"no plan frequency lies in [{f_min}, {f_max}].")
    kept_f = np.ascontiguousarray(freqs[keep], dtype=np.float64)
    kept_l = np.ascontiguousarray(lengths[keep], dtype=np.int64)
    windows: Dict[int, np.ndarray] = {}
    nu = np.empty(keep.size, dtype=np.float64)
    samples = 0
    for row, index in enumerate(keep.tolist()):
        length = int(kept_l[row])
        window = windows.get(length)
        if window is None:
            window = np.ascontiguousarray(np.hanning(length), dtype=np.float64)
            windows[length] = window
        starts = np.asarray(plan["D"][index], dtype=np.int64)
        nu[row] = float(_overlap_dof(window, starts))
        samples += int(starts.size) * length
    if not np.all(np.isfinite(nu)) or np.any(nu <= 0.0):
        raise ValueError("nu must be positive on every scored bin.")
    return kept_f, kept_l, windows, nu, int(samples)


def _blur(
    freqs: np.ndarray,
    lengths: np.ndarray,
    windows: Dict[int, np.ndarray],
    fs: float,
    spectra: Tuple[Spectrum, ...],
) -> np.ndarray:
    matrix = np.empty((freqs.size, len(spectra)), dtype=np.float64)
    groups: Dict[int, np.ndarray] = {}
    for length in np.unique(lengths):
        key = int(length)
        groups[key] = np.flatnonzero(lengths == key)
    for column, spectrum in enumerate(spectra):
        for length, rows in groups.items():
            matrix[rows, column] = predicted_means(
                windows[length],
                fs,
                freqs[rows],
                spectrum,
                order=-1,
            )
    return matrix


def _solve(
    matrix: np.ndarray,
    target: np.ndarray,
    weights: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, float, int]:
    """Weighted least squares, with columns scaled only inside the solve.

    The scaling makes the normal equations finite when ``B0`` and ``B2``
    differ by orders of magnitude. The coefficients are divided back by
    those scales, so they refer to ``B0``, ``B1``, and ``B2``. The reported
    condition number is ``cond(A.T @ W @ A)`` on the unscaled matrix.

    The guard tests the Gram matrix of the scaled columns, each weighted
    column divided by its length. Above ``SCALED_CONDITION_LIMIT``,
    ``1 / sqrt(eps)`` or about ``6.7e7``, the three columns are too close
    to collinear for the solve to keep half of the float64 digits, and the
    function raises. Below 0.2 Hz ``B1`` and ``B2`` are constants, and a
    1–100 mHz band at ``fs = 1`` reaches ``6.2e16``. The frozen pink,
    white, ``f**-3``, and bump bands lie between ``3.6e2`` and ``6.1e3``.
    """
    if matrix.ndim != 2 or matrix.shape[1] != N_BASIS:
        raise ValueError(f"design matrix must have shape (J, {N_BASIS}).")
    if target.shape != (matrix.shape[0],) or weights.shape != target.shape:
        raise ValueError("target and weights must have one entry per row.")
    if not np.all(np.isfinite(matrix)) or not np.all(np.isfinite(target)):
        raise ValueError("design matrix and target must be finite.")
    if not np.all(np.isfinite(weights)) or np.any(weights <= 0.0):
        raise ValueError("weights must be positive and finite.")
    sw = np.sqrt(weights)
    weighted = matrix * sw[:, None]
    scales = np.linalg.norm(weighted, axis=0)
    if np.any(scales == 0.0):
        raise ValueError("a basis column is zero on this band.")
    weighted_scaled = weighted / scales
    gram_scaled = weighted_scaled.T @ weighted_scaled
    scaled_condition = float(np.linalg.cond(gram_scaled))
    if not scaled_condition <= SCALED_CONDITION_LIMIT:
        raise ValueError(
            f"the scaled basis Gram matrix has condition {scaled_condition:.3e}, "
            f"above {SCALED_CONDITION_LIMIT:.3e}. B1 and B2 are constant below "
            f"{FLOOR_HZ} Hz, so the three power laws are not separable on this band."
        )
    coefficients_scaled, _, rank, _ = np.linalg.lstsq(
        weighted_scaled,
        target * sw,
        rcond=None,
    )
    rank = int(rank)
    if rank < N_BASIS:
        raise ValueError(f"the weighted basis has rank {rank}, and {N_BASIS} columns.")
    coefficients = np.asarray(coefficients_scaled, dtype=np.float64) / scales
    gram = weighted.T @ weighted
    condition = float(np.linalg.cond(gram))
    try:
        covariance_scaled = np.linalg.solve(gram_scaled, np.eye(N_BASIS))
    except np.linalg.LinAlgError as exc:
        raise ValueError("the weighted Gram matrix is singular.") from exc
    covariance_scaled = 0.5 * (covariance_scaled + covariance_scaled.T)
    scales_outer = np.outer(scales, scales)
    covariance = covariance_scaled / scales_outer
    return coefficients, covariance, condition, rank


def design_matrix(
    plan: dict,
    fs: float,
    f_min: float,
    f_max: float,
    order: int = -1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Blur the three power laws on the plan rows inside a band.

    Parameters
    ----------
    plan : dict
        Scheduler output with ``f``, ``L``, and ``D``.
    fs : float
        Sampling frequency in Hz.
    f_min, f_max : float
        Inclusive band in Hz.
    order : int, optional
        Detrend order. Only ``-1`` (window only, no polynomial) is available.

    Returns
    -------
    frequencies : (J,) ndarray
        Plan frequencies inside the band.
    matrix : (J, 3) ndarray
        Column ``m`` is ``predicted_means`` of basis ``m`` at that row's
        Hann window.
    nu : (J,) ndarray
        Overlap degrees of freedom from each row's starts.
    segment_samples : int
        ``(number of segments) * L``, summed over the band.

    Raises
    ------
    ValueError
        If ``order`` is not ``-1``, or the band contains no plan frequency.
    """
    _require_order(order)
    freqs, lengths, windows, nu, samples = _band_rows(plan, f_min, f_max)
    matrix = _blur(freqs, lengths, windows, float(fs), _basis_callables())
    return freqs, matrix, nu, samples


def fit_band(
    plan: dict,
    fs: float,
    f_min: float,
    f_max: float,
    spectrum: Spectrum,
    order: int = -1,
) -> DebiasFit:
    """Fit the three power laws to the blurred spectrum on one band.

    ``spectrum`` is the true one-sided ``G(f)``. The target at each row is
    ``predicted_means`` of that function, using the row's Hann window, and
    the weights ``nu / (2 * mu**2)`` use the same ``mu``. The result is a
    model check of the basis on this plan, not an estimate from data. A
    spectrum in the span of ``B0``, ``B1``, and ``B2`` has a zero residual
    when the three columns are linearly independent. Outside that span the
    fit can lose to the WOSA mean: a flat level plus a Gaussian bump at
    5 Hz, width 0.3 Hz, has 7.43 times the Hann WOSA risk on 2–8 Hz.

    Below ``FLOOR_HZ`` the columns ``B1`` and ``B2`` are constant. A band
    whose scaled basis Gram matrix has a condition number above
    ``SCALED_CONDITION_LIMIT`` raises instead of returning a fit.

    Parameters
    ----------
    plan : dict
        Scheduler output with ``f``, ``L``, and ``D``.
    fs : float
        Sampling frequency in Hz.
    f_min, f_max : float
        Inclusive band in Hz.
    spectrum : callable
        True one-sided spectrum ``G(f)`` at a vector of frequencies in Hz.
    order : int, optional
        Detrend order. Only ``-1`` (window only, no polynomial) is available.

    Returns
    -------
    DebiasFit
        Coefficients, condition number, and the mean of the pointwise risks.

    Raises
    ------
    ValueError
        If ``order`` is not ``-1``, the blurred target is not positive, the
        scaled basis Gram matrix has a condition number above
        ``SCALED_CONDITION_LIMIT``, or the weighted basis has fewer than
        three independent columns.
    """
    _require_order(order)
    freqs, lengths, windows, nu, samples = _band_rows(plan, f_min, f_max)
    bases = _basis_callables()
    matrix = _blur(freqs, lengths, windows, float(fs), bases)
    blurred = _blur(freqs, lengths, windows, float(fs), (spectrum,))[:, 0]
    if not np.all(np.isfinite(blurred)) or np.any(blurred <= 0.0):
        raise ValueError(
            "the blurred spectrum must be positive and finite on the band."
        )
    weights = nu / (2.0 * np.square(blurred))
    coefficients, covariance, condition, rank = _solve(matrix, blurred, weights)
    samples_at_f = basis_samples(freqs)
    reconstructed = samples_at_f @ coefficients
    truth = np.asarray(spectrum(freqs), dtype=np.float64)
    if truth.shape != freqs.shape:
        raise ValueError("spectrum must return one value per frequency.")
    variance = np.einsum("ij,jk,ik->i", samples_at_f, covariance, samples_at_f)
    risks = np.square(reconstructed - truth) + variance
    return DebiasFit(
        coefficients=np.ascontiguousarray(coefficients, dtype=np.float64),
        condition=condition,
        rank=rank,
        mean_risk=float(np.mean(risks)),
        segment_samples=samples,
        n_bins=int(freqs.size),
        minimum=float(np.min(reconstructed)),
        f=freqs,
        g_hat=np.ascontiguousarray(reconstructed, dtype=np.float64),
        risks=np.ascontiguousarray(risks, dtype=np.float64),
    )


def fit_measured_band(
    plan: dict,
    fs: float,
    f_min: float,
    f_max: float,
    gxx: ArrayLike,
    nu: ArrayLike,
    order: int = -1,
) -> MeasuredFit:
    """Fit the three blurred power laws to a measured spectrum on one band.

    ``gxx`` is the one-sided ``Gxx`` that ``compute_spectrum`` returned on
    ``plan`` with a Hann window at ``order=-1``, and ``nu`` is that
    result's ``nu``. Both have one entry per plan frequency. The design
    matrix is ``design_matrix`` of the same plan. The target on row ``j``
    is ``gxx[j]``, and the weight is ``nu[j] / (2 * gxx[j]**2)``. The true
    spectrum is not an input.

    The reconstruction is the unblurred ``c0*B0 + c1*B1 + c2*B2``. It is
    not clipped, so a negative ``minimum`` is returned as computed. The
    weights come from the same ``gxx`` as the target, so a row that is
    low by chance gets more weight. The covariance treats neighboring
    bins as independent and is a lower bound. This function does not
    replace ``compute_spectrum``.

    Parameters
    ----------
    plan : dict
        Scheduler output with ``f``, ``L``, and ``D``. It must be the plan
        ``gxx`` was measured on.
    fs : float
        Sampling frequency in Hz.
    f_min, f_max : float
        Inclusive band in Hz.
    gxx : array-like
        Measured one-sided PSD, one value per plan frequency.
    nu : array-like
        Overlap degrees of freedom of that measurement, one value per plan
        frequency.
    order : int, optional
        Detrend order. Only ``-1`` (window only, no polynomial) is available.

    Returns
    -------
    MeasuredFit
        Coefficients, their independent-bin covariance, and the
        reconstruction on the band.

    Raises
    ------
    ValueError
        If ``order`` is not ``-1``, ``gxx`` or ``nu`` does not have one
        entry per plan frequency, a scored ``gxx`` is not positive and
        finite, ``nu`` is not the Hann overlap degrees of freedom of the
        plan rows, or the scaled basis Gram matrix has a condition number
        above ``SCALED_CONDITION_LIMIT``.
    """
    _require_order(order)
    plan_f = np.asarray(plan["f"], dtype=np.float64)
    measured = np.asarray(gxx, dtype=np.float64).reshape(-1)
    measured_nu = np.asarray(nu, dtype=np.float64).reshape(-1)
    if measured.shape != plan_f.shape or measured_nu.shape != plan_f.shape:
        raise ValueError(
            f"gxx and nu must have {plan_f.size} entries, one per plan frequency."
        )
    freqs, lengths, windows, plan_nu, samples = _band_rows(plan, f_min, f_max)
    keep = np.flatnonzero((plan_f >= f_min) & (plan_f <= f_max))
    target = np.ascontiguousarray(measured[keep])
    row_nu = np.ascontiguousarray(measured_nu[keep])
    if not np.all(np.isfinite(target)) or np.any(target <= 0.0):
        raise ValueError("the measured gxx must be positive and finite on the band.")
    if not np.allclose(row_nu, plan_nu, rtol=1e-9, atol=0.0):
        raise ValueError(
            "nu does not match the Hann overlap degrees of freedom of the plan "
            "rows. gxx must be measured with a Hann window on this plan."
        )
    matrix = _blur(freqs, lengths, windows, float(fs), _basis_callables())
    weights = row_nu / (2.0 * np.square(target))
    coefficients, covariance, condition, rank = _solve(matrix, target, weights)
    reconstructed = basis_samples(freqs) @ coefficients
    return MeasuredFit(
        coefficients=np.ascontiguousarray(coefficients, dtype=np.float64),
        covariance=np.ascontiguousarray(covariance, dtype=np.float64),
        condition=condition,
        rank=rank,
        segment_samples=samples,
        n_bins=int(freqs.size),
        minimum=float(np.min(reconstructed)),
        f=freqs,
        g_hat=np.ascontiguousarray(reconstructed, dtype=np.float64),
        gxx=target,
        nu=row_nu,
    )


def tone_continuum_leakage(
    plan: dict,
    fs: float,
    target_hz: float = 8.0,
    order: int = -1,
) -> ToneLeakage:
    """Squared continuum level in the bin above a half-bin cosine.

    The analysis frequency is the plan frequency nearest ``target_hz``.
    The neighbor is one resolution ``fs / L`` higher, with ``L`` the
    analysis segment length. The cosine sits halfway between them. Every
    plan frequency is a row. Its target is ``leaked_density`` of that
    cosine, which is already the one-sided level the estimator returns.
    The three power laws are still blurred by ``predicted_means``. The
    weights are equal.

    Parameters
    ----------
    plan : dict
        Scheduler output with ``f``, ``L``, and ``D``.
    fs : float
        Sampling frequency in Hz.
    target_hz : float, optional
        Frequency in Hz used to pick the analysis bin. Defaults to 8.
    order : int, optional
        Detrend order. Only ``-1`` (window only, no polynomial) is available.

    Returns
    -------
    ToneLeakage
        Raw squared leakage and the squared reconstructed continuum at the
        neighbor.

    Raises
    ------
    ValueError
        If ``order`` is not ``-1``, the plan has no bin above the analysis
        frequency, that bin is not ``fs / L`` above the analysis frequency,
        or the scaled basis Gram matrix has a condition number above
        ``SCALED_CONDITION_LIMIT``.
    """
    _require_order(order)
    freqs = np.asarray(plan["f"], dtype=np.float64)
    if freqs.size < 2:
        raise ValueError("the plan needs an analysis bin and a neighbor.")
    index = int(np.argmin(np.abs(freqs - float(target_hz))))
    if index + 1 >= freqs.size:
        raise ValueError("the neighbor bin is past the last plan frequency.")
    length = int(np.asarray(plan["L"], dtype=np.int64)[index])
    analysis = float(freqs[index])
    resolution = float(fs) / float(length)
    neighbor = analysis + resolution
    plan_neighbor = float(freqs[index + 1])
    if not np.isclose(plan_neighbor, neighbor, rtol=1e-9, atol=0.0):
        raise ValueError(
            "the next plan frequency is "
            f"{plan_neighbor}, and fs/L above the analysis bin is {neighbor}."
        )
    tone = analysis + 0.5 * resolution
    window = np.ascontiguousarray(np.hanning(length), dtype=np.float64)
    raw = leaked_density(window, float(fs), neighbor, tone, order=-1)
    f_min = float(np.min(freqs))
    f_max = float(np.max(freqs))
    kept_f, lengths, windows, _, _ = _band_rows(plan, f_min, f_max)
    matrix = _blur(kept_f, lengths, windows, float(fs), _basis_callables())
    leakage = np.empty(kept_f.size, dtype=np.float64)
    for row, length_row in enumerate(lengths.tolist()):
        leakage[row] = leaked_density(
            windows[int(length_row)],
            float(fs),
            float(kept_f[row]),
            tone,
            order=-1,
        )
    weights = np.ones(kept_f.size, dtype=np.float64)
    coefficients, _, _, _ = _solve(matrix, leakage, weights)
    level = float(basis_samples(np.asarray(neighbor)) @ coefficients)
    return ToneLeakage(
        analysis_hz=analysis,
        neighbor_hz=neighbor,
        tone_hz=tone,
        raw_squared=float(raw * raw),
        continuum_squared=float(level * level),
        coefficients=np.ascontiguousarray(coefficients, dtype=np.float64),
    )
