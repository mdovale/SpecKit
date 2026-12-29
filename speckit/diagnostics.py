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
"""Plan diagnostics from the projected analysis taps, without the samples.

The quantities use the analyzer window, the detrend order, and the integer
segment starts of the plan. They do not read the time series. Spectral
densities follow the one-sided convention of ``compute_spectrum``. The
cross-spectrum orientation is ``X * conj(Y)``.

For a projected tap ``a``, white Gaussian noise of sample variance
``sigma**2`` has expected segment power ``sigma**2 * ||a||**2``. The
one-sided density divides by the raw window energy ``S2``, so the expected
measured level relative to the interior white level is ``||a||**2 / S2``.
The relative standard deviation of that density uses the exact real-Gaussian
covariance ``|aᴴ b|**2 + |aᵀ b|**2`` of two segment powers, including the
second term that grows near DC and Nyquist.

The covariance walk counts overlapping start pairs by lag. It does not
build an ``N`` by ``N`` sample matrix or a dense ``K`` by ``K`` table of
every start pair.

The plan interval uses the same taps. For real white noise the one-sided
density relative to the interior white level is a weighted sum of
chi-square variables. The gain ``g`` is the mean of that law. The moment
degrees of freedom are ``nu* = 2 / relative_psd_std**2``. Equal-tailed
quantiles are inverted from the exact law when that inversion is selected,
and from the chi-square with ``nu*`` degrees of freedom otherwise. Both
quantile pairs are normalized to the measured mean.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np
from scipy.optimize import brentq
from scipy.special import roots_legendre
from scipy.stats import chi2

from speckit.analysis import SpectrumAnalyzer
from speckit.core import _overlap_dof
from speckit.plan import SpectralPlan
from speckit.response import BinResponse

_DELAY_SAMPLE_ATOL = 1e-9
_EXACT_MAX_SEGMENTS = 256
_EXACT_SMALL_K = 4
_EXACT_NU_RTOL = 0.02
_IMHOF_EPS = 1e-10
_EIGENVALUE_ATOL = 1e-15
_RANK2_CDF_TOL = 1e-13
_IMHOF_CDF_TOL = 1e-10
_IMHOF_PANEL = 4096
_GAUSS_CACHE: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def _readonly(values: Any, dtype: np.dtype) -> np.ndarray:
    array = np.array(values, dtype=dtype, copy=True, order="C")
    array.setflags(write=False)
    return array


def _parse_band(band: Any) -> tuple[float, float] | None:
    if band is None:
        return None
    if isinstance(band, (str, bytes)):
        raise TypeError(
            f"band must be a pair of finite floats (f_min, f_max), got {band!r}."
        )
    try:
        n_band = len(band)
    except TypeError as exc:
        raise TypeError(
            f"band must be a pair of finite floats (f_min, f_max), got {band!r}."
        ) from exc
    if n_band != 2:
        raise ValueError(
            f"band must contain exactly two entries (f_min, f_max), got {band!r}."
        )
    try:
        fmin = float(band[0])
        fmax = float(band[1])
    except (TypeError, ValueError, IndexError) as exc:
        raise ValueError(
            f"band must be a pair of finite floats (f_min, f_max), got {band!r}."
        ) from exc
    if not (np.isfinite(fmin) and np.isfinite(fmax) and fmax >= fmin):
        raise ValueError(f"Invalid band (fmin, fmax)={band!r}.")
    return (fmin, fmax)


def _integer_delay_samples(max_delay: float, fs: float) -> int:
    if not np.isfinite(max_delay) or max_delay < 0.0:
        raise ValueError(
            f"max_delay must be a finite lag in seconds >= 0, got {max_delay!r}."
        )
    samples = float(max_delay) * float(fs)
    nearest = int(np.rint(samples))
    scale = max(1.0, abs(samples))
    if abs(samples - nearest) > _DELAY_SAMPLE_ATOL * scale:
        raise ValueError(
            "max_delay must be an integer number of samples at this fs; "
            f"got {max_delay!r} s * {fs!r} Hz = {samples!r} samples."
        )
    return nearest


def _plan_from_mask(
    plan: SpectralPlan, mask: np.ndarray, band: tuple[float, float]
) -> SpectralPlan:
    if not np.any(mask):
        raise ValueError("No frequencies found in the specified band.")
    index = np.flatnonzero(mask)
    raw = {
        "f": plan.f[mask],
        "r": plan.r[mask],
        "b": plan.b[mask],
        "L": plan.L[mask],
        "K": plan.K[mask],
        "navg": plan.navg[mask],
        "O": plan.O[mask],
        "D": [plan.D[int(i)] for i in index],
        "nf": int(index.size),
    }
    return SpectralPlan.from_dict(
        raw,
        fs=plan.fs,
        N=plan.N,
        olap=plan.olap,
        bmin=plan.bmin,
        Lmin=plan.Lmin,
        Jdes=plan.Jdes,
        Kdes=plan.Kdes,
        order=plan.order,
        scheduler=plan.scheduler,
        window=plan.window,
        missing=plan.missing,
        psll=plan.psll,
        band=band,
    )


def _tap_inners(
    tap_a: np.ndarray, tap_b: np.ndarray, lag: int
) -> tuple[complex, complex]:
    """Hermitian and transpose inner products of two taps at integer lag.

    ``lag`` is ``start_b - start_a``. The overlap is the samples that both
    segments contain. The Hermitian product is ``sum conj(a) b``. The
    transpose product is ``sum a b``.
    """
    length_a = int(tap_a.shape[0])
    length_b = int(tap_b.shape[0])
    n0 = max(lag, 0)
    n1 = min(lag + length_b, length_a)
    if n1 <= n0:
        return 0.0j, 0.0j
    slice_a = tap_a[n0:n1]
    slice_b = tap_b[n0 - lag : n1 - lag]
    herm = complex(np.vdot(slice_a, slice_b))
    trans = complex(np.dot(slice_a, slice_b))
    return herm, trans


def _moment_from_inners(herm: complex, trans: complex) -> float:
    return abs(herm) ** 2 + abs(trans) ** 2


def _same_row_moment_sum(tap: np.ndarray, starts: np.ndarray) -> float:
    """Same-bin moment sum by offset over sorted starts.

    For offset ``m = 1, 2, ...`` the separations ``starts[m:] - starts[:-m]``
    are formed in one vector. Offsets stop when no remaining pair overlaps.
    Each distinct lag is evaluated once. The walk stores ``O(K)``
    separations per offset, not a ``K`` by ``K`` table.
    """
    ordered = np.sort(np.asarray(starts, dtype=np.int64))
    k_seg = int(ordered.shape[0])
    length = int(tap.shape[0])
    herm0, trans0 = _tap_inners(tap, tap, 0)
    total = float(k_seg) * _moment_from_inners(herm0, trans0)
    if k_seg < 2:
        return total
    moment_at_lag: dict[int, float] = {0: _moment_from_inners(herm0, trans0)}
    for offset in range(1, k_seg):
        delta = ordered[offset:] - ordered[:-offset]
        near = delta[delta < length]
        if near.size == 0:
            break
        lags, counts = np.unique(near, return_counts=True)
        for lag, count in zip(lags.tolist(), counts.tolist()):
            lag_i = int(lag)
            moment = moment_at_lag.get(lag_i)
            if moment is None:
                herm, trans = _tap_inners(tap, tap, lag_i)
                moment = _moment_from_inners(herm, trans)
                moment_at_lag[lag_i] = moment
            total += 2.0 * float(count) * moment
    return total


def _cross_lag_counts(
    starts_a: np.ndarray,
    length_a: int,
    starts_b: np.ndarray,
    length_b: int,
) -> dict[int, int]:
    """Counts of overlapping lags ``start_b - start_a``.

    Starts are sorted. Each start of ``starts_a`` searches the overlapping
    slice of ``starts_b`` and updates a lag counter. The map holds one
    entry per distinct lag, not one entry per start pair.
    """
    ordered_a = np.sort(np.asarray(starts_a, dtype=np.int64))
    ordered_b = np.sort(np.asarray(starts_b, dtype=np.int64))
    counts: dict[int, int] = {}
    for start_a in ordered_a.tolist():
        lo = int(np.searchsorted(ordered_b, start_a - length_b, side="right"))
        hi = int(np.searchsorted(ordered_b, start_a + length_a, side="left"))
        if hi <= lo:
            continue
        lags = ordered_b[lo:hi] - int(start_a)
        unique, local = np.unique(lags, return_counts=True)
        for lag, count in zip(unique.tolist(), local.tolist()):
            lag_i = int(lag)
            counts[lag_i] = counts.get(lag_i, 0) + int(count)
    return counts


def _cross_moment_sum(
    tap_a: np.ndarray,
    starts_a: np.ndarray,
    tap_b: np.ndarray,
    starts_b: np.ndarray,
) -> float:
    """Sum of ``|aᴴ b|**2 + |aᵀ b|**2`` over every start pair of two bins.

    Non-overlapping pairs contribute 0. Distinct overlapping lags are
    evaluated once and multiplied by the lag count.
    """
    counts = _cross_lag_counts(
        starts_a, int(tap_a.shape[0]), starts_b, int(tap_b.shape[0])
    )
    total = 0.0
    for lag, count in counts.items():
        herm, trans = _tap_inners(tap_a, tap_b, int(lag))
        total += float(count) * _moment_from_inners(herm, trans)
    return total


def _delay_gain(tap: np.ndarray, delay_samples: int) -> float:
    """``|E C| / E U`` for ``y[n] = x[n - delay]`` and real white noise.

    ``C`` is the mean segment product ``X * conj(Y)``. ``U`` is the mean
    segment power of the same channel. The inner product uses the analysis
    tap, so a polynomial detrend is included. A delay of 0 returns 1. A
    delay of ``L`` samples or more returns 0.
    """
    length = int(tap.shape[0])
    power = float(np.vdot(tap, tap).real)
    if delay_samples <= 0:
        return 1.0
    if delay_samples >= length or power <= 0.0:
        return 0.0
    inner = complex(np.dot(tap[:-delay_samples], np.conj(tap[delay_samples:])))
    return float(abs(inner) / power)


class _PlanRowQuantiles(NamedTuple):
    """Plan-law gain, moment degrees of freedom, and measured-mean quantiles.

    Attributes
    ----------
    g : float
        Expected measured white level divided by the interior one-sided
        white level, ``||a||**2 / S2``.
    nu_star : float
        Moment degrees of freedom ``g**2 / sum(lambda_i**2)``.
    q_low, q_high : float
        Equal-tailed quantiles of ``Gxx / mu``, where ``mu`` is the
        expected measured one-sided density.
    exact : bool
        True when ``q_low`` and ``q_high`` come from the weighted
        chi-square law, False when they come from ``nu*``.
    """

    g: float
    nu_star: float
    q_low: float
    q_high: float
    exact: bool


def _plan_half_width(window_name: str, psll: float | None) -> float | None:
    """First-null half-width in bins, or None when the window is unsupported."""
    from speckit.utils import window_half_width

    return window_half_width(window_name, psll=psll)


def _exact_law_selected(k_seg: int, nu: float, nu_star: float) -> bool:
    """Select the exact weighted chi-square law over the ``nu*`` chi-square.

    The Gram matrix of the placed real and imaginary taps has size
    ``2 K``. Routine plan use builds that matrix only when ``K`` is at
    most 256. Inside that limit the exact law is used when ``K`` is at
    most 4, or when ``nu*`` and the overlap ``nu`` differ by more than
    2 percent of ``nu``. The first B-plan row has ``f = 0.048828`` Hz,
    one segment, and ``nu* = 1.50``, and the ``nu*`` coverage gate fails
    there. The Nyquist rows have ``nu*`` well below ``nu``. Interior rows
    with ``nu*`` close to ``nu`` keep the cheaper chi-square.
    """
    if k_seg < 1 or k_seg > _EXACT_MAX_SEGMENTS:
        return False
    if k_seg <= _EXACT_SMALL_K:
        return True
    return bool(nu > 0.0 and abs(nu_star - nu) > _EXACT_NU_RTOL * nu)


def _satterthwaite_quantiles(nu_star: float, conf: float) -> tuple[float, float]:
    """Equal-tailed quantiles of ``chi2(nu*) / nu*``, mean 1."""
    alpha = 1.0 - float(conf)
    q_low = float(chi2.ppf(0.5 * alpha, nu_star) / nu_star)
    q_high = float(chi2.ppf(1.0 - 0.5 * alpha, nu_star) / nu_star)
    return q_low, q_high


def _placed_tap_eigenvalues(
    tap: np.ndarray, starts: np.ndarray, s2: float
) -> np.ndarray:
    """Eigenvalues ``lambda = eig(A A^T) / (K S2)`` of the placed taps.

    ``A`` stacks the real and imaginary parts of each placed tap. The
    Gram matrix is ``2 K`` by ``2 K`` and is filled from overlap inner
    products. The record length ``N`` is not allocated.
    """
    ordered = np.asarray(starts, dtype=np.int64)
    k_seg = int(ordered.shape[0])
    length = int(tap.shape[0])
    real = np.ascontiguousarray(tap.real, dtype=np.float64)
    imag = np.ascontiguousarray(tap.imag, dtype=np.float64)
    dim = 2 * k_seg
    gram = np.zeros((dim, dim), dtype=np.float64)
    for i in range(k_seg):
        start_i = int(ordered[i])
        for j in range(i, k_seg):
            start_j = int(ordered[j])
            lag = start_j - start_i
            n0 = max(lag, 0)
            n1 = min(lag + length, length)
            if n1 <= n0:
                continue
            real_i = real[n0:n1]
            imag_i = imag[n0:n1]
            real_j = real[n0 - lag : n1 - lag]
            imag_j = imag[n0 - lag : n1 - lag]
            rr = float(np.dot(real_i, real_j))
            ri = float(np.dot(real_i, imag_j))
            ir = float(np.dot(imag_i, real_j))
            ii = float(np.dot(imag_i, imag_j))
            gram[2 * i, 2 * j] = rr
            gram[2 * i, 2 * j + 1] = ri
            gram[2 * i + 1, 2 * j] = ir
            gram[2 * i + 1, 2 * j + 1] = ii
            if i != j:
                gram[2 * j, 2 * i] = rr
                gram[2 * j, 2 * i + 1] = ir
                gram[2 * j + 1, 2 * i] = ri
                gram[2 * j + 1, 2 * i + 1] = ii
    scale = float(k_seg) * float(s2)
    evals = np.linalg.eigvalsh(gram) / scale
    return np.clip(evals, 0.0, None)


def _positive_weights(weights: np.ndarray) -> np.ndarray:
    """Positive eigenvalues kept for the weighted chi-square law."""
    lam = np.abs(np.asarray(weights, dtype=np.float64))
    if lam.size == 0:
        return lam
    scale = float(np.max(lam))
    return lam[lam > _EIGENVALUE_ATOL * max(scale, 1.0)]


def _weights_equal(lam: np.ndarray) -> bool:
    """True when every kept weight agrees to 1e-12 relative."""
    if lam.size <= 1:
        return True
    return bool(np.allclose(lam, lam[0], rtol=1e-12, atol=0.0))


def _gauss_legendre(order: int) -> tuple[np.ndarray, np.ndarray]:
    """Cached Gauss-Legendre nodes and weights on ``[-1, 1]``."""
    cached = _GAUSS_CACHE.get(order)
    if cached is None:
        nodes, weights = roots_legendre(order)
        cached = (
            np.asarray(nodes, dtype=np.float64),
            np.asarray(weights, dtype=np.float64),
        )
        _GAUSS_CACHE[order] = cached
    return cached


def _rank2_cdf_once(x: float, lam: np.ndarray, order: int) -> float:
    """Rank-2 CDF from one Gauss-Legendre angular integral.

    ``Q = lambda_1 Z_1**2 + lambda_2 Z_2**2`` with independent standard
    normals. In polar coordinates the chi-square radius integrates out:

    ``P(Q <= x) = (2 / pi) * integral_0^{pi/2} (1 - exp(-x / (2 w(theta)))) d theta``

    with ``w(theta) = lambda_1 cos(theta)**2 + lambda_2 sin(theta)**2``.
    """
    if x <= 0.0:
        return 0.0
    nodes, weights = _gauss_legendre(order)
    theta = 0.25 * np.pi * (nodes + 1.0)
    scale = lam[0] * np.cos(theta) ** 2 + lam[1] * np.sin(theta) ** 2
    integrand = 1.0 - np.exp(-0.5 * float(x) / scale)
    integral = 0.25 * np.pi * float(np.dot(weights, integrand))
    return float(np.clip((2.0 / np.pi) * integral, 0.0, 1.0))


def _rank2_cdf(x: float, lam: np.ndarray) -> float:
    """Rank-2 CDF with Gauss order doubled until the value converges."""
    order = 32
    previous = _rank2_cdf_once(x, lam, order)
    while order < 2048:
        order *= 2
        current = _rank2_cdf_once(x, lam, order)
        if abs(current - previous) <= _RANK2_CDF_TOL:
            return current
        previous = current
    raise ValueError("Rank-2 angular integral did not converge.")


def _imhof_upper_limit(lam: np.ndarray) -> float:
    """Upper Imhof limit where ``1 / (U rho(U))`` is below ``pi * 1e-10``."""
    target = np.pi * _IMHOF_EPS
    upper = 1.0
    for _ in range(80):
        lu = lam * upper
        log_rho = 0.25 * float(np.sum(np.log1p(lu * lu)))
        if log_rho + np.log(upper) >= -np.log(target):
            return upper
        upper *= 2.0
    return upper


def _imhof_integrand(
    grid: np.ndarray, x: float, lam: np.ndarray, gain: float
) -> np.ndarray:
    """Imhof integrand on a positive grid, including the ``u = 0`` limit."""
    values = np.empty(grid.size, dtype=np.float64)
    start = 0
    if grid[0] == 0.0:
        values[0] = 0.5 * (gain - float(x))
        start = 1
    if start < grid.size:
        lu = grid[start:, None] * lam[None, :]
        theta = 0.5 * np.sum(np.arctan(lu), axis=1) - 0.5 * float(x) * grid[start:]
        log_rho = 0.25 * np.sum(np.log1p(lu * lu), axis=1)
        rho = np.exp(np.minimum(log_rho, 80.0))
        values[start:] = np.sin(theta) / (grid[start:] * rho)
    return values


def _imhof_integrate(x: float, lam: np.ndarray, step: float) -> float:
    """Composite Simpson rule of the Imhof integrand in panels of 4096 points."""
    gain = float(np.sum(lam))
    upper = _imhof_upper_limit(lam)
    npts = max(2, int(np.ceil(upper / step)))
    if npts % 2:
        npts += 1
    step = upper / float(npts)
    integral = 0.0
    previous_u = 0.0
    previous_f = 0.5 * (gain - float(x))
    done = 0
    panel = _IMHOF_PANEL if _IMHOF_PANEL % 2 == 0 else _IMHOF_PANEL + 1
    while done < npts:
        take = min(panel, npts - done)
        if take % 2:
            take -= 1
        if take <= 0:
            take = npts - done
        grid = previous_u + step * np.arange(1, take + 1, dtype=np.float64)
        values = _imhof_integrand(grid, x, lam, gain)
        block = np.empty(take + 1, dtype=np.float64)
        block[0] = previous_f
        block[1:] = values
        integral += (step / 3.0) * (
            block[0]
            + block[-1]
            + 4.0 * float(np.sum(block[1:-1:2]))
            + 2.0 * float(np.sum(block[2:-1:2]))
        )
        previous_u = float(grid[-1])
        previous_f = float(values[-1])
        done += take
    cdf = 0.5 - integral / np.pi
    return float(np.clip(cdf, 0.0, 1.0))


def _imhof_cdf(x: float, weights: np.ndarray) -> float:
    """Imhof CDF of ``sum lambda_i chi2_1`` at ``x``, without random draws.

    Rank 1 and rank 2 are handled by the dispatcher. This routine is the
    Imhof integral for three or more positive weights. The integrand is
    ``sin(theta(u)) / (u rho(u))``. Panels hold at most 4096 nodes. The
    step is halved until successive CDF values differ by at most
    ``1e-10``.
    """
    lam = _positive_weights(weights)
    if lam.size == 0:
        return 1.0 if x >= 0.0 else 0.0
    gain = float(np.sum(lam))
    freq = 0.5 * max(abs(float(x)), 0.25 * gain, 1e-8)
    step = min(0.05, (2.0 * np.pi / freq) / 32.0)
    previous = _imhof_integrate(x, lam, step)
    for _ in range(8):
        step *= 0.5
        current = _imhof_integrate(x, lam, step)
        if abs(current - previous) <= _IMHOF_CDF_TOL:
            return current
        previous = current
    raise ValueError("Imhof CDF did not converge.")


def _weighted_chi2_cdf(x: float, weights: np.ndarray) -> float:
    """CDF of ``sum lambda_i chi2_1`` by rank, with no random draws.

    Rank 1 is a scaled chi-square with one degree of freedom. Rank 2 is
    the angular integral. Three or more weights use the Imhof integral.
    Equal weights of any rank reduce to one chi-square.
    """
    lam = _positive_weights(weights)
    if lam.size == 0:
        return 1.0 if x >= 0.0 else 0.0
    if lam.size == 1:
        if x <= 0.0:
            return 0.0
        return float(chi2.cdf(float(x) / float(lam[0]), 1))
    if _weights_equal(lam):
        if x <= 0.0:
            return 0.0
        return float(chi2.cdf(float(x) / float(lam[0]), int(lam.size)))
    if lam.size == 2:
        return _rank2_cdf(x, lam)
    return _imhof_cdf(x, lam)


def _imhof_quantile(probability: float, weights: np.ndarray) -> float:
    """Invert the weighted chi-square CDF by bisection. No random draws."""
    return _weighted_chi2_quantile(probability, weights)


def _weighted_chi2_quantile(probability: float, weights: np.ndarray) -> float:
    """Quantile of ``sum lambda_i chi2_1``. Rank 1 and 2 use closed forms."""
    lam = _positive_weights(weights)
    if probability <= 0.0:
        return 0.0
    if probability >= 1.0:
        return np.inf
    if lam.size == 0:
        return 0.0
    if lam.size == 1:
        return float(lam[0] * chi2.ppf(probability, 1))
    if _weights_equal(lam):
        return float(lam[0] * chi2.ppf(probability, int(lam.size)))
    gain = float(np.sum(lam))
    lo = 0.0
    hi = max(1e-12, gain)
    for _ in range(40):
        if _weighted_chi2_cdf(hi, lam) >= probability:
            break
        hi *= 2.0
    else:
        raise ValueError("Weighted chi-square quantile bracket failed.")

    def objective(value: float) -> float:
        return _weighted_chi2_cdf(value, lam) - float(probability)

    return float(brentq(objective, lo, hi, xtol=1e-12, rtol=1e-12))


def _row_plan_quantiles(
    window: np.ndarray,
    fs: float,
    f: float,
    order: int,
    starts: np.ndarray,
    conf: float,
    *,
    exact: bool | None = None,
) -> _PlanRowQuantiles:
    """Gain, ``nu*``, and measured-mean quantiles of one plan row.

    The window samples, frequency, detrend order, and integer starts fix
    the analysis tap. White Gaussian noise of sample variance 1 then
    gives ``Gxx / G0`` the law ``sum lambda_i chi2_1``. The mean of that
    law is ``g``. The measured mean is ``mu = g G0``, so the returned
    quantiles are those of ``Gxx / mu``.

    Parameters
    ----------
    window : (L,) ndarray
        Window samples at the segment length of this row.
    fs : float
        Sampling frequency in Hz.
    f : float
        Bin frequency in Hz.
    order : int
        Detrend order, one of ``-1``, ``0``, ``1``, ``2``.
    starts : (K,) ndarray
        Integer segment starts.
    conf : float
        Confidence level in ``(0, 1)``.
    exact : bool or None, optional
        ``True`` forces inversion of the exact law. ``False`` forces the
        ``nu*`` chi-square. ``None`` applies ``_exact_law_selected``.
        Defaults to None.

    Returns
    -------
    _PlanRowQuantiles
        ``g``, ``nu*``, equal-tailed ``q_low`` and ``q_high`` of
        ``Gxx / mu``, and whether the exact law was inverted.

    Raises
    ------
    TypeError
        If ``exact`` is not a bool or None.
    ValueError
        If ``conf`` is outside ``(0, 1)``, the window energy is not
        positive, the tap is degenerate, or ``nu*`` is not positive.
    """
    if exact is not None and not isinstance(exact, bool):
        raise TypeError(f"exact must be a bool or None, got {type(exact).__name__}.")
    if not np.isfinite(conf) or not (0.0 < float(conf) < 1.0):
        raise ValueError(f"conf must be in (0, 1), got {conf!r}.")

    samples = np.ascontiguousarray(window, dtype=np.float64)
    starts_i = np.asarray(starts, dtype=np.int64)
    k_seg = int(starts_i.shape[0])
    if k_seg < 1:
        raise ValueError("starts must contain at least one segment.")
    s2 = float(np.dot(samples, samples))
    if s2 <= 0.0:
        raise ValueError("Window energy S2 must be positive.")

    response = BinResponse(samples, float(fs), float(f), order=int(order))
    tap = np.ascontiguousarray(response._tap, dtype=np.complex128)
    power = float(np.vdot(tap, tap).real)
    if power <= 0.0:
        raise ValueError(f"Analysis tap is degenerate at f={float(f):g} Hz.")
    gain = power / s2
    moment = _same_row_moment_sum(tap, starts_i)
    if moment <= 0.0:
        raise ValueError(f"Plan moment is degenerate at f={float(f):g} Hz.")
    relative_std = float(np.sqrt(moment) / (k_seg * power))
    nu_star = float(2.0 / (relative_std * relative_std))
    if not np.isfinite(nu_star) or nu_star <= 0.0:
        raise ValueError(f"nu* must be positive at f={float(f):g} Hz.")

    nu = float(_overlap_dof(samples, starts_i))
    use_exact = (
        bool(exact) if exact is not None else _exact_law_selected(k_seg, nu, nu_star)
    )
    if use_exact:
        weights = _placed_tap_eigenvalues(tap, starts_i, s2)
        alpha = 1.0 - float(conf)
        q_low = _weighted_chi2_quantile(0.5 * alpha, weights) / gain
        q_high = _weighted_chi2_quantile(1.0 - 0.5 * alpha, weights) / gain
        return _PlanRowQuantiles(gain, nu_star, q_low, q_high, True)

    q_low, q_high = _satterthwaite_quantiles(nu_star, float(conf))
    return _PlanRowQuantiles(gain, nu_star, q_low, q_high, False)


@dataclass(frozen=True)
class PlanDiagnostics:
    """Frequency-by-frequency diagnostics of one spectral plan.

    Arrays follow the rows of ``plan``. Densities are one-sided.
    ``relative_psd_std`` is relative to the expected measured white level
    after the detrend, not to the input white level.

    Parameters
    ----------
    plan : SpectralPlan
        Plan rows that the arrays describe. A diagnostic band subsets this
        plan.
    nu : (nf,) ndarray
        Overlap degrees of freedom from ``_overlap_dof`` on the raw window
        and the actual starts.
    enbw : (nf,) ndarray
        Effective noise bandwidth of the analysis tap, in Hz.
    window_enbw : (nf,) ndarray
        Raw-window ENBW ``fs * S2 / S1**2``, in Hz.
    white_gain : (nf,) ndarray
        Expected measured white level divided by the interior one-sided
        white level, ``||a||**2 / S2``.
    relative_psd_std : (nf,) ndarray
        Exact relative standard deviation of the one-sided PSD for real
        Gaussian white noise, ``sqrt(Var(Gxx) / mu**2)``.
    delay_gain : (nf,) ndarray or None
        ``|E C| / E U`` at the requested lag, or None when no lag was
        requested.
    adjacent_correlation : (nf-1,) ndarray or None
        Correlation of neighboring PSD estimates for real Gaussian white
        noise, or None when neighboring covariance was not requested.
    work : int
        Sum of ``K * L`` over the reported rows.
    nominal_relative_psd_std : (nf,) ndarray
        ``sqrt(2 / nu)``, the overlap-model relative standard deviation
        that ignores the second covariance term and the detrend.
    near_dc : (nf,) ndarray
        True when the bin frequency is at most one effective ENBW from
        0 Hz.
    near_nyquist : (nf,) ndarray
        True when the bin frequency is at most one effective ENBW from
        ``fs / 2``.
    window_half_width : float or None
        Limiting first-null half-width of the plan window, in bins.
        None when the window name is unsupported.
    below_half_width : (nf,) ndarray or None
        True when the fractional bin ``b`` is strictly below
        ``window_half_width``. None when the half-width is None.
    """

    plan: SpectralPlan
    nu: np.ndarray
    enbw: np.ndarray
    window_enbw: np.ndarray
    white_gain: np.ndarray
    relative_psd_std: np.ndarray
    delay_gain: np.ndarray | None
    adjacent_correlation: np.ndarray | None
    work: int
    nominal_relative_psd_std: np.ndarray
    near_dc: np.ndarray
    near_nyquist: np.ndarray
    window_half_width: float | None
    below_half_width: np.ndarray | None

    def report(self) -> dict[str, Any]:
        """Adjacent covariance in units of the squared white level.

        ``adjacent_covariance[j]`` is ``Cov(Gxx[j], Gxx[j+1]) / G0**2``
        for real Gaussian white noise. ``G0`` is the interior one-sided
        white level. The value is recovered from the stored correlation,
        white gain, and relative standard deviation:

        ``corr * (std_j * gain_j) * (std_{j+1} * gain_{j+1})``.

        Returns
        -------
        dict
            ``nf``, ``work``, and ``adjacent_covariance``. The covariance
            array is None when neighboring correlation was not requested.
        """
        covariance: np.ndarray | None
        if self.adjacent_correlation is None:
            covariance = None
        else:
            scale = np.asarray(self.relative_psd_std) * np.asarray(self.white_gain)
            covariance = _readonly(
                np.asarray(self.adjacent_correlation) * scale[:-1] * scale[1:],
                np.float64,
            )
        return {
            "nf": int(self.plan.f.shape[0]),
            "work": int(self.work),
            "adjacent_covariance": covariance,
        }


def diagnose_plan(
    analyzer: SpectrumAnalyzer,
    *,
    band: tuple[float, float] | None = None,
    max_delay: float | None = None,
    adjacent: bool = False,
) -> PlanDiagnostics:
    """Calculate plan diagnostics from windows, taps, and segment starts.

    The time-series samples are unused. Each row uses the analyzer window
    at that segment length, the analyzer detrend order, and the integer
    starts stored on the plan. ``nu`` matches ``SpectrumAnalyzer.compute``.

    Parameters
    ----------
    analyzer : SpectrumAnalyzer
        Analyzer whose cached plan, window, and detrend order are diagnosed.
    band : tuple of float, optional
        Inclusive frequency limits ``(f_min, f_max)`` in Hz. Defaults to
        None, which keeps every row of the analyzer plan. A band already
        stored on the analyzer is applied first.
    max_delay : float, optional
        Lag in seconds at which to report the delayed-readout gain.
        Defaults to None, which leaves ``delay_gain`` unset. The lag must
        be an integer number of samples.
    adjacent : bool, optional
        If True, compute the white-noise correlation of each neighboring
        pair of reported frequencies. Defaults to False.

    Returns
    -------
    PlanDiagnostics
        Frozen report. ``delay_gain`` is None when ``max_delay`` is None.
        ``adjacent_correlation`` is None when ``adjacent`` is False.
        ``window_half_width`` is the first-null half-width in bins, or
        None for an unsupported window. ``below_half_width`` marks rows
        with ``b`` strictly below that width.

    Raises
    ------
    TypeError
        If ``analyzer`` is not a ``SpectrumAnalyzer``, ``adjacent`` is
        not a bool, or ``band`` is not a pair of values.
    ValueError
        If ``band`` is invalid or empty, ``max_delay`` is negative,
        non-finite, or a fractional number of samples, a window is
        non-finite or has non-positive energy, or a tap has vanishing
        coherent gain.

    Notes
    -----
    One-sided white level in the interior of the band is ``G0``. After the
    detrend the expected measured density is ``mu = G0 * ||a||**2 / S2``.
    ``white_gain`` is that ratio.

    For real Gaussian white noise the covariance of two segment powers,
    divided by the squared sample variance, is ``|aᴴ b|**2 + |aᵀ b|**2``
    with both taps placed at their starts. The relative variance of the
    averaged PSD is that sum over all start pairs, divided by
    ``K**2 * ||a||**4``. The second term is retained at both ends of the
    band. This is not an interval and not a colored-noise variance.

    ``delay_gain`` is the magnitude of the expected cross-spectrum divided
    by the expected same-channel power at the specified lag. It is not the
    worst gain on ``[0, max_delay]``. The delayed samples are assumed to
    exist, as in the window-autocorrelation formula.

    Neighboring correlation uses the same pair covariance, including
    unequal segment lengths.

    ``window_half_width`` is the limiting first-null half-width of the
    plan window, in bins. A row with fractional bin ``b`` below that
    width has a main lobe that reaches 0 Hz. The scheduler ``bmin`` is
    unchanged.

    Cost: each row builds a tap of length ``L`` and walks overlapping
    start lags. Same-row lags use vectorized offsets over the sorted
    starts and stop when no pair still overlaps. Each distinct lag costs
    ``O(L)``. Neighboring pairs count lags without storing every start
    pair. Only the current tap, and the previous tap when ``adjacent`` is
    True, are kept. Only the last resolved window is kept. The routine
    usage does not allocate an ``N`` by ``N`` or ``K`` by ``K`` matrix.
    ``work`` is ``sum(K L)`` and does not include this diagnostic
    arithmetic.
    """
    if not isinstance(analyzer, SpectrumAnalyzer):
        raise TypeError(
            f"analyzer must be a SpectrumAnalyzer, got {type(analyzer).__name__}."
        )
    if not isinstance(adjacent, bool):
        raise TypeError(f"adjacent must be a bool, got {type(adjacent).__name__}.")

    parsed_band = _parse_band(band)
    delay_samples: int | None
    if max_delay is None:
        delay_samples = None
    else:
        delay_samples = _integer_delay_samples(float(max_delay), float(analyzer.fs))

    plan = analyzer.spectral_plan()
    if parsed_band is not None:
        fmin, fmax = parsed_band
        mask = (plan.f >= fmin) & (plan.f <= fmax)
        plan = _plan_from_mask(plan, mask, parsed_band)

    nf = int(plan.f.shape[0])
    order = int(plan.order)
    fs = float(plan.fs)
    nyquist = 0.5 * fs

    nu = np.empty(nf, dtype=np.float64)
    enbw = np.empty(nf, dtype=np.float64)
    window_enbw = np.empty(nf, dtype=np.float64)
    white_gain = np.empty(nf, dtype=np.float64)
    relative_psd_std = np.empty(nf, dtype=np.float64)
    delay_gain = None if delay_samples is None else np.empty(nf, dtype=np.float64)
    nominal = np.empty(nf, dtype=np.float64)
    near_dc = np.empty(nf, dtype=bool)
    near_nyquist = np.empty(nf, dtype=bool)
    moment_sums = np.empty(nf, dtype=np.float64)
    work = 0
    last_length: int | None = None
    last_window = None
    last_s1 = 0.0
    last_s2 = 0.0
    prev_tap: np.ndarray | None = None
    prev_starts: np.ndarray | None = None
    adjacent_correlation: np.ndarray | None
    if adjacent and nf >= 2:
        adjacent_correlation = np.empty(nf - 1, dtype=np.float64)
    elif adjacent:
        adjacent_correlation = np.zeros(0, dtype=np.float64)
    else:
        adjacent_correlation = None

    for i in range(nf):
        length = int(plan.L[i])
        starts = np.asarray(plan.D[i], dtype=np.int64)
        if last_length != length:
            window, s1, s2 = analyzer._window_powers(length)
            last_length = length
            last_window = window
            last_s1 = s1
            last_s2 = s2
        else:
            window, s1, s2 = last_window, last_s1, last_s2
        if window is None or not np.all(np.isfinite(window)):
            raise ValueError(f"Window samples must be finite at L={length}.")
        if s2 <= 0.0:
            raise ValueError(f"Window energy S2 must be positive at L={length}.")
        if s1 == 0.0:
            raise ValueError(f"Window sum S1 must be nonzero at L={length}.")

        freq = float(plan.f[i])
        response = BinResponse(window, fs, freq, order=order)
        tap = np.ascontiguousarray(response._tap, dtype=np.complex128)
        power = float(np.vdot(tap, tap).real)
        gain = response.coherent_gain
        if power <= 0.0 or abs(gain) == 0.0:
            raise ValueError(
                f"Analysis tap is degenerate at f={freq:g} Hz, L={length}."
            )

        k_seg = int(starts.shape[0])
        work += k_seg * length
        nu[i] = float(_overlap_dof(window, starts))
        enbw[i] = float(response.enbw)
        window_enbw[i] = float(response.window_enbw)
        white_gain[i] = power / s2
        moment = _same_row_moment_sum(tap, starts)
        moment_sums[i] = moment
        relative_psd_std[i] = float(np.sqrt(moment) / (k_seg * power))
        if delay_gain is not None and delay_samples is not None:
            delay_gain[i] = _delay_gain(tap, delay_samples)
        if nu[i] > 0.0:
            nominal[i] = float(np.sqrt(2.0 / nu[i]))
        else:
            nominal[i] = np.inf
        near_dc[i] = freq <= enbw[i]
        near_nyquist[i] = (nyquist - freq) <= enbw[i]

        if adjacent_correlation is not None and i > 0:
            assert prev_tap is not None and prev_starts is not None
            cross = _cross_moment_sum(prev_tap, prev_starts, tap, starts)
            denom = float(np.sqrt(moment_sums[i - 1] * moment_sums[i]))
            if denom <= 0.0:
                raise ValueError(
                    f"Neighboring covariance is degenerate at bins {i - 1} and {i}."
                )
            adjacent_correlation[i - 1] = cross / denom
        if adjacent:
            prev_tap = tap
            prev_starts = starts

    if adjacent_correlation is not None:
        adjacent_correlation = _readonly(adjacent_correlation, np.float64)

    delay_out = None if delay_gain is None else _readonly(delay_gain, np.float64)
    half_width = _plan_half_width(str(plan.window), plan.psll)
    below: np.ndarray | None
    if half_width is None:
        below = None
    else:
        below = _readonly(np.asarray(plan.b) < float(half_width), np.bool_)
    return PlanDiagnostics(
        plan=plan,
        nu=_readonly(nu, np.float64),
        enbw=_readonly(enbw, np.float64),
        window_enbw=_readonly(window_enbw, np.float64),
        white_gain=_readonly(white_gain, np.float64),
        relative_psd_std=_readonly(relative_psd_std, np.float64),
        delay_gain=delay_out,
        adjacent_correlation=adjacent_correlation,
        work=int(work),
        nominal_relative_psd_std=_readonly(nominal, np.float64),
        near_dc=_readonly(near_dc, np.bool_),
        near_nyquist=_readonly(near_nyquist, np.bool_),
        window_half_width=None if half_width is None else float(half_width),
        below_half_width=below,
    )
