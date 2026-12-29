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
"""Experimental pilot model for response-based measurement design.

``fit_pilot`` builds a preliminary continuum, line list, and, for two
channels, a delay and transfer sketch from one independent record. The
estimates use SciPy Welch, periodogram, CSD, and coherence routines. They
are not a second SpecKit scheduler and they are not a public API.

Densities on ``PilotModel.continuum`` are one-sided on ``[0, fs/2]``.
Line powers are one-sided integrated mean-square values, not densities.
A reported line is a heuristic candidate. The module does not attach a
p-value or a detection claim.

SciPy ``csd(x, y)`` returns ``conj(X) * Y``. SpecKit's ``Gxy`` is the
conjugate of that product. The pilot transfer is SciPy ``Pxy / Pxx``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from scipy.ndimage import median_filter
from scipy.signal import coherence, csd, periodogram, welch

_MIN_SAMPLES = 64
_TINY = np.finfo(np.float64).tiny


class PilotModel:
    """Preliminary spectral model estimated from one pilot record.

    Attributes
    ----------
    fs : float
        Sampling frequency in Hz.
    f : ndarray
        Welch frequencies in Hz on ``[0, fs/2]``.
    continuum : ndarray
        Positive one-sided continuum PSD on ``f``, in (input units)^2 / Hz.
        Line neighborhoods are replaced by a local continuum before the
        stored values are written.
    slope : ndarray
        Local log-log slope ``d log10(continuum) / d log10(f)`` on ``f``.
        The DC bin copies the first positive-frequency slope.
    curvature : ndarray
        Local log-log curvature, the derivative of ``slope`` with respect
        to ``log10(f)``. The DC bin copies the first positive-frequency
        curvature.
    line_frequencies : ndarray
        Candidate line frequencies in Hz. Empty when none pass the
        heuristic ratio.
    line_powers : ndarray
        One-sided integrated line power for each candidate, in
        (input units)^2. A sinusoid of amplitude ``A`` has power
        ``A^2 / 2``.
    stationarity_ratio : float
        Ratio of the largest to the smallest block variance, including
        zero-variance blocks. Values near 1 describe a steady level.
        The number is descriptive. A flat block with a live block
        yields ``inf``.
    warnings : tuple of str
        Human-readable limits, flags, and assumptions. The tuple is never
        a significance claim.
    n_channels : int
        1 or 2.
    sensitivity : float
        Median relative scatter of the block continua about ``continuum``.
    block_continua : ndarray
        Shape ``(n_blocks, n_freq)`` one-sided block PSDs on ``f``, with
        the same line exclusions as ``continuum``.
    perturbed_spectra : ndarray
        Same array as ``block_continua``. Each row is one block spectrum
        that a later design step can treat as a perturbation of the
        continuum.
    delay : float or None
        Relative delay in seconds for a two-channel pilot. Positive means
        the second channel is delayed relative to the first. ``None`` for
        one channel. ``nan`` when the pair is too incoherent to support a
        lag.
    coherence : ndarray or None
        Magnitude-squared coherence on ``f`` for two channels.
    transfer : ndarray or None
        Complex transfer ``H(f)`` from channel 0 to channel 1. SciPy
        ``csd(x, y)`` returns ``Pxy = conj(X) * Y``, and
        ``H = Pxy / Pxx``. A pure delay of channel 1 then has phase
        ``-2 π f delay``.
    """

    def __init__(
        self,
        *,
        fs: float,
        f: np.ndarray,
        continuum: np.ndarray,
        slope: np.ndarray,
        curvature: np.ndarray,
        line_frequencies: np.ndarray,
        line_powers: np.ndarray,
        stationarity_ratio: float,
        warnings: tuple[str, ...],
        n_channels: int,
        sensitivity: float,
        block_continua: np.ndarray,
        delay: float | None,
        coherence: np.ndarray | None,
        transfer: np.ndarray | None,
    ) -> None:
        self.fs = float(fs)
        self.f = np.asarray(f, dtype=np.float64)
        self.continuum = np.asarray(continuum, dtype=np.float64)
        self.slope = np.asarray(slope, dtype=np.float64)
        self.curvature = np.asarray(curvature, dtype=np.float64)
        self.line_frequencies = np.asarray(line_frequencies, dtype=np.float64)
        self.line_powers = np.asarray(line_powers, dtype=np.float64)
        self.stationarity_ratio = float(stationarity_ratio)
        self.warnings = tuple(warnings)
        self.n_channels = int(n_channels)
        self.sensitivity = float(sensitivity)
        self.block_continua = np.asarray(block_continua, dtype=np.float64)
        self.perturbed_spectra = self.block_continua
        self.delay = delay
        self.coherence = (
            None if coherence is None else np.asarray(coherence, dtype=np.float64)
        )
        self.transfer = (
            None if transfer is None else np.asarray(transfer, dtype=np.complex128)
        )

    def spectrum(self, freq: ArrayLike) -> float | np.ndarray:
        """Evaluate the positive continuum at ``|frequency|``.

        Parameters
        ----------
        freq : array-like
            Frequency or frequencies in Hz. The absolute value is used, so
            negative frequencies follow the real-spectrum evenness. The
            endpoints ``0`` and ``fs/2`` are accepted.

        Returns
        -------
        spectrum : float or ndarray
            Finite positive one-sided continuum PSD, in
            (input units)^2 / Hz. A scalar input returns a Python float.

        Raises
        ------
        ValueError
            If any frequency is non-finite, or if ``|freq|`` exceeds
            ``fs/2`` by more than a small floating-point margin.
        """
        values = np.asarray(freq, dtype=np.float64)
        scalar = values.ndim == 0
        flat = np.atleast_1d(values)
        if not np.all(np.isfinite(flat)):
            raise ValueError("spectrum frequencies must be finite.")
        magnitude = np.abs(flat)
        nyquist = 0.5 * self.fs
        limit = nyquist + 1e-9 * max(self.fs, 1.0)
        if np.any(magnitude > limit):
            raise ValueError(
                "spectrum frequencies must satisfy |f| <= fs/2, "
                f"got a value outside [0, {nyquist}]."
            )
        magnitude = np.minimum(magnitude, nyquist)
        evaluated = _interp_continuum(self.f, self.continuum, magnitude)
        if scalar:
            return float(evaluated[0])
        return evaluated.reshape(values.shape)


def fit_pilot(
    data: ArrayLike,
    fs: float,
    *,
    nperseg: int | None = None,
    noverlap: int | None = None,
    n_blocks: int = 8,
    line_ratio: float = 8.0,
    max_lines: int = 16,
    stationarity_threshold: float = 2.0,
    max_delay: float | None = None,
) -> PilotModel:
    """Fit an experimental pilot model from one independent record.

    The continuum is a Hann Welch density. Candidate lines come from a
    Hann periodogram compared with a running-median continuum. Block
    Welch spectra describe level changes and sensitivity. A two-channel
    record also yields a PHAT delay and a Welch transfer sketch.

    Parameters
    ----------
    data : array-like
        Finite real samples. A 1D array is one channel. A 2D array with
        shape ``(2, N)`` or ``(N, 2)`` is a pair, matching
        ``compute_spectrum``. A sequence of two 1D arrays is also a pair.
        The spectral model uses the first channel.
    fs : float
        Sampling frequency in Hz. Must be positive and finite.
    nperseg : int, optional
        Welch segment length. Defaults to ``min(256, N // 4)``, at least
        32, and at most ``N``.
    noverlap : int, optional
        Welch overlap in samples. Defaults to ``nperseg // 2``.
    n_blocks : int, optional
        Number of contiguous blocks used for the stationarity ratio and
        the perturbed spectra. Defaults to 8. The count is reduced when
        a block would be shorter than ``nperseg``.
    line_ratio : float, optional
        Periodogram-to-continuum ratio that marks a candidate peak.
        Defaults to 8. This is a heuristic threshold, not a significance
        level.
    max_lines : int, optional
        Maximum number of candidate lines to keep, strongest first.
        Defaults to 16.
    stationarity_threshold : float, optional
        ``stationarity_ratio`` above this value adds a nonstationarity
        warning. Defaults to 2. The comparison is descriptive.
    max_delay : float, optional
        Half-width of the delay search in seconds. Defaults to one
        quarter of the record duration. A value below ``1/fs`` searches
        only lag 0.

    Returns
    -------
    PilotModel
        Continuum, slope, curvature, candidate lines, stationarity
        ratio, warnings, and, for two channels, delay and transfer.

    Raises
    ------
    TypeError
        If ``data`` cannot be interpreted as one or two real series, or
        if a keyword has the wrong type.
    ValueError
        If ``fs`` is not positive and finite, if samples are non-finite
        or complex, if the record is shorter than 64 samples, if the
        first channel is constant, or if a keyword is outside its
        allowed range.

    Notes
    -----
    One-sided Welch densities follow SciPy: for a real unit-variance
    white series the continuum is near ``2 / fs``. Generator two-sided
    levels are a different convention.

    Samples are scaled by the RMS after mean removal before the FFTs,
    and the densities are restored, so a tiny strain series stays
    finite. A constant first channel is rejected.

    Line frequencies are parabolic interpolations of periodogram peaks.
    Line powers are time-domain least-squares sinusoid powers at those
    frequencies. Neither step is a calibrated detection. Block continua
    use the same line exclusions as the full-record continuum.

    ``spectrum(freq)`` interpolates the continuum in log-log coordinates
    for ``f > 0`` and returns the first positive-bin value at DC. The
    result is finite and positive on ``[0, fs/2]``.

    Two-channel delay assumes one dominant lag, linear coupling, and a
    search inside ``max_delay``. Positive delay means the second series
    is delayed. SciPy ``csd(x, y)`` is ``conj(X) * Y``, so the transfer
    is ``H = Pxy / Pxx``. Low coherence produces a warning and may set
    ``delay`` to ``nan``.

    The pilot does not choose a SpecKit plan and does not claim that a
    later analysis record is independent of this fit.
    """
    fs_value = _require_fs(fs)
    channels = _as_channels(data)
    n_channels, n_samples = channels.shape
    if n_samples < _MIN_SAMPLES:
        raise ValueError(
            f"pilot record must contain at least {_MIN_SAMPLES} samples, "
            f"got {n_samples}."
        )

    nperseg_value = _require_nperseg(nperseg, n_samples)
    noverlap_value = _require_noverlap(noverlap, nperseg_value)
    n_blocks_value = _require_n_blocks(n_blocks)
    line_ratio_value = _require_positive_float(line_ratio, "line_ratio")
    max_lines_value = _require_positive_int(max_lines, "max_lines")
    threshold_value = _require_positive_float(
        stationarity_threshold, "stationarity_threshold"
    )
    duration = n_samples / fs_value
    if max_delay is None:
        max_delay_value = 0.25 * duration
    else:
        max_delay_value = _require_positive_float(max_delay, "max_delay")
        if max_delay_value > 0.5 * duration:
            raise ValueError("max_delay must not exceed half the record duration.")

    warning_list = [
        (
            "Pilot estimates are experimental and descriptive; they are not "
            "significance claims."
        ),
        "The continuum and lines are estimated from this pilot record only.",
    ]

    primary = channels[0]
    scale = _rms_scale(primary)
    if scale <= 0.0:
        raise ValueError(
            "the first pilot channel is constant; a continuum is undefined."
        )
    scaled = primary / scale

    f, raw_psd = _welch_psd(scaled, fs_value, nperseg_value, noverlap_value)
    raw_psd = raw_psd * (scale * scale)

    line_freq, line_power, line_notes = _candidate_lines(
        scaled,
        fs_value,
        scale,
        line_ratio_value,
        max_lines_value,
    )
    warning_list.extend(line_notes)

    continuum = _line_excluded_continuum(f, raw_psd, line_freq, nperseg_value, fs_value)
    slope, curvature = _loglog_derivatives(f, continuum)

    block_continua, stationarity_ratio, n_blocks_used, flat_blocks = _block_products(
        channels,
        fs_value,
        nperseg_value,
        noverlap_value,
        n_blocks_value,
        f,
        scale,
        line_freq,
    )
    if n_blocks_used < n_blocks_value:
        warning_list.append(
            f"Only {n_blocks_used} stationarity blocks fit in the record."
        )
    if flat_blocks:
        warning_list.append(
            "At least one block has zero variance; the stationarity ratio "
            "includes that flat block. This flag is descriptive."
        )
    if stationarity_ratio > threshold_value:
        warning_list.append(
            "Block level ratio is "
            f"{stationarity_ratio:.4g}; the pilot may be nonstationary. "
            "This flag is descriptive and is not a hypothesis test."
        )

    sensitivity = _block_sensitivity(block_continua, continuum)

    delay = None
    coh = None
    transfer = None
    if n_channels == 2:
        delay, coh, transfer, pair_notes = _pair_structure(
            channels[0],
            channels[1],
            fs_value,
            nperseg_value,
            noverlap_value,
            f,
            max_delay_value,
        )
        warning_list.extend(pair_notes)

    return PilotModel(
        fs=fs_value,
        f=f,
        continuum=continuum,
        slope=slope,
        curvature=curvature,
        line_frequencies=line_freq,
        line_powers=line_power,
        stationarity_ratio=stationarity_ratio,
        warnings=tuple(warning_list),
        n_channels=n_channels,
        sensitivity=sensitivity,
        block_continua=block_continua,
        delay=delay,
        coherence=coh,
        transfer=transfer,
    )


def _require_fs(fs: Any) -> float:
    if isinstance(fs, (bool, np.bool_)) or not np.isscalar(fs):
        raise TypeError(f"fs must be a positive finite float, got {fs!r}.")
    try:
        value = float(fs)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"fs must be a positive finite float, got {fs!r}.") from exc
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError(f"fs must be a positive finite float, got {fs!r}.")
    return value


def _as_channels(data: ArrayLike) -> np.ndarray:
    if isinstance(data, (list, tuple)) and len(data) == 2:
        left = _as_series(data[0], "data[0]")
        right = _as_series(data[1], "data[1]")
        if left.size != right.size:
            raise ValueError("paired pilot channels must have the same length.")
        return np.vstack((left, right))

    array = np.asarray(data)
    if np.iscomplexobj(array):
        raise ValueError("pilot data must be real-valued.")
    if array.ndim == 1:
        return _as_series(array, "data")[np.newaxis, :]
    if array.ndim != 2:
        raise TypeError(
            "pilot data must be a 1D series, a pair of series, or a 2D "
            f"array with shape (2, N) or (N, 2); got ndim={array.ndim}."
        )
    if array.shape[0] == 2 and array.shape[1] != 2:
        rows = array
    elif array.shape[1] == 2 and array.shape[0] != 2:
        rows = array.T
    elif array.shape == (2, 2):
        rows = array
    else:
        raise TypeError(
            "two-channel pilot data must have shape (2, N) or (N, 2); "
            f"got {array.shape}."
        )
    first = _as_series(rows[0], "data[0]")
    second = _as_series(rows[1], "data[1]")
    return np.vstack((first, second))


def _as_series(data: ArrayLike, name: str) -> np.ndarray:
    array = np.asarray(data)
    if np.iscomplexobj(array):
        raise ValueError(f"{name} must be real-valued.")
    if array.ndim != 1:
        raise TypeError(f"{name} must be one-dimensional, got shape {array.shape}.")
    try:
        series = np.asarray(array, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain real numeric samples.") from exc
    if series.size == 0:
        raise ValueError(f"{name} must not be empty.")
    if not np.all(np.isfinite(series)):
        raise ValueError(f"{name} must contain only finite samples.")
    return np.ascontiguousarray(series)


def _require_nperseg(nperseg: int | None, n_samples: int) -> int:
    if nperseg is None:
        length = min(256, max(32, n_samples // 4))
        return int(min(length, n_samples))
    length = _require_positive_int(nperseg, "nperseg")
    if length < 16 or length > n_samples:
        raise ValueError(
            f"nperseg must be between 16 and the record length {n_samples}, "
            f"got {length}."
        )
    return length


def _require_noverlap(noverlap: int | None, nperseg: int) -> int:
    if noverlap is None:
        return nperseg // 2
    if isinstance(noverlap, (bool, np.bool_)) or not isinstance(
        noverlap, (int, np.integer)
    ):
        raise TypeError(f"noverlap must be an integer, got {noverlap!r}.")
    value = int(noverlap)
    if value < 0 or value >= nperseg:
        raise ValueError(f"noverlap must satisfy 0 <= noverlap < nperseg, got {value}.")
    return value


def _require_n_blocks(n_blocks: int) -> int:
    value = _require_positive_int(n_blocks, "n_blocks")
    if value < 2:
        raise ValueError(f"n_blocks must be at least 2, got {value}.")
    return value


def _require_positive_int(value: Any, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer, got {value!r}.")
    number = int(value)
    if number <= 0:
        raise ValueError(f"{name} must be positive, got {number}.")
    return number


def _require_positive_float(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not np.isscalar(value):
        raise TypeError(f"{name} must be a positive finite float, got {value!r}.")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(
            f"{name} must be a positive finite float, got {value!r}."
        ) from exc
    if not np.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be a positive finite float, got {value!r}.")
    return number


def _rms_scale(series: np.ndarray) -> float:
    """Return the RMS after mean removal, or 0 for a constant series."""
    centered = series - np.mean(series)
    rms = float(np.sqrt(np.mean(np.square(centered))))
    if np.isfinite(rms) and rms > 0.0:
        return rms
    return 0.0


def _welch_psd(
    series: np.ndarray, fs: float, nperseg: int, noverlap: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return a one-sided Hann Welch density of ``series``."""
    freq, psd = welch(
        series,
        fs=fs,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        detrend="constant",
        scaling="density",
        average="mean",
    )
    return np.asarray(freq, dtype=np.float64), np.asarray(psd, dtype=np.float64)


def _positive_floor(values: np.ndarray) -> np.ndarray:
    """Replace non-positive or non-finite entries by a positive floor."""
    finite = values[np.isfinite(values) & (values > 0.0)]
    floor = _TINY if finite.size == 0 else max(float(np.min(finite)) * 1e-12, _TINY)
    cleaned = np.array(values, dtype=np.float64, copy=True)
    cleaned[~np.isfinite(cleaned) | (cleaned <= 0.0)] = floor
    return cleaned


def _interp_continuum(
    freq: np.ndarray, continuum: np.ndarray, query: np.ndarray
) -> np.ndarray:
    """Interpolate a positive continuum in log-log coordinates.

    DC queries return the continuum at the first positive frequency.
    """
    positive = freq > 0.0
    src_f = freq[positive]
    src_s = continuum[positive]
    out = np.empty(query.shape, dtype=np.float64)
    dc = query <= 0.0
    out[dc] = src_s[0]
    interior = ~dc
    if np.any(interior):
        clipped = np.clip(query[interior], src_f[0], src_f[-1])
        out[interior] = np.exp(np.interp(np.log(clipped), np.log(src_f), np.log(src_s)))
    return _positive_floor(out)


def _smooth_continuum(continuum: np.ndarray) -> np.ndarray:
    """Median-smooth a positive continuum in log density over five bins."""
    if continuum.size < 5:
        return _positive_floor(continuum)
    smoothed = np.exp(median_filter(np.log(continuum), size=5, mode="nearest"))
    return _positive_floor(smoothed)


def _line_excluded_continuum(
    freq: np.ndarray,
    psd: np.ndarray,
    line_freq: np.ndarray,
    nperseg: int,
    fs: float,
) -> np.ndarray:
    """Replace line neighborhoods, then smooth, returning a positive continuum."""
    continuum = _continuum_without_lines(freq, psd, line_freq, nperseg, fs)
    return _smooth_continuum(_positive_floor(continuum))


def _loglog_derivatives(
    freq: np.ndarray, continuum: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return local log-log slope and curvature from quadratic fits.

    At each positive frequency the routine fits
    ``log10(S) = a + b x + c x^2`` with ``x = log10(f / f0)`` over about
    eleven bins. The slope is ``b`` and the curvature is ``2 c``.
    """
    slope = np.zeros(freq.shape, dtype=np.float64)
    curvature = np.zeros(freq.shape, dtype=np.float64)
    positive = np.flatnonzero(freq > 0.0)
    if positive.size < 3:
        return slope, curvature
    log_f = np.log10(freq[positive])
    log_s = np.log10(continuum[positive])
    half = 5
    slope_pos = np.empty(positive.size, dtype=np.float64)
    curv_pos = np.empty(positive.size, dtype=np.float64)
    for index in range(positive.size):
        left = max(0, index - half)
        right = min(positive.size, index + half + 1)
        if right - left < 3:
            left = max(0, index - 1)
            right = min(positive.size, index + 2)
        x = log_f[left:right] - log_f[index]
        coef = np.polyfit(x, log_s[left:right], 2)
        slope_pos[index] = coef[1]
        curv_pos[index] = 2.0 * coef[0]
    slope[positive] = slope_pos
    curvature[positive] = curv_pos
    slope[freq <= 0.0] = slope_pos[0]
    curvature[freq <= 0.0] = curv_pos[0]
    slope[~np.isfinite(slope)] = 0.0
    curvature[~np.isfinite(curvature)] = 0.0
    return slope, curvature


def _candidate_lines(
    scaled: np.ndarray,
    fs: float,
    scale: float,
    line_ratio: float,
    max_lines: int,
) -> tuple[np.ndarray, np.ndarray, list]:
    """Find heuristic line candidates from a Hann periodogram ratio.

    Peak frequencies use parabolic interpolation. Powers are one-sided
    least-squares sinusoid powers, restored by ``scale ** 2``.
    """
    notes: list[str] = []
    freq, psd = periodogram(
        scaled, fs=fs, window="hann", detrend="constant", scaling="density"
    )
    freq = np.asarray(freq, dtype=np.float64)
    psd = _positive_floor(np.asarray(psd, dtype=np.float64))
    n_freq = freq.size
    empty = (np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64), notes)
    if n_freq < 8:
        return empty

    window = int(min(n_freq - 1 if n_freq % 2 == 0 else n_freq, 31))
    if window % 2 == 0:
        window -= 1
    window = max(window, 5)
    continuum = np.exp(median_filter(np.log(psd), size=window, mode="nearest"))
    ratio = psd / continuum

    peak_index = [
        index
        for index in range(2, n_freq - 2)
        if ratio[index] >= line_ratio
        and ratio[index] >= ratio[index - 1]
        and ratio[index] > ratio[index + 1]
    ]
    if not peak_index:
        return empty

    merged = _merge_peaks(peak_index, ratio, min_separation=3)
    merged.sort(key=lambda idx: ratio[idx], reverse=True)
    merged = sorted(merged[:max_lines])

    df = float(freq[1] - freq[0]) if freq.size > 1 else fs
    frequencies = []
    powers = []
    for index in merged:
        frac = _parabolic_offset(np.log(ratio), index)
        frequency = float(freq[index] + frac * df)
        if frequency <= 0.0 or frequency >= 0.5 * fs:
            continue
        frequencies.append(frequency)
        powers.append(_sine_power(scaled, fs, frequency) * scale * scale)

    notes.append(
        "Line frequencies are heuristic candidates from a periodogram "
        "ratio; they are not a significance claim."
    )
    return (
        np.asarray(frequencies, dtype=np.float64),
        np.asarray(powers, dtype=np.float64),
        notes,
    )


def _merge_peaks(
    indices: Sequence[int], score: np.ndarray, min_separation: int
) -> list:
    kept: list[int] = []
    for index in indices:
        if kept and index - kept[-1] < min_separation:
            if score[index] > score[kept[-1]]:
                kept[-1] = index
        else:
            kept.append(index)
    return kept


def _parabolic_offset(values: np.ndarray, index: int) -> float:
    """Return the fractional offset of a parabolic peak, in bins."""
    if index <= 0 or index >= values.size - 1:
        return 0.0
    left = float(values[index - 1])
    center = float(values[index])
    right = float(values[index + 1])
    denom = left - 2.0 * center + right
    if denom == 0.0 or not np.isfinite(denom):
        return 0.0
    offset = 0.5 * (left - right) / denom
    if not np.isfinite(offset):
        return 0.0
    return float(np.clip(offset, -0.5, 0.5))


def _sine_power(series: np.ndarray, fs: float, frequency: float) -> float:
    """Return ``(a^2 + b^2) / 2`` from a mean-removed cosine-sine fit."""
    time = np.arange(series.size, dtype=np.float64) / fs
    centered = series - np.mean(series)
    angle = 2.0 * np.pi * frequency * time
    design = np.column_stack((np.cos(angle), np.sin(angle)))
    coef, *_ = np.linalg.lstsq(design, centered, rcond=None)
    power = 0.5 * float(coef[0] * coef[0] + coef[1] * coef[1])
    if not np.isfinite(power) or power < 0.0:
        return 0.0
    return power


def _continuum_without_lines(
    freq: np.ndarray,
    psd: np.ndarray,
    line_freq: np.ndarray,
    nperseg: int,
    fs: float,
) -> np.ndarray:
    """Replace Welch bins within two ``fs/nperseg`` of each line by neighbors."""
    continuum = np.array(psd, dtype=np.float64, copy=True)
    if line_freq.size == 0 or freq.size < 3:
        return continuum
    df = fs / float(nperseg)
    mask = np.zeros(freq.shape, dtype=bool)
    for frequency in line_freq:
        mask |= np.abs(freq - frequency) <= 2.0 * df
    if not np.any(mask) or np.all(mask):
        return continuum
    good = ~mask
    continuum[mask] = np.interp(freq[mask], freq[good], continuum[good])
    return continuum


def _block_products(
    channels: np.ndarray,
    fs: float,
    nperseg: int,
    noverlap: int,
    n_blocks: int,
    freq: np.ndarray,
    primary_scale: float,
    line_freq: np.ndarray,
) -> tuple[np.ndarray, float, int, bool]:
    """Return line-excluded block continua and the block-variance ratio.

    Zero-variance blocks stay in the ratio. A flat block beside a live
    block makes the ratio infinite.
    """
    n_samples = channels.shape[1]
    n_used = n_blocks
    while n_used > 2 and (n_samples // n_used) < nperseg:
        n_used -= 1
    edges = np.linspace(0, n_samples, n_used + 1, dtype=int)
    variances = []
    block_rows = []
    flat_blocks = False
    scale = primary_scale
    for channel_index, channel in enumerate(channels):
        channel_vars = []
        for start, stop in zip(edges[:-1], edges[1:]):
            block = channel[start:stop]
            centered = block - np.mean(block)
            variance = float(np.mean(np.square(centered)))
            channel_vars.append(variance)
            if variance <= 0.0:
                flat_blocks = True
        variances.append(channel_vars)
        if channel_index != 0:
            continue
        for start, stop in zip(edges[:-1], edges[1:]):
            block = channel[start:stop] / scale
            block_nperseg = min(nperseg, block.size)
            block_noverlap = min(noverlap, max(block_nperseg - 1, 0))
            if block.size < 16:
                density = np.full(freq.shape, _TINY, dtype=np.float64)
            else:
                block_f, block_psd = _welch_psd(
                    block, fs, block_nperseg, block_noverlap
                )
                density = _interp_continuum(block_f, _positive_floor(block_psd), freq)
                density = density * (scale * scale)
                density = _line_excluded_continuum(
                    freq, density, line_freq, nperseg, fs
                )
            block_rows.append(_positive_floor(density))

    ratios = []
    for channel_vars in variances:
        lowest = min(channel_vars)
        highest = max(channel_vars)
        if highest <= 0.0:
            ratios.append(1.0)
        elif lowest <= 0.0:
            ratios.append(float("inf"))
        else:
            ratios.append(highest / lowest)
    stationarity_ratio = float(max(ratios)) if ratios else 1.0
    if not np.isfinite(stationarity_ratio) and stationarity_ratio != float("inf"):
        stationarity_ratio = 1.0
    stationarity_ratio = max(stationarity_ratio, 1.0)
    return np.vstack(block_rows), stationarity_ratio, n_used, flat_blocks


def _block_sensitivity(block_continua: np.ndarray, continuum: np.ndarray) -> float:
    """Return the median relative scatter of block continua about ``continuum``."""
    if block_continua.shape[0] < 2:
        return 0.0
    scatter = np.std(block_continua, axis=0, ddof=1)
    relative = scatter / np.maximum(continuum, _TINY)
    value = float(np.median(relative[np.isfinite(relative)]))
    if not np.isfinite(value) or value < 0.0:
        return 0.0
    return value


def _pair_structure(
    first: np.ndarray,
    second: np.ndarray,
    fs: float,
    nperseg: int,
    noverlap: int,
    freq: np.ndarray,
    max_delay: float,
) -> tuple[float, np.ndarray, np.ndarray, list]:
    """Estimate delay, coherence, and ``H = Pxy / Pxx`` for a channel pair.

    SciPy ``csd(first, second)`` returns ``Pxy = conj(X) * Y``. Positive
    delay means ``second`` is delayed.
    """
    notes = [
        (
            "Two-channel delay assumes one dominant lag and linear coupling. "
            "Positive delay means the second channel is delayed relative to "
            "the first. The search half-width is "
            f"{max_delay:.6g} s."
        ),
        (
            "The transfer is H = Pxy / Pxx with SciPy Pxy = conj(X) * Y, so "
            "a delayed second channel has negative phase."
        ),
    ]
    scale_x = _rms_scale(first)
    scale_y = _rms_scale(second)
    if scale_x <= 0.0 or scale_y <= 0.0:
        notes.append("A paired channel has zero RMS; delay and transfer are unset.")
        nan_coh = np.zeros(freq.shape, dtype=np.float64)
        nan_tf = np.full(freq.shape, np.nan + 1j * np.nan, dtype=np.complex128)
        return float("nan"), nan_coh, nan_tf, notes

    x = first / scale_x
    y = second / scale_y
    coh_f, coh = coherence(
        x,
        y,
        fs=fs,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        detrend="constant",
    )
    coh_on_grid = np.clip(np.interp(freq, coh_f, coh), 0.0, 1.0)

    csd_f, pxy = csd(
        x,
        y,
        fs=fs,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        detrend="constant",
        scaling="density",
    )
    _, pxx = welch(
        x,
        fs=fs,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        detrend="constant",
        scaling="density",
    )
    pxx = np.maximum(np.asarray(pxx, dtype=np.float64), _TINY)
    # SciPy Pxy = conj(X) * Y, so Pxy / Pxx estimates Y/X.
    transfer_native = np.asarray(pxy) / pxx
    transfer_real = np.interp(freq, csd_f, np.real(transfer_native))
    transfer_imag = np.interp(freq, csd_f, np.imag(transfer_native))
    transfer = (transfer_real + 1j * transfer_imag) * (scale_y / scale_x)

    delay, delay_note = _phat_delay(x, y, fs, max_delay)
    notes.append(delay_note)
    median_coh = float(np.median(coh_on_grid[1:-1])) if freq.size > 2 else 0.0
    if median_coh < 0.2:
        notes.append(
            "Median coherence is "
            f"{median_coh:.3g}; the delay and transfer are weakly "
            "supported. This is a descriptive flag, not a test."
        )
        delay = float("nan")
    return delay, coh_on_grid, transfer, notes


def _phat_delay(
    first: np.ndarray, second: np.ndarray, fs: float, max_delay: float
) -> tuple[float, str]:
    """Return the PHAT delay of ``second`` relative to ``first``.

    The cross-spectrum is ``Y * conj(X)``, so a delayed second channel
    peaks at a positive lag. Lags run contiguously from ``-max_lag`` to
    ``+max_lag``. ``max_lag`` is ``floor(max_delay * fs)`` and may be 0.
    """
    n_samples = first.size
    nfft = 1 << int(np.ceil(np.log2(max(2 * n_samples, 2))))
    spectrum_x = np.fft.rfft(first - np.mean(first), n=nfft)
    spectrum_y = np.fft.rfft(second - np.mean(second), n=nfft)
    cross = spectrum_y * np.conj(spectrum_x)
    weight = np.maximum(np.abs(cross), _TINY)
    corr = np.fft.irfft(cross / weight, n=nfft)
    max_lag = int(min(nfft // 2 - 1, max(0, np.floor(max_delay * fs))))
    if max_lag == 0:
        lags = np.array([0], dtype=int)
        values = np.array([corr[0]], dtype=np.float64)
    else:
        lags = np.arange(-max_lag, max_lag + 1)
        values = np.concatenate((corr[-max_lag:], corr[: max_lag + 1]))
    peak = int(np.argmax(values))
    lag = int(lags[peak])
    offset = _parabolic_offset(values, peak)
    delay = (lag + offset) / fs
    note = (
        "Delay is the peak of a PHAT cross-correlation of the second "
        "channel against the first."
    )
    if max_lag > 0 and abs(lag) >= max_lag:
        note += " The peak sits on the search boundary."
    peak_height = float(values[peak])
    typical = float(np.median(np.abs(values)))
    if typical > 0.0 and peak_height < 4.0 * typical:
        note += " The correlation peak is weak relative to the search window."
    return float(delay), note
