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
"""Fixed-target plan selection from a pilot model or a known continuum.

``fit_pilot`` is re-exported from the pilot fit. ``select_plan`` scores a
precomputed ``DesignResult`` at the same physical frequencies for every
candidate. It does not read estimator samples or a validation record.
``import speckit`` does not export this module.

The target is the one-sided continuum. A deterministic line is a
contaminant: its expected leakage adds to the predicted mean and therefore
to the bias. Densities follow the one-sided convention of
``compute_spectrum``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from speckit._pilot import PilotModel, fit_pilot
from speckit.analysis import SpectrumAnalyzer
from speckit.response import BinResponse

__all__ = [
    "BlockSensitivity",
    "CandidateScore",
    "PilotModel",
    "SelectionResult",
    "TargetPrediction",
    "fit_pilot",
    "select_plan",
]

_EDGE_ATOL = 1e-12
_ANALYZER_KEYS = (
    "olap",
    "bmin",
    "Lmin",
    "Jdes",
    "Kdes",
    "order",
    "psll",
    "win",
    "scheduler",
    "band",
    "missing",
    "num_patch_pts",
    "force_target_nf",
)
_VARIANCE_NOTE = (
    "Continuum variance uses the exact real-Gaussian white relative scatter "
    "from the plan diagnostics, applied to the predicted continuum. That "
    "scatter is not a colored-noise variance. A line makes the bin "
    "noncentral, so the same scatter is not the variance of the "
    "line-contaminated estimate. The number is not an interval."
)

Spectrum = Callable[[np.ndarray], Any]


@dataclass(frozen=True)
class TargetPrediction:
    """Predicted continuum, leakage, and relative risk at one target.

    Parameters
    ----------
    target : float
        Physical frequency in Hz.
    index : int
        Nearest reported plan row.
    frequency : float
        Reported frequency of that row, in Hz.
    offset : float
        ``frequency - target`` in Hz.
    continuum : float
        Predicted one-sided continuum mean at the reported row.
    leakage : float
        Expected one-sided line leakage at the reported row.
    mean : float
        ``continuum + leakage``.
    variance : float
        Approximate continuum variance at the reported row.
    truth : float
        Continuum at the physical target, in the one-sided convention.
    risk : float
        ``((mean - truth)**2 + variance) / truth**2``.
    """

    target: float
    index: int
    frequency: float
    offset: float
    continuum: float
    leakage: float
    mean: float
    variance: float
    truth: float
    risk: float


@dataclass(frozen=True)
class CandidateScore:
    """Risk of one design candidate at the common targets.

    Parameters
    ----------
    candidate : object
        The scored ``DesignCandidate``.
    risk : float
        Weighted mean of the per-target relative risks. Infinite when the
        candidate cannot be selected.
    indices : tuple of int
        Nearest plan row for each target. ``-1`` when no row was used.
    offsets : tuple of float
        ``reported - target`` in Hz for each target.
    predictions : tuple of TargetPrediction
        Per-target predictions. Empty when the candidate was not scored.
    warnings : tuple of str
        Reasons the candidate was skipped or scored with a caveat.
    feasible : bool
        True when the candidate may be recommended.
    """

    candidate: Any
    risk: float
    indices: tuple[int, ...]
    offsets: tuple[float, ...]
    predictions: tuple[TargetPrediction, ...]
    warnings: tuple[str, ...]
    feasible: bool


@dataclass(frozen=True)
class BlockSensitivity:
    """Whether the recommended digest stays the same on each pilot block.

    The line list stays the list from the full pilot. Each block continuum
    is scored on its own.

    Parameters
    ----------
    digests : tuple of str or None
        Recommended digest on each block, or None when that block had no
        selectable plan.
    winner_changed : bool
        True when any block winner differs from the full-pilot winner.
    agreement : float
        Fraction of blocks whose winner matches the full-pilot winner.
    """

    digests: tuple[str | None, ...]
    winner_changed: bool
    agreement: float


@dataclass(frozen=True)
class SelectionResult:
    """Recommended candidate and the score of every design candidate.

    Parameters
    ----------
    recommended : object
        Lowest-risk selectable ``DesignCandidate``.
    scores : tuple of CandidateScore
        One score per input candidate, in the input order.
    warnings : tuple of str
        Pilot flags, variance caveats, and sensitivity notes.
    sensitivity : BlockSensitivity or None
        Block-winner evidence in pilot mode. None in oracle mode.
    """

    recommended: Any
    scores: tuple[CandidateScore, ...]
    warnings: tuple[str, ...]
    sensitivity: BlockSensitivity | None


def select_plan(
    design: Any,
    targets: ArrayLike,
    *,
    pilot: PilotModel | None = None,
    spectrum: Spectrum | None = None,
    lines: Sequence[tuple[float, float]] = (),
    weights: ArrayLike | None = None,
) -> SelectionResult:
    """Choose a design candidate by relative risk at fixed physical targets.

    Every candidate is scored at the same target frequencies. The estimate
    used at a target is the nearest reported row, with no interpolation.
    A candidate is selectable only when it is design-feasible and every
    target is in the design band and within one local Fourier spacing of
    a reported row. Targets sharing a row keep their weights and produce
    a warning. They do not provide separate measurements.

    Parameters
    ----------
    design : object
        Precomputed design result with ``candidates``, ``fs``, and ``N``.
        Each candidate supplies ``settings`` (including ``band``),
        ``diagnostics``, ``feasible``, and ``digest``.
    targets : array-like
        Physical frequencies in Hz. The same targets are used for every
        candidate.
    pilot : PilotModel, optional
        Continuum, line list, and block spectra from an independent pilot.
        Mutually exclusive with ``spectrum``.
    spectrum : callable, optional
        Oracle one-sided continuum ``G(f)``. The callable receives a 1D
        frequency array in Hz and returns densities of the same shape.
        Mutually exclusive with ``pilot``.
    lines : sequence of tuple, optional
        Oracle lines as ``(frequency_hz, integrated_power)`` pairs.
        Integrated power is the one-sided mean-square value; a sinusoid
        of amplitude ``A`` has power ``A**2 / 2``. Used only with
        ``spectrum``. Defaults to no lines.
    weights : array-like, optional
        Non-negative target weights. Defaults to equal weights. The
        values are normalized to sum to 1.

    Returns
    -------
    SelectionResult
        ``recommended`` is the selectable candidate with the smallest
        weighted relative risk. Ties break on work, then digest.

    Raises
    ------
    TypeError
        If ``design`` lacks the public fields, if both or neither of
        ``pilot`` and ``spectrum`` are given, or if ``lines`` is used
        with a pilot.
    ValueError
        If the sampling rates disagree, a target or weight is invalid,
        the continuum is non-positive, a line is invalid, or no
        candidate is selectable.

    Notes
    -----
    The continuum mean is the projected ``BinResponse`` tap on a refined
    FFT grid of length at least ``8 L``, rounded up to a power of two.
    The tap is ``a = (I - P) (w exp(-i 2 π f n / fs))``. The FFT bin
    ``k`` is the response at frequency ``-k fs / nfft``, so the grid is
    reversed before the even continuum ``G(|f|)`` is applied. The
    one-sided mean is ``sum |H|**2 G / (nfft S2)``. Orders ``-1``,
    ``0``, ``1``, and ``2`` use the same tap. For white noise the mean
    equals ``G * ||a||**2 / S2``.

    Line leakage uses both images of each fixed physical frequency. For
    independent uniform phase the expected one-sided density is
    ``P (|H(f)|**2 + |H(-f)|**2) / (fs S2)``, with ``P`` the integrated
    line power and ``H`` the ``BinResponse`` coefficient.

    Relative risk at a target is the squared bias of the predicted mean
    against the target continuum, plus the continuum variance, divided
    by the squared target continuum. The variance caveats are listed on
    the result.
    """
    fs, n_samples, candidates = _require_design(design)
    target_freq = _require_targets(targets, fs)
    weight = _require_weights(weights, target_freq.size)
    continuum, line_freq, line_power, source_warnings, model = _require_source(
        pilot=pilot,
        spectrum=spectrum,
        lines=lines,
        fs=fs,
    )

    warning_list = list(source_warnings)
    warning_list.append(_VARIANCE_NOTE)

    scores = tuple(
        _score_candidate(
            candidate,
            n_samples=n_samples,
            fs=fs,
            targets=target_freq,
            weights=weight,
            continuum=continuum,
            line_freq=line_freq,
            line_power=line_power,
        )
        for candidate in candidates
    )
    selectable = [score for score in scores if score.feasible]
    if not selectable:
        raise ValueError(
            "no feasible plan covers every target within one local Fourier spacing."
        )
    winner = min(selectable, key=_rank_key)
    warning_list.extend(winner.warnings)
    sensitivity = None
    if model is not None:
        sensitivity = _block_sensitivity(
            model,
            design_candidates=candidates,
            n_samples=n_samples,
            fs=fs,
            targets=target_freq,
            weights=weight,
            line_freq=line_freq,
            line_power=line_power,
            winner_digest=_candidate_digest(winner.candidate),
        )
        if sensitivity.winner_changed:
            warning_list.append(
                "The recommended plan changed on at least one pilot block "
                "when the line list was held fixed."
            )
        warning_list.extend(model.warnings)
    return SelectionResult(
        recommended=winner.candidate,
        scores=scores,
        warnings=tuple(warning_list),
        sensitivity=sensitivity,
    )


def _require_design(design: Any) -> tuple[float, int, tuple[Any, ...]]:
    for name in ("candidates", "fs", "N"):
        if not hasattr(design, name):
            raise TypeError(f"design must provide .{name}.")
    try:
        fs = float(design.fs)
        n_samples = int(design.N)
    except (TypeError, ValueError) as exc:
        raise TypeError("design.fs and design.N must be numeric.") from exc
    if not np.isfinite(fs) or fs <= 0.0:
        raise ValueError(
            f"design.fs must be a positive finite float, got {design.fs!r}."
        )
    if n_samples < 1:
        raise ValueError(f"design.N must be a positive integer, got {design.N!r}.")
    candidates = tuple(design.candidates)
    if not candidates:
        raise ValueError("design.candidates must contain at least one candidate.")
    for index, candidate in enumerate(candidates):
        for name in ("settings", "diagnostics", "feasible", "digest"):
            if not hasattr(candidate, name):
                raise TypeError(f"design.candidates[{index}] must provide .{name}.")
        if not isinstance(candidate.settings, Mapping):
            raise TypeError(f"design.candidates[{index}].settings must be a mapping.")
    return fs, n_samples, candidates


def _require_targets(targets: ArrayLike, fs: float) -> np.ndarray:
    values = np.asarray(targets, dtype=np.float64).reshape(-1)
    if values.size < 1:
        raise ValueError("targets must contain at least one frequency.")
    if not np.all(np.isfinite(values)):
        raise ValueError("targets must be finite frequencies in Hz.")
    nyquist = 0.5 * fs
    if np.any(values < 0.0) or np.any(values > nyquist):
        raise ValueError(f"targets must lie in [0, fs/2] = [0, {nyquist:g}] Hz.")
    return values


def _require_weights(weights: ArrayLike | None, n_targets: int) -> np.ndarray:
    if weights is None:
        return np.full(n_targets, 1.0 / float(n_targets), dtype=np.float64)
    values = np.asarray(weights, dtype=np.float64).reshape(-1)
    if values.size != n_targets:
        raise ValueError(f"weights must have length {n_targets}, got {values.size}.")
    if not np.all(np.isfinite(values)) or np.any(values < 0.0):
        raise ValueError("weights must be finite and non-negative.")
    largest = float(np.max(values))
    if largest <= 0.0:
        raise ValueError("weights must sum to a positive value.")
    scaled = values / largest
    return scaled / np.sum(scaled)


def _require_source(
    *,
    pilot: PilotModel | None,
    spectrum: Spectrum | None,
    lines: Sequence[tuple[float, float]],
    fs: float,
) -> tuple[Spectrum, np.ndarray, np.ndarray, tuple[str, ...], PilotModel | None]:
    if (pilot is None) == (spectrum is None):
        raise TypeError("provide exactly one of pilot or spectrum.")
    if pilot is not None:
        if not isinstance(pilot, PilotModel):
            raise TypeError(f"pilot must be a PilotModel, got {type(pilot).__name__}.")
        if lines:
            raise TypeError("lines are accepted only in oracle spectrum mode.")
        if abs(float(pilot.fs) - float(fs)) > 1e-12 * max(fs, 1.0):
            raise ValueError(f"pilot.fs={pilot.fs!r} does not match design.fs={fs!r}.")
        line_freq = np.asarray(pilot.line_frequencies, dtype=np.float64)
        line_power = np.asarray(pilot.line_powers, dtype=np.float64)
        _require_lines(line_freq, line_power, fs)
        return pilot.spectrum, line_freq, line_power, (), pilot

    if not callable(spectrum):
        raise TypeError("spectrum must be a callable one-sided continuum.")
    line_freq, line_power = _parse_oracle_lines(lines, fs)
    return (
        _wrap_spectrum(spectrum),
        line_freq,
        line_power,
        (),
        None,
    )


def _wrap_spectrum(spectrum: Spectrum) -> Spectrum:
    def continuum(freq: np.ndarray) -> np.ndarray:
        query = np.abs(np.asarray(freq, dtype=np.float64))
        values = np.asarray(spectrum(query), dtype=np.float64)
        if values.shape != query.shape:
            if values.ndim == 0 and query.size == 1:
                values = np.reshape(values, query.shape)
            else:
                raise ValueError(
                    f"spectrum must return shape {query.shape}, got {values.shape}."
                )
        return _require_positive_density(values, "spectrum")

    return continuum


def _parse_oracle_lines(
    lines: Sequence[tuple[float, float]], fs: float
) -> tuple[np.ndarray, np.ndarray]:
    if lines is None:
        raise TypeError("lines must be a sequence of (frequency, power) pairs.")
    frequencies = []
    powers = []
    for index, item in enumerate(lines):
        try:
            frequency = float(item[0])
            power = float(item[1])
        except (TypeError, ValueError, IndexError) as exc:
            raise TypeError(
                f"lines[{index}] must be a (frequency_hz, integrated_power) pair."
            ) from exc
        frequencies.append(frequency)
        powers.append(power)
    freq = np.asarray(frequencies, dtype=np.float64)
    power = np.asarray(powers, dtype=np.float64)
    _require_lines(freq, power, fs)
    return freq, power


def _require_lines(freq: np.ndarray, power: np.ndarray, fs: float) -> None:
    if freq.shape != power.shape:
        raise ValueError("line frequencies and powers must have the same length.")
    if freq.size == 0:
        return
    if not np.all(np.isfinite(freq)) or not np.all(np.isfinite(power)):
        raise ValueError("line frequencies and powers must be finite.")
    nyquist = 0.5 * fs
    if np.any(freq <= 0.0) or np.any(freq >= nyquist):
        raise ValueError("line frequencies must lie in (0, fs/2).")
    if np.any(power < 0.0):
        raise ValueError("line integrated powers must be non-negative.")


def _require_positive_density(values: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must return finite densities.")
    if np.any(array <= 0.0):
        raise ValueError(f"{name} must return positive densities.")
    return array


def _score_candidate(
    candidate: Any,
    *,
    n_samples: int,
    fs: float,
    targets: np.ndarray,
    weights: np.ndarray,
    continuum: Spectrum,
    line_freq: np.ndarray,
    line_power: np.ndarray,
) -> CandidateScore:
    n_targets = int(targets.size)
    empty_index = tuple(-1 for _ in range(n_targets))
    empty_offset = tuple(float("nan") for _ in range(n_targets))
    notes: list[str] = []
    if not bool(candidate.feasible):
        notes.append("The design candidate is not feasible.")
    diagnostics = candidate.diagnostics
    if diagnostics is None or not hasattr(diagnostics, "plan"):
        notes.append("The candidate has no plan diagnostics.")
        return CandidateScore(
            candidate=candidate,
            risk=float("inf"),
            indices=empty_index,
            offsets=empty_offset,
            predictions=(),
            warnings=tuple(notes),
            feasible=False,
        )

    plan = diagnostics.plan
    if abs(float(plan.fs) - fs) > 1e-12 * max(fs, 1.0) or int(plan.N) != n_samples:
        raise ValueError("candidate plan fs or N does not match the design result.")
    if (
        candidate.digest is not None
        and hasattr(plan, "digest")
        and plan.digest() != candidate.digest
    ):
        notes.append("Candidate digest does not match the diagnostic plan digest.")

    frequencies = np.asarray(plan.f, dtype=np.float64)
    spacing = np.asarray(plan.r, dtype=np.float64)
    lengths = np.asarray(plan.L, dtype=np.int64)
    if frequencies.size < 1:
        notes.append("The candidate plan has no reported rows.")
        return CandidateScore(
            candidate=candidate,
            risk=float("inf"),
            indices=empty_index,
            offsets=empty_offset,
            predictions=(),
            warnings=tuple(notes),
            feasible=False,
        )

    indices = []
    offsets = []
    missed = False
    for target in targets.tolist():
        index = int(np.argmin(np.abs(frequencies - target)))
        offset = float(frequencies[index] - target)
        indices.append(index)
        offsets.append(offset)
        if plan.band is not None and not plan.band[0] <= target <= plan.band[1]:
            missed = True
            notes.append(f"Target {target:g} Hz lies outside the design band.")
        elif abs(offset) > float(spacing[index]) + _EDGE_ATOL:
            missed = True
            notes.append(
                f"Target {target:g} Hz has nearest row {frequencies[index]:g} Hz, "
                f"offset {offset:g} Hz, beyond one spacing {float(spacing[index]):g} Hz."
            )
    if missed:
        return CandidateScore(
            candidate=candidate,
            risk=float("inf"),
            indices=tuple(indices),
            offsets=tuple(offsets),
            predictions=(),
            warnings=tuple(notes),
            feasible=False,
        )

    if len(set(indices)) < len(indices):
        notes.append(
            "Several targets share a reported row. Their weights are retained, "
            "but the estimates are not independent."
        )
    analyzer = _analyzer_from_settings(n_samples, fs, candidate.settings)
    order = int(plan.order)
    rel_std = np.asarray(diagnostics.relative_psd_std, dtype=np.float64)
    predictions = []
    risks = []
    window_cache: dict[int, tuple[np.ndarray, float]] = {}
    for target, index in zip(targets.tolist(), indices):
        length = int(lengths[index])
        if length not in window_cache:
            window, _s1, s2 = analyzer._window_powers(length)
            window_cache[length] = (window, float(s2))
        window, s2 = window_cache[length]
        row_freq = float(frequencies[index])
        continuum_mean = _continuum_mean(window, fs, row_freq, order, continuum, s2)
        leakage = _line_leakage(window, fs, row_freq, order, line_freq, line_power, s2)
        mean = continuum_mean + leakage
        truth = float(np.asarray(continuum(np.array([target]))).reshape(-1)[0])
        variance = float(rel_std[index] * continuum_mean) ** 2
        # Form the ratios before squaring. A small positive PSD can have
        # a square below the floating-point range even for unit relative risk.
        bias_ratio = (mean - truth) / truth
        scatter_ratio = float(rel_std[index]) * (continuum_mean / truth)
        risk = bias_ratio**2 + scatter_ratio**2
        predictions.append(
            TargetPrediction(
                target=float(target),
                index=int(index),
                frequency=row_freq,
                offset=float(row_freq - target),
                continuum=float(continuum_mean),
                leakage=float(leakage),
                mean=float(mean),
                variance=float(variance),
                truth=truth,
                risk=float(risk),
            )
        )
        risks.append(risk)

    weighted = float(np.dot(weights, np.asarray(risks, dtype=np.float64)))
    feasible = bool(candidate.feasible) and np.isfinite(weighted)
    if (
        candidate.digest is not None
        and hasattr(plan, "digest")
        and plan.digest() != candidate.digest
    ):
        feasible = False
    return CandidateScore(
        candidate=candidate,
        risk=weighted if feasible else float("inf"),
        indices=tuple(indices),
        offsets=tuple(offsets),
        predictions=tuple(predictions),
        warnings=tuple(notes),
        feasible=feasible,
    )


def _analyzer_from_settings(
    n_samples: int, fs: float, settings: Mapping[str, Any]
) -> SpectrumAnalyzer:
    kwargs = {key: settings[key] for key in _ANALYZER_KEYS if key in settings}
    dummy = np.zeros(int(n_samples), dtype=np.float64)
    return SpectrumAnalyzer(dummy, float(fs), **kwargs)


def _refined_nfft(length: int) -> int:
    target = max(8 * int(length), int(length), 1)
    nfft = 1
    while nfft < target:
        nfft *= 2
    return nfft


def _grid_abs_freq(fs: float, nfft: int) -> np.ndarray:
    grid = np.arange(nfft, dtype=np.float64) * (float(fs) / float(nfft))
    return np.minimum(grid, float(fs) - grid)


def _tap_power(
    window: np.ndarray, fs: float, freq: float, order: int, nfft: int
) -> np.ndarray:
    """Return ``|H|**2`` on the refined grid after aligning the FFT sign.

    The analysis tap already contains ``exp(-i ω n)``. ``fft(a)[k]`` is
    therefore the response at frequency ``-k fs / nfft``. Reversing the
    bin index puts the response at ``+k fs / nfft`` in slot ``k``.
    """
    tap = np.asarray(
        BinResponse(window, fs, freq, order=order)._tap, dtype=np.complex128
    )
    padded = np.zeros(nfft, dtype=np.complex128)
    padded[: window.size] = tap
    transform = np.fft.fft(padded)
    index = np.mod(-np.arange(nfft), nfft)
    return np.abs(transform[index]) ** 2


def _continuum_mean(
    window: np.ndarray,
    fs: float,
    freq: float,
    order: int,
    continuum: Spectrum,
    s2: float,
) -> float:
    nfft = _refined_nfft(int(window.size))
    power = _tap_power(window, fs, freq, order, nfft)
    density = _require_positive_density(
        np.asarray(continuum(_grid_abs_freq(fs, nfft)), dtype=np.float64),
        "spectrum",
    )
    if density.shape != power.shape:
        raise ValueError("spectrum must return one density per refined FFT bin.")
    mean = float(np.dot(power, density) / (float(nfft) * float(s2)))
    if not np.isfinite(mean) or mean <= 0.0:
        raise ValueError("predicted continuum mean must be positive and finite.")
    return mean


def _line_leakage(
    window: np.ndarray,
    fs: float,
    freq: float,
    order: int,
    line_freq: np.ndarray,
    line_power: np.ndarray,
    s2: float,
) -> float:
    if line_freq.size == 0:
        return 0.0
    response = BinResponse(window, fs, freq, order=order)
    total = 0.0
    scale = float(fs) * float(s2)
    for tone, power in zip(line_freq.tolist(), line_power.tolist()):
        href = abs(response.coefficient(float(tone))) ** 2
        himage = abs(response.coefficient(-float(tone))) ** 2
        total += float(power) * (href + himage) / scale
    if not np.isfinite(total) or total < 0.0:
        raise ValueError("predicted line leakage must be finite and non-negative.")
    return total


def _rank_key(score: CandidateScore) -> tuple[Any, ...]:
    diagnostics = score.candidate.diagnostics
    work = int(diagnostics.work) if diagnostics is not None else 2**62
    digest = _candidate_digest(score.candidate) or ""
    return (float(score.risk), work, digest)


def _candidate_digest(candidate: Any) -> str | None:
    digest = getattr(candidate, "digest", None)
    if digest is None:
        return None
    return str(digest)


def _block_spectrum(model: PilotModel, row: np.ndarray) -> Spectrum:
    freq = np.asarray(model.f, dtype=np.float64)
    values = _require_positive_density(np.asarray(row, dtype=np.float64), "block")

    def continuum(query: np.ndarray) -> np.ndarray:
        magnitude = np.abs(np.asarray(query, dtype=np.float64))
        nyquist = 0.5 * float(model.fs)
        magnitude = np.minimum(magnitude, nyquist)
        positive = freq > 0.0
        src_f = freq[positive]
        src_s = values[positive]
        out = np.empty(magnitude.shape, dtype=np.float64)
        dc = magnitude <= 0.0
        out[dc] = src_s[0]
        interior = ~dc
        if np.any(interior):
            clipped = np.clip(magnitude[interior], src_f[0], src_f[-1])
            out[interior] = np.exp(
                np.interp(np.log(clipped), np.log(src_f), np.log(src_s))
            )
        return _require_positive_density(out, "block continuum")

    return continuum


def _block_sensitivity(
    model: PilotModel,
    *,
    design_candidates: Sequence[Any],
    n_samples: int,
    fs: float,
    targets: np.ndarray,
    weights: np.ndarray,
    line_freq: np.ndarray,
    line_power: np.ndarray,
    winner_digest: str | None,
) -> BlockSensitivity:
    blocks = np.asarray(model.block_continua, dtype=np.float64)
    digests: list[str | None] = []
    matches = 0
    for row in blocks:
        continuum = _block_spectrum(model, row)
        scores = [
            _score_candidate(
                candidate,
                n_samples=n_samples,
                fs=fs,
                targets=targets,
                weights=weights,
                continuum=continuum,
                line_freq=line_freq,
                line_power=line_power,
            )
            for candidate in design_candidates
        ]
        selectable = [score for score in scores if score.feasible]
        if not selectable:
            digests.append(None)
            continue
        digest = _candidate_digest(min(selectable, key=_rank_key).candidate)
        digests.append(digest)
        if digest == winner_digest:
            matches += 1
    n_blocks = max(len(digests), 1)
    agreement = float(matches) / float(n_blocks) if digests else 0.0
    winner_changed = any(digest != winner_digest for digest in digests)
    return BlockSensitivity(
        digests=tuple(digests),
        winner_changed=bool(winner_changed),
        agreement=agreement,
    )
