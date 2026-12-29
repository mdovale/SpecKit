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
"""Requirement-driven spectral design from plan diagnostics, without samples.

``design_spectrum`` builds a bounded set of ``SpectrumAnalyzer`` settings,
schedules each plan on a zero dummy record, and scores the plan with
``diagnose_plan``. The time-series amplitudes are unused. Spectral
densities follow the one-sided convention of ``compute_spectrum``. The
cross-spectrum orientation is ``X * conj(Y)``.

A feasible candidate meets every requested limit on the reported band.
The recommended candidate is the feasible plan with the smallest
``sum(K L)``. Ties break on a deterministic settings key. That ranking
is not a claim that no cheaper plan exists outside the candidate set.
A failed finite search is not a proof that the requirements are
physically impossible.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from speckit.analysis import SpectrumAnalyzer
from speckit.diagnostics import PlanDiagnostics, _integer_delay_samples, diagnose_plan
from speckit.flattop import win_dict

_SETTING_KEYS = (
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
_BASELINE = {
    "olap": "default",
    "bmin": 1.0,
    "Lmin": 1,
    "Jdes": 500,
    "Kdes": 100,
    "order": 0,
    "psll": 200.0,
    "win": "kaiser",
    "scheduler": "vectorized_ltf",
    "missing": "raise",
}
_KAISER_PSLL = (150.0, 200.0, 250.0)
_BMIN_CHOICES = (4.0, 8.0)
_SCHEDULERS = ("lpsd", "ltf", "vectorized_ltf", "new_ltf")
_MAX_CANDIDATES = 48
_MAX_JDES = 5000
_MAX_KDES = 10000
_MAX_RECORD = 10_000_000
_MAX_OLAP = 0.99
_EDGE_ATOL = 1e-12


@dataclass(frozen=True)
class ConstraintViolation:
    """One failed requirement on a candidate plan.

    Parameters
    ----------
    name : str
        Requirement name, such as ``max_spacing`` or ``low_end_reach``.
    frequency : float or None
        Frequency in Hz when the failure is local to one bin or one
        neighboring pair. None for a plan-level failure.
    value : float or None
        Measured quantity, when a number is available.
    limit : float or None
        Requested limit, when a number is available.
    message : str
        Short statement of the failure.
    """

    name: str
    frequency: float | None
    value: float | None
    limit: float | None
    message: str


@dataclass(frozen=True)
class DesignCandidate:
    """One scored set of analyzer settings.

    Parameters
    ----------
    settings : dict
        Keyword arguments reusable as ``SpectrumAnalyzer(data, fs, **settings)``.
        The dict includes ``band``.
    diagnostics : PlanDiagnostics or None
        Band diagnostics, or None when the plan produced no rows.
    feasible : bool
        True when ``violations`` is empty.
    violations : tuple of ConstraintViolation
        Failed requirements, including per-frequency rows.
    digest : str or None
        SHA-256 digest of the band plan, or None when no plan was built.
    """

    settings: dict[str, Any]
    diagnostics: PlanDiagnostics | None
    feasible: bool
    violations: tuple[ConstraintViolation, ...]
    digest: str | None


@dataclass(frozen=True)
class DesignResult:
    """Result of a finite requirement-driven search.

    Parameters
    ----------
    recommended : DesignCandidate or None
        Lowest-work feasible candidate, or None when the search found none.
    alternatives : tuple of DesignCandidate
        Remaining feasible candidates, ranked by work.
    candidates : tuple of DesignCandidate
        Every scored candidate, feasible first, then by work.
    reasons : tuple of str
        Practical statements about success or failure. A failed search is
        not described as a physical impossibility.
    N : int
        Record length that was searched.
    fs : float
        Sampling frequency in Hz.
    band : tuple of float
        Inclusive frequency limits in Hz.
    extra_N : int or None
        Longer record length that was replanned, when requested.
    extra_duration : float or None
        Additional duration ``(extra_N - N) / fs`` in seconds, when a
        longer record was requested.
    extra_verified : bool or None
        True when the longer record produced a feasible candidate. None
        when no longer record was requested.
    """

    recommended: DesignCandidate | None
    alternatives: tuple[DesignCandidate, ...]
    candidates: tuple[DesignCandidate, ...]
    reasons: tuple[str, ...]
    N: int
    fs: float
    band: tuple[float, float]
    extra_N: int | None
    extra_duration: float | None
    extra_verified: bool | None


def _as_finite(name: str, value: Any) -> float:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a finite float, got {value!r}.")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite float, got {value!r}.") from exc
    if not np.isfinite(number):
        raise ValueError(f"{name} must be a finite float, got {value!r}.")
    return number


def _as_positive_int(name: str, value: Any, *, hi: int | None = None) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a positive integer, got {value!r}.")
    if isinstance(value, (int, np.integer)):
        number = int(value)
    else:
        try:
            number = int(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{name} must be a positive integer, got {value!r}."
            ) from exc
        if float(value) != float(number):
            raise ValueError(f"{name} must be a positive integer, got {value!r}.")
    if number < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}.")
    if hi is not None and number > hi:
        raise ValueError(f"{name}={number} exceeds the design limit {hi}.")
    return number


def _parse_band(band: Any, fs: float) -> tuple[float, float]:
    if band is None:
        raise ValueError("band is required and must be a pair (f_min, f_max) in Hz.")
    if isinstance(band, (str, bytes)) or not isinstance(band, Sequence):
        raise TypeError(
            f"band must be a pair of finite floats (f_min, f_max), got {band!r}."
        )
    if len(band) != 2:
        raise ValueError(
            f"band must be a pair of finite floats (f_min, f_max), got {band!r}."
        )
    fmin = _as_finite("band[0]", band[0])
    fmax = _as_finite("band[1]", band[1])
    nyquist = 0.5 * float(fs)
    if fmax < fmin:
        raise ValueError(f"Invalid band (fmin, fmax)={band!r}.")
    if fmin < 0.0 or fmax > nyquist:
        raise ValueError(
            f"band must lie in [0, fs/2] = [0, {nyquist:g}] Hz, got {band!r}."
        )
    return (fmin, fmax)


def _optional_limit(
    name: str, value: Any, *, lo: float, hi: float | None, closed_lo: bool
) -> float | None:
    if value is None:
        return None
    number = _as_finite(name, value)
    too_small = number < lo if closed_lo else number <= lo
    too_large = hi is not None and number > hi
    if too_small or too_large:
        raise ValueError(f"{name} is outside the allowed range, got {value!r}.")
    return number


def _canonical_window(win: Any) -> str:
    if not isinstance(win, str):
        raise TypeError(f"win must be a window name string, got {win!r}.")
    lowered = win.lower()
    if lowered in ("hann", "hanning"):
        return "hann"
    if lowered == "kaiser":
        return "kaiser"
    if win in win_dict:
        return win
    for name in win_dict:
        if name.lower() == lowered:
            return name
    raise ValueError(
        f"Unknown window {win!r}. Use kaiser, hann, or a flat-top name such as HFT248D."
    )


def _parse_windows(windows: Any) -> tuple[str, ...]:
    if isinstance(windows, str) or not isinstance(windows, Iterable):
        raise TypeError(f"windows must be a sequence of window names, got {windows!r}.")
    names = []
    seen = set()
    for item in windows:
        name = _canonical_window(item)
        if name not in seen:
            names.append(name)
            seen.add(name)
    if not names:
        raise ValueError("windows must contain at least one window name.")
    return tuple(names)


def _validate_olap(olap: Any) -> str | float:
    if olap == "default":
        return "default"
    number = _as_finite("olap", olap)
    if not (0.0 <= number < 1.0):
        raise ValueError(f"olap must be 'default' or a float in [0, 1), got {olap!r}.")
    return number


def _reject_dense_overlap(olap: float) -> None:
    if not 0.0 <= olap < _MAX_OLAP:
        raise ValueError(
            f"resolved overlap {olap:g} is too close to 1. "
            "Start counts grow as 1/(1-olap), so the design search rejects "
            f"overlap >= {_MAX_OLAP:g}."
        )


def _effective_controls(settings: Mapping[str, Any]) -> tuple[float, int]:
    """Return the ``bmin`` and ``Lmin`` the chosen scheduler actually uses."""
    if settings["scheduler"] == "lpsd":
        return 1.0, 1
    return float(settings["bmin"]), int(settings["Lmin"])


def _validate_settings(
    settings: Mapping[str, Any], *, N: int, fs: float
) -> dict[str, Any]:
    """Return analyzer kwargs after rejecting values that can hang or explode."""
    unknown = [key for key in settings if key not in _SETTING_KEYS]
    if unknown:
        raise ValueError(
            "candidate settings contain unsupported keys: " + ", ".join(sorted(unknown))
        )
    parsed = dict(_BASELINE)
    parsed.update(dict(settings))
    bmin = _as_finite("bmin", parsed["bmin"])
    if bmin <= 0.0:
        raise ValueError(
            f"bmin must be positive, got {parsed['bmin']!r}. "
            "A zero or negative bmin can hang the logarithmic scheduler."
        )
    parsed["bmin"] = bmin
    parsed["Lmin"] = _as_positive_int("Lmin", parsed["Lmin"], hi=N)
    parsed["Jdes"] = _as_positive_int("Jdes", parsed["Jdes"], hi=_MAX_JDES)
    parsed["Kdes"] = _as_positive_int("Kdes", parsed["Kdes"], hi=_MAX_KDES)
    order = parsed["order"]
    if isinstance(order, bool) or order not in (-1, 0, 1, 2):
        raise ValueError(f"order must be one of {{-1, 0, 1, 2}}, got {order!r}.")
    parsed["order"] = int(order)
    parsed["win"] = _canonical_window(parsed["win"])
    parsed["olap"] = _validate_olap(parsed["olap"])
    if parsed.get("force_target_nf"):
        raise ValueError(
            "force_target_nf is not allowed in design candidates; "
            "the Jdes search can allocate repeated full-record plans."
        )
    parsed["force_target_nf"] = False
    if parsed["win"] == "kaiser":
        if parsed["psll"] is None:
            raise ValueError("PSLL must be specified for the Kaiser window.")
        parsed["psll"] = _as_finite("psll", parsed["psll"])
        if parsed["psll"] <= 0.0:
            raise ValueError(f"psll must be positive, got {parsed['psll']!r}.")
    else:
        parsed["psll"] = None
    if parsed["scheduler"] not in _SCHEDULERS:
        raise ValueError(
            f"scheduler must be a built-in plan name, got {parsed['scheduler']!r}."
        )
    missing = parsed.get("missing", "raise")
    if missing not in ("raise", "zero"):
        raise ValueError(f"missing must be 'raise' or 'zero', got {missing!r}.")
    parsed["missing"] = missing
    if parsed.get("band") is not None:
        parsed["band"] = _parse_band(parsed["band"], fs)
    return parsed


def _olap_key(olap: Any) -> tuple[int, float]:
    if olap == "default":
        return (0, 0.0)
    return (1, float(olap))


def _settings_key(settings: Mapping[str, Any]) -> tuple[Any, ...]:
    psll = settings.get("psll")
    return (
        str(settings["win"]),
        _olap_key(settings["olap"]),
        float(settings["bmin"]),
        int(settings["Lmin"]),
        int(settings["Jdes"]),
        int(settings["Kdes"]),
        int(settings["order"]),
        -1.0 if psll is None else float(psll),
        str(settings["scheduler"]),
    )


def _jdes_from_relative_spacing(N: int, relative_spacing: float) -> int:
    ratio = 0.5 * float(N)
    if ratio <= 1.0:
        return 1
    denom = math.log1p(float(relative_spacing))
    if denom <= 0.0:
        return _MAX_JDES
    value = math.log(ratio) / denom
    if not math.isfinite(value):
        return _MAX_JDES
    return min(_MAX_JDES, max(1, math.ceil(value)))


def _kdes_from_relative_std(max_relative_psd_std: float) -> int:
    """Seed the raw count with the independent-average target ``1/eps**2``."""
    eps = float(max_relative_psd_std)
    if eps >= 1.0:
        return 1
    square = eps * eps
    if square <= 0.0 or not math.isfinite(square):
        return _MAX_KDES
    count = 1.0 / square
    if not math.isfinite(count):
        return _MAX_KDES
    return min(_MAX_KDES, max(1, math.ceil(count)))


def _length_from_resolution(fs: float, resolution: float, N: int) -> int | None:
    """Segment length for a target spacing, or None when ``L`` would exceed ``N``."""
    if resolution <= 0.0:
        return None
    if resolution < float(fs) / float(N):
        return None
    raw = float(fs) / float(resolution)
    if not math.isfinite(raw) or raw > float(N):
        return None
    return min(int(N), max(1, math.ceil(raw)))


def _lmin_from_delay(
    delay_samples: int, max_delay_attenuation: float | None, N: int
) -> int | None:
    if delay_samples <= 0:
        return 1
    if max_delay_attenuation is None or max_delay_attenuation <= 0.0:
        length = delay_samples + 1
    else:
        ratio = float(delay_samples) / float(max_delay_attenuation)
        if not math.isfinite(ratio) or ratio > float(N):
            return None
        length = max(delay_samples + 1, math.ceil(ratio))
    if length > N:
        return None
    return max(1, length)


def _bmin_for_low_edge(N: int, fs: float, fmin: float) -> float:
    reach = float(fmin) * float(N) / float(fs)
    if reach <= 0.0:
        return float(_BASELINE["bmin"])
    return min(float(_BASELINE["bmin"]), reach)


def _emit(store: list[dict[str, Any]], seen: set, settings: dict[str, Any]) -> None:
    key = _settings_key(settings)
    if key in seen or len(store) >= _MAX_CANDIDATES:
        return
    seen.add(key)
    store.append(settings)


def _generated_candidates(
    *,
    N: int,
    fs: float,
    band: tuple[float, float],
    windows: Sequence[str],
    relative_spacing: float | None,
    max_spacing: float | None,
    max_enbw: float | None,
    max_relative_psd_std: float | None,
    max_white_bias: float | None,
    max_delay: float | None,
    max_delay_attenuation: float | None,
) -> list[dict[str, Any]]:
    """Build a bounded list from the requested windows and derived knobs."""
    delay_samples = 0 if max_delay is None else _integer_delay_samples(max_delay, fs)
    derived_jdes = (
        None
        if relative_spacing is None
        else _jdes_from_relative_spacing(N, relative_spacing)
    )
    derived_kdes = (
        None
        if max_relative_psd_std is None
        else _kdes_from_relative_std(max_relative_psd_std)
    )
    derived_lmin = 1
    if max_spacing is not None:
        spacing_lmin = _length_from_resolution(fs, max_spacing, N)
        if spacing_lmin is not None:
            derived_lmin = max(derived_lmin, spacing_lmin)
    if max_enbw is not None:
        enbw_lmin = _length_from_resolution(fs, max_enbw, N)
        if enbw_lmin is not None:
            derived_lmin = max(derived_lmin, enbw_lmin)
    if max_delay is not None:
        delay_lmin = _lmin_from_delay(delay_samples, max_delay_attenuation, N)
        if delay_lmin is not None:
            derived_lmin = max(derived_lmin, delay_lmin)
    derived_bmin = _bmin_for_low_edge(N, fs, band[0])

    store: list[dict[str, Any]] = []
    seen: set = set()

    def base_for(win: str) -> dict[str, Any]:
        settings = dict(_BASELINE)
        settings["win"] = win
        settings["band"] = band
        settings["order"] = 0
        if win != "kaiser":
            settings["psll"] = None
        return settings

    def with_updates(win: str, **updates: Any) -> dict[str, Any]:
        settings = base_for(win)
        settings.update(updates)
        return settings

    for win in windows:
        _emit(store, seen, base_for(win))

    if "kaiser" in windows:
        for psll in _KAISER_PSLL:
            _emit(store, seen, with_updates("kaiser", psll=float(psll)))

    for win in windows:
        if derived_jdes is not None:
            _emit(store, seen, with_updates(win, Jdes=int(derived_jdes)))
        if derived_kdes is not None:
            _emit(store, seen, with_updates(win, Kdes=int(derived_kdes)))
        if derived_lmin > 1:
            _emit(store, seen, with_updates(win, Lmin=int(derived_lmin)))
        if derived_bmin < float(_BASELINE["bmin"]):
            _emit(store, seen, with_updates(win, bmin=float(derived_bmin)))
        for bmin in _BMIN_CHOICES:
            if bmin * fs / N <= band[0] + _EDGE_ATOL:
                _emit(store, seen, with_updates(win, bmin=float(bmin)))
        if max_white_bias is not None:
            _emit(
                store, seen, with_updates(win, bmin=max(float(_BASELINE["bmin"]), 2.0))
            )
        if max_relative_psd_std is not None:
            _emit(store, seen, with_updates(win, olap=0.75))

        combined: dict[str, Any] = {}
        if derived_jdes is not None:
            combined["Jdes"] = int(derived_jdes)
        if derived_kdes is not None:
            combined["Kdes"] = int(derived_kdes)
        if derived_lmin > 1:
            combined["Lmin"] = int(derived_lmin)
        if derived_bmin < float(_BASELINE["bmin"]):
            combined["bmin"] = float(derived_bmin)
        elif max_white_bias is not None and 4.0 * fs / N <= band[0] + _EDGE_ATOL:
            combined["bmin"] = 4.0
        if max_relative_psd_std is not None:
            combined["olap"] = 0.75
        if combined:
            _emit(store, seen, with_updates(win, **combined))

    return store


def _dummy_analyzer(N: int, fs: float, settings: Mapping[str, Any]) -> SpectrumAnalyzer:
    kwargs = {key: settings[key] for key in _SETTING_KEYS if key in settings}
    analyzer = SpectrumAnalyzer(np.zeros(int(N), dtype=np.float64), float(fs), **kwargs)
    _reject_dense_overlap(analyzer.config["final_olap"])
    return analyzer


def _violation(
    name: str,
    message: str,
    *,
    frequency: float | None = None,
    value: float | None = None,
    limit: float | None = None,
) -> ConstraintViolation:
    return ConstraintViolation(name, frequency, value, limit, message)


def _allowed_edge_gap(
    frequency: float,
    local_r: float,
    *,
    max_spacing: float | None,
    relative_spacing: float | None,
) -> float:
    gaps = [float(local_r)]
    if max_spacing is not None:
        gaps.append(float(max_spacing))
    if relative_spacing is not None:
        gaps.append(float(relative_spacing) * max(float(frequency), _EDGE_ATOL))
    return min(gaps)


def _failed(
    settings: dict[str, Any], violations: list[ConstraintViolation]
) -> DesignCandidate:
    return DesignCandidate(dict(settings), None, False, tuple(violations), None)


def _row_violations(
    name: str,
    freq: np.ndarray,
    values: np.ndarray,
    limit: float,
    message: str,
    *,
    absolute: bool = False,
) -> list[ConstraintViolation]:
    found = []
    for i, raw in enumerate(np.asarray(values, dtype=np.float64).tolist()):
        value = abs(raw) if absolute else raw
        if value > limit + _EDGE_ATOL:
            found.append(
                _violation(
                    name,
                    message.format(value=value, limit=limit),
                    frequency=float(freq[i]),
                    value=float(value),
                    limit=float(limit),
                )
            )
    return found


def _score_candidate(
    *,
    N: int,
    fs: float,
    band: tuple[float, float],
    settings: dict[str, Any],
    relative_spacing: float | None,
    max_spacing: float | None,
    max_enbw: float | None,
    max_relative_psd_std: float | None,
    max_white_bias: float | None,
    max_delay: float | None,
    max_delay_attenuation: float | None,
    max_adjacent_correlation: float | None,
    max_work: int | None,
) -> DesignCandidate:
    violations: list[ConstraintViolation] = []
    fmin, fmax = band
    bmin_used, _lmin_used = _effective_controls(settings)
    reach = bmin_used * float(fs) / float(N)
    if reach > fmin + _EDGE_ATOL:
        violations.append(
            _violation(
                "low_end_reach",
                (
                    f"bmin*fs/N = {reach:g} Hz lies above the band start "
                    f"{fmin:g} Hz, so the low edge is unreachable."
                ),
                frequency=fmin,
                value=reach,
                limit=fmin,
            )
        )

    try:
        analyzer = _dummy_analyzer(N, fs, settings)
        plan = analyzer.spectral_plan()
        digest = plan.digest()
        diagnostics = diagnose_plan(
            analyzer,
            max_delay=max_delay,
            adjacent=max_adjacent_correlation is not None,
        )
    except ValueError as exc:
        text = str(exc)
        if "No frequencies" not in text and "band" not in text.lower():
            raise
        violations.append(
            _violation(
                "missing_band",
                (
                    f"The plan has no frequencies in [{fmin:g}, {fmax:g}] Hz. "
                    "A missing target is not a success."
                ),
            )
        )
        return _failed(settings, violations)

    freq = np.asarray(diagnostics.plan.f, dtype=np.float64)
    spacing = np.asarray(diagnostics.plan.r, dtype=np.float64)
    first_gap = float(freq[0] - fmin)
    last_gap = float(fmax - freq[-1])
    first_allow = _allowed_edge_gap(
        float(freq[0]),
        float(spacing[0]),
        max_spacing=max_spacing,
        relative_spacing=relative_spacing,
    )
    last_allow = _allowed_edge_gap(
        float(freq[-1]),
        float(spacing[-1]),
        max_spacing=max_spacing,
        relative_spacing=relative_spacing,
    )
    if first_gap > first_allow + _EDGE_ATOL:
        violations.append(
            _violation(
                "low_edge",
                (
                    f"The first in-band frequency {float(freq[0]):g} Hz is "
                    f"{first_gap:g} Hz above the band start {fmin:g} Hz."
                ),
                frequency=fmin,
                value=float(freq[0]),
                limit=fmin,
            )
        )
    if last_gap > last_allow + _EDGE_ATOL:
        violations.append(
            _violation(
                "high_edge",
                (
                    f"The last in-band frequency {float(freq[-1]):g} Hz is "
                    f"{last_gap:g} Hz below the band end {fmax:g} Hz."
                ),
                frequency=fmax,
                value=float(freq[-1]),
                limit=fmax,
            )
        )

    if max_spacing is not None:
        violations.extend(
            _row_violations(
                "max_spacing",
                freq,
                spacing,
                max_spacing,
                "Fourier spacing {value:g} Hz exceeds max_spacing={limit:g} Hz.",
            )
        )
        hops = np.diff(freq)
        if hops.size:
            violations.extend(
                _row_violations(
                    "max_spacing",
                    freq[:-1],
                    hops,
                    max_spacing,
                    "Neighbor hop {value:g} Hz exceeds max_spacing={limit:g} Hz.",
                )
            )
    if relative_spacing is not None:
        relative = spacing / np.maximum(freq, _EDGE_ATOL)
        violations.extend(
            _row_violations(
                "relative_spacing",
                freq,
                relative,
                relative_spacing,
                "Relative spacing {value:g} exceeds relative_spacing={limit:g}.",
            )
        )
    if max_enbw is not None:
        violations.extend(
            _row_violations(
                "max_enbw",
                freq,
                diagnostics.enbw,
                max_enbw,
                "Effective ENBW {value:g} Hz exceeds max_enbw={limit:g} Hz.",
            )
        )
    if max_relative_psd_std is not None:
        violations.extend(
            _row_violations(
                "max_relative_psd_std",
                freq,
                diagnostics.relative_psd_std,
                max_relative_psd_std,
                "Relative PSD std {value:g} exceeds max_relative_psd_std={limit:g}.",
            )
        )
    if max_white_bias is not None:
        bias = 1.0 - np.asarray(diagnostics.white_gain, dtype=np.float64)
        violations.extend(
            _row_violations(
                "max_white_bias",
                freq,
                bias,
                max_white_bias,
                "White-noise bias {value:g} exceeds max_white_bias={limit:g}.",
            )
        )
    if max_delay is not None and max_delay_attenuation is not None:
        min_gain = 1.0 - float(max_delay_attenuation)
        delay_gain = np.asarray(diagnostics.delay_gain, dtype=np.float64)
        for i, value in enumerate(delay_gain.tolist()):
            if value + _EDGE_ATOL < min_gain:
                violations.append(
                    _violation(
                        "max_delay_attenuation",
                        (
                            f"Delay gain {value:g} is below "
                            f"{min_gain:g} at lag {max_delay:g} s."
                        ),
                        frequency=float(freq[i]),
                        value=float(value),
                        limit=float(min_gain),
                    )
                )
    if max_adjacent_correlation is not None:
        corr = np.asarray(diagnostics.adjacent_correlation, dtype=np.float64)
        if corr.size:
            violations.extend(
                _row_violations(
                    "max_adjacent_correlation",
                    freq[:-1],
                    corr,
                    max_adjacent_correlation,
                    (
                        "Neighboring correlation {value:g} exceeds "
                        "max_adjacent_correlation={limit:g}."
                    ),
                    absolute=True,
                )
            )
    if max_work is not None and int(diagnostics.work) > int(max_work):
        violations.append(
            _violation(
                "max_work",
                f"Work {int(diagnostics.work)} exceeds max_work={int(max_work)}.",
                value=float(diagnostics.work),
                limit=float(max_work),
            )
        )

    return DesignCandidate(
        settings=dict(settings),
        diagnostics=diagnostics,
        feasible=len(violations) == 0,
        violations=tuple(violations),
        digest=digest,
    )


def _rank_key(candidate: DesignCandidate) -> tuple[Any, ...]:
    work = (
        int(candidate.diagnostics.work) if candidate.diagnostics is not None else 2**62
    )
    return (0 if candidate.feasible else 1, work, _settings_key(candidate.settings))


def _spacing_std_conflict_note(
    *,
    N: int,
    fs: float,
    max_spacing: float | None,
    max_relative_psd_std: float | None,
    candidates: Sequence[DesignCandidate],
) -> str | None:
    if max_spacing is None or max_relative_psd_std is None:
        return None
    if float(max_spacing) < float(fs) / float(N):
        return (
            f"max_spacing={max_spacing:g} Hz is finer than fs/N={fs / N:g} Hz, "
            "the finest Fourier spacing on this record."
        )
    length = _length_from_resolution(fs, max_spacing, N)
    if length is None:
        length = int(N)
    met_spacing = [
        candidate
        for candidate in candidates
        if candidate.diagnostics is not None
        and all(item.name != "max_spacing" for item in candidate.violations)
    ]
    if not met_spacing:
        return (
            f"No candidate kept Fourier spacing at or below {max_spacing:g} Hz. "
            f"That spacing needs L>={length} on this record."
        )
    best_std = min(
        float(np.max(candidate.diagnostics.relative_psd_std))
        for candidate in met_spacing
    )
    if best_std > max_relative_psd_std:
        return (
            f"Candidates that met max_spacing={max_spacing:g} Hz still had "
            f"relative PSD std at least {best_std:g}, above "
            f"max_relative_psd_std={max_relative_psd_std:g}. "
            "On this record, finer spacing and tighter scatter conflict."
        )
    return None


def _practical_reasons(
    *,
    recommended: DesignCandidate | None,
    candidates: Sequence[DesignCandidate],
    N: int,
    fs: float,
    band: tuple[float, float],
    max_spacing: float | None,
    max_relative_psd_std: float | None,
    extra_verified: bool | None,
    extra_N: int | None,
) -> tuple[str, ...]:
    reasons = [
        (
            f"Searched {len(candidates)} candidate setting(s) on N={N}, "
            f"fs={fs:g} Hz, band=({band[0]:g}, {band[1]:g}) Hz."
        )
    ]
    if recommended is not None:
        reasons.append(
            "Recommended the feasible candidate with the smallest work "
            f"sum(K L)={recommended.diagnostics.work}."
        )
        reasons.append(
            "The ranking uses only this finite candidate set and is not a "
            "global optimum."
        )
        return tuple(reasons)

    reasons.append(
        "No candidate in this finite search met every requirement. "
        "That outcome is not a proof that the requirements are physically "
        "impossible."
    )
    conflict = _spacing_std_conflict_note(
        N=N,
        fs=fs,
        max_spacing=max_spacing,
        max_relative_psd_std=max_relative_psd_std,
        candidates=candidates,
    )
    if conflict is not None:
        reasons.append(conflict)
    names = []
    for candidate in candidates:
        for item in candidate.violations:
            if item.name not in names:
                names.append(item.name)
    if names:
        reasons.append("Failed requirements included: " + ", ".join(names) + ".")
    if extra_N is not None:
        if extra_verified:
            reasons.append(
                f"Replanning with N={extra_N} produced a feasible candidate."
            )
        else:
            reasons.append(
                f"Replanning with N={extra_N} still found no feasible candidate."
            )
    else:
        reasons.append(
            "A longer record can be checked by calling design_spectrum again "
            "with a larger N, or by passing try_N."
        )
    return tuple(reasons)


def design_spectrum(
    *,
    N: int,
    fs: float,
    band: tuple[float, float],
    relative_spacing: float | None = None,
    max_spacing: float | None = None,
    max_enbw: float | None = None,
    max_relative_psd_std: float | None = None,
    max_white_bias: float | None = None,
    max_delay: float | None = None,
    max_delay_attenuation: float | None = None,
    max_adjacent_correlation: float | None = None,
    max_work: int | None = None,
    windows: Sequence[str] = ("kaiser", "hann"),
    candidates: Iterable[Mapping[str, Any]] | None = None,
    try_N: int | None = None,
) -> DesignResult:
    """Choose analyzer settings from measurement requirements.

    The search uses record length, sampling rate, window response, and the
    requested limits. It does not read observed amplitudes. Each candidate
    is a ``SpectrumAnalyzer`` setting dict. Diagnostics come from
    ``diagnose_plan`` on a zero dummy record of length ``N``.

    Parameters
    ----------
    N : int
        Record length in samples. Must be a positive integer.
    fs : float
        Sampling frequency in Hz. Must be positive and finite.
    band : tuple of float
        Inclusive frequency limits ``(f_min, f_max)`` in Hz, inside
        ``[0, fs/2]``.
    relative_spacing : float, optional
        Maximum ``(fs / L) / f``. Defaults to None, which skips this limit.
    max_spacing : float, optional
        Maximum Fourier spacing ``fs / L`` in Hz. Defaults to None.
    max_enbw : float, optional
        Maximum effective noise bandwidth in Hz. Defaults to None.
    max_relative_psd_std : float, optional
        Maximum relative standard deviation of the one-sided PSD for real
        Gaussian white noise. Defaults to None.
    max_white_bias : float, optional
        Maximum white-noise bias ``1 - white_gain``. Defaults to None.
    max_delay : float, optional
        Lag in seconds for the delayed-readout gain. Must be an integer
        number of samples. Required when ``max_delay_attenuation`` is set.
    max_delay_attenuation : float, optional
        Maximum allowed drop ``1 - delay_gain`` at ``max_delay``. Defaults
        to None.
    max_adjacent_correlation : float, optional
        Maximum absolute white-noise correlation of neighboring PSD bins.
        Defaults to None.
    max_work : int, optional
        Maximum ``sum(K L)`` on the band rows. Defaults to None.
    windows : sequence of str, optional
        Window names used when generating candidates. Defaults to
        ``("kaiser", "hann")``. Windows that are not listed are omitted.
    candidates : iterable of dict, optional
        Explicit ``SpectrumAnalyzer`` keyword dicts. When given, the
        generator is skipped. Each dict is validated before scheduling.
    try_N : int, optional
        Longer record length to replan when the search on ``N`` fails.
        Defaults to None, which skips the extra plan.

    Returns
    -------
    DesignResult
        ``recommended`` is None when no candidate is feasible.
        ``candidates`` holds every scored setting.

    Raises
    ------
    TypeError
        If ``windows`` or a candidate is the wrong type.
    ValueError
        If ``N``, ``fs``, ``band``, a limit, a window, or a candidate
        setting is invalid, including ``bmin <= 0``, a boolean integer,
        ``force_target_nf``, or a resolved overlap ``>= 0.99``.

    Notes
    -----
    One-sided densities follow ``compute_spectrum``. ``relative_psd_std``
    is the exact real-Gaussian white value from ``diagnose_plan``, not an
    interval and not a colored-noise variance.

    Low-end reach uses the scheduler's actual ``bmin``. ``lpsd`` ignores
    ``bmin`` and ``Lmin`` and uses 1. Both band edges and the spacing
    inside the band are checked. An empty band is a failure.

    Generated candidates stay bounded, keep detrend order 0, and use only
    the requested windows. The generator writes a baseline, Kaiser
    ``psll`` values when Kaiser is requested, ``bmin`` values 4 and 8 when
    those starts still reach the band, and one-at-a-time plus joint
    choices derived from the requirements. It does not form a cartesian
    product and it does not add a scheduler.

    ``Jdes`` and ``Kdes`` seeds are heuristics and are capped. The
    ``Kdes`` seed is ``1/eps**2`` effective counts. Spacing finer than
    ``fs/N`` does not raise ``Lmin`` to ``N``. Resolved overlap, including
    default Kaiser overlap, must stay below 0.99 so start vectors cannot
    grow as ``1/(1-olap)``. ``N`` is capped at 10_000_000.
    """
    N = _as_positive_int("N", N, hi=_MAX_RECORD)
    fs = _as_finite("fs", fs)
    if fs <= 0.0:
        raise ValueError(f"fs must be a positive finite float, got {fs!r}.")
    band = _parse_band(band, fs)
    relative_spacing = _optional_limit(
        "relative_spacing", relative_spacing, lo=0.0, hi=None, closed_lo=False
    )
    max_spacing = _optional_limit(
        "max_spacing", max_spacing, lo=0.0, hi=None, closed_lo=False
    )
    max_enbw = _optional_limit("max_enbw", max_enbw, lo=0.0, hi=None, closed_lo=False)
    max_relative_psd_std = _optional_limit(
        "max_relative_psd_std",
        max_relative_psd_std,
        lo=0.0,
        hi=None,
        closed_lo=False,
    )
    max_white_bias = _optional_limit(
        "max_white_bias", max_white_bias, lo=0.0, hi=1.0, closed_lo=True
    )
    max_adjacent_correlation = _optional_limit(
        "max_adjacent_correlation",
        max_adjacent_correlation,
        lo=0.0,
        hi=1.0,
        closed_lo=True,
    )
    if max_delay is not None:
        max_delay = _as_finite("max_delay", max_delay)
        _integer_delay_samples(max_delay, fs)
    if max_delay_attenuation is not None:
        max_delay_attenuation = _optional_limit(
            "max_delay_attenuation",
            max_delay_attenuation,
            lo=0.0,
            hi=1.0,
            closed_lo=True,
        )
        if max_delay is None:
            raise ValueError("max_delay_attenuation requires max_delay.")
    if max_work is not None:
        max_work = _as_positive_int("max_work", max_work)
    windows = _parse_windows(windows)
    if try_N is not None:
        try_N = _as_positive_int("try_N", try_N, hi=_MAX_RECORD)
        if try_N <= N:
            raise ValueError(f"try_N must be larger than N={N}, got {try_N!r}.")

    if candidates is None:
        raw_candidates = _generated_candidates(
            N=N,
            fs=fs,
            band=band,
            windows=windows,
            relative_spacing=relative_spacing,
            max_spacing=max_spacing,
            max_enbw=max_enbw,
            max_relative_psd_std=max_relative_psd_std,
            max_white_bias=max_white_bias,
            max_delay=max_delay,
            max_delay_attenuation=max_delay_attenuation,
        )
    else:
        raw_candidates = []
        for index, item in enumerate(candidates):
            if not isinstance(item, Mapping):
                raise TypeError(
                    f"candidates[{index}] must be a dict of SpectrumAnalyzer kwargs."
                )
            raw_candidates.append(dict(item))
        if not raw_candidates:
            raise ValueError("candidates must contain at least one setting dict.")

    scored: list[DesignCandidate] = []
    for raw in raw_candidates:
        settings = _validate_settings(raw, N=N, fs=fs)
        settings["band"] = band
        scored.append(
            _score_candidate(
                N=N,
                fs=fs,
                band=band,
                settings=settings,
                relative_spacing=relative_spacing,
                max_spacing=max_spacing,
                max_enbw=max_enbw,
                max_relative_psd_std=max_relative_psd_std,
                max_white_bias=max_white_bias,
                max_delay=max_delay,
                max_delay_attenuation=max_delay_attenuation,
                max_adjacent_correlation=max_adjacent_correlation,
                max_work=max_work,
            )
        )

    scored.sort(key=_rank_key)
    feasible = tuple(candidate for candidate in scored if candidate.feasible)
    recommended = feasible[0] if feasible else None
    alternatives = feasible[1:] if feasible else ()

    extra_verified: bool | None = None
    extra_duration: float | None = None
    if recommended is None and try_N is not None:
        extra_duration = (float(try_N) - float(N)) / float(fs)
        replay_candidates = None
        if candidates is not None:
            replay_candidates = [dict(candidate.settings) for candidate in scored]
        longer = design_spectrum(
            N=try_N,
            fs=fs,
            band=band,
            relative_spacing=relative_spacing,
            max_spacing=max_spacing,
            max_enbw=max_enbw,
            max_relative_psd_std=max_relative_psd_std,
            max_white_bias=max_white_bias,
            max_delay=max_delay,
            max_delay_attenuation=max_delay_attenuation,
            max_adjacent_correlation=max_adjacent_correlation,
            max_work=max_work,
            windows=windows,
            candidates=replay_candidates,
            try_N=None,
        )
        extra_verified = longer.recommended is not None

    reasons = _practical_reasons(
        recommended=recommended,
        candidates=scored,
        N=N,
        fs=fs,
        band=band,
        max_spacing=max_spacing,
        max_relative_psd_std=max_relative_psd_std,
        extra_verified=extra_verified,
        extra_N=try_N if recommended is None else None,
    )
    return DesignResult(
        recommended=recommended,
        alternatives=alternatives,
        candidates=tuple(scored),
        reasons=reasons,
        N=N,
        fs=fs,
        band=band,
        extra_N=try_N if recommended is None else None,
        extra_duration=extra_duration,
        extra_verified=extra_verified,
    )
