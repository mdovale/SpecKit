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
"""JSON summaries of the one-sided spectrum estimator.

Each function returns a short dict. The samples and the spectrum stay in
files. Spectral densities are one-sided. A cross-spectrum is
``Gxy = X * conj(Y)``, with channel 0 as ``X``. This module does not
import ``mcp``.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
import time
from importlib.metadata import PackageNotFoundError, version
from typing import Any, Callable, Dict, Optional, Sequence

import numpy as np

from speckit.analysis import SpectrumAnalyzer, compute_single_bin
from speckit.flattop import win_dict
from speckit.spectral import integral_rms

_WIN_NAMES = ("kaiser", "hann", *tuple(win_dict))
_SCHEDULERS = ("lpsd", "ltf", "vectorized_ltf", "new_ltf")
_SHAPE = "accepted shapes are a 1D series, or (2, N) or (N, 2) with layout 'channels'"
_REPORT_KEYS = (
    "nf",
    "f_min",
    "f_max",
    "L_min",
    "L_max",
    "K_median",
    "olap_min",
    "olap_max",
    "n_k1",
    "n_L_at_bound",
)


def plan_spectrum(
    path: str,
    fs: float,
    *,
    layout: str = "series",
    win: Optional[str] = None,
    psll: Optional[float] = None,
    olap: Optional[float] = None,
    order: Optional[int] = None,
    Jdes: Optional[int] = None,
    Kdes: Optional[int] = None,
    bmin: Optional[float] = None,
    Lmin: Optional[int] = None,
    scheduler: Optional[str] = None,
    band: Optional[Sequence[float]] = None,
    missing: Optional[str] = None,
    plan_json: Optional[str] = None,
) -> Dict[str, Any]:
    """Plans a one-sided spectrum. Gxy = X * conj(Y).

    Builds the frequency plan and returns its counts, the segment-sample
    cost ``work``, and the two SHA-256 digests. Does not run the kernel
    and does not write an archive. Omitted estimator arguments leave the
    library defaults.

    Parameters
    ----------
    path : str
        ``.npy`` file. One axis is one series. ``layout='channels'``
        accepts shape ``(2, N)`` or ``(N, 2)``.
    fs : float
        Sampling frequency in Hz. Must be positive and finite.
    layout : str, optional
        ``series`` (default) or ``channels``.
    win : str, optional
        ``kaiser``, ``hann``, or a flat-top name. Omitted leaves Kaiser.
    psll : float, optional
        Kaiser peak-sidelobe level in dB. Omitted leaves 200.
    olap : float, optional
        Fractional overlap in ``[0, 1)``. Omitted leaves the window default.
    order : int, optional
        Detrend order, one of ``-1, 0, 1, 2``. Omitted leaves 0.
    Jdes : int, optional
        Desired bin count. Omitted leaves 500.
    Kdes : int, optional
        Desired segment count. Omitted leaves 100.
    bmin : float, optional
        Minimum fractional bin. Omitted leaves 1.
    Lmin : int, optional
        Minimum segment length. Omitted leaves 1.
    scheduler : str, optional
        ``lpsd``, ``ltf``, ``vectorized_ltf``, or ``new_ltf``. Omitted
        leaves ``vectorized_ltf``.
    band : sequence of float, optional
        ``(fmin, fmax)`` in Hz. Omitted leaves the full band.
    missing : str, optional
        ``raise`` or ``zero``. Omitted leaves ``raise``.
    plan_json : str, optional
        Path for ``SpectralPlan.to_json()``. The default writes nothing,
        because the file stores every segment start.

    Returns
    -------
    dict
        ``SpectralPlan.report`` counts except ``text``, plus ``work``,
        the resolved window settings, ``plan_sha256``, ``data_sha256``,
        ``n_replaced``, and ``psd`` (``one-sided``). No spectral array.

    Raises
    ------
    ValueError
        If the path, the shape, ``fs``, or an estimator name is refused,
        or if the series has a non-finite sample and ``missing`` is
        ``raise``. The non-finite message is the analyzer's, including
        the count.
    """
    if plan_json is not None:
        _check_directory(plan_json)
    samples = _load_npy(path, layout)
    data_hash = _data_hash(samples)
    analyzer = SpectrumAnalyzer(
        samples,
        _fs(fs),
        **_estimator_kwargs(
            win, psll, olap, order, Jdes, Kdes, bmin, Lmin, scheduler, band, missing
        ),
    )
    plan = analyzer.spectral_plan()
    if plan_json is not None:
        text = plan.to_json()
        _replace(plan_json, lambda handle: handle.write(text.encode("utf-8")))
    channels = 2 if analyzer.iscsd else 1
    return _plain(_summary(plan, analyzer.n_replaced, data_hash, channels))


def compute_spectrum(
    path: str,
    fs: float,
    out: str,
    *,
    layout: str = "series",
    win: Optional[str] = None,
    psll: Optional[float] = None,
    olap: Optional[float] = None,
    order: Optional[int] = None,
    Jdes: Optional[int] = None,
    Kdes: Optional[int] = None,
    bmin: Optional[float] = None,
    Lmin: Optional[int] = None,
    scheduler: Optional[str] = None,
    band: Optional[Sequence[float]] = None,
    missing: Optional[str] = None,
    plan_json: Optional[str] = None,
) -> Dict[str, Any]:
    """Computes a one-sided spectrum and writes an archive. Gxy = X * conj(Y).

    The archive holds the same arrays as ``speckit spectrum``. The dict
    is the plan summary plus ``elapsed_s``, ``out``, and ``meta``. It
    does not contain a spectral array.

    Parameters
    ----------
    path : str
        ``.npy`` file. One axis is one series. ``layout='channels'``
        accepts shape ``(2, N)`` or ``(N, 2)``.
    fs : float
        Sampling frequency in Hz. Must be positive and finite.
    out : str
        Archive path. Must end in ``.npz``.
    layout : str, optional
        ``series`` (default) or ``channels``.
    win : str, optional
        ``kaiser``, ``hann``, or a flat-top name. Omitted leaves Kaiser.
    psll : float, optional
        Kaiser peak-sidelobe level in dB. Omitted leaves 200.
    olap : float, optional
        Fractional overlap in ``[0, 1)``. Omitted leaves the window default.
    order : int, optional
        Detrend order, one of ``-1, 0, 1, 2``. Omitted leaves 0.
    Jdes : int, optional
        Desired bin count. Omitted leaves 500.
    Kdes : int, optional
        Desired segment count. Omitted leaves 100.
    bmin : float, optional
        Minimum fractional bin. Omitted leaves 1.
    Lmin : int, optional
        Minimum segment length. Omitted leaves 1.
    scheduler : str, optional
        ``lpsd``, ``ltf``, ``vectorized_ltf``, or ``new_ltf``. Omitted
        leaves ``vectorized_ltf``.
    band : sequence of float, optional
        ``(fmin, fmax)`` in Hz. Omitted leaves the full band.
    missing : str, optional
        ``raise`` or ``zero``. Omitted leaves ``raise``.
    plan_json : str, optional
        Path for ``SpectralPlan.to_json()``. The default writes nothing.

    Returns
    -------
    dict
        Plan summary, ``elapsed_s``, ``out``, ``n_replaced``, and
        ``meta``. ``meta`` matches the command-line archive record.

    Raises
    ------
    ValueError
        If ``out`` does not end in ``.npz``, a destination directory is
        missing, or the series is refused. A refusal does not replace an
        archive already at ``out``.
    """
    if not os.fspath(out).endswith(".npz"):
        raise ValueError("out must be a path ending in .npz.")
    _check_directory(out)
    if plan_json is not None:
        _check_directory(plan_json)
    samples = _load_npy(path, layout)
    data_hash = _data_hash(samples)
    analyzer = SpectrumAnalyzer(
        samples,
        _fs(fs),
        **_estimator_kwargs(
            win, psll, olap, order, Jdes, Kdes, bmin, Lmin, scheduler, band, missing
        ),
    )
    plan = analyzer.spectral_plan()
    started = time.perf_counter()
    result = analyzer.compute()
    elapsed = time.perf_counter() - started
    channels = 2 if analyzer.iscsd else 1
    meta = _meta(plan, _package_version(), analyzer.n_replaced, data_hash, channels)
    _replace(out, lambda handle: _save_archive(handle, result, meta, channels))
    if plan_json is not None:
        text = plan.to_json()
        _replace(plan_json, lambda handle: handle.write(text.encode("utf-8")))
    payload = _summary(plan, analyzer.n_replaced, data_hash, channels)
    payload["elapsed_s"] = float(elapsed)
    payload["out"] = os.fspath(out)
    payload["meta"] = meta
    return _plain(payload)


def probe_bin(
    path: str,
    fs: float,
    freq: float,
    *,
    fres: Optional[float] = None,
    L: Optional[int] = None,
    layout: str = "series",
    win: Optional[str] = None,
    psll: Optional[float] = None,
    olap: Optional[float] = None,
    order: Optional[int] = None,
    bmin: Optional[float] = None,
    Lmin: Optional[int] = None,
    scheduler: Optional[str] = None,
    band: Optional[Sequence[float]] = None,
    missing: Optional[str] = None,
) -> Dict[str, Any]:
    """Estimates one bin of a one-sided spectrum. Gxy = X * conj(Y).

    Calls ``compute_single_bin`` with ``storage='summary'``. Either
    ``fres`` or ``L`` is required.

    Parameters
    ----------
    path : str
        ``.npy`` file. One axis is one series. ``layout='channels'``
        accepts shape ``(2, N)`` or ``(N, 2)``.
    fs : float
        Sampling frequency in Hz. Must be positive and finite.
    freq : float
        Fourier frequency in Hz.
    fres : float, optional
        Frequency resolution in Hz. Provide this or ``L``, not both.
    L : int, optional
        Segment length in samples. Provide this or ``fres``, not both.
    layout : str, optional
        ``series`` (default) or ``channels``.
    win : str, optional
        ``kaiser``, ``hann``, or a flat-top name. Omitted leaves Kaiser.
    psll : float, optional
        Kaiser peak-sidelobe level in dB. Omitted leaves 200.
    olap : float, optional
        Fractional overlap in ``[0, 1)``. Omitted leaves the window default.
    order : int, optional
        Detrend order, one of ``-1, 0, 1, 2``. Omitted leaves 0.
    bmin : float, optional
        Minimum fractional bin. Omitted leaves 1.
    Lmin : int, optional
        Minimum segment length. Omitted leaves 1.
    scheduler : str, optional
        ``lpsd``, ``ltf``, ``vectorized_ltf``, or ``new_ltf``. Omitted
        leaves ``vectorized_ltf``.
    band : sequence of float, optional
        ``(fmin, fmax)`` in Hz. Omitted leaves the full band.
    missing : str, optional
        ``raise`` or ``zero``. Omitted leaves ``raise``.

    Returns
    -------
    dict
        ``f``, ``Gxx``, ``asd`` (``sqrt(Gxx)``), ``nu``, ``L``, and
        ``K``. Two channels add ``Gyy``, ``Gxy_re``, and ``Gxy_im``.

    Raises
    ------
    ValueError
        If the series is refused, or if ``fres`` and ``L`` are both set
        or both omitted. That second check is ``compute_single_bin``.
    """
    samples = _load_npy(path, layout)
    result = compute_single_bin(
        samples,
        _fs(fs),
        freq,
        fres=fres,
        L=None if L is None else _as_int("L", L),
        storage="summary",
        **_estimator_kwargs(
            win,
            psll,
            olap,
            order,
            None,
            None,
            bmin,
            Lmin,
            scheduler,
            band,
            missing,
        ),
    )
    gxx = np.asarray(result.Gxx, dtype=np.float64).reshape(-1)[0]
    payload: Dict[str, Any] = {
        "psd": "one-sided",
        "csd": "X*conj(Y)",
        "channels": 2 if result.iscsd else 1,
        "f": _scalar(result.f),
        "Gxx": float(gxx),
        "asd": float(np.sqrt(gxx)),
        "nu": _scalar(result.nu),
        "L": _iscalar(result.L),
        "K": _iscalar(result.K),
    }
    if result.iscsd:
        gxy = np.asarray(result.Gxy).reshape(-1)[0]
        payload["Gyy"] = _scalar(result.Gyy)
        payload["Gxy_re"] = float(np.real(gxy))
        payload["Gxy_im"] = float(np.imag(gxy))
    return _plain(payload)


def read_spectrum(
    path: str,
    *,
    fmin: Optional[float] = None,
    fmax: Optional[float] = None,
    freq: Optional[float] = None,
) -> Dict[str, Any]:
    """Reads a one-sided spectrum archive and summarizes a band. Gxy = X * conj(Y).

    Loads ``.npz`` with ``allow_pickle=False``. The band is the bins with
    ``fmin <= f <= fmax``. The RMS is ``integral_rms`` of ``sqrt(Gxx)``
    over that same interval, and only for one channel.

    Parameters
    ----------
    path : str
        Archive written by ``compute_spectrum`` or ``speckit spectrum``.
    fmin, fmax : float, optional
        Band limits in Hz. Omit both to use the whole grid. Pass both, or
        neither.
    freq : float, optional
        A frequency in Hz. The result adds the nearest bin, the minimum
        of ``|f - freq|`` on the whole grid.

    Returns
    -------
    dict
        ``meta`` and the counts visible from ``f``, ``L``, and ``K``.
        One channel adds ``n_band``, ``gxx_median``,
        ``gxx_over_2_median``, and ``rms``. Two channels add ``n_band``,
        ``gxx_median``, ``gyy_median``, ``gxy_re_median``, and
        ``gxy_im_median``, and omit ``rms``. ``nearest`` holds one bin
        when ``freq`` is set.

    Raises
    ------
    ValueError
        If the file is not an archive with ``f``, ``Gxx``, ``nu``, ``L``,
        ``K``, and ``meta``, or if the band contains no bins.
    """
    text = os.fspath(path)
    if not text.endswith(".npz"):
        raise ValueError("path must be an archive ending in .npz.")
    if not os.path.isfile(text):
        raise ValueError(f"file not found: {text}")
    try:
        with np.load(text, allow_pickle=False) as archive:
            names = set(archive.files)
            _require_names(names)
            freq_hz = np.ascontiguousarray(archive["f"], dtype=np.float64)
            gxx = np.ascontiguousarray(archive["Gxx"], dtype=np.float64)
            nu = np.ascontiguousarray(archive["nu"], dtype=np.float64)
            length = np.ascontiguousarray(archive["L"], dtype=np.int64)
            count = np.ascontiguousarray(archive["K"], dtype=np.int64)
            meta = json.loads(_meta_text(archive["meta"]))
            gyy = None
            gxy = None
            if "Gyy" in names or "Gxy" in names:
                if "Gyy" not in names or "Gxy" not in names:
                    raise ValueError("a cross-spectrum archive needs both Gyy and Gxy.")
                gyy = np.ascontiguousarray(archive["Gyy"], dtype=np.float64)
                gxy = np.ascontiguousarray(archive["Gxy"], dtype=np.complex128)
    except (OSError, ValueError) as exc:
        if str(exc).startswith("a cross-spectrum") or str(exc).startswith("archive"):
            raise
        raise ValueError(f"could not read {text}: {exc}") from exc
    _same_length(freq_hz, gxx, nu, length, count)
    channels = 1 if gyy is None else 2
    if "channels" in meta and int(meta["channels"]) != channels:
        raise ValueError(
            f"meta channels is {meta['channels']}, the arrays have {channels}."
        )
    payload: Dict[str, Any] = _archive_counts(freq_hz, length, count, meta)
    payload["meta"] = meta
    payload["channels"] = channels
    mask, band = _band_mask(freq_hz, fmin, fmax)
    kept_gxx = gxx[mask]
    payload["n_band"] = int(kept_gxx.shape[0])
    payload["gxx_median"] = float(np.median(kept_gxx))
    if channels == 1:
        payload["gxx_over_2_median"] = float(np.median(kept_gxx / 2.0))
        payload["rms"] = float(integral_rms(freq_hz, np.sqrt(gxx), band))
    elif gyy is None or gxy is None:
        raise ValueError("a cross-spectrum archive needs both Gyy and Gxy.")
    else:
        payload["gyy_median"] = float(np.median(gyy[mask]))
        payload["gxy_re_median"] = float(np.median(np.real(gxy[mask])))
        payload["gxy_im_median"] = float(np.median(np.imag(gxy[mask])))
    if freq is not None:
        payload["nearest"] = _nearest(freq_hz, gxx, nu, length, count, freq, gyy, gxy)
    return _plain(payload)


def _estimator_kwargs(
    win: Optional[str],
    psll: Optional[float],
    olap: Optional[float],
    order: Optional[int],
    jdes: Optional[int],
    kdes: Optional[int],
    bmin: Optional[float],
    lmin: Optional[int],
    scheduler: Optional[str],
    band: Optional[Sequence[float]],
    missing: Optional[str],
) -> Dict[str, Any]:
    """Keep only the estimator arguments the caller set."""
    if win is not None and win not in _WIN_NAMES:
        raise ValueError(
            "win must be kaiser, hann, or a flat-top name such as HFT248D, "
            f"got {win!r}."
        )
    if scheduler is not None and scheduler not in _SCHEDULERS:
        raise ValueError(
            "scheduler must be lpsd, ltf, vectorized_ltf, or new_ltf, "
            f"got {scheduler!r}."
        )
    if missing is not None and missing not in ("raise", "zero"):
        raise ValueError(f"missing must be 'raise' or 'zero', got {missing!r}.")
    kwargs: Dict[str, Any] = {}
    if win is not None:
        kwargs["win"] = win
    if psll is not None:
        kwargs["psll"] = float(psll)
    if olap is not None:
        kwargs["olap"] = float(olap)
    if order is not None:
        number = _as_int("order", order)
        if number not in (-1, 0, 1, 2):
            raise ValueError(f"order must be -1, 0, 1, or 2, got {order!r}.")
        kwargs["order"] = number
    if jdes is not None:
        kwargs["Jdes"] = _as_int("Jdes", jdes)
    if kdes is not None:
        kwargs["Kdes"] = _as_int("Kdes", kdes)
    if bmin is not None:
        kwargs["bmin"] = float(bmin)
    if lmin is not None:
        kwargs["Lmin"] = _as_int("Lmin", lmin)
    if scheduler is not None:
        kwargs["scheduler"] = scheduler
    if missing is not None:
        kwargs["missing"] = missing
    if band is not None:
        kwargs["band"] = _band_pair(band)
    return kwargs


def _as_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer, float)):
        raise TypeError(f"{name} must be an integer, got {value!r}.")
    if isinstance(value, float) and not value.is_integer():
        raise ValueError(f"{name} must be an integer, got {value!r}.")
    return int(value)


def _band_pair(band: Sequence[float]) -> tuple:
    try:
        fmin = float(band[0])
        fmax = float(band[1])
    except (TypeError, ValueError, IndexError) as exc:
        raise ValueError("band must be two frequencies, fmin and fmax, in Hz.") from exc
    if len(band) != 2:
        raise ValueError("band must be two frequencies, fmin and fmax, in Hz.")
    if not (math.isfinite(fmin) and math.isfinite(fmax)):
        raise ValueError("band frequencies must be finite.")
    return (fmin, fmax)


def _fs(fs: float) -> float:
    try:
        value = float(fs)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"fs must be a positive finite float, got {fs!r}.") from exc
    if isinstance(fs, bool) or not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"fs must be a positive finite float, got {fs!r}.")
    return value


def _load_npy(path: str, layout: str) -> np.ndarray:
    if layout not in ("series", "channels"):
        raise ValueError("layout must be 'series' or 'channels'. " + _SHAPE + ".")
    text = os.fspath(path)
    if not text.endswith(".npy"):
        raise ValueError("path must end in .npy. " + _SHAPE + ".")
    if not os.path.isfile(text):
        raise ValueError(f"file not found: {text}")
    try:
        loaded = np.load(text, allow_pickle=False)
    except (OSError, ValueError) as exc:
        raise ValueError(f"could not read {text}: {exc}") from exc
    if layout == "channels":
        return _as_channels(np.asarray(loaded))
    return _as_series(np.asarray(loaded))


def _as_series(array: np.ndarray) -> np.ndarray:
    squeezed = np.squeeze(array)
    if squeezed.ndim == 1:
        return np.ascontiguousarray(squeezed, dtype=np.float64)
    raise ValueError(_SHAPE + ".")


def _as_channels(array: np.ndarray) -> np.ndarray:
    squeezed = np.squeeze(array)
    if squeezed.ndim != 2:
        raise ValueError(_SHAPE + ".")
    rows, cols = int(squeezed.shape[0]), int(squeezed.shape[1])
    if rows == 2 and cols == 2:
        raise ValueError(
            "a 2 by 2 array does not say which axis is time. " + _SHAPE + "."
        )
    if rows == 2 and cols != 2:
        oriented = squeezed
    elif cols == 2 and rows != 2:
        oriented = squeezed.T
    else:
        raise ValueError(_SHAPE + ".")
    return np.ascontiguousarray(oriented, dtype=np.float64)


def _data_hash(samples: np.ndarray) -> str:
    raw = np.ascontiguousarray(samples, dtype="<f8").tobytes()
    return hashlib.sha256(raw).hexdigest()


def _work(plan: Any) -> int:
    total = 0
    for length, count in zip(plan.L.tolist(), plan.K.tolist()):
        total += int(length) * int(count)
    return total


def _summary(
    plan: Any, n_replaced: int, data_hash: str, channels: int
) -> Dict[str, Any]:
    facts = plan.report()
    payload: Dict[str, Any] = {key: facts[key] for key in _REPORT_KEYS}
    band = None if plan.band is None else [float(plan.band[0]), float(plan.band[1])]
    payload.update(
        {
            "work": _work(plan),
            "window": str(plan.window),
            "psll": None if plan.psll is None else float(plan.psll),
            "olap": float(plan.olap),
            "order": int(plan.order),
            "missing": str(plan.missing),
            "scheduler": str(plan.scheduler),
            "n_replaced": int(n_replaced),
            "plan_sha256": plan.digest(),
            "data_sha256": data_hash,
            "psd": "one-sided",
            "csd": "X*conj(Y)",
            "channels": int(channels),
            "fs": float(plan.fs),
            "N": int(plan.N),
            "Jdes": int(plan.Jdes),
            "Kdes": int(plan.Kdes),
            "bmin": float(plan.bmin),
            "Lmin": int(plan.Lmin),
            "band": band,
        }
    )
    return payload


def _package_version() -> str:
    try:
        return version("speckit")
    except PackageNotFoundError:
        return "unknown"


def _meta(
    plan: Any,
    package: str,
    n_replaced: int,
    data_hash: str,
    channels: int,
) -> Dict[str, Any]:
    band = None if plan.band is None else [float(plan.band[0]), float(plan.band[1])]
    return {
        "archive_schema": 1,
        "speckit": package,
        "psd": "one-sided",
        "csd": "X*conj(Y)",
        "channels": int(channels),
        "fs": float(plan.fs),
        "N": int(plan.N),
        "window": str(plan.window),
        "psll": None if plan.psll is None else float(plan.psll),
        "olap": float(plan.olap),
        "order": int(plan.order),
        "scheduler": str(plan.scheduler),
        "Jdes": int(plan.Jdes),
        "Kdes": int(plan.Kdes),
        "bmin": float(plan.bmin),
        "Lmin": int(plan.Lmin),
        "band": band,
        "missing": str(plan.missing),
        "n_replaced": int(n_replaced),
        "plan_sha256": plan.digest(),
        "data_sha256": data_hash,
    }


def _save_archive(
    handle: Any, result: Any, meta: Dict[str, Any], channels: int
) -> None:
    """Write the command-line archive: float64 densities, int64 plan, JSON meta."""
    payload = {
        "f": np.ascontiguousarray(result.f, dtype=np.float64),
        "Gxx": np.ascontiguousarray(result.Gxx, dtype=np.float64),
        "nu": np.ascontiguousarray(result.nu, dtype=np.float64),
        "L": np.ascontiguousarray(result.L, dtype=np.int64),
        "K": np.ascontiguousarray(result.K, dtype=np.int64),
        "meta": np.array(json.dumps(meta)),
    }
    if channels == 2:
        payload["Gyy"] = np.ascontiguousarray(result.Gyy, dtype=np.float64)
        payload["Gxy"] = np.ascontiguousarray(result.Gxy, dtype=np.complex128)
    np.savez(handle, **payload)


def _check_directory(path: str) -> None:
    directory = os.path.dirname(os.path.abspath(os.fspath(path))) or "."
    if not os.path.isdir(directory):
        raise ValueError(f"directory does not exist: {directory}")


def _replace(path: str, write: Callable[[Any], None]) -> None:
    directory = os.path.dirname(os.path.abspath(os.fspath(path))) or "."
    fd, tmp = tempfile.mkstemp(prefix=".speckit-", dir=directory)
    try:
        with os.fdopen(fd, "wb") as handle:
            write(handle)
        os.replace(tmp, os.fspath(path))
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _require_names(names: set) -> None:
    missing = [key for key in ("f", "Gxx", "nu", "L", "K", "meta") if key not in names]
    if missing:
        raise ValueError("archive is missing " + ", ".join(missing) + ".")


def _meta_text(value: Any) -> str:
    text = value.item() if getattr(value, "shape", None) == () else value
    if isinstance(text, bytes):
        return text.decode("utf-8")
    return str(text)


def _same_length(*arrays: np.ndarray) -> None:
    shapes = [array.shape for array in arrays]
    if any(array.ndim != 1 for array in arrays) or len(set(shapes)) != 1:
        raise ValueError("archive arrays f, Gxx, nu, L, and K have different lengths.")
    if arrays[0].size == 0:
        raise ValueError("archive f must be a non-empty 1D array.")


def _archive_counts(
    freq_hz: np.ndarray,
    length: np.ndarray,
    count: np.ndarray,
    meta: Dict[str, Any],
) -> Dict[str, Any]:
    payload = {
        "nf": int(freq_hz.shape[0]),
        "f_min": float(freq_hz[0]),
        "f_max": float(freq_hz[-1]),
        "L_min": int(np.min(length)),
        "L_max": int(np.max(length)),
        "K_median": float(np.median(count)),
        "n_k1": int(np.count_nonzero(count == 1)),
    }
    if "Lmin" in meta and "N" in meta:
        lmin = int(meta["Lmin"])
        n_samples = int(meta["N"])
        at_bound = (length == lmin) | (length == n_samples)
        payload["n_L_at_bound"] = int(np.count_nonzero(at_bound))
    return payload


def _band_mask(
    freq_hz: np.ndarray, fmin: Optional[float], fmax: Optional[float]
) -> tuple:
    if (fmin is None) != (fmax is None):
        raise ValueError("fmin and fmax are a pair of frequencies in Hz.")
    if fmin is None or fmax is None:
        return np.ones(freq_hz.shape[0], dtype=bool), None
    try:
        lo = float(fmin)
        hi = float(fmax)
    except (TypeError, ValueError) as exc:
        raise ValueError("fmin and fmax must be finite.") from exc
    if not (math.isfinite(lo) and math.isfinite(hi)):
        raise ValueError("fmin and fmax must be finite.")
    if hi < lo:
        raise ValueError(f"fmin ({lo}) must be <= fmax ({hi}).")
    mask = (freq_hz >= lo) & (freq_hz <= hi)
    if not np.any(mask):
        raise ValueError("no bins with fmin <= f <= fmax.")
    return mask, (lo, hi)


def _nearest(
    freq_hz: np.ndarray,
    gxx: np.ndarray,
    nu: np.ndarray,
    length: np.ndarray,
    count: np.ndarray,
    freq: float,
    gyy: Optional[np.ndarray],
    gxy: Optional[np.ndarray],
) -> Dict[str, Any]:
    try:
        target = float(freq)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"freq must be finite, got {freq!r}.") from exc
    if isinstance(freq, bool) or not math.isfinite(target):
        raise ValueError(f"freq must be finite, got {freq!r}.")
    index = int(np.argmin(np.abs(freq_hz - target)))
    bin_gxx = float(gxx[index])
    found: Dict[str, Any] = {
        "f": float(freq_hz[index]),
        "Gxx": bin_gxx,
        "asd": float(np.sqrt(bin_gxx)),
        "nu": float(nu[index]),
        "L": int(length[index]),
        "K": int(count[index]),
    }
    if gyy is not None and gxy is not None:
        found["Gyy"] = float(gyy[index])
        found["Gxy_re"] = float(np.real(gxy[index]))
        found["Gxy_im"] = float(np.imag(gxy[index]))
    return found


def _scalar(value: Any) -> float:
    return float(np.asarray(value, dtype=np.float64).reshape(-1)[0])


def _iscalar(value: Any) -> int:
    return int(np.asarray(value).reshape(-1)[0])


def _plain(value: Any) -> Any:
    """Return a JSON value. An array is a mistake in a tool result."""
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, np.ndarray):
        raise TypeError("a tool result cannot contain an array")
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (str, bool, int, float)) or value is None:
        return value
    raise TypeError(f"a tool result cannot contain {type(value).__name__}")
