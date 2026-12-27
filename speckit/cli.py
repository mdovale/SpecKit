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
"""Command-line front end for the one-sided spectrum estimator.

``speckit spectrum`` reads a series, draws the frequency plan, then draws
the one-sided spectrum that plan produced. Spectral densities in the
archive are one-sided. A noise generator's ``psd`` argument is two-sided,
so a round trip compares ``Gxx`` with ``2 * psd``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import signal
import sys
import tempfile
import threading
import time
from importlib.metadata import PackageNotFoundError, version
from typing import Any, Callable, Dict, Optional, Sequence, TextIO, Tuple

import numpy as np

from speckit import core
from speckit.analysis import SpectrumAnalyzer
from speckit.cli_view import render_plan, render_spectrum
from speckit.flattop import win_dict

_WIN_NAMES = ("kaiser", "hann", *tuple(win_dict))
_SCHEDULERS = ("lpsd", "ltf", "vectorized_ltf", "new_ltf")
_DESCRIPTION = (
    "Spectral densities are one-sided. The command draws the\n"
    "frequency plan, then the spectrum that plan produced.\n"
    "Each estimator flag is passed through only when you set it."
)
_EPILOG = """\
examples:
  speckit spectrum series.npy --fs 10 --out spectrum.npz
  speckit spectrum series.npy --fs 10 --dry-run
  speckit spectrum series.npy --fs 10 --out - | head

With Numba installed, the first run on a machine compiles the kernels.
"""


class _UsageError(Exception):
    """A command line that cannot be run."""


class _HelpFormatter(argparse.RawDescriptionHelpFormatter):
    """Keep every help line inside 80 columns."""

    def __init__(self, prog: str) -> None:
        super().__init__(prog, max_help_position=24, width=80)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run ``speckit`` and return an exit code.

    Parameters
    ----------
    argv : sequence of str, optional
        Arguments, without the program name. Defaults to ``sys.argv[1:]``.

    Returns
    -------
    int
        0 when the run finished, 1 when the file or the data was refused,
        2 for a usage error, and 130 for a keyboard interrupt outside the
        kernel.
    """
    parser = _parser()
    try:
        args = parser.parse_args(None if argv is None else list(argv))
    except SystemExit as exc:
        code = exc.code
        if code is None:
            return 0
        return int(code)
    try:
        return _run_spectrum(args)
    except _UsageError as exc:
        print(f"speckit spectrum: error: {exc}", file=sys.stderr)
        return 2
    except BrokenPipeError:
        _silence_stdout()
        return 0
    except KeyboardInterrupt:
        return 130
    except (ValueError, OSError) as exc:
        print(f"speckit spectrum: error: {exc}", file=sys.stderr)
        return 1


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="speckit",
        description="Dynamic-resolution spectral analysis.",
        formatter_class=_HelpFormatter,
    )
    parser.add_argument("--version", action="version", version=_version_line())
    commands = parser.add_subparsers(dest="command", required=True)
    spectrum = commands.add_parser(
        "spectrum",
        prog="speckit spectrum",
        description=_DESCRIPTION,
        epilog=_EPILOG,
        formatter_class=_HelpFormatter,
    )
    incoming = spectrum.add_argument_group("input")
    incoming.add_argument(
        "path",
        help="Series path, or - for text on stdin. .npy is an array.",
    )
    incoming.add_argument(
        "--fs",
        type=_positive_fs,
        required=True,
        metavar="HZ",
        help="Sampling frequency in Hz. Required.",
    )
    incoming.add_argument(
        "--delimiter",
        metavar="CHAR",
        help="Text separator, passed to loadtxt. Not guessed.",
    )
    incoming.add_argument(
        "--skip-rows",
        type=int,
        metavar="N",
        help="Text rows to skip, passed to loadtxt.",
    )
    incoming.add_argument(
        "--layout",
        choices=("series", "channels"),
        default="series",
        help="series is one column. channels is two, with X first.",
    )
    incoming.add_argument(
        "--time-col",
        type=int,
        metavar="INDEX",
        help="Text column of time in seconds, counted from 0.",
    )
    estimate = spectrum.add_argument_group("estimator")
    estimate.add_argument(
        "--win",
        choices=_WIN_NAMES,
        metavar="NAME",
        help="kaiser, hann, or a flat-top name such as HFT248D.",
    )
    estimate.add_argument(
        "--psll",
        type=float,
        metavar="DB",
        help="Kaiser peak-sidelobe level in dB.",
    )
    estimate.add_argument(
        "--olap",
        type=float,
        metavar="FRACTION",
        help="Overlap in [0, 1). Omitted means the window default.",
    )
    estimate.add_argument(
        "--order",
        type=int,
        choices=(-1, 0, 1, 2),
        help="Detrend order. Omitted means 0.",
    )
    estimate.add_argument("--jdes", type=int, metavar="N", help="Desired bin count.")
    estimate.add_argument(
        "--kdes", type=int, metavar="N", help="Desired segment count."
    )
    estimate.add_argument(
        "--bmin", type=float, metavar="X", help="Minimum fractional bin."
    )
    estimate.add_argument(
        "--lmin", type=int, metavar="N", help="Minimum segment length."
    )
    estimate.add_argument(
        "--scheduler",
        choices=_SCHEDULERS,
        metavar="NAME",
        help="lpsd, ltf, vectorized_ltf, or new_ltf.",
    )
    estimate.add_argument(
        "--band",
        nargs=2,
        type=float,
        metavar=("FMIN", "FMAX"),
        help="Keep frequencies from FMIN to FMAX, in Hz.",
    )
    estimate.add_argument(
        "--missing",
        choices=("raise", "zero"),
        help="Non-finite samples. zero replaces them and is the 1.0.3 behavior.",
    )
    outgoing = spectrum.add_argument_group("output")
    outgoing.add_argument(
        "--out",
        metavar="FILE",
        help="Archive ending in .npz, or - for a text table on stdout.",
    )
    outgoing.add_argument(
        "--plan-json",
        metavar="FILE",
        help="Write SpectralPlan JSON. Large plans make a large file.",
    )
    outgoing.add_argument(
        "--figure",
        metavar="FILE",
        help="Save SpectrumResult.plot. One channel only.",
    )
    outgoing.add_argument(
        "--dry-run",
        action="store_true",
        help="Draw the plan, print its digest, and stop.",
    )
    display = spectrum.add_argument_group("display")
    exclusive = display.add_mutually_exclusive_group()
    exclusive.add_argument(
        "--view",
        action="store_true",
        help="Draw on stderr even when stderr is not a terminal.",
    )
    exclusive.add_argument(
        "--quiet",
        action="store_true",
        help="Do not draw the plan or the spectrum.",
    )
    display.add_argument(
        "--color",
        choices=("auto", "always", "never"),
        default="auto",
        help="auto colors a terminal and honors NO_COLOR.",
    )
    display.add_argument(
        "--ascii",
        action="store_true",
        help="Draw stars instead of braille.",
    )
    display.add_argument(
        "--which",
        choices=("asd", "psd"),
        default="asd",
        help="Terminal curve and --figure. asd is sqrt(Gxx).",
    )
    return parser


def _version_line() -> str:
    text = _package_version()
    if text is None:
        return "speckit (version unknown)"
    return f"speckit {text}"


def _package_version() -> Optional[str]:
    try:
        return version("speckit")
    except PackageNotFoundError:
        return None


def _positive_fs(text: str) -> float:
    try:
        value = float(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"--fs must be a positive finite float, got {text!r}"
        ) from exc
    if not math.isfinite(value) or value <= 0.0:
        raise argparse.ArgumentTypeError(
            f"--fs must be a positive finite float, got {text!r}"
        )
    return value


def _run_spectrum(args: argparse.Namespace) -> int:
    if args.command != "spectrum":
        raise _UsageError(f"unknown command {args.command!r}")
    _check_usage(args)
    samples = _load_samples(args)
    data_hash = hashlib.sha256(
        np.ascontiguousarray(samples, dtype="<f8").tobytes()
    ).hexdigest()
    analyzer = SpectrumAnalyzer(samples, float(args.fs), **_analyzer_kwargs(args))
    plan = analyzer.spectral_plan()
    draw = _draw_picture(args)
    if draw:
        _write_stderr(
            render_plan(
                plan,
                _block_width(),
                _plan_rows(),
                _use_color(args.color),
                _use_braille(args.ascii),
                _thread_count(),
                int(analyzer.n_replaced),
            )
        )
    if args.dry_run:
        _write_outputs(args, plan=plan, result=None, meta=None, channels=0)
        sys.stdout.write(plan.digest() + "\n")
        sys.stdout.flush()
        return 0
    elapsed, result = _compute(analyzer, show_status=not args.quiet)
    channels = 2 if analyzer.iscsd else 1
    if draw:
        curve = np.sqrt(result.Gxx) if args.which == "asd" else np.asarray(result.Gxx)
        saved = _saved_text(args)
        _write_stderr(
            render_spectrum(
                np.asarray(result.f),
                np.asarray(curve),
                _block_width(),
                _spectrum_rows(),
                _use_color(args.color),
                _use_braille(args.ascii),
                args.which,
                elapsed,
                saved,
                channel0=channels == 2,
            )
        )
    meta = _meta(
        plan,
        _package_version() or "unknown",
        int(analyzer.n_replaced),
        data_hash,
        channels,
    )
    _write_outputs(args, plan=plan, result=result, meta=meta, channels=channels)
    if args.out == "-":
        _write_table(result, channels)
    elif args.out is not None:
        sys.stdout.write(args.out + "\n")
        sys.stdout.flush()
    return 0


def _check_usage(args: argparse.Namespace) -> None:
    if args.skip_rows is not None and args.skip_rows < 0:
        raise _UsageError("--skip-rows must be >= 0")
    if args.time_col is not None and args.path.endswith(".npy"):
        raise _UsageError("--time-col does not apply to .npy input")
    if args.out is not None and args.out != "-" and not args.out.endswith(".npz"):
        raise _UsageError("--out file must end in .npz")
    if args.figure is not None and args.layout == "channels":
        raise _UsageError(
            "--figure is not available with --layout channels, because "
            "plot draws a Bode figure and the terminal draws channel 0"
        )
    _check_directory(args.out, "--out")
    _check_directory(args.plan_json, "--plan-json")
    _check_directory(args.figure, "--figure")
    if not _produces_something(args):
        raise _UsageError(
            "nothing to do: pass --out FILE.npz, --out -, --plan-json, "
            "--figure, --dry-run, or --view"
        )


def _check_directory(path: Optional[str], label: str) -> None:
    if path is None or path == "-":
        return
    parent = os.path.dirname(os.path.abspath(path))
    if parent and not os.path.isdir(parent):
        raise _UsageError(f"{label} directory does not exist: {parent}")


def _produces_something(args: argparse.Namespace) -> bool:
    picture = _draw_picture(args)
    return bool(
        args.out is not None
        or args.plan_json is not None
        or args.figure is not None
        or args.dry_run
        or picture
    )


def _draw_picture(args: argparse.Namespace) -> bool:
    return (not args.quiet) and (args.view or sys.stderr.isatty())


def _load_samples(args: argparse.Namespace) -> np.ndarray:
    array = _read_array(args)
    if args.time_col is not None:
        array = _drop_time(array, int(args.time_col), float(args.fs))
    if args.layout == "channels":
        return _as_channels(array)
    return _as_series(array)


def _read_array(args: argparse.Namespace) -> np.ndarray:
    if args.path != "-" and str(args.path).endswith(".npy"):
        return np.load(args.path, allow_pickle=False)
    kwargs: Dict[str, Any] = {"comments": "#", "ndmin": 2}
    if args.delimiter is not None:
        kwargs["delimiter"] = args.delimiter
    if args.skip_rows is not None:
        kwargs["skiprows"] = args.skip_rows
    source: Any = sys.stdin if args.path == "-" else args.path
    return np.loadtxt(source, **kwargs)


def _drop_time(array: np.ndarray, index: int, fs: float) -> np.ndarray:
    table = np.asarray(array)
    if table.ndim == 1:
        table = table.reshape(-1, 1)
    squeezed = np.squeeze(table)
    if squeezed.ndim == 1:
        squeezed = squeezed.reshape(-1, 1)
    if squeezed.ndim != 2:
        raise _UsageError("--time-col needs a two-dimensional text table")
    n_cols = int(squeezed.shape[1])
    if index < 0 or index >= n_cols:
        raise _UsageError(f"--time-col {index} is outside the table ({n_cols} columns)")
    stamps = np.asarray(squeezed[:, index], dtype=np.float64)
    _check_time(stamps, fs)
    keep = [col for col in range(n_cols) if col != index]
    if not keep:
        raise _UsageError("--time-col removed the only column")
    return squeezed[:, keep]


def _check_time(stamps: np.ndarray, fs: float) -> None:
    if stamps.size < 2:
        raise ValueError("time column needs at least two stamps")
    if not np.all(np.isfinite(stamps)):
        raise ValueError("time column contains a non-finite stamp")
    steps = np.diff(stamps)
    bad = np.flatnonzero(np.abs(steps * fs - 1.0) > 0.5)
    if bad.size:
        row = int(bad[0] + 1)
        dt = float(steps[int(bad[0])])
        raise ValueError(f"time column step at row {row} has dt={dt:.6g} s")
    span = (float(stamps[-1]) - float(stamps[0])) * fs / (stamps.size - 1)
    if abs(span - 1.0) > 1e-3:
        mean_dt = (float(stamps[-1]) - float(stamps[0])) / (stamps.size - 1)
        raise ValueError(
            f"time column mean step is {mean_dt:.6g} s, not {1.0 / fs:.6g} s"
        )


def _as_series(array: np.ndarray) -> np.ndarray:
    data = np.asarray(array)
    if data.ndim == 1:
        return np.ascontiguousarray(data, dtype=np.float64)
    squeezed = np.squeeze(data)
    if squeezed.ndim == 0:
        return np.ascontiguousarray(squeezed.reshape(1), dtype=np.float64)
    if squeezed.ndim == 1:
        return np.ascontiguousarray(squeezed, dtype=np.float64)
    if squeezed.ndim == 2 and (squeezed.shape[0] == 2 or squeezed.shape[1] == 2):
        raise _UsageError("two columns need --time-col INDEX or --layout channels")
    raise _UsageError("three or more channels belong on SpectrumResult.spectral_matrix")


def _as_channels(array: np.ndarray) -> np.ndarray:
    data = np.asarray(array)
    if data.ndim == 1:
        raise _UsageError("--layout channels needs two columns")
    squeezed = np.squeeze(data)
    if squeezed.ndim == 1:
        raise _UsageError("--layout channels needs two columns")
    if squeezed.ndim != 2:
        raise _UsageError(
            "three or more channels belong on SpectrumResult.spectral_matrix"
        )
    rows, cols = int(squeezed.shape[0]), int(squeezed.shape[1])
    if rows >= 3 and cols >= 3:
        raise _UsageError(
            "three or more channels belong on SpectrumResult.spectral_matrix"
        )
    if rows == 2 and cols != 2:
        oriented = squeezed
    elif cols == 2 and rows != 2:
        oriented = squeezed.T
    elif rows == 2 and cols == 2:
        raise _UsageError("a 2 by 2 array does not say which axis is time")
    else:
        raise _UsageError(
            "three or more channels belong on SpectrumResult.spectral_matrix"
        )
    return np.ascontiguousarray(oriented, dtype=np.float64)


def _analyzer_kwargs(args: argparse.Namespace) -> Dict[str, Any]:
    mapping = {
        "win": args.win,
        "psll": args.psll,
        "olap": args.olap,
        "order": args.order,
        "Jdes": args.jdes,
        "Kdes": args.kdes,
        "bmin": args.bmin,
        "Lmin": args.lmin,
        "scheduler": args.scheduler,
        "missing": args.missing,
    }
    kwargs = {key: value for key, value in mapping.items() if value is not None}
    if args.band is not None:
        kwargs["band"] = (float(args.band[0]), float(args.band[1]))
    return kwargs


def _compute(analyzer: SpectrumAnalyzer, show_status: bool) -> Tuple[float, Any]:
    previous = signal.getsignal(signal.SIGINT)
    ticker = _StatusLine(sys.stderr) if show_status and sys.stderr.isatty() else None
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    if ticker is not None:
        ticker.start()
    try:
        started = time.perf_counter()
        result = analyzer.compute()
        elapsed = time.perf_counter() - started
    finally:
        if ticker is not None:
            ticker.finish()
        signal.signal(signal.SIGINT, previous)
    return elapsed, result


class _StatusLine:
    """Rewrite one stderr line once a second while the kernel runs."""

    def __init__(self, stream: TextIO) -> None:
        self._stream = stream
        self._stop = threading.Event()
        self._wrote = 0
        self._thread = threading.Thread(
            target=self._run, name="speckit-status", daemon=True
        )

    def start(self) -> None:
        self._thread.start()

    def finish(self) -> None:
        self._stop.set()
        self._thread.join()
        if self._wrote:
            self._stream.write("\r" + (" " * self._wrote) + "\r")
            self._stream.flush()

    def _run(self) -> None:
        started = time.perf_counter()
        while not self._stop.wait(1.0):
            sec = max(1, int(time.perf_counter() - started))
            text = f"running  {sec} s"
            self._stream.write("\r" + text)
            self._stream.flush()
            self._wrote = len(text)


def _meta(
    plan: Any,
    package: str,
    n_replaced: int,
    data_hash: str,
    channels: int,
) -> Dict[str, Any]:
    band = None if plan.band is None else [float(plan.band[0]), float(plan.band[1])]
    psll = None if plan.psll is None else float(plan.psll)
    return {
        "archive_schema": 1,
        "speckit": package,
        "psd": "one-sided",
        "csd": "X*conj(Y)",
        "channels": int(channels),
        "fs": float(plan.fs),
        "N": int(plan.N),
        "window": str(plan.window),
        "psll": psll,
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


def _write_outputs(
    args: argparse.Namespace,
    plan: Any,
    result: Any,
    meta: Optional[Dict[str, Any]],
    channels: int,
) -> None:
    if args.plan_json is not None:
        text = plan.to_json()
        _replace(args.plan_json, lambda handle: handle.write(text.encode("utf-8")))
    if result is None:
        return
    if args.figure is not None:
        _write_figure(args.figure, result, args.which)
    if args.out is not None and args.out != "-":
        _replace(
            args.out,
            lambda handle: _save_archive(handle, result, meta, channels),
        )


def _save_archive(
    handle: Any, result: Any, meta: Optional[Dict[str, Any]], channels: int
) -> None:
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


def _write_figure(path: str, result: Any, which: str) -> None:
    import matplotlib.pyplot as plt

    plt.switch_backend("Agg")
    fig, _axes = result.plot(which=which)
    try:
        _replace(path, lambda handle: fig.savefig(handle, format=_figure_format(path)))
    finally:
        plt.close(fig)


def _figure_format(path: str) -> str:
    ext = os.path.splitext(path)[1].lower().lstrip(".")
    if ext in {"png", "pdf", "svg", "eps"}:
        return ext
    return "png"


def _write_table(result: Any, channels: int) -> None:
    freq = np.asarray(result.f, dtype=np.float64)
    gxx = np.asarray(result.Gxx, dtype=np.float64)
    nu = np.asarray(result.nu, dtype=np.float64)
    if channels == 2:
        gyy = np.asarray(result.Gyy, dtype=np.float64)
        gxy = np.asarray(result.Gxy, dtype=np.complex128)
        columns = np.column_stack([freq, gxx, gyy, gxy.real, gxy.imag, nu])
        header = "f\tGxx\tGyy\tGxy_re\tGxy_im\tnu"
    else:
        columns = np.column_stack([freq, gxx, nu])
        header = "f\tGxx\tnu"
    np.savetxt(
        sys.stdout,
        columns,
        fmt="%.17g",
        delimiter="\t",
        header=header,
        comments="# ",
    )
    sys.stdout.flush()


def _saved_text(args: argparse.Namespace) -> str:
    if args.out is None:
        return "nothing (pass --out FILE.npz, or --out -)"
    return args.out


def _replace(path: str, write: Callable[[Any], None]) -> None:
    directory = os.path.dirname(os.path.abspath(path)) or "."
    fd, tmp = tempfile.mkstemp(prefix=".speckit-", dir=directory)
    try:
        with os.fdopen(fd, "wb") as handle:
            write(handle)
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _write_stderr(text: str) -> None:
    sys.stderr.write(text)
    sys.stderr.flush()


def _silence_stdout() -> None:
    try:
        null = os.open(os.devnull, os.O_WRONLY)
        os.dup2(null, sys.stdout.fileno())
        os.close(null)
    except OSError:
        pass


def _block_width() -> int:
    columns = _positive_env("COLUMNS")
    if columns is None:
        columns = _stderr_size("columns")
    if columns is None:
        columns = 80
    if columns < 60:
        return columns
    return min(columns, 100)


def _plan_rows() -> int:
    if _block_width() < 60:
        return 0
    return 8 if _tall_terminal() else 5


def _spectrum_rows() -> int:
    if _block_width() < 60:
        return 0
    return 12 if _tall_terminal() else 8


def _tall_terminal() -> bool:
    lines = _positive_env("LINES")
    if lines is None:
        lines = _stderr_size("lines")
    if lines is None:
        return True
    return lines >= 34


def _positive_env(name: str) -> Optional[int]:
    raw = os.environ.get(name)
    if not raw:
        return None
    try:
        value = int(raw)
    except ValueError:
        return None
    if value > 0:
        return value
    return None


def _stderr_size(attr: str) -> Optional[int]:
    if not sys.stderr.isatty():
        return None
    try:
        size = os.get_terminal_size(sys.stderr.fileno())
    except OSError:
        return None
    value = int(getattr(size, attr))
    if value > 0:
        return value
    return None


def _use_color(mode: str) -> bool:
    if mode == "never":
        return False
    if mode == "always":
        return True
    if not sys.stderr.isatty():
        return False
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("TERM") == "dumb":
        return False
    if sys.platform == "win32" and not os.environ.get("WT_SESSION"):
        return False
    return True


def _use_braille(ascii_flag: bool) -> bool:
    if ascii_flag:
        return False
    encoding = getattr(sys.stderr, "encoding", None) or "ascii"
    try:
        "\u28ff".encode(encoding)
    except (LookupError, UnicodeError):
        return False
    return True


def _thread_count() -> int:
    if not core._NUMBA_ENABLED:
        return 1
    try:
        from numba import get_num_threads

        count = int(get_num_threads())
    except (ImportError, TypeError, ValueError):
        count = 0
    if count > 0:
        return count
    raw = os.environ.get("NUMBA_NUM_THREADS", "")
    if raw.isdigit() and int(raw) > 0:
        return int(raw)
    return 1
