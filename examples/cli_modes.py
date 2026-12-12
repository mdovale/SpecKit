#!/usr/bin/env python3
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
"""Run every ``speckit spectrum`` mode on one short series.

The series is white noise: 4096 samples, ``fs = 10`` Hz, two-sided
``psd = 4``, seed 0. A second channel uses seed 1. Each mode is a
separate ``python -m speckit`` process. A passing mode prints one line.
``--show``, or naming a mode, also prints that mode's picture.

.. code-block:: text

    python examples/cli_modes.py
    python examples/cli_modes.py --list
    python examples/cli_modes.py --show asd narrow tty
    python examples/cli_modes.py --keep /tmp/speckit-cli
    python examples/cli_modes.py interrupt

``interrupt`` is omitted from the full run. It loads 8273972 samples on
one thread, waits until the plan block is visible, then sends SIGINT.
The process should die from that signal and leave no archive.

The first process on a machine compiles the Numba kernels.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import os
import re
import select
import shlex
import signal
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from speckit import SpectralPlan, compute_spectrum
from speckit.analysis import SpectrumAnalyzer
from speckit.noise import white_noise

FS = 10.0
N = 4096
_LONG_N = 8_273_972
_SGR = re.compile("\x1b\\[[0-9;]*m")
_SAVED_NOTHING = b"saved=nothing (pass --out FILE.npz, or --out -)"
_NO_FANCY = (b"\x1b[48", b"\x1b[38;5", b"\x1b[38;2")


@dataclass
class Case:
    """One command line and the checks that command must satisfy."""

    name: str
    argv: List[str]
    group: str
    code: int = 0
    tty: bool = False
    show: bool = False
    preview: bool = False
    columns: str = "80"
    rows: str = "40"
    env: Dict[str, Optional[str]] = field(default_factory=dict)
    stdin: Optional[bytes] = None
    out_has: Tuple[bytes, ...] = ()
    err_has: Tuple[bytes, ...] = ()
    err_lacks: Tuple[bytes, ...] = ()
    stdout_empty: bool = False
    width: Optional[int] = None
    exact_width: bool = False
    width_of: str = "stderr"
    pipes: Optional[int] = None
    braille: Optional[bool] = None
    absent: Tuple[str, ...] = ()
    kind: str = ""
    samples: str = "x"
    analyzer: Dict[str, Any] = field(default_factory=dict)
    archive: Optional[str] = None
    plan_json: Optional[str] = None
    figure: Optional[str] = None
    sentinel: Optional[str] = None
    cross: bool = False
    expect_digest: bool = False


@dataclass
class Result:
    """Captured exit code and streams from one process."""

    code: int
    out: bytes
    err: bytes


@dataclass
class Fixtures:
    """Arrays and paths shared by the modes."""

    root: Path
    x: np.ndarray
    channels: np.ndarray
    nan: np.ndarray
    text: bytes

    def array(self, name: str) -> np.ndarray:
        """Return the named sample array."""
        if name == "channels":
            return self.channels
        if name == "nan":
            return self.nan
        return self.x


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the requested modes and return 0 when every mode passes.

    Parameters
    ----------
    argv : sequence of str, optional
        Arguments, without the program name. Defaults to ``sys.argv[1:]``.

    Returns
    -------
    int
        0 when every selected mode passes, 1 when one fails, 2 for an
        unknown mode name.
    """
    parser = _parser()
    args = parser.parse_args(None if argv is None else list(argv))
    if args.list:
        _print_list(build_cases(Path("."), b""))
        return 0
    if args.keep:
        root = Path(args.keep)
        root.mkdir(parents=True, exist_ok=True)
        return _run_suite(root, args)
    with tempfile.TemporaryDirectory(prefix="speckit-cli-") as tmp:
        return _run_suite(Path(tmp), args)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run every speckit spectrum mode on one short series."
    )
    parser.add_argument(
        "modes",
        nargs="*",
        help="Mode names to run. The default is every mode except interrupt.",
    )
    parser.add_argument("--list", action="store_true", help="Print the mode names.")
    parser.add_argument(
        "--show",
        action="store_true",
        help="Print the picture for each display mode and each dry-run.",
    )
    parser.add_argument(
        "--keep",
        metavar="DIR",
        help="Write the series and the output files in DIR, and leave them.",
    )
    parser.add_argument(
        "--interrupt",
        action="store_true",
        help="Include the Ctrl-C mode in a full run.",
    )
    return parser


def _run_suite(root: Path, args: argparse.Namespace) -> int:
    logging.getLogger().setLevel(logging.ERROR)
    fixtures = _write_fixtures(root)
    cases, status = _select(build_cases(root, fixtures.text), args)
    if status != 0:
        return status
    print(f"series: {N} samples, fs={FS:g} Hz, two-sided psd=4, seed=0")
    print(f"modes: {len(cases)}    files: {root}")
    started = time.perf_counter()
    failed = 0
    reveal_named = bool(args.modes)
    for case in cases:
        reveal = bool(args.show or (reveal_named and (case.show or case.preview)))
        print(f"{case.name:<20}", end=" ", flush=True)
        t0 = time.perf_counter()
        result: Optional[Result] = None
        try:
            result = _invoke(case, fixtures, reveal)
            _evaluate(case, result, fixtures)
        except Exception as exc:
            failed += 1
            print("fail")
            print(f"  {type(exc).__name__}: {exc}")
            print(f"  {_command(case.argv)}")
            if result is not None:
                _print_tail("stdout", result.out)
                _print_tail("stderr", result.err)
            continue
        elapsed = time.perf_counter() - t0
        note = f"  exit {case.code}" if case.code else ""
        print(f"pass  {elapsed:5.2f}s{note}")
        if reveal and result.err:
            print(f"--- {case.name} ---")
            sys.stdout.write(result.err.decode("utf-8", "replace"))
            if not result.err.endswith(b"\n"):
                print()
            print(f"--- end {case.name} ---")
    total = time.perf_counter() - started
    passed = len(cases) - failed
    print(f"{passed} passed, {failed} failed, {total:.1f}s")
    return 1 if failed else 0


def _select(cases: List[Case], args: argparse.Namespace) -> Tuple[List[Case], int]:
    names = {case.name for case in cases}
    wanted = list(args.modes)
    if wanted:
        unknown = [name for name in wanted if name not in names]
        if unknown:
            print("unknown mode: " + ", ".join(unknown), file=sys.stderr)
            print("Use --list to see the mode names.", file=sys.stderr)
            return [], 2
        by_name = {case.name: case for case in cases}
        return [by_name[name] for name in wanted], 0
    if args.interrupt:
        return cases, 0
    return [case for case in cases if case.name != "interrupt"], 0


def _print_list(cases: List[Case]) -> None:
    group = ""
    for case in cases:
        if case.group != group:
            group = case.group
            print(group)
        suffix = ""
        if case.name == "interrupt":
            suffix = "  (only with --interrupt, or by name)"
        print(f"  {case.name}{suffix}")


def _write_fixtures(root: Path) -> Fixtures:
    x = np.ascontiguousarray(
        white_noise(f_sample=FS, psd=4.0, seed=0).get_series(N), dtype=np.float64
    )
    y = np.ascontiguousarray(
        white_noise(f_sample=FS, psd=4.0, seed=1).get_series(N), dtype=np.float64
    )
    channels = np.vstack([x, y])
    nan = x.copy()
    nan[3] = np.nan
    stamps = np.arange(N, dtype=np.float64) / FS
    text_path = root / "series.txt"
    np.savetxt(text_path, x, fmt="%.17g")
    _write_time_table(root / "time.txt", stamps, x, delimiter=None, skip=False)
    _write_time_table(root / "delimited.txt", stamps, x, delimiter=";", skip=False)
    _write_time_table(root / "skipped.txt", stamps, x, delimiter=None, skip=True)
    gap = np.ones(N, dtype=bool)
    gap[10] = False
    _write_time_table(
        root / "time_gap.txt", stamps[gap], x[gap], delimiter=None, skip=False
    )
    np.savetxt(root / "two.txt", np.column_stack([x, y]), fmt="%.17g")
    np.savetxt(root / "three.txt", np.column_stack([x, y, x]), fmt="%.17g")
    np.save(root / "series.npy", x)
    np.save(root / "channels.npy", channels)
    np.save(root / "nan.npy", nan)
    np.save(root / "square.npy", np.arange(4, dtype=np.float64).reshape(2, 2))
    (root / "keep.npz").write_bytes(b"keep")
    return Fixtures(
        root=root,
        x=x,
        channels=channels,
        nan=nan,
        text=text_path.read_bytes(),
    )


def _write_time_table(
    path: Path,
    stamps: np.ndarray,
    values: np.ndarray,
    delimiter: Optional[str],
    skip: bool,
) -> None:
    with path.open("w", encoding="utf-8") as handle:
        if skip:
            handle.write("not-a-sample\n")
        sep = " " if delimiter is None else delimiter
        for stamp, value in zip(stamps, values):
            handle.write(f"{stamp:.17g}{sep}{value:.17g}\n")


def build_cases(root: Path, text: bytes) -> List[Case]:
    """Build every mode against the fixtures in ``root``.

    Parameters
    ----------
    root : pathlib.Path
        Directory that holds the series files.
    text : bytes
        One-column text of the seed-0 series, used as stdin.

    Returns
    -------
    list of Case
        Display, output, input, estimator, usage, and the interrupt mode.
    """
    series = str(root / "series.npy")
    archive = str(root / "spectrum.npz")
    quiet_npz = str(root / "quiet.npz")
    dry_npz = str(root / "dry-run.npz")
    dry_png = str(root / "dry-run.png")
    plan = str(root / "plan.json")
    figure = str(root / "figure.png")
    missing_npz = str(root / "missing.npz")
    keep = str(root / "keep.npz")
    cases: List[Case] = []

    def add(name: str, argv: List[str], group: str, **kwargs: Any) -> None:
        cases.append(Case(name=name, argv=argv, group=group, **kwargs))

    def spec(path: str, *flags: str) -> List[str]:
        return ["spectrum", path, "--fs", "10", *flags]

    picture = dict(
        show=True,
        braille=True,
        pipes=20,
        width=80,
        exact_width=True,
        stdout_empty=True,
    )
    add(
        "asd",
        spec(series, "--view", "--color", "always"),
        "display",
        err_has=(b"one-sided ASD", b"\x1b[32m", b"\x1b[36m", b"\x1b[35m", b"\x1b[1m"),
        err_lacks=_NO_FANCY,
        **picture,
    )
    add(
        "psd",
        spec(series, "--view", "--which", "psd", "--color", "never"),
        "display",
        err_has=(b"one-sided PSD = Gxx",),
        err_lacks=(b"\x1b[", b"sqrt(Gxx)"),
        **picture,
    )
    add(
        "ascii",
        spec(series, "--view", "--ascii", "--color", "never"),
        "display",
        err_has=(b"*", b"one-sided ASD"),
        err_lacks=(b"\x1b[",),
        show=True,
        braille=False,
        pipes=20,
        width=80,
        exact_width=True,
        stdout_empty=True,
    )
    add(
        "auto-pipe",
        spec(series, "--view"),
        "display",
        err_has=(b"one-sided ASD",),
        err_lacks=(b"\x1b[",),
        **picture,
    )
    add(
        "tty",
        spec(series),
        "display",
        tty=True,
        err_has=(b"one-sided ASD", b"\x1b[32m", b"\x1b[1m", _SAVED_NOTHING),
        err_lacks=_NO_FANCY,
        **picture,
    )
    plan_view = dict(
        show=True,
        braille=True,
        pipes=8,
        width=80,
        exact_width=True,
        expect_digest=True,
    )
    add(
        "tty-nocolor",
        spec(series, "--dry-run"),
        "display",
        tty=True,
        env={"NO_COLOR": "1"},
        err_lacks=(b"\x1b[", b"one-sided"),
        **plan_view,
    )
    add(
        "tty-dumb",
        spec(series, "--dry-run"),
        "display",
        tty=True,
        env={"TERM": "dumb"},
        err_lacks=(b"\x1b[", b"one-sided"),
        **plan_view,
    )
    add(
        "narrow",
        spec(series, "--view", "--dry-run"),
        "display",
        columns="59",
        pipes=0,
        width=59,
        show=True,
        expect_digest=True,
        err_lacks=(b"+---", b"one-sided"),
    )
    add(
        "wide",
        spec(series, "--view", "--dry-run"),
        "display",
        columns="100",
        show=True,
        braille=True,
        pipes=8,
        width=100,
        exact_width=True,
        expect_digest=True,
    )
    add(
        "short",
        spec(series, "--view", "--dry-run"),
        "display",
        rows="20",
        show=True,
        braille=True,
        pipes=5,
        width=80,
        exact_width=True,
        expect_digest=True,
    )
    add(
        "quiet",
        spec(series, "--quiet", "--out", quiet_npz),
        "display",
        tty=True,
        kind="out-path",
        archive=quiet_npz,
    )
    add(
        "archive",
        spec(series, "--quiet", "--out", archive),
        "output",
        kind="archive",
        archive=archive,
    )
    add(
        "dry-run",
        spec(
            series,
            "--dry-run",
            "--view",
            "--color",
            "always",
            "--out",
            dry_npz,
            "--figure",
            dry_png,
        ),
        "output",
        show=True,
        expect_digest=True,
        absent=(dry_npz, dry_png),
        braille=True,
        pipes=8,
        width=80,
        exact_width=True,
        err_has=(b"\x1b[36m", b"\x1b[35m", b"\x1b[1m"),
        err_lacks=(b"\x1b[32m", b"one-sided", *_NO_FANCY),
    )
    add(
        "plan-json",
        spec(series, "--dry-run", "--plan-json", plan),
        "output",
        kind="plan",
        plan_json=plan,
        expect_digest=True,
    )
    add(
        "figure",
        spec(series, "--figure", figure),
        "output",
        kind="figure",
        figure=figure,
    )
    add(
        "broken-pipe",
        spec(series, "--out", "-"),
        "output",
        kind="broken",
    )
    add("text", spec(str(root / "series.txt"), "--out", "-"), "input", kind="table")
    add(
        "stdin",
        spec("-", "--out", "-"),
        "input",
        kind="table",
        stdin=text,
    )
    add(
        "delimiter",
        spec(
            str(root / "delimited.txt"),
            "--delimiter",
            ";",
            "--time-col",
            "0",
            "--out",
            "-",
        ),
        "input",
        kind="table",
    )
    add(
        "skip-rows",
        spec(
            str(root / "skipped.txt"),
            "--skip-rows",
            "1",
            "--time-col",
            "0",
            "--out",
            "-",
        ),
        "input",
        kind="table",
    )
    add(
        "time",
        spec(str(root / "time.txt"), "--time-col", "0", "--out", "-"),
        "input",
        kind="table",
    )
    add(
        "time-gap",
        spec(str(root / "time_gap.txt"), "--time-col", "0", "--dry-run"),
        "input",
        code=1,
        err_has=(b"row 10",),
    )
    add(
        "channels",
        spec(
            str(root / "channels.npy"),
            "--layout",
            "channels",
            "--view",
            "--color",
            "never",
            "--out",
            "-",
        ),
        "input",
        kind="table",
        samples="channels",
        cross=True,
        show=True,
        braille=True,
        pipes=20,
        width=80,
        exact_width=True,
        err_has=(b"channel 0", b"one-sided ASD"),
        err_lacks=(b"\x1b[",),
    )
    add(
        "layout-series",
        spec(series, "--layout", "series", "--dry-run"),
        "input",
        expect_digest=True,
    )
    add(
        "nan-raise",
        spec(str(root / "nan.npy"), "--out", keep),
        "input",
        code=1,
        kind="unchanged",
        sentinel=keep,
        err_has=(b"1 non-finite",),
    )
    add(
        "missing-zero",
        spec(
            str(root / "nan.npy"),
            "--missing",
            "zero",
            "--view",
            "--out",
            missing_npz,
        ),
        "input",
        kind="missing-zero",
        archive=missing_npz,
        samples="nan",
        analyzer={"missing": "zero"},
        show=True,
        err_has=(b"n_replaced=1",),
    )
    _estimator_modes(add, spec, series)
    add("version", ["--version"], "usage", out_has=(b"speckit ",))
    add(
        "help",
        ["spectrum", "--help"],
        "usage",
        out_has=(b"one-sided",),
        width=80,
        width_of="stdout",
    )
    add("no-fs", ["spectrum", series], "usage", code=2, err_has=(b"--fs",))
    add(
        "view-quiet",
        spec(series, "--view", "--quiet", "--dry-run"),
        "usage",
        code=2,
    )
    add(
        "nothing",
        spec(series),
        "usage",
        code=2,
        err_has=(b"nothing to do",),
    )
    add(
        "two-columns",
        spec(str(root / "two.txt"), "--dry-run"),
        "usage",
        code=2,
        err_has=(b"--time-col", b"--layout"),
    )
    add(
        "three-channels",
        spec(str(root / "three.txt"), "--dry-run"),
        "usage",
        code=2,
        err_has=(b"spectral_matrix",),
    )
    add(
        "time-npy",
        spec(series, "--time-col", "0", "--dry-run"),
        "usage",
        code=2,
        err_has=(b".npy",),
    )
    add(
        "figure-channels",
        spec(
            str(root / "channels.npy"),
            "--layout",
            "channels",
            "--figure",
            figure,
        ),
        "usage",
        code=2,
        err_has=(b"channel 0",),
    )
    add(
        "out-suffix",
        spec(series, "--out", str(root / "not-an-archive.txt")),
        "usage",
        code=2,
        err_has=(b".npz",),
    )
    add(
        "skip-negative",
        spec(series, "--skip-rows", "-1", "--dry-run"),
        "usage",
        code=2,
        err_has=(b"--skip-rows",),
    )
    add(
        "bad-window",
        spec(series, "--win", "nope", "--dry-run"),
        "usage",
        code=2,
        err_has=(b"invalid choice",),
    )
    add(
        "missing-file",
        spec(str(root / "missing.npy"), "--dry-run"),
        "usage",
        code=1,
        err_has=(b"error:",),
    )
    add(
        "bad-directory",
        spec(series, "--out", str(root / "no-such" / "out.npz")),
        "usage",
        code=2,
        err_has=(b"does not exist",),
    )
    add(
        "square",
        spec(str(root / "square.npy"), "--layout", "channels", "--dry-run"),
        "usage",
        code=2,
        err_has=(b"which axis",),
    )
    add(
        "interrupt",
        spec(str(root / "long.npy"), "--view", "--out", str(root / "long.npz")),
        "signal",
        kind="interrupt",
        show=True,
    )
    return cases


def _estimator_modes(add: Any, spec: Any, series: str) -> None:
    modes = (
        ("win-hann", ["--win", "hann"], {"win": "hann"}),
        ("win-hft248d", ["--win", "HFT248D"], {"win": "HFT248D"}),
        ("psll", ["--psll", "100"], {"psll": 100.0}),
        ("olap", ["--olap", "0.5"], {"olap": 0.5}),
        ("order-none", ["--order=-1"], {"order": -1}),
        ("order-1", ["--order", "1"], {"order": 1}),
        ("order-2", ["--order", "2"], {"order": 2}),
        ("jdes", ["--jdes", "40"], {"Jdes": 40}),
        ("kdes", ["--kdes", "10"], {"Kdes": 10}),
        ("bmin", ["--bmin", "2"], {"bmin": 2.0}),
        ("lmin", ["--lmin", "32"], {"Lmin": 32}),
        ("sched-lpsd", ["--scheduler", "lpsd"], {"scheduler": "lpsd"}),
        ("sched-ltf", ["--scheduler", "ltf"], {"scheduler": "ltf"}),
        (
            "sched-vectorized",
            ["--scheduler", "vectorized_ltf"],
            {"scheduler": "vectorized_ltf"},
        ),
        ("sched-new-ltf", ["--scheduler", "new_ltf"], {"scheduler": "new_ltf"}),
        ("band", ["--band", "0.1", "1"], {"band": (0.1, 1.0)}),
        ("missing-raise", ["--missing", "raise"], {"missing": "raise"}),
    )
    for name, flags, analyzer in modes:
        add(
            name,
            spec(series, "--dry-run", *flags),
            "estimator",
            expect_digest=True,
            preview=True,
            analyzer=analyzer,
        )


def _invoke(case: Case, fixtures: Fixtures, reveal: bool) -> Result:
    argv = list(case.argv)
    if reveal and case.preview and "--view" not in argv:
        argv.extend(["--view", "--color", "always"])
    if case.kind == "broken":
        return _run_broken(argv, _child_env(case))
    if case.kind == "interrupt":
        return _run_interrupt(fixtures, _child_env(case))
    return _run(argv, case)


def _child_env(case: Case) -> Dict[str, str]:
    env = os.environ.copy()
    env["COLUMNS"] = case.columns
    env["LINES"] = case.rows
    env["TERM"] = "xterm-256color"
    env.pop("NO_COLOR", None)
    env.pop("WT_SESSION", None)
    for key, value in case.env.items():
        if value is None:
            env.pop(key, None)
        else:
            env[key] = value
    return env


def _run(argv: List[str], case: Case) -> Result:
    if case.tty:
        return _run_tty(argv, case)
    proc = subprocess.run(
        [sys.executable, "-m", "speckit", *argv],
        input=b"" if case.stdin is None else case.stdin,
        capture_output=True,
        env=_child_env(case),
        check=False,
        timeout=180,
    )
    return Result(proc.returncode, proc.stdout, proc.stderr)


def _run_tty(argv: List[str], case: Case) -> Result:
    import fcntl
    import pty
    import struct
    import termios
    import tty

    master, slave = pty.openpty()
    try:
        winsize = struct.pack("HHHH", int(case.rows), int(case.columns), 0, 0)
        fcntl.ioctl(slave, termios.TIOCSWINSZ, winsize)
        tty.setraw(slave)
        proc = subprocess.Popen(
            [sys.executable, "-m", "speckit", *argv],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=slave,
            env=_child_env(case),
        )
    except Exception:
        os.close(master)
        os.close(slave)
        raise
    os.close(slave)
    assert proc.stdin is not None and proc.stdout is not None
    payload = b"" if case.stdin is None else case.stdin
    if payload:
        proc.stdin.write(payload)
    proc.stdin.close()
    out_parts: List[bytes] = []
    err_parts: List[bytes] = []
    stdout_fd = proc.stdout.fileno()
    pending = {stdout_fd, master}
    try:
        while pending:
            ready, _, _ = select.select(list(pending), [], [], 180)
            if not ready:
                proc.kill()
                raise AssertionError("timed out waiting for the terminal process")
            for fd in ready:
                try:
                    chunk = os.read(fd, 65536)
                except OSError:
                    chunk = b""
                if not chunk:
                    pending.discard(fd)
                    continue
                if fd == master:
                    err_parts.append(chunk)
                else:
                    out_parts.append(chunk)
        code = proc.wait(timeout=30)
    finally:
        os.close(master)
        proc.stdout.close()
    return Result(code, b"".join(out_parts), b"".join(err_parts))


def _run_broken(argv: List[str], env: Dict[str, str]) -> Result:
    proc = subprocess.Popen(
        [sys.executable, "-m", "speckit", *argv],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )
    assert proc.stdout is not None and proc.stderr is not None
    err_parts: List[bytes] = []

    def _drain() -> None:
        assert proc.stderr is not None
        err_parts.append(proc.stderr.read())

    thread = threading.Thread(target=_drain)
    thread.start()
    proc.stdout.close()
    code = proc.wait(timeout=180)
    thread.join(timeout=30)
    return Result(code, b"", b"".join(err_parts))


def _run_interrupt(fixtures: Fixtures, env: Dict[str, str]) -> Result:
    path = fixtures.root / "long.npy"
    if not path.exists():
        long = white_noise(f_sample=FS, psd=1.0, seed=0).get_series(_LONG_N)
        np.save(path, np.ascontiguousarray(long, dtype=np.float64))
    out = fixtures.root / "long.npz"
    if out.exists():
        out.unlink()
    env = dict(env)
    env["NUMBA_NUM_THREADS"] = "1"
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "speckit",
            "spectrum",
            str(path),
            "--fs",
            "10",
            "--view",
            "--out",
            str(out),
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
    )
    assert proc.stderr is not None
    fd = proc.stderr.fileno()
    err_parts: List[bytes] = []
    seen = False
    deadline = time.monotonic() + 45
    while time.monotonic() < deadline:
        ready, _, _ = select.select([fd], [], [], 0.2)
        if proc.poll() is not None and not ready:
            break
        if not ready:
            continue
        chunk = os.read(fd, 65536)
        if not chunk:
            break
        err_parts.append(chunk)
        if b"plan sha256=" in b"".join(err_parts):
            seen = True
            break
    if not seen:
        proc.kill()
        proc.wait(timeout=10)
        raise AssertionError(
            "the plan block was not visible before the kernel finished"
        )
    time.sleep(1.0)
    proc.send_signal(signal.SIGINT)
    t0 = time.monotonic()
    code = proc.wait(timeout=10)
    delay = time.monotonic() - t0
    err = b"".join(err_parts)
    if code != -signal.SIGINT:
        raise AssertionError(f"exit {code}, expected signal {signal.SIGINT}")
    if delay >= 2.0:
        raise AssertionError(f"process lived {delay:.2f}s after SIGINT")
    if out.exists():
        raise AssertionError("SIGINT wrote an archive")
    return Result(0, b"", err)


def _evaluate(case: Case, result: Result, fixtures: Fixtures) -> None:
    if case.kind != "interrupt":
        _need(
            result.code == case.code,
            f"exit {result.code}, expected {case.code}",
        )
    for needle in case.out_has:
        _need(needle in result.out, f"stdout lacks {needle!r}")
    for needle in case.err_has:
        _need(needle in result.err, f"stderr lacks {needle!r}")
    for needle in case.err_lacks:
        _need(needle not in result.err, f"stderr contains {needle!r}")
    if case.stdout_empty:
        _need(result.out == b"", "stdout was not empty")
    if case.braille is not None:
        found = _has_braille(result.err)
        _need(found is case.braille, f"braille is {found}")
    if case.width is not None:
        _check_width(result, case)
    if case.pipes is not None:
        count = sum(1 for line in _visible(result.err) if "|" in line)
        _need(count == case.pipes, f"{count} panel rows, expected {case.pipes}")
    plan_at = result.err.find(b"segment length")
    spec_at = result.err.find(b"one-sided")
    if plan_at >= 0 and spec_at >= 0:
        _need(plan_at < spec_at, "the spectrum block was drawn before the plan")
    for path in case.absent:
        _need(not Path(path).exists(), f"wrote {path}")
    if case.expect_digest:
        digest = _digest(fixtures.array(case.samples), case.analyzer)
        _need(result.out.decode() == digest + "\n", "stdout is not the plan digest")
    if case.kind == "archive":
        _check_archive(case, result, fixtures)
    elif case.kind == "out-path":
        _check_out_path(case, result)
    elif case.kind == "table":
        _check_table(case, result, fixtures)
    elif case.kind == "plan":
        _check_plan(case, result, fixtures)
    elif case.kind == "figure":
        _check_figure(case, result)
    elif case.kind == "unchanged":
        _need(Path(case.sentinel or "").read_bytes() == b"keep", "archive was replaced")
    elif case.kind == "missing-zero":
        _check_missing_zero(case, result, fixtures)


def _check_width(result: Result, case: Case) -> None:
    blob = result.out if case.width_of == "stdout" else result.err
    lengths = [len(line) for line in _visible(blob)]
    limit = int(case.width or 0)
    if not lengths:
        _need(not case.exact_width, "no lines to measure")
        return
    longest = max(lengths)
    _need(longest <= limit, f"longest line is {longest}, limit is {limit}")
    if case.exact_width:
        _need(longest == limit, f"longest line is {longest}, expected {limit}")


def _check_archive(case: Case, result: Result, fixtures: Fixtures) -> None:
    path = Path(case.archive or "")
    _need(result.out == f"{path}\n".encode(), "stdout is not the archive path")
    _need(result.err == b"", "stderr was not empty")
    samples = fixtures.array(case.samples)
    ref = compute_spectrum(samples, FS, **case.analyzer)
    with np.load(path, allow_pickle=False) as archive:
        _same("f", archive["f"], ref.f, np.float64)
        _same("Gxx", archive["Gxx"], ref.Gxx, np.float64)
        _same("nu", archive["nu"], ref.nu, np.float64)
        _same("L", archive["L"], ref.L, np.int64)
        _same("K", archive["K"], ref.K, np.int64)
        meta = json.loads(archive["meta"].item())
    _need(meta["psd"] == "one-sided", "meta psd is not one-sided")
    _need(meta["csd"] == "X*conj(Y)", "meta csd is not X*conj(Y)")
    _need(meta["channels"] == 1, "meta channels is not 1")
    _need(meta["plan_sha256"] == _digest(samples, case.analyzer), "plan hash differs")
    _need(meta["data_sha256"] == _sha(samples), "sample hash differs")


def _check_out_path(case: Case, result: Result) -> None:
    path = Path(case.archive or "")
    _need(result.out == f"{path}\n".encode(), "stdout is not the archive path")
    _need(result.err == b"", "stderr was not empty")
    _need(path.is_file(), "archive was not written")


def _check_table(case: Case, result: Result, fixtures: Fixtures) -> None:
    samples = fixtures.array(case.samples)
    ref = compute_spectrum(samples, FS, **case.analyzer)
    expected = _table_text(ref, case.cross)
    if result.out.decode() != expected:
        raise AssertionError(_first_diff(result.out.decode(), expected))


def _check_plan(case: Case, result: Result, fixtures: Fixtures) -> None:
    text = Path(case.plan_json or "").read_text(encoding="utf-8")
    restored = SpectralPlan.from_json(text)
    digest = result.out.decode().strip()
    _need(restored.digest() == digest, "plan JSON digest differs from stdout")
    samples = fixtures.array(case.samples)
    _need(digest == _digest(samples, case.analyzer), "plan JSON digest differs")


def _check_figure(case: Case, result: Result) -> None:
    data = Path(case.figure or "").read_bytes()
    _need(result.out == b"", "stdout was not empty")
    _need(data.startswith(b"\x89PNG"), "figure is not a PNG")
    _need(len(data) > 1000, "figure is empty")


def _check_missing_zero(case: Case, result: Result, fixtures: Fixtures) -> None:
    path = Path(case.archive or "")
    _need(result.out == f"{path}\n".encode(), "stdout is not the archive path")
    samples = fixtures.array(case.samples)
    with np.load(path, allow_pickle=False) as archive:
        gxx = np.asarray(archive["Gxx"])
        meta = json.loads(archive["meta"].item())
    _need(bool(np.isfinite(gxx).all()), "Gxx is not finite")
    _need(meta["n_replaced"] == 1, f"n_replaced is {meta['n_replaced']}")
    _need(meta["missing"] == "zero", "missing is not zero")
    _need(
        meta["data_sha256"] == _sha(samples), "sample hash changed before replacement"
    )
    _need(
        meta["plan_sha256"] == _digest(samples, case.analyzer),
        "plan hash differs",
    )


def _table_text(result: Any, cross: bool) -> str:
    freq = np.asarray(result.f, dtype=np.float64)
    gxx = np.asarray(result.Gxx, dtype=np.float64)
    nu = np.asarray(result.nu, dtype=np.float64)
    if cross:
        gyy = np.asarray(result.Gyy, dtype=np.float64)
        gxy = np.asarray(result.Gxy, dtype=np.complex128)
        columns = np.column_stack([freq, gxx, gyy, gxy.real, gxy.imag, nu])
        header = "f\tGxx\tGyy\tGxy_re\tGxy_im\tnu"
    else:
        columns = np.column_stack([freq, gxx, nu])
        header = "f\tGxx\tnu"
    buffer = io.StringIO()
    np.savetxt(
        buffer,
        columns,
        fmt="%.17g",
        delimiter="\t",
        header=header,
        comments="# ",
    )
    return buffer.getvalue()


def _digest(samples: np.ndarray, analyzer: Dict[str, Any]) -> str:
    plan = SpectrumAnalyzer(np.asarray(samples), FS, **analyzer).spectral_plan()
    return str(plan.digest())


def _sha(samples: np.ndarray) -> str:
    raw = np.ascontiguousarray(samples, dtype="<f8").tobytes()
    return hashlib.sha256(raw).hexdigest()


def _same(name: str, got: np.ndarray, expected: Any, dtype: Any) -> None:
    left = np.ascontiguousarray(got, dtype=dtype).tobytes()
    right = np.ascontiguousarray(expected, dtype=dtype).tobytes()
    _need(left == right, f"{name} does not match compute_spectrum")


def _visible(blob: bytes) -> List[str]:
    text = _SGR.sub("", blob.decode("utf-8", "replace"))
    return [line.split("\r")[-1] for line in text.splitlines()]


def _has_braille(blob: bytes) -> bool:
    text = _SGR.sub("", blob.decode("utf-8", "replace"))
    return any(0x2800 <= ord(char) <= 0x28FF for char in text)


def _need(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def _first_diff(got: str, expected: str) -> str:
    got_lines = got.splitlines()
    expected_lines = expected.splitlines()
    limit = max(len(got_lines), len(expected_lines))
    for index in range(limit):
        left = got_lines[index] if index < len(got_lines) else "<missing>"
        right = expected_lines[index] if index < len(expected_lines) else "<missing>"
        if left != right:
            return (
                f"table line {index + 1} differs\n"
                f"  got: {left[:120]}\n"
                f"  expected: {right[:120]}"
            )
    return "table text differs"


def _command(argv: Sequence[str]) -> str:
    parts = [sys.executable, "-m", "speckit", *argv]
    return " ".join(shlex.quote(part) for part in parts)


def _print_tail(label: str, blob: bytes) -> None:
    if not blob:
        return
    lines = blob.decode("utf-8", "replace").splitlines()
    print(f"  {label}:")
    for line in lines[-20:]:
        print(f"    {line}")


if __name__ == "__main__":
    sys.exit(main())
