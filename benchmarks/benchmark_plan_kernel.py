#!/usr/bin/env python3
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
"""Wall time of a default ``compute_spectrum`` call on seeded white noise.

Every call uses ``fs = 2`` and the defaults: ``vectorized_ltf_plan``,
``Jdes = 500``, ``Kdes = 100``, the Kaiser window with ``psll = 200``, and
the default overlap. Only ``order`` changes. For each ``N`` the series is

    rng = numpy.random.default_rng(0)
    x = rng.standard_normal(N)
    y = rng.standard_normal(N)

One channel is ``x``. The two-channel row is ``numpy.vstack([x, y])`` at
``N = 1_000_000`` and ``order = -1``.

Each row prints the first call in its own column, then the minimum of five
more calls. Within one process only the first row of each kernel pays for
Numba compilation. Set ``NUMBA_CACHE_DIR`` to an empty directory to make
that a cold compile. Each row also prints the first 16 hex digits of the
SHA-256 of ``Gxx`` and ``nu``, and of ``Gxy`` viewed as float64 for the
two-channel row, so a second run can check that the arrays did not move.

Run from the repository root:

    python benchmarks/benchmark_plan_kernel.py
"""

from __future__ import annotations

import hashlib
import os
import platform
import subprocess
import sys
import time

import numba
import numpy as np
import scipy

from speckit import compute_spectrum

FS = 2.0
LENGTHS = (1_000, 10_000, 100_000, 1_000_000)
ORDERS = (-1, 0, 1, 2)
WARM_CALLS = 5


def _sha(values: np.ndarray) -> str:
    array = np.ascontiguousarray(values)
    return hashlib.sha256(array.tobytes()).hexdigest()[:16]


def _machine() -> str:
    try:
        brand = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        brand = ""
    return brand or platform.processor() or platform.machine()


def _series(n: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    x = rng.standard_normal(n)
    y = rng.standard_normal(n)
    return x, y


def _time_row(data: np.ndarray, order: int) -> tuple[float, float, object]:
    start = time.perf_counter()
    result = compute_spectrum(data, fs=FS, order=order)
    first = time.perf_counter() - start
    best = float("inf")
    for _ in range(WARM_CALLS):
        start = time.perf_counter()
        result = compute_spectrum(data, fs=FS, order=order)
        best = min(best, time.perf_counter() - start)
    return first, best, result


def main() -> None:
    print(f"machine {_machine()}")
    print(f"os.cpu_count() {os.cpu_count()}")
    print(f"numba threads {numba.get_num_threads()}")
    print(f"numba threading layer env {os.environ.get('NUMBA_THREADING_LAYER')}")
    print(f"NUMBA_CACHE_DIR {os.environ.get('NUMBA_CACHE_DIR', '(default)')}")
    print(
        f"python {sys.version.split()[0]} numpy {np.__version__} "
        f"scipy {scipy.__version__} numba {numba.__version__}"
    )
    print()
    header = (
        f"{'N':>9} {'order':>5} {'chan':>4} {'nf':>4} {'first ms':>9} "
        f"{'min ms':>8}  {'Gxx sha':16}  {'nu sha':16}  Gxy sha"
    )
    print(header)
    rows = [(n, order, 1) for n in LENGTHS for order in ORDERS]
    rows.append((LENGTHS[-1], -1, 2))
    for n, order, channels in rows:
        x, y = _series(n)
        data = x if channels == 1 else np.vstack([x, y])
        first, best, result = _time_row(data, order)
        gxy = ""
        if channels == 2:
            gxy = _sha(np.ascontiguousarray(result.Gxy).view(np.float64))
        print(
            f"{n:>9} {order:>5} {channels:>4} {result.nf:>4} "
            f"{1e3 * first:>9.1f} {1e3 * best:>8.1f}  "
            f"{_sha(result.Gxx)}  {_sha(result.nu)}  {gxy}",
            flush=True,
        )


if __name__ == "__main__":
    main()
