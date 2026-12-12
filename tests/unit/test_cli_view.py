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
"""Terminal plan and spectrum blocks."""

from __future__ import annotations

import re

import numpy as np

from speckit.cli_view import braille_cell, render_plan, render_spectrum
from speckit.plan import SpectralPlan

_SGR = re.compile(r"\x1b\[[0-9;]*m")


def _visible(text: str) -> str:
    return _SGR.sub("", text)


def _plan(nf: int = 8) -> SpectralPlan:
    freq = np.logspace(-2, 1, nf)
    length = np.linspace(32, 8, nf).astype(np.int64)
    count = np.linspace(1, 8, nf).astype(np.int64)
    n = 128
    starts = []
    for seg_l, seg_k in zip(length, count):
        room = n - int(seg_l)
        steps = max(int(seg_k), 1)
        if steps == 1:
            row = [0]
        else:
            row = [round(i * room / (steps - 1)) for i in range(steps)]
        starts.append(np.asarray(row, dtype=np.int64))
    raw = {
        "f": freq,
        "r": np.full(nf, 0.1),
        "b": np.ones(nf),
        "L": length,
        "K": count,
        "navg": count.copy(),
        "D": starts,
        "O": np.full(nf, 0.5),
        "nf": nf,
    }
    return SpectralPlan.from_dict(
        raw,
        fs=10.0,
        N=n,
        olap=0.5,
        bmin=1.0,
        Lmin=1,
        Jdes=100,
        Kdes=10,
        order=0,
        scheduler="vectorized_ltf",
        window="kaiser",
        missing="raise",
        psll=200.0,
    )


def _axis_pair(text: str):
    lines = text.splitlines()
    for index, line in enumerate(lines):
        if "+-" in line:
            return line, lines[index + 1]
    raise AssertionError("axis line not found")


def test_braille_dot_bits():
    expected = (0x01, 0x02, 0x04, 0x40, 0x08, 0x10, 0x20, 0x80)
    for index, bits in enumerate(expected):
        dots = np.zeros((4, 2), dtype=bool)
        if index < 4:
            dots[index, 0] = True
        else:
            dots[index - 4, 1] = True
        assert braille_cell(dots) == chr(0x2800 + bits)


def test_plan_block_names_schedule_and_digest():
    plan = _plan()
    text = render_plan(plan, 80, 8, False, True, threads=4)
    assert "L=" in text
    assert plan.digest() in text
    assert "one-sided ASD" not in text
    assert "Gxx" not in text


def test_widths_share_axis_and_fit():
    plan = _plan()
    curve = np.ones(plan.f.shape, dtype=np.float64)
    for width in (60, 80, 100):
        for color in (False, True):
            plan_text = render_plan(plan, width, 8, color, True, threads=4)
            spec_text = render_spectrum(
                plan.f,
                curve,
                width,
                12,
                color,
                True,
                "asd",
                0.08,
                "spectrum.npz",
            )
            for text in (plan_text, spec_text):
                for line in _visible(text).splitlines():
                    assert len(line) <= width
            assert _axis_pair(plan_text) == _axis_pair(spec_text)


def test_spike_reaches_the_top_row():
    freq = np.logspace(-2, 2, 500)
    curve = np.ones(500)
    curve[250] = 100.0
    text = render_spectrum(freq, curve, 60, 12, False, True, "asd", 0.1, "nothing")
    rows = [line for line in text.splitlines() if line[8:10] == " |"]
    assert rows
    assert any(char != " " for char in rows[0][10:-2])


def test_zero_breaks_the_line_and_is_counted():
    freq = np.logspace(0, 2, 5)
    curve = np.ones(5)
    curve[2] = 0.0
    text = render_spectrum(freq, curve, 80, 8, False, True, "asd", 0.1, "nothing")
    assert "1 bin" in text
    gap = False
    for line in text.splitlines():
        if len(line) < 10 or line[8:10] != " |":
            continue
        body = line[10:-2].strip()
        if body and " " in body:
            gap = True
    assert gap


def test_ascii_frame_is_ascii():
    plan = _plan()
    text = render_plan(plan, 80, 8, False, False, threads=2)
    text.encode("ascii")
    curve = render_spectrum(
        plan.f,
        np.ones(plan.f.shape),
        80,
        8,
        False,
        False,
        "psd",
        1.0,
        "out.npz",
    )
    curve.encode("ascii")
    assert "one-sided PSD" in curve


def test_single_frequency_has_no_panel():
    plan = _plan(nf=1)
    text = render_plan(plan, 80, 8, False, True, threads=1)
    assert "+" not in text
    assert plan.digest() in text
