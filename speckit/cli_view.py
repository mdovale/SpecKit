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
"""Terminal blocks for a spectral plan and a one-sided spectrum.

The functions in this module do not read the environment, ask the
terminal, or write. The caller passes the width, the row count, the
color flag, and the braille flag. A braille cell is two dots wide and
four dots tall. An ASCII cell is one star.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

# Left column, top to bottom, then right column, top to bottom.
# Unicode braille is U+2800 plus these bits.
_LEFT = (0x01, 0x02, 0x04, 0x40)
_RIGHT = (0x08, 0x10, 0x20, 0x80)
_COLOR_L = "36"
_COLOR_K = "35"
_COLOR_SPECTRUM = "32"
_Cell = Tuple[str, Optional[str]]


def braille_cell(dots: np.ndarray) -> str:
    """Return the braille character for a 4 by 2 dot grid.

    Parameters
    ----------
    dots : (4, 2) ndarray
        True where a dot is lit. Row 0 is the top of the cell and
        column 0 is the left column.

    Returns
    -------
    str
        One character, U+2800 plus the lit-dot bits.
    """
    grid = np.asarray(dots, dtype=bool)
    if grid.shape != (4, 2):
        raise ValueError(f"dots must have shape (4, 2), got {grid.shape}.")
    mask = 0
    for row in range(4):
        if grid[row, 0]:
            mask |= _LEFT[row]
        if grid[row, 1]:
            mask |= _RIGHT[row]
    return chr(0x2800 + mask)


def render_plan(
    plan: Any,
    width: int,
    rows: int,
    color: bool,
    braille: bool,
    threads: int,
    n_replaced: int = 0,
) -> str:
    """Draw ``L`` and ``K`` for a spectral plan.

    ``L`` is the segment length in samples. ``K`` is the number of
    segments averaged, including overlapped segments. Both use one
    logarithmic axis. The footer states the plan digest.

    Parameters
    ----------
    plan : SpectralPlan
        Plan whose ``f``, ``L``, ``K``, ``report``, and ``digest`` are read.
    width : int
        Block width in characters. A panel is drawn when ``rows`` is
        positive and ``width`` is at least 12.
    rows : int
        Braille or ASCII rows in the panel. Zero skips the panel.
    color : bool
        Wrap ``L`` and ``K`` in basic foreground SGR codes when True.
        A cell that holds both takes the color of ``K``.
    braille : bool
        Draw braille cells when True, and stars when False.
    threads : int
        Numba thread count printed in the footer.
    n_replaced : int, optional
        Samples replaced when ``missing`` is ``zero``. Defaults to 0.

    Returns
    -------
    str
        The plan block, including a trailing newline.
    """
    title = "plan: L = segment length in samples, K = segments averaged"
    footers = _plan_footers(plan, threads, n_replaced)
    panel: List[str] = []
    span = _frequency_span(plan.f)
    if rows > 0 and width >= 12 and span is not None:
        f0, f1 = span
        limits = _limits((plan.L, plan.K))
        if limits is not None:
            panel = _panel(
                plan.f,
                ((np.asarray(plan.L), 1, _COLOR_L, "L"),),
                extra=((np.asarray(plan.K), 2, _COLOR_K, "K"),),
                f0=f0,
                f1=f1,
                limits=limits,
                width=width,
                rows=rows,
                color=color,
                braille=braille,
                counts=True,
            )
    return _block(title, panel, footers, width, color)


def render_spectrum(
    f: np.ndarray,
    curve: np.ndarray,
    width: int,
    rows: int,
    color: bool,
    braille: bool,
    which: str,
    elapsed: float,
    saved: str,
    channel0: bool = False,
) -> str:
    """Draw a one-sided spectrum on the same frequency axis as the plan.

    The default curve is the amplitude spectral density, ``sqrt(Gxx)``.
    ``which="psd"`` draws the one-sided power spectral density ``Gxx``.

    Parameters
    ----------
    f : ndarray
        Frequency in Hz, the same grid the plan used.
    curve : ndarray
        Positive samples of the one-sided curve. A value that is not
        positive and finite breaks the line.
    width : int
        Block width in characters.
    rows : int
        Panel rows. Zero skips the panel.
    color : bool
        Wrap the curve in a basic foreground SGR code when True.
    braille : bool
        Draw braille cells when True, and stars when False.
    which : str
        ``asd`` or ``psd``.
    elapsed : float
        Wall time of ``compute``, in seconds.
    saved : str
        Text after ``saved=``.
    channel0 : bool, optional
        Add ``channel 0 (X)`` to the title. Defaults to False.

    Returns
    -------
    str
        The spectrum block, including a trailing newline.

    Raises
    ------
    ValueError
        If ``which`` is not ``asd`` or ``psd``, or if ``f`` and ``curve``
        have different shapes.
    """
    if which not in ("asd", "psd"):
        raise ValueError(f"which must be 'asd' or 'psd', got {which!r}.")
    freq = np.asarray(f, dtype=np.float64)
    values = np.asarray(curve, dtype=np.float64)
    if freq.shape != values.shape:
        raise ValueError(f"f and curve shapes differ: {freq.shape} and {values.shape}.")
    if which == "asd":
        title = "one-sided ASD = sqrt(Gxx), in input units per sqrt(Hz)"
    else:
        title = "one-sided PSD = Gxx, in input units squared per Hz"
    if channel0:
        title += ", channel 0 (X)"
    n_bad = int(np.count_nonzero(~(np.isfinite(values) & (values > 0.0))))
    positive = values[np.isfinite(values) & (values > 0.0)]
    footers = [f"elapsed={elapsed:.2f} s", f"saved={saved}"]
    if positive.size == 0:
        panel = _wrap("no positive finite value", width)
    else:
        if n_bad:
            noun = "bin" if n_bad == 1 else "bins"
            footers.append(f"skipped {n_bad} {noun}")
        panel = []
        span = _frequency_span(freq)
        limits = _limits((values,))
        if rows > 0 and width >= 12 and span is not None and limits is not None:
            f0, f1 = span
            panel = _panel(
                freq,
                ((values, 1, _COLOR_SPECTRUM, ""),),
                extra=(),
                f0=f0,
                f1=f1,
                limits=limits,
                width=width,
                rows=rows,
                color=color,
                braille=braille,
                counts=False,
            )
    return _block(title, panel, footers, width, color)


def _block(
    title: str,
    panel: Sequence[str],
    footers: Sequence[str],
    width: int,
    color: bool,
) -> str:
    lines = _emphasize(_wrap(title, width), color)
    lines.extend(panel)
    for line in footers:
        lines.extend(_wrap(line, width))
    return "\n".join(lines) + "\n"


def _emphasize(lines: Sequence[str], color: bool) -> List[str]:
    if not color:
        return list(lines)
    return [f"\x1b[1m{line}\x1b[0m" for line in lines]


def _wrap(text: str, width: int) -> List[str]:
    """Wrap ``text`` on spaces. A token longer than ``width`` is split."""
    limit = max(int(width), 1)
    if len(text) <= limit:
        return [text]
    lines: List[str] = []
    rest = text
    while len(rest) > limit:
        cut = rest.rfind(" ", 0, limit + 1)
        if cut <= 0:
            cut = limit
            nxt = rest[cut:]
        else:
            nxt = rest[cut + 1 :]
        lines.append(rest[:cut])
        rest = nxt
    if rest:
        lines.append(rest)
    return lines


def _plan_footers(plan: Any, threads: int, n_replaced: int) -> List[str]:
    facts = plan.report()
    line1 = (
        f"nf={facts['nf']}  "
        f"f=[{facts['f_min']:.6g}, {facts['f_max']:.6g}] Hz  "
        f"L=[{facts['L_min']}, {facts['L_max']}]  "
        f"K median={facts['K_median']:.6g}"
    )
    line2 = (
        f"K=1 bins={facts['n_k1']}  "
        f"L at bound={facts['n_L_at_bound']}  "
        f"overlap=[{facts['olap_min']:.6g}, {facts['olap_max']:.6g}]"
    )
    window = f"window={plan.window}"
    if plan.window == "kaiser" and plan.psll is not None:
        window += f" psll={_plain_number(plan.psll)}"
    missing = f"missing={plan.missing}"
    if plan.missing == "zero":
        missing += f" n_replaced={int(n_replaced)}"
    line3 = f"{window}  order={int(plan.order)}  {missing}  scheduler={plan.scheduler}"
    work = 0
    for length, count in zip(plan.L, plan.K):
        work += int(length) * int(count)
    line4 = f"work={work} segment-samples  threads={int(threads)}"
    line5 = f"plan sha256={plan.digest()}"
    return [line1, line2, line3, line4, line5]


def _plain_number(value: float) -> str:
    number = float(value)
    if number == int(number):
        return str(int(number))
    return format(number, ".6g")


def _frequency_span(f: np.ndarray) -> Optional[Tuple[float, float]]:
    values = np.asarray(f, dtype=np.float64).ravel()
    if values.size < 2:
        return None
    first = float(values[0])
    last = float(values[-1])
    if not (math.isfinite(first) and math.isfinite(last)):
        return None
    if first <= 0.0 or last <= first:
        return None
    return first, last


def _limits(parts: Sequence[np.ndarray]) -> Optional[Tuple[float, float]]:
    kept = []
    for part in parts:
        data = np.asarray(part, dtype=np.float64).ravel()
        good = data[np.isfinite(data) & (data > 0.0)]
        if good.size:
            kept.append(good)
    if not kept:
        return None
    data = np.concatenate(kept)
    lo = float(np.min(data))
    hi = float(np.max(data))
    if not (math.isfinite(lo) and math.isfinite(hi) and lo > 0.0):
        return None
    if lo == hi or math.log10(hi) - math.log10(lo) < 1.0:
        mid = 0.5 * (math.log10(lo) + math.log10(hi))
        lo = 10.0 ** (mid - 0.5)
        hi = 10.0 ** (mid + 0.5)
    return lo, hi


def _panel(
    f: np.ndarray,
    series: Sequence[Tuple[np.ndarray, int, str, str]],
    extra: Sequence[Tuple[np.ndarray, int, str, str]],
    f0: float,
    f1: float,
    limits: Tuple[float, float],
    width: int,
    rows: int,
    color: bool,
    braille: bool,
    counts: bool,
) -> List[str]:
    curves = tuple(series) + tuple(extra)
    cells = width - 12
    n_x = 2 * cells if braille else cells
    n_y = 4 * rows if braille else rows
    grid = np.zeros((n_y, n_x), dtype=np.int8)
    xs, x_ok = _x_dots(np.asarray(f, dtype=np.float64), f0, f1, n_x)
    tags: List[List[_Cell]] = [[(" ", None), (" ", None)] for _ in range(rows)]
    letters: List[List[Tuple[str, str]]] = [[] for _ in range(rows)]
    lo, hi = limits
    for values, kind, color_code, letter in curves:
        ys, ok = _y_dots(np.asarray(values, dtype=np.float64), x_ok, lo, hi, n_y)
        _draw(grid, xs, ys, ok, kind)
        if letter and np.any(ok):
            last = int(np.flatnonzero(ok)[-1])
            screen = _screen_row(int(ys[last]), rows, braille)
            letters[screen].append((letter, color_code))
    for screen, items in enumerate(letters):
        if len(items) >= 2:
            tags[screen] = [(items[0][0], items[0][1]), (items[1][0], items[1][1])]
        elif len(items) == 1:
            tags[screen] = [(" ", None), (items[0][0], items[0][1])]
    palette = {kind: code for _values, kind, code, _letter in curves}
    labels = _y_labels(lo, hi, rows, braille, counts)
    lines: List[str] = []
    for screen in range(rows):
        body = _row_cells(grid, screen, rows, cells, braille, palette)
        line = f"{labels[screen]} |" + _paint(body, color) + _paint(tags[screen], color)
        lines.append(line)
    axis, ticks = _frequency_lines(f0, f1, width, braille)
    lines.append(axis)
    lines.append(ticks)
    return lines


def _x_dots(
    f: np.ndarray, f0: float, f1: float, n_x: int
) -> Tuple[np.ndarray, np.ndarray]:
    valid = np.isfinite(f) & (f > 0.0)
    frac = np.zeros(f.shape, dtype=np.float64)
    span = math.log10(f1) - math.log10(f0)
    frac[valid] = (np.log10(f[valid]) - math.log10(f0)) / span
    dots = np.rint(frac * (n_x - 1)).astype(np.int64)
    np.clip(dots, 0, n_x - 1, out=dots)
    dots = dots.copy()
    dots[~valid] = -1
    return dots, valid


def _y_dots(
    values: np.ndarray,
    x_ok: np.ndarray,
    lo: float,
    hi: float,
    n_y: int,
) -> Tuple[np.ndarray, np.ndarray]:
    valid = x_ok & np.isfinite(values) & (values > 0.0)
    frac = np.zeros(values.shape, dtype=np.float64)
    span = math.log10(hi) - math.log10(lo)
    frac[valid] = (np.log10(values[valid]) - math.log10(lo)) / span
    dots = np.rint(frac * (n_y - 1)).astype(np.int64)
    np.clip(dots, 0, n_y - 1, out=dots)
    return dots, valid


def _draw(
    grid: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    ok: np.ndarray,
    kind: int,
) -> None:
    prev: Optional[Tuple[int, int]] = None
    for x_dot, y_dot, good in zip(xs, ys, ok):
        if not good:
            prev = None
            continue
        point = (int(x_dot), int(y_dot))
        if prev is None:
            _stamp(grid, point[0], point[1], kind)
        else:
            _line(grid, prev[0], prev[1], point[0], point[1], kind)
        prev = point


def _stamp(grid: np.ndarray, x_dot: int, y_dot: int, kind: int) -> None:
    height, width = grid.shape
    if x_dot < 0 or y_dot < 0 or x_dot >= width or y_dot >= height:
        return
    if kind >= int(grid[y_dot, x_dot]):
        grid[y_dot, x_dot] = kind


def _line(grid: np.ndarray, x0: int, y0: int, x1: int, y1: int, kind: int) -> None:
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx - dy
    while True:
        _stamp(grid, x0, y0, kind)
        if x0 == x1 and y0 == y1:
            break
        twice = 2 * err
        if twice > -dy:
            err -= dy
            x0 += sx
        if twice < dx:
            err += dx
            y0 += sy


def _screen_row(dot: int, rows: int, braille: bool) -> int:
    cell = dot // 4 if braille else dot
    return rows - 1 - cell


def _y_labels(
    lo: float, hi: float, rows: int, braille: bool, counts: bool
) -> List[str]:
    labels = [""] * rows
    labels[0] = _format_y(hi, counts)
    labels[-1] = _format_y(lo, counts)
    n_y = 4 * rows if braille else rows
    log_lo = math.log10(lo)
    span = math.log10(hi) - log_lo
    best = {}
    exp = math.floor(log_lo) - 1
    last = math.ceil(math.log10(hi)) + 1
    for exponent in range(exp, last + 1):
        value = 10.0**exponent
        if not (lo < value < hi):
            continue
        frac = (math.log10(value) - log_lo) / span
        dot = round(min(1.0, max(0.0, frac)) * (n_y - 1))
        screen = _screen_row(dot, rows, braille)
        if screen <= 0 or screen >= rows - 1:
            continue
        if braille:
            center = (rows - 1 - screen) * 4 + 1.5
        else:
            center = float(rows - 1 - screen)
        distance = abs(dot - center)
        current = best.get(screen)
        if current is None or distance < current[0]:
            best[screen] = (distance, _format_y(value, counts))
    for screen, (_distance, text) in best.items():
        labels[screen] = text
    return [_fit8(text) for text in labels]


def _format_y(value: float, counts: bool) -> str:
    if counts:
        nearest = round(value)
        if abs(value - nearest) <= 1e-6 * max(1.0, abs(value)):
            return str(int(nearest))
    return format(float(value), ".3g")


def _fit8(text: str) -> str:
    if len(text) > 8:
        text = text[:8]
    return f"{text:>8}"


def _format_pow10(exponent: int) -> str:
    if exponent >= 0:
        return str(10**exponent)
    return "0." + ("0" * (-exponent - 1)) + "1"


def _frequency_lines(
    f0: float, f1: float, width: int, braille: bool
) -> Tuple[str, str]:
    cells = width - 12
    axis = f"{'':>8} +{'-' * cells}{'':>2}"
    n_dots = 2 * cells if braille else cells
    chars = [" "] * width
    chars[-2] = "H"
    chars[-1] = "z"
    log0 = math.log10(f0)
    span = math.log10(f1) - log0
    prev_end = -2
    guard = width - 3
    first = math.floor(log0) - 1
    last = math.ceil(math.log10(f1)) + 1
    for exponent in range(first, last + 1):
        value = 10.0**exponent
        if not (f0 < value < f1):
            continue
        text = _format_pow10(exponent)
        frac = (math.log10(value) - log0) / span
        dot = round(min(1.0, max(0.0, frac)) * (n_dots - 1))
        cell = dot // 2 if braille else dot
        center = 10 + cell + 0.5
        start = round(center - len(text) / 2.0)
        end = start + len(text) - 1
        if start < 0 or start < prev_end + 2 or end >= guard:
            continue
        for offset, char in enumerate(text):
            chars[start + offset] = char
        prev_end = end
    return axis, "".join(chars)


def _row_cells(
    grid: np.ndarray,
    screen: int,
    rows: int,
    cells: int,
    braille: bool,
    palette: Dict[int, str],
) -> List[_Cell]:
    row: List[_Cell] = []
    if braille:
        cell_from_bottom = rows - 1 - screen
        top = cell_from_bottom * 4 + 3
        for cell in range(cells):
            x0 = 2 * cell
            dots = np.zeros((4, 2), dtype=bool)
            kinds = set()
            for local in range(4):
                y_dot = top - local
                for column in (0, 1):
                    kind = int(grid[y_dot, x0 + column])
                    if kind:
                        dots[local, column] = True
                        kinds.add(kind)
            if kinds:
                glyph = braille_cell(dots)
                row.append((glyph, _kind_color(kinds, palette)))
            else:
                row.append((" ", None))
        return row
    y_dot = rows - 1 - screen
    for cell in range(cells):
        kind = int(grid[y_dot, cell])
        if kind:
            row.append(("*", _kind_color({kind}, palette)))
        else:
            row.append((" ", None))
    return row


def _kind_color(kinds: Set[int], palette: Dict[int, str]) -> Optional[str]:
    if 2 in kinds:
        return palette.get(2)
    if 1 in kinds:
        return palette.get(1)
    return None


def _paint(cells: Sequence[_Cell], enabled: bool) -> str:
    if not enabled:
        return "".join(char for char, _color in cells)
    parts: List[str] = []
    index = 0
    count = len(cells)
    while index < count:
        color = cells[index][1]
        end = index + 1
        while end < count and cells[end][1] == color:
            end += 1
        text = "".join(cells[pos][0] for pos in range(index, end))
        if color is not None and text.strip(" "):
            parts.append(f"\x1b[{color}m{text}\x1b[0m")
        else:
            parts.append(text)
        index = end
    return "".join(parts)
