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
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, Callable, TypeVar

_K = TypeVar("_K")

MIN_JDES = 100
MAX_JDES = 1000000


def find_Jdes_binary_search(
    scheduler: Callable[..., dict[str, Any]],
    target_nf: int,
    **args: Any,
) -> int | None:
    """Performs a binary search to find the `Jdes` for a scheduler.

    This utility function iteratively calls a given scheduler to find the
    integer `Jdes` (desired number of frequencies) that results in a plan
    with exactly `target_nf` frequency bins. It is designed to support the
    `force_target_nf` functionality in the `SpectrumAnalyzer`.

    The search is performed within a predefined range defined by `MIN_JDES`
    and `MAX_JDES`.

    Parameters
    ----------
    scheduler : callable
        The scheduler function to be evaluated, e.g., `lpsd_plan` or `ltf_plan`.
    target_nf : int
        The target number of frequencies (`nf`) that the scheduler should generate.
    *args : tuple
        A tuple of the other arguments required by the scheduler, passed in a
        specific, fixed order: `(N, fs, olap, bmin, Lmin, Kdes)`. The function
        internally selects the correct arguments from this tuple based on
        which scheduler is provided.

    Returns
    -------
    int or None
        The integer value of `Jdes` that produces exactly `target_nf`
        frequencies. Returns `None` if the binary search completes without
        finding an exact match.

    Raises
    ------
    ValueError
        If the provided scheduler function does not return a dictionary
        containing the key 'nf'.

    Notes
    -----
    - This function requires an **exact match**. If no integer `Jdes` within
      the search range produces `nf == target_nf`, the function will return `None`.
    - The `*args` parameter has a rigid structure and must contain the scheduler
      parameters in the order `(N, fs, olap, bmin, Lmin, Kdes)`, even if a
      specific scheduler (like `lpsd_plan`) does not use all of them.

    """
    lower = MIN_JDES
    upper = MAX_JDES

    while lower <= upper:
        Jdes = (lower + upper) // 2

        # Build call with candidate Jdes; schedulers validate required keys.
        call_kwargs = dict(args)
        call_kwargs["Jdes"] = int(Jdes)

        output = scheduler(**call_kwargs)

        nf = output.get("nf") if isinstance(output, dict) else None
        if nf is None:
            raise ValueError("Scheduler did not return 'nf' in output.")

        if nf == target_nf:
            return Jdes
        elif nf < target_nf:
            lower = Jdes + 1
        else:
            upper = Jdes - 1

    return None


def kaiser_alpha(psll: float) -> float:
    """Calculates Kaiser window shape parameter (alpha/beta) from PSLL.

    This function provides a polynomial approximation to determine the required
    shape parameter (`alpha`, often denoted as `β`) for a Kaiser window to
    achieve a desired Peak Side-Lobe Level (PSLL). This is useful because
    engineers often specify window performance in terms of sidelobe
    attenuation in decibels, whereas window generation functions require the
    `β` parameter.

    Parameters
    ----------
    psll : float
        The desired Peak Side-Lobe Level in positive decibels (dB). For example,
        a value of 200 corresponds to extremely high sidelobe attenuation.

    Returns
    -------
    float
        The calculated shape parameter `alpha` (or `β`) for use in a Kaiser
        window function like `numpy.kaiser`.

    See Also
    --------
    kaiser_rov : Calculates the recommended overlap from this alpha value.
    numpy.kaiser : The NumPy function that uses this shape parameter.
    """
    a0 = -0.0821377
    a1 = 4.71469
    a2 = -0.493285
    a3 = 0.0889732

    x = psll / 100
    return ((((a3 * x) + a2) * x) + a1) * x + a0


# Limiting first-null half-widths in DFT bins. Hann is the Hanning window.
# Flat-top values follow Heinzel, Rüdiger, and Schilling (2002). FTSRS is
# tabulated as 4.72 bins; the cosine-sum transform null is 4.71886 bins.
_HANN_HALF_WIDTH = 2.0
_FLAT_TOP_HALF_WIDTH = {
    "sft3f": 3.0,
    "sft3m": 3.0,
    "ftni": 3.0,
    "sft4f": 4.0,
    "sft5f": 5.0,
    "sft4m": 4.0,
    "fthp": 4.0,
    "hft70": 4.0,
    "ftsrs": 4.72,
    "ftsr": 4.72,
    "sft5m": 5.0,
    "hft90d": 5.0,
    "hft95": 5.0,
    "hft116d": 6.0,
    "hft144d": 7.0,
    "hft169d": 8.0,
    "hft196d": 9.0,
    "hft223d": 10.0,
    "hft248d": 11.0,
}


def window_half_width(window: Any, psll: float | None = 200) -> float | None:
    """Calculates the limiting first-null half-width of a named window, in bins.

    The half-width is the distance from the peak of the window transform to
    its first null, measured in DFT bins of the segment. A plan row whose
    fractional bin ``b`` is smaller than this width has a main lobe that
    reaches 0 Hz. The scheduler default ``bmin = 1`` is unchanged; this
    value is the window quantity that a first-null diagnostic compares
    with ``b``.

    Parameters
    ----------
    window : str
        Window name. Accepts the analyzer ``win_name`` variants: ``kaiser``,
        ``hann`` or ``hanning``, a ``win_dict`` key, and the lowercased
        form of those keys. ``FTSR`` is accepted as the function name of
        ``FTSRS``. Matching is case-insensitive. A non-string value
        returns ``None``.
    psll : float or None, optional
        Peak side-lobe level in dB for a Kaiser window. Defaults to 200.
        Ignored for every other window, including when the value is
        ``None``. A Kaiser call with ``psll=None`` uses 200.

    Returns
    -------
    float or None
        Half-width in bins. ``None`` when ``window`` is not a supported
        name, including ``custom_win`` and any other custom window.

    Notes
    -----
    Kaiser uses the continuous-window formula
    ``sqrt(1 + (beta / pi)**2)`` with ``beta = pi * kaiser_alpha(psll)``.
    At ``psll = 200``, ``kaiser_alpha`` is about 8.085888, ``beta`` is
    about 25.402566, and the half-width is about 8.147489 bins.

    Hann returns 2. Flat-top names return the Heinzel 2002 first-zero
    figures. FTSRS is tabulated as 4.72 bins.

    These numbers are limiting values of the window transform. Finite
    samples can sit at a slightly different first null. ``numpy.hanning(L)``
    has its first null at ``2 L / (L - 1)`` bins. The analyzer Kaiser
    samples ``numpy.kaiser(L + 1, beta)[:-1]`` approach the formula as
    ``L`` grows. The periodic flat-top samples already place the first
    null on the tabulated bin at moderate ``L``.

    See Also
    --------
    kaiser_alpha : Kaiser shape parameter from the peak side-lobe level.
    """
    if not isinstance(window, str):
        return None
    name = window.strip().lower()
    if name == "kaiser":
        level = 200.0 if psll is None else float(psll)
        alpha = kaiser_alpha(level)
        return math.sqrt(1.0 + alpha * alpha)
    if name in ("hann", "hanning"):
        return _HANN_HALF_WIDTH
    return _FLAT_TOP_HALF_WIDTH.get(name)


def kaiser_rov(alpha: float) -> float:
    """Calculates the recommended fractional overlap for a Kaiser window.

    Based on the window's shape parameter (`alpha` or `β`), this function
    provides an empirically derived recommendation for the fractional overlap
    between segments in a Short-Time Fourier Transform (STFT) or Welch's
    method analysis. Windows with higher sidelobe suppression (larger `alpha`)
    have a wider main lobe and thus require more overlap to avoid scalloping
    loss and ensure signal conservation.

    Parameters
    ----------
    alpha : float
        The shape parameter `alpha` (or `β`) of the Kaiser window, which is
        typically the output from the `kaiser_alpha` function.

    Returns
    -------
    float
        The recommended fractional overlap, as a value between 0.0 and 1.0
        (e.g., 0.5 for 50% overlap).

    See Also
    --------
    kaiser_alpha : The function used to generate the `alpha` parameter.
    """
    a0 = 0.0061076
    a1 = 0.00912223
    a2 = -0.000925946
    a3 = 4.42204e-05
    x = alpha
    return (100 - 1 / (((((a3 * x) + a2) * x) + a1) * x + a0)) / 100


def round_half_up(val: float) -> int:
    """Rounds a number to the nearest integer, with halves rounded up.

    This function implements the "round half up" strategy, which differs from
    Python's built-in `round()` function that uses "round half to even"
    (also known as banker's rounding). This is often the rounding behavior
    expected in traditional contexts.

    Parameters
    ----------
    val : float or int
        The number to be rounded.

    Returns
    -------
    int
        The value rounded to the nearest integer.
    """
    if (float(val) % 1) >= 0.5:
        x = math.ceil(val)
    else:
        x = round(val)
    return x


def chunker(iter: Sequence[Any], chunk_size: int) -> list[Any]:
    """Splits an iterable into smaller lists of a fixed size.

    This function takes a sequence (like a list or tuple) and divides it
    into a list of sub-lists, where each sub-list has a maximum length of
    `chunk_size`. The final chunk may be smaller if the total number of
    elements is not evenly divisible by `chunk_size`.

    Parameters
    ----------
    iter : Iterable
        The iterable (e.g., a list or tuple) to be chunked.
    chunk_size : int
        The desired maximum size of each chunk.

    Returns
    -------
    list of lists
        A list containing the smaller chunked lists.

    Raises
    ------
    ValueError
        If `chunk_size` is less than 1.
    """
    chunks = []
    if chunk_size < 1:
        raise ValueError("Chunk size must be greater than 0.")
    for i in range(0, len(iter), chunk_size):
        chunks.append(iter[i : (i + chunk_size)])
    return chunks


def is_function_in_dict(
    function_to_check: Callable[..., Any],
    function_dict: dict[_K, Callable[..., Any]],
) -> bool:
    """Checks if a function object exists as a value in a dictionary.

    This is useful for verifying if a provided callable is one of a set of
    pre-defined, named functions.

    Parameters
    ----------
    function_to_check : callable
        Callable to look for.
    function_dict : dict
        Mapping whose values are callables.

    Returns
    -------
    bool
        True when ``function_to_check`` is one of the values.
    """
    return function_to_check in function_dict.values()


def get_key_for_function(
    function_to_check: Callable[..., Any],
    function_dict: dict[_K, Callable[..., Any]],
) -> _K | None:
    """Performs a reverse lookup to find the key for a given function value.

    Iterates through a dictionary to find which key corresponds to the given
    function object. This is useful for retrieving the string name of a
    callable from a mapping.

    Parameters
    ----------
    function_to_check : callable
        Callable to look for.
    function_dict : dict
        Mapping whose values are callables.

    Returns
    -------
    key or None
        The first key whose value is ``function_to_check``, or None.
    """
    for key, func in function_dict.items():
        if func == function_to_check:
            return key
    return None  # Return None if the function is not found
