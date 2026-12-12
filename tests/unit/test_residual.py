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
"""Two-channel residual against ``GyyRx``, and the singular refusal."""

from __future__ import annotations

import inspect

import numpy as np
import pytest

import speckit
import speckit.matrix
from speckit.analysis import compute_spectrum
from speckit.matrix import residual_spectrum
from tests.integration.test_estimator_contract import _locked_series

_FS = 200.0
_JDES = 64
_KDES = 20
_EPS = float(np.finfo(np.float64).eps)


def test_two_channels_match_gyyrx():
    """The lock pair, orders ``-1``, ``0``, ``1``, and ``2``.

    Both formulas subtract nearly equal numbers where ``1 - coh`` is
    small, so the check is ``|residual - GyyRx| <= 24 * eps * Gyy`` on
    every row with ``K > 1``. ``24`` counts the roundings in the two
    formulas. Where ``GyyRx`` is 0 the residual is 0. The one-segment
    row is NaN.
    """
    _channel, pair = _locked_series()
    for order in (-1, 0, 1, 2):
        result = compute_spectrum(pair, _FS, Jdes=_JDES, Kdes=_KDES, order=order)
        counts = np.asarray(result.K)
        residual = residual_spectrum(result.spectral_matrix, counts)
        gyy = np.asarray(result.Gyy)
        gyyrx = np.asarray(result.GyyRx)
        rows = counts > 1
        assert np.all(np.isnan(residual[~rows]))
        assert np.all(np.isfinite(residual[rows]))
        gap = np.abs(residual[rows] - gyyrx[rows])
        assert np.all(gap <= 24.0 * _EPS * gyy[rows])
        zero = rows & (gyyrx == 0.0)
        assert np.all(residual[zero] == 0.0)
        print(
            f"order {order} max |residual - GyyRx| / (eps Gyy) "
            f"{np.max(gap / (_EPS * gyy[rows])):.3f}"
        )


def test_identical_inputs_are_refused():
    """The lock channel stacked three times, order ``-1``.

    Two copies are the inputs and the third is the output. The first row
    with ``K > 2`` has ``lambda_min / trace = 0.0``, below ``sqrt(eps)``,
    so the call raises. No pseudoinverse is used.
    """
    channel, _pair = _locked_series()
    result = compute_spectrum(
        np.vstack([channel, channel, channel]),
        _FS,
        Jdes=_JDES,
        Kdes=_KDES,
        order=-1,
    )
    with pytest.raises(ValueError, match=r"singular"):
        residual_spectrum(result.spectral_matrix, result.K)


def test_hand_matrix_is_the_schur_complement():
    """A fixed positive-definite 3x3 block, ``K = 5``.

    The residual is ``d - conj(c) @ inv(A) @ c`` for the 2x2 input block.
    """
    a = np.array([[2.0, 0.5 + 0.25j], [0.5 - 0.25j, 1.0]])
    c = np.array([0.3 - 0.1j, 0.2 + 0.4j])
    d = 1.5
    block = np.empty((3, 3), dtype=np.complex128)
    block[:2, :2] = a
    block[:2, 2] = c
    block[2, :2] = np.conj(c)
    block[2, 2] = d
    expected = d - np.real(np.conj(c) @ np.linalg.inv(a) @ c)
    got = residual_spectrum(block[None], np.array([5]))
    assert got[0] == pytest.approx(expected, rel=1e-14)


def test_rows_without_spare_segments_are_nan():
    """``K <= q`` leaves no residual, so those rows are NaN."""
    block = np.eye(3, dtype=np.complex128)
    got = residual_spectrum(np.stack([block, block, block]), np.array([1, 2, 3]))
    assert np.isnan(got[0]) and np.isnan(got[1])
    assert got[2] == pytest.approx(1.0, rel=1e-15)


def test_bad_shapes_are_rejected():
    block = np.eye(2, dtype=np.complex128)[None]
    with pytest.raises(ValueError, match=r"n_chan >= 2"):
        residual_spectrum(np.ones((4, 1, 1)), np.array([3, 3, 3, 3]))
    with pytest.raises(ValueError, match=r"counts must have shape"):
        residual_spectrum(block, np.array([3, 3]))
    with pytest.raises(ValueError, match=r"at least 1"):
        residual_spectrum(block, np.array([0]))
    with pytest.raises(ValueError, match=r"trace"):
        residual_spectrum(np.zeros((1, 2, 2)), np.array([3]))


def test_residual_is_a_point_estimate_with_no_interval():
    """The package reports the residual and no interval for it.

    The 60-seed coverages in ``tests/integration/test_residual_interval.py``
    reject the ``nu`` interval at ``K = 3`` and separate no other rule, so
    no ``residual_interval`` exists in ``speckit`` or ``speckit.matrix``.
    ``residual_spectrum`` stays exported and returns one array.
    """
    assert "residual_spectrum" in speckit.__all__
    assert speckit.residual_spectrum is residual_spectrum
    assert "residual_interval" not in speckit.__all__
    assert not hasattr(speckit, "residual_interval")
    assert not hasattr(speckit.matrix, "residual_interval")
    functions = dict(inspect.getmembers(speckit.matrix, inspect.isfunction))
    assert "residual_interval" not in functions
    assert not any("interval" in name for name in functions)
    block = np.eye(3, dtype=np.complex128)
    got = residual_spectrum(np.stack([block, block]), np.array([5, 5]))
    assert isinstance(got, np.ndarray)
    assert got.shape == (2,)
