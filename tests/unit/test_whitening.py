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
"""Closed form of the Hermitian inverse square root, and the singular refusal."""

from __future__ import annotations

import numpy as np
import pytest

from speckit.analysis import compute_spectrum
from speckit.matrix import whitening_matrix
from tests.integration.test_estimator_contract import _locked_series

_FS = 200.0
_JDES = 64
_KDES = 20


def _identity_error(whitener: np.ndarray, gram: np.ndarray) -> float:
    eye = np.eye(gram.shape[0], dtype=np.complex128)
    return float(np.max(np.abs(whitener @ gram @ whitener - eye)))


def test_closed_form_two_by_two():
    """``G = [[2, 1], [1, 2]]`` with ``K = 2``.

    The eigenvalues are 3 and 1. ``W`` matches the closed form at a
    relative tolerance of ``1e-12``, and ``W @ G @ W`` is the identity
    to the same absolute tolerance.
    """
    gram = np.array([[2.0, 1.0], [1.0, 2.0]], dtype=np.complex128)
    root3 = np.sqrt(3.0)
    a = (1.0 + 1.0 / root3) / 2.0
    b = (1.0 / root3 - 1.0) / 2.0
    expected = np.array([[a, b], [b, a]], dtype=np.complex128)
    got = whitening_matrix(gram[None], np.array([2]))[0]
    assert got == pytest.approx(expected, rel=1e-12)
    assert _identity_error(got, gram) <= 1e-12


def test_diagonal_scales_by_the_reciprocal_square_root():
    """``G = diag(4, 1, 0.25)`` with ``K = 3`` gives ``diag(0.5, 1, 2)``."""
    gram = np.diag([4.0, 1.0, 0.25]).astype(np.complex128)
    got = whitening_matrix(gram[None], np.array([3]))[0]
    assert got == pytest.approx(np.diag([0.5, 1.0, 2.0]), rel=1e-12)


def test_channel_swap_swaps_the_whitener():
    """Swapping channels 0 and 1 of the closed form swaps ``W`` the same way."""
    gram = np.array([[2.0, 1.0], [1.0, 2.0]], dtype=np.complex128)
    swap = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    original = whitening_matrix(gram[None], np.array([2]))[0]
    swapped = whitening_matrix((swap @ gram @ swap.T)[None], np.array([2]))[0]
    assert swapped == pytest.approx(swap @ original @ swap.T, rel=1e-12)


def test_rows_with_too_few_segments_are_nan():
    """``K < n_chan`` cannot be whitened to the identity, so those rows are NaN."""
    gram = np.eye(3, dtype=np.complex128)
    got = whitening_matrix(np.stack([gram, gram, gram]), np.array([1, 2, 3]))
    assert np.all(np.isnan(got[0])) and np.all(np.isnan(got[1]))
    assert got[2] == pytest.approx(np.eye(3), rel=1e-12)
    assert _identity_error(got[2], gram) <= 1e-12


def test_identical_channels_are_refused():
    """The lock channel stacked three times, order ``-1``.

    Rows 0 and 1 have ``K < 3``. The first row with ``K >= 3`` has a zero
    eigenvalue, so the call raises. No pseudoinverse is used.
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
        whitening_matrix(result.spectral_matrix, result.K)


def test_bad_shapes_are_rejected():
    block = np.eye(2, dtype=np.complex128)[None]
    with pytest.raises(ValueError, match=r"n_chan >= 1"):
        whitening_matrix(np.ones((4, 2)), np.array([3, 3, 3, 3]))
    with pytest.raises(ValueError, match=r"counts must have shape"):
        whitening_matrix(block, np.array([3, 3]))
    with pytest.raises(ValueError, match=r"at least 1"):
        whitening_matrix(block, np.array([0]))
    with pytest.raises(ValueError, match=r"trace"):
        whitening_matrix(np.zeros((1, 2, 2)), np.array([3]))
