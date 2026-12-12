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
"""Scaled identity and the rank-1 Hilbert-Schmidt shrinkage."""

from __future__ import annotations

import numpy as np
import pytest

from speckit.matrix import shrunk_matrix


def test_scaled_identity_is_unchanged():
    """``S = 4 I`` with ``K = 3`` and two channels has ``rho = 1``."""
    gram = 4.0 * np.eye(2, dtype=np.complex128)
    shrunk, rho = shrunk_matrix(gram[None], np.array([3]))
    assert abs(float(rho[0]) - 1.0) <= 1e-12
    assert np.max(np.abs(shrunk[0] - gram)) <= 1e-12


@pytest.mark.parametrize("p", [2, 3, 5, 7])
@pytest.mark.parametrize("c", [0.1, 0.3, 0.7, 1.0 / 3.0, 2.2, 1e-7, 123.456])
def test_every_scaled_identity_has_unit_intensity(c, p):
    """``c I`` at ``K = 1000`` returns ``rho = 1`` and ``S_star = S``.

    Before the ``excess`` clamp, 7 of these 28 blocks raised because the
    old denominator rounded a few ulps below 1.
    """
    gram = c * np.eye(p, dtype=np.complex128)
    shrunk, rho = shrunk_matrix(gram[None], np.array([1000]))
    assert abs(float(rho[0]) - 1.0) <= 1e-12
    assert np.max(np.abs(shrunk[0] - gram)) <= 1e-12 * c


def test_non_hermitian_block_is_rejected():
    """A block with ``p * t2 < t1**2`` far beyond rounding raises."""
    gram = np.array([[1.0, 1.0], [-1.0, 1.0]], dtype=np.complex128)
    with pytest.raises(ValueError, match=r"not Hermitian"):
        shrunk_matrix(gram[None], np.array([10]))


def test_rank_one_matches_the_closed_form():
    """``[[2, 2], [2, 2]]`` with ``K = 2`` shrinks to ``[[2, 1], [1, 2]]``."""
    gram = np.full((2, 2), 2.0, dtype=np.complex128)
    expected = np.array([[2.0, 1.0], [1.0, 2.0]], dtype=np.complex128)
    shrunk, rho = shrunk_matrix(gram[None], np.array([2]))
    assert abs(float(rho[0]) - 0.5) <= 1e-12
    assert shrunk[0] == pytest.approx(expected, rel=1e-12)


def test_channel_swap_swaps_the_shrunk_matrix():
    """Swapping channels of the rank-1 matrix swaps ``S_star`` the same way."""
    gram = np.full((2, 2), 2.0, dtype=np.complex128)
    swap = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    original, _rho = shrunk_matrix(gram[None], np.array([2]))
    swapped, _rho_swapped = shrunk_matrix((swap @ gram @ swap.T)[None], np.array([2]))
    assert swapped[0] == pytest.approx(swap @ original[0] @ swap.T, rel=1e-12)


def test_rows_with_too_few_segments_are_nan():
    """``K < n_chan`` stays NaN, including ``rho``."""
    gram = np.eye(3, dtype=np.complex128)
    shrunk, rho = shrunk_matrix(np.stack([gram, gram, gram]), np.array([1, 2, 3]))
    assert np.all(np.isnan(shrunk[0])) and np.all(np.isnan(shrunk[1]))
    assert np.isnan(rho[0]) and np.isnan(rho[1])
    assert shrunk[2] == pytest.approx(gram, rel=1e-12)
    assert abs(float(rho[2]) - 1.0) <= 1e-12


def test_nonpositive_trace_is_rejected():
    with pytest.raises(ValueError, match=r"trace"):
        shrunk_matrix(np.zeros((1, 2, 2)), np.array([3]))
