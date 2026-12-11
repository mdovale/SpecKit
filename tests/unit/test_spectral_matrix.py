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
"""Rank-1 identity of three copies of one series."""

from __future__ import annotations

import numpy as np
import pytest

from speckit.analysis import compute_spectrum


def _assert_hermitian_and_floor(matrix: np.ndarray, counts: np.ndarray) -> None:
    """Hermitian to a few ulps, and the eigenvalue floor from the note."""
    eps = float(np.finfo(np.float64).eps)
    n_chan = int(matrix.shape[1])
    for index in range(int(matrix.shape[0])):
        block = matrix[index]
        scale = float(np.max(np.abs(block)))
        gap = float(np.max(np.abs(block - block.conj().T)))
        count = int(counts[index])
        assert gap <= n_chan * count * eps * max(scale, 1.0)
        values = np.linalg.eigvalsh(block)
        trace = float(np.real(np.trace(block)))
        assert values[0] >= -n_chan * count * eps * trace


def test_identical_channels_are_rank_one():
    """Three copies of one series, order ``-1``.

    Every entry equals the diagonal at a relative tolerance of ``1e-12``.
    The largest eigenvalue is ``3`` times that diagonal. The other two
    are at most ``1e-8`` of the largest. A tolerance of ``1e-2`` is not
    this check.
    """
    series = np.random.default_rng(20261025).standard_normal(4096)
    result = compute_spectrum(
        np.vstack([series, series, series]),
        200.0,
        Jdes=64,
        Kdes=20,
        order=-1,
    )
    matrix = result.spectral_matrix
    assert matrix is not None
    assert matrix.shape == (result.nf, 3, 3)
    diagonal = matrix[:, 0, 0]
    for row in range(3):
        for column in range(3):
            assert matrix[:, row, column] == pytest.approx(diagonal, rel=1e-12)
    for index in range(int(matrix.shape[0])):
        values = np.linalg.eigvalsh(matrix[index])
        assert values[-1] == pytest.approx(
            3.0 * float(np.real(diagonal[index])), rel=1e-12
        )
        assert abs(values[0]) <= 1e-8 * values[-1]
        assert abs(values[1]) <= 1e-8 * values[-1]
    _assert_hermitian_and_floor(matrix, result.K)


def test_time_major_layout_is_rejected():
    """More than two channels are ``(n_chan, n_time)`` only."""
    series = np.random.default_rng(0).standard_normal((128, 4))
    with pytest.raises(ValueError, match=r"n_chan, n_time"):
        compute_spectrum(series, 64.0, Jdes=8, Kdes=4, order=-1)
