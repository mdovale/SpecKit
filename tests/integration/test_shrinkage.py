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
"""Three copies become whitening-acceptable, and off-diagonals shrink."""

from __future__ import annotations

import numpy as np
import pytest

import speckit
from speckit.analysis import compute_spectrum
from speckit.matrix import shrunk_matrix, whitening_matrix
from tests.integration.test_estimator_contract import _locked_series

_FS = 200.0
_JDES = 64
_KDES = 20
_CUTOFF = float(np.sqrt(np.finfo(np.float64).eps))


def _eigen_ratio(block: np.ndarray) -> float:
    trace = float(np.real(np.trace(block)))
    return float(np.linalg.eigvalsh(block)[0]) / trace


def _off_norm(block: np.ndarray) -> float:
    mask = ~np.eye(block.shape[0], dtype=bool)
    return float(np.linalg.norm(block[mask]))


def test_three_copies_become_acceptable():
    """The lock channel stacked three times, order ``-1``.

    ``whitening_matrix`` raises on the raw matrix. On the first row with
    ``K >= 3`` the shrunk block passes the same cutoff, and whitening the
    shrunk matrix does not raise.
    """
    channel, _pair = _locked_series()
    result = compute_spectrum(
        np.vstack([channel, channel, channel]),
        _FS,
        Jdes=_JDES,
        Kdes=_KDES,
        order=-1,
    )
    counts = np.asarray(result.K)
    raw = result.spectral_matrix
    with pytest.raises(ValueError, match=r"singular"):
        whitening_matrix(raw, counts)
    shrunk, rho = shrunk_matrix(raw, counts)
    whitening_matrix(shrunk, counts)
    row = int(np.flatnonzero(counts >= 3)[0])
    ratio = _eigen_ratio(shrunk[row])
    print(f"row {row} rho={float(rho[row]):.6g} lambda_min/trace={ratio:.6g}")
    print(f"raw lambda_min/trace={_eigen_ratio(raw[row]):.6g}")
    assert ratio >= _CUTOFF


def test_independent_channels_shrink_off_diagonals():
    """Three standard-normal draws, order ``-1``.

    Rows with ``K < 3`` are NaN. On later rows with an off-diagonal norm
    above ``1e-30``, the largest ratio of shrunk to raw off-diagonal
    Frobenius norms is strictly less than 1.
    """
    rng = np.random.default_rng(20261211)
    data = rng.standard_normal((3, 4096))
    result = compute_spectrum(data, _FS, Jdes=_JDES, Kdes=_KDES, order=-1)
    counts = np.asarray(result.K)
    shrunk, rho = shrunk_matrix(result.spectral_matrix, counts)
    short = counts < 3
    assert np.all(np.isnan(shrunk[short]))
    assert np.all(np.isnan(rho[short]))
    largest = 0.0
    for index in np.flatnonzero(~short):
        raw_norm = _off_norm(result.spectral_matrix[index])
        if raw_norm <= 1e-30:
            continue
        ratio = _off_norm(shrunk[index]) / raw_norm
        largest = max(largest, ratio)
        assert ratio == pytest.approx(1.0 - float(rho[index]), rel=1e-12)
    print(f"largest off-diagonal ratio {largest:.6g}")
    assert largest < 1.0


def test_package_exports_the_shrinkage():
    assert speckit.shrunk_matrix is shrunk_matrix
