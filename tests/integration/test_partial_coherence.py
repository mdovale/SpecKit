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
"""Raw inverse versus QLP partial coherence, and the singular refusal."""

from __future__ import annotations

import numpy as np
import pytest

import speckit
from speckit.analysis import compute_spectrum
from speckit.matrix import partial_coherence
from tests.integration.test_estimator_contract import _locked_series

_FS = 200.0
_JDES = 64
_KDES = 20


def _off_mean(gamma: np.ndarray) -> float:
    mask = ~np.eye(gamma.shape[0], dtype=bool)
    return float(np.mean(gamma[mask]))


def _raw_partial(block: np.ndarray) -> np.ndarray:
    precision = np.linalg.inv(block)
    diag = np.real(np.diag(precision))
    size = int(block.shape[0])
    gamma = np.eye(size, dtype=np.float64)
    for row in range(size):
        for col in range(row + 1, size):
            value = float(abs(precision[row, col]) ** 2 / (diag[row] * diag[col]))
            gamma[row, col] = value
            gamma[col, row] = value
    return gamma


def test_raw_inverse_matches_ordinary_coherence():
    """The lock pair, order ``-1``.

    On rows with ``K > 2`` the partial coherence of ``inv(G)`` matches
    ``coh``. This check does not call QLP.
    """
    _channel, pair = _locked_series()
    result = compute_spectrum(pair, _FS, Jdes=_JDES, Kdes=_KDES, order=-1)
    counts = np.asarray(result.K)
    rows = counts > 2
    gaps = []
    for index in np.flatnonzero(rows):
        gamma = _raw_partial(result.spectral_matrix[index])
        gaps.append(abs(float(gamma[0, 1]) - float(result.coh[index])))
    assert max(gaps) <= 1e-12


def test_three_copies_are_refused():
    """The lock channel stacked three times, order ``-1``.

    The first row with ``K > 4`` is singular, so the call raises. No
    pseudoinverse is used.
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
        partial_coherence(result.spectral_matrix, result.K)


def test_independent_channels_shrink_partial_coherence():
    """Three standard-normal draws, order ``-1``.

    Rows with ``K <= 4`` are NaN. The mean off-diagonal QLP partial
    coherence is strictly below the mean from ``inv(G)``.
    """
    rng = np.random.default_rng(20261211)
    data = rng.standard_normal((3, 4096))
    result = compute_spectrum(data, _FS, Jdes=_JDES, Kdes=_KDES, order=-1)
    counts = np.asarray(result.K)
    gamma, _alpha, _beta = partial_coherence(result.spectral_matrix, counts)
    short = counts <= 4
    assert np.all(np.isnan(gamma[short]))
    later = np.flatnonzero(~short)
    qlp = np.mean([_off_mean(gamma[index]) for index in later])
    raw = np.mean(
        [_off_mean(_raw_partial(result.spectral_matrix[index])) for index in later]
    )
    print(f"mean QLP partial coherence {qlp:.6g}")
    print(f"mean raw partial coherence {raw:.6g}")
    assert qlp < raw


def test_package_exports_partial_coherence():
    assert speckit.partial_coherence is partial_coherence
