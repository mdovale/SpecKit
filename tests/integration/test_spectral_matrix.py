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
"""Lock hashes, and the third channel against segment coefficients.

The reference at each frequency is ``segment_coefficients`` on the
starts the matrix call stored. Separate pair calls are not the reference.
"""

from __future__ import annotations

import numpy as np
import pytest
from numpy import kaiser as np_kaiser

import speckit
from speckit.analysis import compute_spectrum
from speckit.core import _NUMBA_ENABLED, segment_coefficients
from speckit.matrix import spectral_matrix
from speckit.utils import kaiser_alpha
from tests.integration.test_estimator_contract import (
    _GXX_SHA,
    _GXY_SHA,
    _locked_series,
    _sha,
)
from tests.unit.test_spectral_matrix import _assert_hermitian_and_floor

_FS = 200.0
_JDES = 64
_KDES = 20
_NU_NOW = "34996ae510a9f291" if _NUMBA_ENABLED else "5005a59bc1fe627a"


def _third_channel(length: int) -> np.ndarray:
    return np.random.default_rng(20261211).standard_normal(length)


def _kaiser(length: int) -> np.ndarray:
    """Default Kaiser window, ``psll = 200``, including the dropped sample."""
    alpha = kaiser_alpha(200.0)
    return np.ascontiguousarray(
        np_kaiser(length + 1, alpha * np.pi)[:-1], dtype=np.float64
    )


@pytest.mark.lock
def test_lock_hashes_match_the_pair_slice():
    """Orders ``-1``, ``0``, ``1``, and ``2`` on the 1.0.3 lock series.

    The 1-channel diagonal hashes as ``Gxx``. The 2-channel entry
    ``(0, 1)`` hashes as ``Gxy``. The plan still has 47 frequencies.
    ``nu`` follows the active kernel backend.
    """
    channel, pair = _locked_series()
    for order, gxx_sha in _GXX_SHA.items():
        auto = compute_spectrum(channel, _FS, Jdes=_JDES, Kdes=_KDES, order=order)
        cross = compute_spectrum(pair, _FS, Jdes=_JDES, Kdes=_KDES, order=order)
        assert auto.nf == 47
        assert cross.nf == 47
        diagonal = np.real(auto.spectral_matrix[:, 0, 0])
        assert _sha(diagonal) == gxx_sha
        assert np.array_equal(diagonal, auto.Gxx)
        assert auto.G is not None and np.array_equal(auto.G, auto.Gxx)
        off = np.ascontiguousarray(cross.spectral_matrix[:, 0, 1])
        assert _sha(off.view(np.float64)) == _GXY_SHA[order]
        assert np.array_equal(off, cross.Gxy)
        assert cross.G is None
        assert _sha(auto.nu) == _NU_NOW
        _assert_hermitian_and_floor(cross.spectral_matrix, cross.K)


def test_third_channel_matches_the_outer_product():
    """Channel 2 is an independent draw. Orders ``-1`` and ``0``.

    Entries whose modulus exceeds ``1e-30`` agree with the one-sided
    mean of ``z z.H`` at a relative tolerance of ``1e-12``.
    """
    channel, pair = _locked_series()
    third = _third_channel(channel.size)
    data = np.vstack([channel, pair[1], third])
    for order in (-1, 0):
        result = compute_spectrum(data, _FS, Jdes=_JDES, Kdes=_KDES, order=order)
        matrix = result.spectral_matrix
        assert matrix.shape[1:] == (3, 3)
        for index in range(int(result.nf)):
            length = int(result.L[index])
            window = _kaiser(length)
            s2 = float(np.sum(window * window))
            assert s2 == float(result.S2[index])
            starts = np.asarray(result.D[index], dtype=np.int64)
            omega = 2.0 * np.pi * float(result.f[index]) / _FS
            columns = np.empty((int(starts.size), 3), dtype=np.complex128)
            for channel_index in range(3):
                coef, _ = segment_coefficients(
                    data[channel_index],
                    None,
                    starts,
                    length,
                    window,
                    omega,
                    order,
                )
                columns[:, channel_index] = coef
            products = columns[:, :, None] * np.conj(columns[:, None, :])
            reference = np.mean(products, axis=0) * (2.0 / (_FS * s2))
            got = matrix[index]
            mask = np.abs(reference) > 1e-30
            assert got[mask] == pytest.approx(reference[mask], rel=1e-12)
        _assert_hermitian_and_floor(matrix, result.K)


def test_package_exports_the_matrix():
    """``compute_spectrum`` accepts three channels, and ``G`` stays put."""
    assert speckit.spectral_matrix is spectral_matrix
    assert speckit.compute_spectrum.__module__ == "speckit.analysis"
    channel, _pair = _locked_series()
    result = compute_spectrum(
        np.vstack([channel, channel, channel]),
        _FS,
        Jdes=_JDES,
        Kdes=_KDES,
        order=-1,
    )
    assert result.spectral_matrix.shape == (result.nf, 3, 3)
