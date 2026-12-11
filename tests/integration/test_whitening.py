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
"""Three independent channels, whitened to the identity."""

from __future__ import annotations

import numpy as np

import speckit
from speckit.analysis import compute_spectrum
from speckit.matrix import whitening_matrix

_FS = 200.0
_JDES = 64
_KDES = 20


def test_independent_channels_whiten_to_the_identity():
    """Three standard-normal draws, order ``-1``.

    Rows with ``K < 3`` are NaN. On every later row the largest absolute
    entry of ``W @ G @ W - I`` is printed and must be at most ``1e-8``.
    """
    rng = np.random.default_rng(20261211)
    data = rng.standard_normal((3, 4096))
    result = compute_spectrum(data, _FS, Jdes=_JDES, Kdes=_KDES, order=-1)
    counts = np.asarray(result.K)
    whitener = whitening_matrix(result.spectral_matrix, counts)
    short = counts < 3
    assert np.all(np.isnan(whitener[short]))
    eye = np.eye(3, dtype=np.complex128)
    largest = 0.0
    for index in np.flatnonzero(~short):
        gram = result.spectral_matrix[index]
        error = whitener[index] @ gram @ whitener[index] - eye
        largest = max(largest, float(np.max(np.abs(error))))
    print(f"largest |W @ G @ W - I| {largest:.3e}")
    assert largest <= 1e-8


def test_package_exports_the_whitener():
    assert speckit.whitening_matrix is whitening_matrix
