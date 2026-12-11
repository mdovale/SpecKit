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
"""Exact linear dependence, and the residual against the MISO solver."""

from __future__ import annotations

import numpy as np

import speckit
from speckit.analysis import compute_spectrum
from speckit.matrix import residual_spectrum
from speckit.systems import MISO_numeric_optimal_spectral_analysis

_FS = 200.0
_JDES = 64
_KDES = 20


def _inputs():
    rng = np.random.default_rng(20261211)
    x = rng.standard_normal(4096)
    y = rng.standard_normal(4096)
    return rng, x, y


def test_exact_dependence_leaves_roundoff():
    """``output = 0.5 * x + 0.25 * y``, order ``-1``.

    On rows with ``K > 2`` and an output auto-spectrum above ``1e-30``,
    the residual is at most ``1e-12`` times that auto-spectrum. Rows with
    ``K <= 2`` are NaN.
    """
    _rng, x, y = _inputs()
    result = compute_spectrum(
        np.vstack([x, y, 0.5 * x + 0.25 * y]),
        _FS,
        Jdes=_JDES,
        Kdes=_KDES,
        order=-1,
    )
    counts = np.asarray(result.K)
    residual = residual_spectrum(result.spectral_matrix, counts)
    auto = np.real(result.spectral_matrix[:, 2, 2])
    rows = counts > 2
    assert np.all(np.isnan(residual[~rows]))
    mask = rows & (auto > 1e-30)
    assert np.all(residual[mask] <= 1e-12 * auto[mask])
    print(
        f"exact dependence max residual / auto {np.max(residual[mask] / auto[mask]):.3e}"
    )


def test_well_conditioned_matches_miso():
    """``output = 0.5 * x + 0.25 * y + noise``, order ``-1``.

    The MISO solver returns an ASD. Its square is the residual it
    computed from separate pair calls. On rows where this residual is
    finite and the squared ASD exceeds ``1e-30``, the maximum relative
    difference is printed and must be at most ``1e-6``.
    """
    rng, x, y = _inputs()
    noise = rng.standard_normal(4096)
    output = 0.5 * x + 0.25 * y + noise
    keywords = {"Jdes": _JDES, "Kdes": _KDES, "order": -1}
    result = compute_spectrum(np.vstack([x, y, output]), _FS, **keywords)
    residual = residual_spectrum(result.spectral_matrix, result.K)
    freqs, asd = MISO_numeric_optimal_spectral_analysis([x, y], output, _FS, **keywords)
    assert np.array_equal(freqs, result.f)
    squared = asd**2
    mask = np.isfinite(residual) & (squared > 1e-30)
    assert int(np.count_nonzero(mask)) == int(
        np.count_nonzero(np.asarray(result.K) > 2)
    )
    difference = float(np.max(np.abs(residual[mask] - squared[mask]) / squared[mask]))
    print(f"inputs 2, MISO max relative difference {difference:.3e}")
    assert difference <= 1e-6


def test_package_exports_the_residual():
    assert speckit.residual_spectrum is residual_spectrum
