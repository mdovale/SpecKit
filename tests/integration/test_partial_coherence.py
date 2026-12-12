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

import json
from pathlib import Path

import numpy as np
import pytest

import speckit
from speckit.analysis import SpectrumAnalyzer, compute_spectrum
from speckit.matrix import partial_coherence
from tests.integration.test_estimator_contract import _locked_series

_FS = 200.0
_JDES = 64
_KDES = 20
_NOTEBOOK = (
    Path(__file__).resolve().parents[2] / "notebooks" / "1.16_partial-coherence.ipynb"
)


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


def _gamma_of(precision: np.ndarray) -> np.ndarray:
    diag = np.einsum("...aa->...a", precision).real
    return np.abs(precision) ** 2 / (diag[..., :, None] * diag[..., None, :])


# QLP wins (True) or loses (False) against the raw inverse on the squared
# error summed over channel pairs. Keys are (channels, mixing c, K). The
# true partial coherence of the coupled pair is c**2: 0, 0.09, and 0.64.
_QLP_WINS = {
    (3, 0.0, 10): True,
    (3, 0.0, 20): True,
    (3, 0.0, 50): True,
    (3, 0.3, 10): True,
    (3, 0.3, 20): True,
    (3, 0.3, 50): True,
    (3, 0.8, 10): False,
    (3, 0.8, 20): False,
    (3, 0.8, 50): False,
    (10, 0.0, 12): True,
    (10, 0.0, 16): True,
    (10, 0.0, 40): True,
    (10, 0.3, 12): True,
    (10, 0.3, 16): True,
    (10, 0.3, 40): True,
    (10, 0.8, 12): True,
    (10, 0.8, 16): True,
    (10, 0.8, 40): False,
}


def test_qlp_against_the_raw_inverse_on_a_coupled_pair():
    """Complex Gaussian blocks, 4000 trials per cell, seed 1.

    Channel 1 is ``c`` times channel 0 plus ``sqrt(1 - c**2)`` of its own
    noise. The other channels are independent. QLP minimizes a loss on
    the precision, not on the partial coherence, so it shrinks every
    value toward 0. It wins at true 0 and 0.09, and at 10 channels with
    ``K = 12`` or ``16``. It loses at true 0.64 with 3 channels at every
    ``K``, and with 10 channels at ``K = 40``. Those losses are asserted
    as losses.
    """
    rng = np.random.default_rng(1)
    trials = 4000
    outcome = {}
    for p, counts in ((3, (10, 20, 50)), (10, (12, 16, 40))):
        upper = np.triu_indices(p, 1)
        for c in (0.0, 0.3, 0.8):
            mixing = np.eye(p)
            mixing[1, 0], mixing[1, 1] = c, np.sqrt(1.0 - c * c)
            true = _gamma_of(np.linalg.inv(mixing @ mixing.T))[upper]
            for count in counts:
                z = rng.standard_normal((trials, count, p))
                z = z + 1j * rng.standard_normal((trials, count, p))
                z = z / np.sqrt(2.0) @ mixing.T
                blocks = np.einsum("nka,nkb->nab", z, z.conj()) / count
                qlp, _alpha, _beta = partial_coherence(blocks, np.full(trials, count))
                raw = _gamma_of(np.linalg.inv(blocks))
                qlp_off = qlp[:, upper[0], upper[1]]
                assert np.all((qlp_off >= 0.0) & (qlp_off <= 1.0))
                e_qlp = float(np.mean(np.sum((qlp_off - true) ** 2, axis=1)))
                e_raw = float(
                    np.mean(np.sum((raw[:, upper[0], upper[1]] - true) ** 2, axis=1))
                )
                print(f"p={p} c={c} K={count} raw {e_raw:.4g} QLP {e_qlp:.4g}")
                outcome[(p, c, count)] = e_qlp < e_raw
    assert outcome == _QLP_WINS


def test_counts_are_the_overlapped_segment_counts():
    """The count a SpecKit plan passes in is ``result.K``, not ``nu / 2``.

    The series is the one in ``notebooks/1.16_partial-coherence.ipynb``:
    three independent standard-normal channels, seed 20261211,
    ``N = 4096``, ``fs = 200``, ``Jdes = 64``, ``Kdes = 20``, ``order=-1``,
    and the default Kaiser window, overlap 0.7658. ``result.K`` equals the
    number of starts on each plan row. That count includes overlapped
    segments. The paper's ``K`` counts independent replicates, which an
    overlapped row is not. On every overlapped row ``nu / 2`` is a
    different, smaller number, for example ``(K, nu / 2)`` is
    ``(3, 2.8153)``, ``(17, 15.3243)``, and ``(511, 458.0488)`` on rows 2,
    12, and 40. The notebook passes ``result.K``. A failure here means a
    caller switched to another count. Do not adopt ``nu / 2`` to fix it.
    """
    rng = np.random.default_rng(20261211)
    data = rng.standard_normal((3, 4096))
    result = compute_spectrum(data, _FS, Jdes=_JDES, Kdes=_KDES, order=-1)
    plan = SpectrumAnalyzer(data, _FS, Jdes=_JDES, Kdes=_KDES, order=-1).plan()
    counts = np.asarray(result.K)
    starts = [np.sort(np.asarray(row, dtype=np.int64)) for row in plan["D"]]
    assert np.array_equal(counts, result.K)
    assert np.array_equal(counts, plan["K"])
    assert np.array_equal(counts, [row.size for row in starts])

    lengths = np.asarray(plan["L"], dtype=np.int64)
    overlapped = np.array(
        [
            row.size > 1 and int(np.min(np.diff(row))) < int(length)
            for row, length in zip(starts, lengths)
        ]
    )
    half_nu = np.asarray(result.nu, dtype=np.float64) / 2.0
    assert int(np.count_nonzero(overlapped)) == 46
    assert np.all(half_nu[overlapped] < counts[overlapped])
    assert not np.array_equal(counts, half_nu)
    pairs = {2: 2.815303097736305, 12: 15.324258938717415, 40: 458.04880376064785}
    expected_counts = {2: 3, 12: 17, 40: 511}
    for row, value in pairs.items():
        assert int(counts[row]) == expected_counts[row]
        assert half_nu[row] == pytest.approx(value, rel=1e-12)

    gamma, alpha, beta = partial_coherence(result.spectral_matrix, result.K)
    kept = counts > 4
    assert np.all(np.isfinite(alpha[kept])) and np.all(np.isfinite(beta[kept]))
    assert np.all(np.isnan(gamma[~kept]))

    notebook = json.loads(_NOTEBOOK.read_text(encoding="utf-8"))
    code = "".join(
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    )
    assert "counts = np.asarray(result.K)" in code
    assert "partial_coherence(result.spectral_matrix, counts)" in code
    assert "result.nu" not in code


def test_package_exports_partial_coherence():
    assert speckit.partial_coherence is partial_coherence
