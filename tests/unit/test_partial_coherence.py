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
"""Identity and the closed form of the QLP partial coherence."""

from __future__ import annotations

import numpy as np
import pytest

from speckit.matrix import partial_coherence

_ALPHA = 3.0 / 25.0
_BETA = 17.0 / 42.0
_GAMMA = 1764.0 / 259081.0


def test_identity_partial_coherence_is_zero():
    """``S = 2 I``, two channels, ``K = 10``.

    ``alpha`` may be negative. The off-diagonal partial coherence is 0
    and the diagonal is 1.
    """
    gram = 2.0 * np.eye(2, dtype=np.complex128)
    gamma, _alpha, _beta = partial_coherence(gram[None], np.array([10]))
    assert abs(float(gamma[0, 0, 1])) <= 1e-12
    assert gamma[0, 0, 0] == pytest.approx(1.0)
    assert gamma[0, 1, 1] == pytest.approx(1.0)


def test_closed_form_matches_the_fractions():
    """``[[2, 1], [1, 2]]`` at ``K = 10``."""
    gram = np.array([[2.0, 1.0], [1.0, 2.0]], dtype=np.complex128)
    gamma, alpha, beta = partial_coherence(gram[None], np.array([10]))
    assert float(alpha[0]) == pytest.approx(_ALPHA, rel=1e-12)
    assert float(beta[0]) == pytest.approx(_BETA, rel=1e-12)
    assert float(gamma[0, 0, 1]) == pytest.approx(_GAMMA, rel=1e-12)
    assert gamma[0, 0, 0] == pytest.approx(1.0)
    assert gamma[0, 1, 1] == pytest.approx(1.0)


def test_channel_swap_swaps_the_partial_coherence():
    """Swapping channels of ``[[4, 1], [1, 2]]`` swaps ``gamma`` the same way."""
    gram = np.array([[4.0, 1.0], [1.0, 2.0]], dtype=np.complex128)
    swap = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    gamma, _alpha, _beta = partial_coherence(gram[None], np.array([10]))
    swapped, _alpha_s, _beta_s = partial_coherence(
        (swap @ gram @ swap.T)[None], np.array([10])
    )
    assert swapped[0] == pytest.approx(swap @ gamma[0] @ swap.T, rel=1e-12)


def test_rows_at_or_below_the_moment_bound_are_nan():
    """``K <= p + 1`` is NaN, including ``alpha`` and ``beta``."""
    gram = 2.0 * np.eye(2, dtype=np.complex128)
    gamma, alpha, beta = partial_coherence(
        np.stack([gram, gram, gram, gram]), np.array([1, 2, 3, 10])
    )
    assert np.all(np.isnan(gamma[:3]))
    assert np.all(np.isnan(alpha[:3])) and np.all(np.isnan(beta[:3]))
    assert abs(float(gamma[3, 0, 1])) <= 1e-12


def test_negative_alpha_gives_zero_partial_coherence():
    """``[[2, 0.1], [0.1, 2]]`` at ``K = 10`` has ``alpha < 0``.

    The block is close to ``2 I``. The off-diagonal partial coherence is
    set to 0, and ``alpha`` is returned with its sign.
    """
    gram = np.array([[2.0, 0.1], [0.1, 2.0]], dtype=np.complex128)
    gamma, alpha, beta = partial_coherence(gram[None], np.array([10]))
    assert float(alpha[0]) < 0.0
    assert float(beta[0]) > 0.0
    assert np.array_equal(gamma[0], np.eye(2))


def test_seeded_blocks_stay_in_the_unit_interval():
    """20000 independent 5-channel blocks at ``K = 7``, seed 0.

    Before the ``alpha <= 0`` rule, block 9509 had ``alpha = -0.0126``, an
    indefinite precision, and a partial coherence of ``3.87``.
    """
    rng = np.random.default_rng(0)
    p, count, n = 5, 7, 20000
    z = rng.standard_normal((n, count, p)) + 1j * rng.standard_normal((n, count, p))
    blocks = np.einsum("nka,nkb->nab", z / np.sqrt(2), z.conj() / np.sqrt(2)) / count
    gamma, alpha, _beta = partial_coherence(blocks, np.full(n, count))
    off = gamma[:, ~np.eye(p, dtype=bool)]
    assert float(alpha[9509]) < 0.0
    assert np.all(off[9509] == 0.0)
    assert np.all((off >= 0.0) & (off <= 1.0))


def test_nonpositive_trace_is_rejected():
    with pytest.raises(ValueError, match=r"trace"):
        partial_coherence(np.zeros((1, 2, 2)), np.array([10]))
