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
"""Sixty-seed variance of the uncorrected MISO residual."""

from __future__ import annotations

import numpy as np
import pytest

import speckit
from tests.integration.residual_study import (
    DIGITS,
    N_SEEDS,
    NU,
    NU_DIGITS,
    ROWS,
    K,
    Q,
    rejected,
    selected,
)

_REJECTED = {2: ["2/nu"], 12: [], 40: []}


def _predictions(k: float, nu: float) -> dict:
    half = nu / 2.0
    return {
        "2/nu": 2.0 / nu,
        "(K-q)/K**2": (k - Q) / k**2,
        "(nu/2-q)/(nu/2)**2": (half - Q) / half**2,
    }


def test_sixty_seed_variances_reject_two_over_nu_at_row_2(residual_study):
    """Rows 2, 12, and 40 of the well-conditioned model.

    The three-digit means are ``0.274``, ``0.915``, and ``1.005``.
    ``s²`` is the sample variance of residual / (2/fs) in one bin across
    the 60 records, with divisor 59. SE is the standard error of ``s²``.
    On each row the test does two things:

    - It rejects every prediction more than 3 SE from ``s²``. At row 2
      (``K = 3``) the uncorrected ``2/nu = 0.355`` is about 12 SE from
      ``s² = 0.0726`` and is rejected. Rows 12 and 40 reject none.
    - It selects a prediction only when its distance is smaller than
      every other prediction's distance by more than 3 SE. No row
      selects one.

    ``residual_spectrum`` is the uncorrected complement.
    """
    ratios, counts, dof = (
        residual_study.ratios,
        residual_study.counts,
        residual_study.dof,
    )
    mean = np.mean(ratios, axis=0)
    rejections = {}
    selections = []
    for row in ROWS:
        assert f"{mean[row]:.3f}" == DIGITS[row]
        assert int(counts[row]) == K[row]
        assert dof[row] == pytest.approx(NU[row], rel=1e-12)
        assert format(float(dof[row]), ".6g") == NU_DIGITS[row]
        half = float(dof[row]) / 2.0
        assert half > Q
        samples = ratios[:, row]
        center = float(np.mean(samples))
        squared = (samples - center) ** 2
        variance = float(np.sum(squared) / (N_SEEDS - 1))
        se = (
            (N_SEEDS / (N_SEEDS - 1))
            * float(np.std(squared, ddof=1))
            / np.sqrt(N_SEEDS)
        )
        predictions = _predictions(float(counts[row]), float(dof[row]))
        distances = {name: abs(variance - value) for name, value in predictions.items()}
        print(
            f"row {row} K={int(counts[row])} nu={float(dof[row]):.16g} "
            f"mean={mean[row]:.3f} s2={variance:.6g} SE={se:.6g}"
        )
        for name, distance in distances.items():
            print(f"  |s2-({name})|={distance:.6g} = {distance / se:.1f} SE")
        rejections[row] = rejected(distances, se)
        selections.extend(selected(distances, se))
    assert rejections == _REJECTED
    assert selections == []
    print("rejected", rejections)
    print("selected none")
    assert not hasattr(speckit, "residual_variance")
