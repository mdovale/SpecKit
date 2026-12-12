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
"""Sixty-seed mean of the uncorrected MISO residual."""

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

_REJECTED = {2: ["1"], 12: [], 40: []}


def _predictions(k: float, nu: float) -> dict:
    return {
        "1": 1.0,
        "1-q/K": 1.0 - Q / k,
        "1-q/(nu/2)": 1.0 - Q / (nu / 2.0),
    }


def test_sixty_seed_means_reject_the_uncorrected_level_at_row_2(residual_study):
    """Rows 2, 12, and 40 of the well-conditioned model.

    The three-digit means of residual / (2/fs) are ``0.274``, ``0.915``,
    and ``1.005``. SE is the standard error of the 60-seed mean. On each
    row the test does two things:

    - It rejects every prediction more than 3 SE from the mean. At row 2
      (``K = 3``) the uncorrected ``1`` is about 21 SE away and is
      rejected. Rows 12 and 40 reject none. At row 12 the ``1`` is 2.9 SE
      away.
    - It selects a prediction only when its distance is smaller than
      every other prediction's distance by more than 3 SE. No row
      selects one. At row 2, ``1 - q/K`` and ``1 - q/(nu/2)`` are within
      1.7 SE of the mean and of each other.

    ``residual_spectrum`` is the uncorrected complement.
    """
    ratios, counts, dof = (
        residual_study.ratios,
        residual_study.counts,
        residual_study.dof,
    )
    mean = np.mean(ratios, axis=0)
    deviation = np.std(ratios, axis=0, ddof=1)
    rejections = {}
    selections = []
    for row in ROWS:
        assert f"{mean[row]:.3f}" == DIGITS[row]
        assert int(counts[row]) == K[row]
        assert dof[row] == pytest.approx(NU[row], rel=1e-12)
        assert format(float(dof[row]), ".6g") == NU_DIGITS[row]
        predictions = _predictions(float(counts[row]), float(dof[row]))
        distances = {
            name: abs(float(mean[row]) - value) for name, value in predictions.items()
        }
        se = float(deviation[row]) / np.sqrt(N_SEEDS)
        print(
            f"row {row} K={int(counts[row])} nu={dof[row]:.16g} "
            f"mean={mean[row]:.6g} s={deviation[row]:.6g}"
        )
        for name, distance in distances.items():
            print(f"  |mean-({name})|={distance:.6g} = {distance / se:.1f} SE")
        rejections[row] = rejected(distances, se)
        selections.extend(selected(distances, se))
    assert rejections == _REJECTED
    assert selections == []
    print("rejected", rejections)
    print("selected none")
    assert not hasattr(speckit, "residual_mean_scale")
