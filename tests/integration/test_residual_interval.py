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
"""Sixty-seed coverage of intervals for the uncorrected MISO residual."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import chi2

import speckit
from tests.integration.residual_study import (
    DIGITS,
    LEVEL,
    N_SEEDS,
    NU,
    ROWS,
    K,
    Q,
    rejected,
    selected,
)

_SEGMENT_DOF = {2: 2.0, 12: 30.0, 40: 990.0}
_OVERLAP_DOF = {
    2: 1.6234779039427973,
    12: 26.57124341912519,
    40: 884.3936964941496,
}
_ALPHA = 0.05
_NOMINAL = 0.95
_REJECTED = {2: ["nu"], 12: [], 40: []}


def _bounds(residual: np.ndarray, k: float, nu: float) -> dict:
    upper = 1.0 - _ALPHA / 2.0
    lower = _ALPHA / 2.0
    segment = 2.0 * (k - Q)
    overlap = nu - 2.0 * Q
    rules = {
        "nu": (nu, nu),
        "2(K-q)": (segment, 2.0 * k),
        "nu-2q": (overlap, nu),
    }
    out = {}
    for name, (dof, scale) in rules.items():
        out[name] = (
            dof,
            scale * residual / chi2.ppf(upper, dof),
            scale * residual / chi2.ppf(lower, dof),
        )
    return out


def test_sixty_seed_coverages_reject_the_nu_interval_at_row_2(residual_study):
    """Rows 2, 12, and 40 of the well-conditioned model.

    The three-digit means are ``0.274``, ``0.915``, and ``1.004``.
    Coverage is the fraction of the 60 records whose 0.95 interval
    contains ``2 / fs``. SE is the nominal binomial standard error,
    ``sqrt(0.95 * 0.05 / 60) = 0.0281``. On each row the test does two
    things:

    - It rejects every interval whose coverage is more than 3 SE from
      0.95. At row 2 (``K = 3``) the ``nu`` interval covers 32/60, about
      15 SE low, and is rejected. Rows 12 and 40 reject none.
    - It selects an interval only when its distance from 0.95 is smaller
      than every other interval's distance by more than 3 SE. No row
      selects one.

    ``residual_spectrum`` is the uncorrected complement.
    """
    residuals, counts, dof = (
        residual_study.residuals,
        residual_study.counts,
        residual_study.dof,
    )
    mean = np.mean(residuals / LEVEL, axis=0)
    se = float(np.sqrt(_NOMINAL * (1.0 - _NOMINAL) / N_SEEDS))
    rejections = {}
    selections = []
    for row in ROWS:
        assert f"{mean[row]:.3f}" == DIGITS[row]
        assert int(counts[row]) == K[row]
        assert dof[row] == pytest.approx(NU[row], rel=1e-12)
        samples = residuals[:, row]
        assert np.all(np.isfinite(samples))
        bounds = _bounds(samples, float(counts[row]), float(dof[row]))
        assert bounds["2(K-q)"][0] > 0.0
        assert bounds["nu-2q"][0] > 0.0
        assert bounds["2(K-q)"][0] == pytest.approx(_SEGMENT_DOF[row], rel=1e-12)
        assert bounds["nu-2q"][0] == pytest.approx(_OVERLAP_DOF[row], rel=1e-12)
        distances = {}
        print(
            f"row {row} K={int(counts[row])} nu={float(dof[row]):.16g} "
            f"mean={mean[row]:.3f}"
        )
        for name, (degrees, low, high) in bounds.items():
            hits = int(np.count_nonzero((low <= LEVEL) & (LEVEL <= high)))
            coverage = hits / N_SEEDS
            distances[name] = abs(coverage - _NOMINAL)
            print(
                f"  {name} dof={float(degrees):.16g} "
                f"{hits}/{N_SEEDS} |c-0.95|={distances[name]:.6g} "
                f"= {distances[name] / se:.1f} SE"
            )
        rejections[row] = rejected(distances, se)
        selections.extend(selected(distances, se))
    assert rejections == _REJECTED
    assert selections == []
    print("rejected", rejections)
    print("selected none")
    assert not hasattr(speckit, "residual_interval")
