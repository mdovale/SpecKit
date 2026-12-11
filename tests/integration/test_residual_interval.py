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
from speckit import compute_spectrum, residual_spectrum

_FS = 200.0
_LEVEL = 2.0 / _FS
_ROWS = (2, 12, 40)
_DIGITS = {2: "0.274", 12: "0.915", 40: "1.005"}
_K = {2: 3, 12: 17, 40: 511}
_NU = {
    2: 5.63060619547261,
    12: 30.64851787743483,
    40: 916.0976075212957,
}
_SEGMENT_DOF = {2: 2.0, 12: 30.0, 40: 1018.0}
_OVERLAP_DOF = {
    2: 1.63060619547261,
    12: 26.64851787743483,
    40: 912.0976075212957,
}
_Q = 2
_N_SEEDS = 60
_ALPHA = 0.05
_NOMINAL = 0.95


def _residuals():
    """Residual over seeds ``1000`` to ``1059``."""
    residuals = []
    counts = None
    dof = None
    for seed in range(1000, 1000 + _N_SEEDS):
        rng = np.random.default_rng(seed)
        x = rng.standard_normal(4096)
        y = rng.standard_normal(4096)
        noise = rng.standard_normal(4096)
        output = 0.5 * x + 0.25 * y + noise
        result = compute_spectrum(
            np.vstack([x, y, output]),
            _FS,
            Jdes=64,
            Kdes=20,
            order=-1,
        )
        residual = residual_spectrum(result.spectral_matrix, result.K)
        if counts is None:
            counts = np.asarray(result.K)
            dof = np.asarray(result.nu)
        residuals.append(residual)
    return np.asarray(residuals), counts, dof


def _bounds(residual: np.ndarray, k: float, nu: float) -> dict:
    upper = 1.0 - _ALPHA / 2.0
    lower = _ALPHA / 2.0
    segment = 2.0 * (k - _Q)
    overlap = nu - 2.0 * _Q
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


def _separated(errors: dict, se: float, name: str) -> bool:
    return all(
        errors[name] + 3.0 * se < errors[other] for other in errors if other != name
    )


def test_sixty_seed_coverages_select_no_interval():
    """Rows 2, 12, and 40 of the well-conditioned model.

    The three-digit means are ``0.274``, ``0.915``, and ``1.005``.
    Coverage is the fraction of the 60 records whose 0.95 interval
    contains ``2 / fs``. An interval is selected only when it beats
    both others by more than three nominal binomial standard errors on
    every one of those rows. None does. ``residual_spectrum`` is the
    uncorrected complement.
    """
    residuals, counts, dof = _residuals()
    mean = np.mean(residuals / _LEVEL, axis=0)
    se = float(np.sqrt(_NOMINAL * (1.0 - _NOMINAL) / _N_SEEDS))
    selected = []
    for row in _ROWS:
        assert f"{mean[row]:.3f}" == _DIGITS[row]
        assert int(counts[row]) == _K[row]
        assert dof[row] == pytest.approx(_NU[row], rel=1e-12)
        samples = residuals[:, row]
        assert np.all(np.isfinite(samples))
        bounds = _bounds(samples, float(counts[row]), float(dof[row]))
        assert bounds["2(K-q)"][0] > 0.0
        assert bounds["nu-2q"][0] > 0.0
        assert bounds["2(K-q)"][0] == pytest.approx(_SEGMENT_DOF[row], rel=1e-12)
        assert bounds["nu-2q"][0] == pytest.approx(_OVERLAP_DOF[row], rel=1e-12)
        errors = {}
        print(
            f"row {row} K={int(counts[row])} nu={float(dof[row]):.16g} "
            f"mean={mean[row]:.3f}"
        )
        for name, (degrees, low, high) in bounds.items():
            hits = int(np.count_nonzero((low <= _LEVEL) & (_LEVEL <= high)))
            coverage = hits / _N_SEEDS
            errors[name] = abs(coverage - _NOMINAL)
            print(
                f"  {name} dof={float(degrees):.16g} "
                f"{hits}/{_N_SEEDS} |c-0.95|={errors[name]:.6g}"
            )
        winners = [name for name in bounds if _separated(errors, se, name)]
        if len(winners) == 1:
            selected.append(winners[0])
    assert selected == []
    print("selected none")
    assert not hasattr(speckit, "residual_interval")
