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
_Q = 2
_N_SEEDS = 60


def _ratios():
    """Residual over seeds ``1000`` to ``1059``, divided by ``2 / fs``."""
    ratios = []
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
        ratios.append(residual / _LEVEL)
    return np.asarray(ratios), counts, dof


def _predictions(k: float, nu: float) -> dict:
    half = nu / 2.0
    return {
        "2/nu": 2.0 / nu,
        "(K-q)/K**2": (k - _Q) / k**2,
        "(nu/2-q)/(nu/2)**2": (half - _Q) / half**2,
    }


def _separated(errors: dict, se: float, name: str) -> bool:
    return all(
        errors[name] + 3.0 * se < errors[other] for other in errors if other != name
    )


def test_sixty_seed_variances_select_no_prediction():
    """Rows 2, 12, and 40 of the well-conditioned model.

    The three-digit means are ``0.274``, ``0.915``, and ``1.005``.
    ``s²`` is the sample variance of one bin across the 60 records,
    with divisor 59. A prediction is selected only when it beats both
    others by more than three standard errors of ``s²`` on every one
    of those rows. None does. ``residual_spectrum`` is the uncorrected
    complement.
    """
    ratios, counts, dof = _ratios()
    mean = np.mean(ratios, axis=0)
    selected = []
    for row in _ROWS:
        assert f"{mean[row]:.3f}" == _DIGITS[row]
        assert int(counts[row]) == _K[row]
        assert dof[row] == pytest.approx(_NU[row], rel=1e-12)
        assert (
            format(float(dof[row]), ".6g")
            == {
                2: "5.63061",
                12: "30.6485",
                40: "916.098",
            }[row]
        )
        half = float(dof[row]) / 2.0
        assert half > _Q
        samples = ratios[:, row]
        center = float(np.mean(samples))
        squared = (samples - center) ** 2
        variance = float(np.sum(squared) / (_N_SEEDS - 1))
        se = (
            (_N_SEEDS / (_N_SEEDS - 1))
            * float(np.std(squared, ddof=1))
            / np.sqrt(_N_SEEDS)
        )
        predictions = _predictions(float(counts[row]), float(dof[row]))
        errors = {name: abs(variance - value) for name, value in predictions.items()}
        print(
            f"row {row} K={int(counts[row])} nu={float(dof[row]):.16g} "
            f"mean={mean[row]:.3f} s2={variance:.6g} SE={se:.6g}"
        )
        for name, error in errors.items():
            print(f"  |s2-({name})|={error:.6g}")
        winners = [name for name in predictions if _separated(errors, se, name)]
        if len(winners) == 1:
            selected.append(winners[0])
    assert selected == []
    print("selected none")
    assert not hasattr(speckit, "residual_variance")
