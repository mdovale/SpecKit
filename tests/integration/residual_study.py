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
"""The 60-seed MISO residual simulation shared by the residual studies.

Each seed ``s`` in ``1000`` to ``1059`` draws three standard-normal series
of 4096 samples, ``x``, ``y``, and ``noise``, from
``numpy.random.default_rng(s)``. The output is
``0.5 * x + 0.25 * y + noise``. ``compute_spectrum`` runs on the three
channels at ``fs = 200``, ``Jdes = 64``, ``Kdes = 20``, ``order = -1``, and
``residual_spectrum`` returns the one-sided residual of the output. The
true residual is the one-sided white level ``2 / fs``.

A prediction is rejected on a row when its distance from the measured
statistic is more than three standard errors. A prediction is selected on
a row when its distance is smaller than every other prediction's distance
by more than three standard errors. The tests assert both lists.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np

from speckit import compute_spectrum, residual_spectrum

FS = 200.0
LEVEL = 2.0 / FS
ROWS = (2, 12, 40)
DIGITS = {2: "0.274", 12: "0.915", 40: "1.005"}
K = {2: 3, 12: 17, 40: 511}
NU = {
    2: 5.63060619547261,
    12: 30.64851787743483,
    40: 916.0976075212957,
}
NU_DIGITS = {2: "5.63061", 12: "30.6485", 40: "916.098"}
Q = 2
N_SEEDS = 60


@dataclass(frozen=True)
class ResidualStudy:
    """Residuals of every seed, and the plan's ``K`` and ``nu``.

    ``residuals`` has shape ``(N_SEEDS, nf)``. ``counts`` and ``dof`` are
    the same on every seed, because the plan depends only on ``N`` and
    ``fs``.
    """

    residuals: np.ndarray
    counts: np.ndarray
    dof: np.ndarray

    @property
    def ratios(self) -> np.ndarray:
        """Residual divided by the true level ``2 / fs``."""
        return self.residuals / LEVEL


def simulate() -> ResidualStudy:
    """Run the 60-seed simulation once."""
    residuals = []
    counts = None
    dof = None
    for seed in range(1000, 1000 + N_SEEDS):
        rng = np.random.default_rng(seed)
        x = rng.standard_normal(4096)
        y = rng.standard_normal(4096)
        noise = rng.standard_normal(4096)
        output = 0.5 * x + 0.25 * y + noise
        result = compute_spectrum(
            np.vstack([x, y, output]),
            FS,
            Jdes=64,
            Kdes=20,
            order=-1,
        )
        residuals.append(residual_spectrum(result.spectral_matrix, result.K))
        if counts is None:
            counts = np.asarray(result.K)
            dof = np.asarray(result.nu)
    return ResidualStudy(np.asarray(residuals), counts, dof)


def rejected(distances: Dict[str, float], se: float) -> List[str]:
    """Predictions more than ``3 * se`` from the measurement."""
    return [name for name, distance in distances.items() if distance > 3.0 * se]


def selected(distances: Dict[str, float], se: float) -> List[str]:
    """Predictions closer than every other one by more than ``3 * se``."""
    return [
        name
        for name in distances
        if all(
            distances[name] + 3.0 * se < distances[other]
            for other in distances
            if other != name
        )
    ]
