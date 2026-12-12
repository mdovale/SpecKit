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
"""Power-law recovery on the frozen white and pink plans."""

from __future__ import annotations

import inspect

import numpy as np
import pytest

from speckit.debias import design_matrix, fit_band, fit_measured_band
from speckit.schedulers import vectorized_ltf_plan

_SCHEDULER = {
    "olap": 0.5,
    "bmin": 1.0,
    "Lmin": 1,
    "Jdes": 48,
    "Kdes": 40,
}


def _flat(level: float):
    def spectrum(freq: np.ndarray) -> np.ndarray:
        return np.full(np.shape(freq), level, dtype=np.float64)

    return spectrum


def _pink(freq: np.ndarray) -> np.ndarray:
    """One-sided pink spectrum, ``2/f``, floored at 0.2 Hz."""
    floor = np.maximum(np.asarray(freq, dtype=np.float64), 0.2)
    return 2.0 / floor


def test_flat_column_is_one():
    """Blur of ``B0 = 1`` on the white band.

    ``predicted_means`` of a constant returns that constant, so column 0
    is 1 at every scored frequency. The largest absolute error on this
    plan is a few times ``1e-16``. The tolerance ``1e-12`` still rejects
    a missing or extra factor of 2.
    """
    plan = vectorized_ltf_plan(N=256 * 200, fs=256.0, **_SCHEDULER)
    _, matrix, _, _ = design_matrix(plan, 256.0, 8.0, 64.0)
    assert matrix.shape[1] == 3
    assert matrix[:, 0] == pytest.approx(1.0, abs=1e-12)


def test_white_coefficients_match_a_flat_spectrum():
    """Truth ``(2/fs) * B0`` on 8–64 Hz, ``fs = 256``, ``N = 256 * 200``.

    The solved vector is ``(2/fs, 0, 0)``. Residuals on this plan are
    about ``1e-16``. The tolerance ``1e-12`` sits above that residual
    and below a wrong scale.
    """
    fs = 256.0
    level = 2.0 / fs
    plan = vectorized_ltf_plan(N=256 * 200, fs=fs, **_SCHEDULER)
    fit = fit_band(plan, fs, 8.0, 64.0, _flat(level))
    assert fit.rank == 3
    assert fit.condition == pytest.approx(2.970110365e6, rel=1e-6)
    assert fit.coefficients[0] == pytest.approx(level, rel=1e-12)
    assert fit.coefficients[1:] == pytest.approx(0.0, abs=1e-12)
    assert fit.g_hat == pytest.approx(level, rel=1e-12, abs=1e-15)
    assert fit.minimum > 0.0


def test_pink_coefficients_match_two_over_f():
    """Truth ``2 * B1`` on 2–8 Hz, ``fs = 256``, ``N = 2**16``.

    The solved vector is ``(0, 2, 0)``. The same tolerance as the white
    case applies. The condition number is the unscaled Gram matrix.
    """
    fs = 256.0
    plan = vectorized_ltf_plan(N=2**16, fs=fs, **_SCHEDULER)
    fit = fit_band(plan, fs, 2.0, 8.0, _pink)
    assert fit.rank == 3
    assert fit.condition == pytest.approx(33700.60937, rel=1e-6)
    assert fit.coefficients[0] == pytest.approx(0.0, abs=1e-12)
    assert fit.coefficients[1] == pytest.approx(2.0, rel=1e-12)
    assert fit.coefficients[2] == pytest.approx(0.0, abs=1e-12)
    assert fit.g_hat == pytest.approx(_pink(fit.f), rel=1e-12, abs=1e-12)
    assert fit.minimum > 0.0


def test_band_below_the_floor_is_refused():
    """``1/f`` on 1–100 mHz, ``fs = 1``, ``N = 2**16``.

    ``B1`` and ``B2`` are constant below 0.2 Hz, so the scaled Gram matrix
    has a condition number near ``6.2e16``. Before the guard this band
    returned coefficients near ``1e9`` and a reconstruction 136% off.
    """
    plan = vectorized_ltf_plan(N=2**16, fs=1.0, **_SCHEDULER)

    def truth(freq: np.ndarray) -> np.ndarray:
        return 2.0 / np.maximum(np.asarray(freq, dtype=np.float64), 1e-4)

    with pytest.raises(ValueError, match=r"not separable"):
        fit_band(plan, 1.0, 1e-3, 1e-1, truth)


def test_other_detrend_orders_raise():
    """Only ``order=-1`` is implemented."""
    plan = vectorized_ltf_plan(N=2**16, fs=256.0, **_SCHEDULER)
    with pytest.raises(ValueError, match="order=-1"):
        fit_band(plan, 256.0, 2.0, 8.0, _pink, order=0)


def _noiseless_measurement(plan: dict, fs: float, f_min: float, f_max: float, c):
    """Full-plan ``gxx`` and ``nu`` whose band rows are the blurred ``c``.

    Rows outside the band hold 1, which the fit does not read.
    """
    freqs = np.asarray(plan["f"], dtype=np.float64)
    keep = np.flatnonzero((freqs >= f_min) & (freqs <= f_max))
    _, matrix, nu, _ = design_matrix(plan, fs, f_min, f_max)
    gxx = np.ones(freqs.size)
    gxx[keep] = matrix @ np.asarray(c, dtype=np.float64)
    nu_full = np.ones(freqs.size)
    nu_full[keep] = nu
    return gxx, nu_full


def test_measured_fit_takes_no_spectrum_callable():
    """The inputs are the plan, the band, and the measured arrays."""
    names = list(inspect.signature(fit_measured_band).parameters)
    assert names == ["plan", "fs", "f_min", "f_max", "gxx", "nu", "order"]


def test_noiseless_measurement_returns_the_model_check():
    """A ``gxx`` equal to the blurred ``2 * B1`` gives ``fit_band``'s answer.

    With no noise, the target is ``A @ c`` and the weights are the ones
    ``fit_band`` builds from the true spectrum, so both return ``(0, 2, 0)``
    at the tolerance of the pink test above.
    """
    fs = 256.0
    plan = vectorized_ltf_plan(N=2**16, fs=fs, **_SCHEDULER)
    gxx, nu = _noiseless_measurement(plan, fs, 2.0, 8.0, (0.0, 2.0, 0.0))
    measured = fit_measured_band(plan, fs, 2.0, 8.0, gxx, nu)
    model = fit_band(plan, fs, 2.0, 8.0, _pink)
    assert measured.coefficients == pytest.approx(model.coefficients, abs=1e-12)
    assert measured.coefficients[1] == pytest.approx(2.0, rel=1e-12)
    assert measured.condition == pytest.approx(model.condition, rel=1e-9)
    assert measured.segment_samples == model.segment_samples == 784599


def test_measured_fit_refuses_bad_inputs():
    """Non-positive ``gxx``, the wrong length, and a non-Hann ``nu`` raise."""
    fs = 256.0
    plan = vectorized_ltf_plan(N=2**16, fs=fs, **_SCHEDULER)
    gxx, nu = _noiseless_measurement(plan, fs, 2.0, 8.0, (0.0, 2.0, 0.0))
    freqs = np.asarray(plan["f"], dtype=np.float64)
    inside = int(np.flatnonzero((freqs >= 2.0) & (freqs <= 8.0))[0])
    bad = gxx.copy()
    bad[inside] = 0.0
    with pytest.raises(ValueError, match="positive"):
        fit_measured_band(plan, fs, 2.0, 8.0, bad, nu)
    with pytest.raises(ValueError, match="one per plan frequency"):
        fit_measured_band(plan, fs, 2.0, 8.0, gxx[:-1], nu)
    with pytest.raises(ValueError, match="Hann"):
        fit_measured_band(plan, fs, 2.0, 8.0, gxx, nu * 1.01)
    with pytest.raises(ValueError, match="order=-1"):
        fit_measured_band(plan, fs, 2.0, 8.0, gxx, nu, order=0)


def test_measured_fit_refuses_the_band_below_the_floor():
    """1–100 mHz at ``fs = 1`` raises through the same condition limit."""
    fs = 1.0
    plan = vectorized_ltf_plan(N=2**16, fs=fs, **_SCHEDULER)
    freqs = np.asarray(plan["f"], dtype=np.float64)
    keep = np.flatnonzero((freqs >= 1e-3) & (freqs <= 1e-1))
    _, _, nu_band, _ = design_matrix(plan, fs, 1e-3, 1e-1)
    nu = np.ones(freqs.size)
    nu[keep] = nu_band
    gxx = 2.0 / np.maximum(freqs, 1e-4)
    with pytest.raises(ValueError, match=r"not separable"):
        fit_measured_band(plan, fs, 1e-3, 1e-1, gxx, nu)
