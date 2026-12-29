# BSD 3-Clause License

# Copyright (c) 2025, Miguel Dovale (University of Arizona),
# Gerhard Heinzel (Albert Einstein Institute).

# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:

# 1. Redistributions of source code must retain the above copyright notice, this
#    list of conditions and the following disclaimer.

# 2. Redistributions in binary form must reproduce the above copyright notice,
#    this list of conditions and the following disclaimer in the documentation
#    and/or other materials provided with the distribution.

# 3. Neither the name of the copyright holder nor the names of its
#    contributors may be used to endorse or promote products derived from
#    this software without specific prior written permission.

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

# This software may be subject to U.S. export control laws. By accepting this
# software, the user agrees to comply with all applicable U.S. export laws and
# regulations. User has the responsibility to obtain export licenses, or other
# export authority as may be required before exporting such information to
# foreign countries or providing access to foreign persons.
#
"""Seeded checks of the experimental pilot model."""

from __future__ import annotations

import numpy as np
import pytest

from speckit._pilot import PilotModel, fit_pilot


def test_white_scale_and_tiny_strain():
    """White continuum follows one-sided 2/fs and scales with amplitude."""
    rng = np.random.default_rng(20261228)
    fs = 256.0
    n_samples = 8192
    white = rng.normal(size=n_samples)
    model = fit_pilot(white, fs)
    assert isinstance(model, PilotModel)
    interior = (model.f > 8.0) & (model.f < 80.0)
    expected = 2.0 / fs
    assert np.median(model.continuum[interior]) == pytest.approx(expected, rel=0.25)
    assert abs(float(np.median(model.slope[interior]))) < 0.4
    assert np.all(np.isfinite(model.continuum))
    assert np.all(model.continuum > 0.0)
    assert model.spectrum(0.0) > 0.0
    assert model.spectrum(0.5 * fs) > 0.0
    assert model.spectrum(-12.0) == pytest.approx(model.spectrum(12.0))
    assert np.isfinite(model.spectrum(12.0))
    assert model.block_continua.shape[1] == model.f.size
    assert model.perturbed_spectra is model.block_continua
    assert model.sensitivity >= 0.0
    assert model.n_channels == 1
    assert model.delay is None

    strain = 1e-21 * white
    tiny = fit_pilot(strain, fs)
    ratio = np.median(tiny.continuum[interior]) / np.median(model.continuum[interior])
    assert ratio == pytest.approx(1e-42, rel=1e-6)
    assert np.all(np.isfinite(tiny.continuum))
    assert np.all(tiny.continuum > 0.0)


def test_red_continuum_slope():
    """A random-walk continuum has log-log slope near -2."""
    rng = np.random.default_rng(7)
    fs = 256.0
    walk = np.cumsum(rng.normal(size=8192))
    model = fit_pilot(walk, fs)
    band = (model.f > 4.0) & (model.f < 40.0)
    slope = float(np.median(model.slope[band]))
    assert -2.5 < slope < -1.5
    assert abs(float(np.median(model.curvature[band]))) < 1.0


def test_off_grid_line_frequency_and_power():
    """An off-grid tone is listed with integrated power near A^2/2."""
    rng = np.random.default_rng(11)
    fs = 256.0
    n_samples = 8192
    frequency = 33.3
    amplitude = np.sqrt(2.0)
    time = np.arange(n_samples) / fs
    series = rng.normal(size=n_samples) + amplitude * np.sin(
        2.0 * np.pi * frequency * time
    )
    model = fit_pilot(series, fs)
    assert model.line_frequencies.size >= 1
    nearest = int(np.argmin(np.abs(model.line_frequencies - frequency)))
    assert model.line_frequencies[nearest] == pytest.approx(frequency, abs=0.15)
    assert model.line_powers[nearest] == pytest.approx(1.0, rel=0.2)
    assert any("not a significance claim" in text for text in model.warnings)
    away = (model.f > 8.0) & (model.f < 20.0)
    assert np.median(model.continuum[away]) == pytest.approx(2.0 / fs, rel=0.35)


def test_nonstationarity_flag():
    """A mid-record level jump raises the stationarity ratio and a warning."""
    rng = np.random.default_rng(3)
    fs = 128.0
    series = rng.normal(size=8192)
    series[4096:] *= 4.0
    model = fit_pilot(series, fs)
    assert model.stationarity_ratio > 2.0
    assert any("nonstationary" in text for text in model.warnings)

    steady = fit_pilot(rng.normal(size=8192), fs)
    assert steady.stationarity_ratio < 2.0
    assert not any("nonstationary" in text for text in steady.warnings)


def test_paired_delay_positive_when_second_channel_lags():
    """Positive delay means the second channel is delayed."""
    rng = np.random.default_rng(19)
    fs = 200.0
    first = rng.normal(size=4096)
    lag = 6
    second = np.roll(first, lag)
    second[:lag] = 0.0
    paired = np.vstack((first, second))
    model = fit_pilot(paired, fs)
    assert model.n_channels == 2
    assert model.delay == pytest.approx(lag / fs, abs=1.0 / fs)
    assert model.coherence is not None
    assert model.transfer is not None
    assert model.coherence.shape == model.f.shape
    assert np.median(model.coherence[1:-1]) > 0.5
    assert any("second channel is delayed" in text for text in model.warnings)

    opposite = fit_pilot(np.vstack((second, first)), fs)
    assert opposite.delay == pytest.approx(-lag / fs, abs=1.0 / fs)


def test_transfer_phase_for_noninteger_period_delay():
    """A delayed second channel has transfer phase near -2 π f τ."""
    rng = np.random.default_rng(23)
    fs = 200.0
    n_samples = 4096
    first = rng.normal(size=n_samples)
    delay_samples = 2.5
    freq = np.fft.rfftfreq(n_samples)
    second = np.fft.irfft(
        np.fft.rfft(first) * np.exp(-2j * np.pi * freq * delay_samples),
        n=n_samples,
    )
    model = fit_pilot(np.vstack((first, second)), fs)
    tau = delay_samples / fs
    band = (model.f > 10.0) & (model.f < 40.0)
    phase = np.angle(model.transfer[band] * np.exp(2j * np.pi * model.f[band] * tau))
    assert model.delay == pytest.approx(tau, abs=1.0 / fs)
    assert abs(float(np.median(phase))) < 0.15
    assert float(np.median(np.angle(model.transfer[band]))) < 0.0


def test_constant_primary_and_flat_blocks():
    """A constant primary is rejected; a flat block is flagged."""
    rng = np.random.default_rng(5)
    fs = 128.0
    with pytest.raises(ValueError, match="constant"):
        fit_pilot(np.ones(256), fs)

    series = rng.normal(size=8192)
    series[:1024] = 0.0
    model = fit_pilot(series, fs)
    assert np.isinf(model.stationarity_ratio)
    assert any("zero variance" in text for text in model.warnings)


def test_block_continua_exclude_lines():
    """Block continua drop the same line neighborhood as the full continuum."""
    rng = np.random.default_rng(11)
    fs = 256.0
    n_samples = 8192
    frequency = 33.3
    time = np.arange(n_samples) / fs
    series = rng.normal(size=n_samples) + np.sqrt(2.0) * np.sin(
        2.0 * np.pi * frequency * time
    )
    model = fit_pilot(series, fs)
    line_bin = int(np.argmin(np.abs(model.f - frequency)))
    continuum_at_line = float(model.continuum[line_bin])
    block_at_line = float(np.median(model.block_continua[:, line_bin]))
    assert continuum_at_line < 0.05
    assert block_at_line == pytest.approx(continuum_at_line, rel=0.75)
    assert block_at_line < 0.1


def test_short_max_delay_searches_only_zero_lag():
    """A max_delay below one sample does not open a one-sample search."""
    rng = np.random.default_rng(19)
    fs = 200.0
    first = rng.normal(size=4096)
    second = np.roll(first, 6)
    second[:6] = 0.0
    model = fit_pilot(np.vstack((first, second)), fs, max_delay=0.4 / fs)
    assert model.delay == pytest.approx(0.0, abs=1e-15)


def test_invalid_input_rejected():
    """Non-finite, complex, and illegal sampling frequencies are rejected."""
    fs = 100.0
    good = np.sin(np.linspace(0.0, 20.0, 128))
    with pytest.raises(ValueError):
        fit_pilot(good, 0.0)
    with pytest.raises(ValueError):
        fit_pilot(good, np.nan)
    with pytest.raises(ValueError):
        fit_pilot(np.array([1.0, np.nan, 2.0] + [0.0] * 80), fs)
    with pytest.raises(ValueError):
        fit_pilot(good.astype(np.complex128), fs)
    with pytest.raises(ValueError):
        fit_pilot(np.ones(16), fs)
    with pytest.raises(ValueError):
        fit_pilot(good, fs).spectrum(fs)
    model = fit_pilot(np.sin(np.linspace(0.0, 20.0, 256)), fs)
    with pytest.raises(ValueError):
        model.spectrum(np.inf)
