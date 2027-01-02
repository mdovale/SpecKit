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
import warnings

import numpy as np
import pytest
from scipy.signal import welch
from scipy.stats import linregress

from speckit import core, noise


@pytest.fixture
def n_samples_large() -> int:
    """Provides a large number of samples (2^18) for robust statistical testing."""
    return 2**18


def test_white_noise_reproducibility():
    """
    Tests that two white_noise generators initialized with the same seed
    produce identical output sequences, ensuring reproducibility.
    """
    gen1 = noise.white_noise(f_sample=1000.0, psd=1.0, seed=123)
    gen2 = noise.white_noise(f_sample=1000.0, psd=1.0, seed=123)

    series1 = gen1.get_series(100)
    series2 = gen2.get_series(100)

    np.testing.assert_array_equal(series1, series2)


def test_white_noise_statistics(n_samples_large):
    """
    Tests that the generated white noise has the correct mean (approx. 0) and
    Root Mean Square (RMS) value, validating its statistical properties.
    """
    f_samp = 200000.0
    psd = 1e-10  # Example two-sided PSD in V^2 / Hz

    gen = noise.white_noise(f_sample=f_samp, psd=psd, seed=42)
    series = gen.get_series(n_samples_large)

    # The theoretical RMS of a real signal generated from a two-sided PSD
    # is sqrt(PSD * f_sample).
    expected_rms = np.sqrt(psd * f_samp)

    # Assert that the mean is close to zero.
    assert np.mean(series) == pytest.approx(0.0, abs=1e-3)
    # Assert that the measured RMS is close to the theoretical value.
    # A relative tolerance is used as this is a statistical quantity.
    assert np.std(series) == pytest.approx(expected_rms, rel=1e-2)


def test_alpha_noise_reproducibility():
    """
    Tests that the alpha_noise generator is reproducible with a given seed.
    """
    gen1 = noise.alpha_noise(
        f_sample=1000.0, f_min=10.0, f_max=400.0, alpha=1.0, seed=456, init_filter=False
    )
    gen2 = noise.alpha_noise(
        f_sample=1000.0, f_min=10.0, f_max=400.0, alpha=1.0, seed=456, init_filter=False
    )

    series1 = gen1.get_series(1000)
    series2 = gen2.get_series(1000)

    np.testing.assert_array_equal(series1, series2)


@pytest.mark.parametrize("alpha", [0.5, 1.0, 1.5, 2.0])
def test_alpha_noise_spectral_slope(alpha, n_samples_large):
    """
    Validates the core feature of alpha_noise: that the generated noise has
    the correct spectral slope in the frequency domain.

    This test generates a long noise series, computes its Power Spectral
    Density (PSD), and performs a linear regression on the log-log plot of
    the PSD to verify that its slope is approximately -alpha.

    Parameters
    ----------
    alpha : float
        The spectral exponent to test.
    n_samples_large : int
        The number of samples to generate, provided by the fixture.
    """
    f_samp = 10000.0
    f_min = 20.0
    f_max = 4000.0

    # Generate a long series for good frequency resolution and statistics
    gen = noise.alpha_noise(f_samp, f_min, f_max, alpha=alpha, seed=int(alpha * 100))
    series = gen.get_series(n_samples_large)

    # Calculate the Power Spectral Density using Welch's method
    freqs, psd = welch(series, fs=f_samp, nperseg=n_samples_large // 16)

    # We only fit the slope in the region where it should be 1/f^alpha,
    # avoiding the filter transition bands at the edges.
    fit_mask = (freqs > f_min * 2) & (freqs < f_max / 2) & (psd > 0)

    # Perform a linear regression on the log10-transformed data
    log_freqs = np.log10(freqs[fit_mask])
    log_psd = np.log10(psd[fit_mask])

    # The slope of the line in log-log space is the spectral index
    result = linregress(log_freqs, log_psd)

    # For a PSD proportional to 1/f^alpha, the log-log slope is -alpha
    expected_slope = -alpha

    # Assert that the measured slope is close to the expected slope.
    # A generous tolerance is used because this is a statistical test on a
    # random process.
    assert result.slope == pytest.approx(expected_slope, abs=0.15)


def _two_sided_level(series, f_samp, alpha, band):
    """Mean of the two-sided Welch PSD times f**alpha over ``band``.

    Welch returns a one-sided density, so the two-sided PSD is half of it.
    The arithmetic mean keeps the estimator unbiased, unlike the median.
    """
    freqs, psd_one_sided = welch(series, fs=f_samp, nperseg=2**15)
    mask = (freqs >= band[0]) & (freqs <= band[1])
    return np.mean(psd_one_sided[mask] / 2.0 * freqs[mask] ** alpha)


@pytest.mark.parametrize("alpha", [0.01, 0.5, 1.0, 1.5, 2.0])
def test_alpha_noise_absolute_level(alpha):
    """
    The two-sided PSD of alpha_noise is f**-alpha, i.e. 1.0 at 1 Hz.

    The band starts a decade above f_min, where the first-order corner is
    negligible, and stops at fs / 40, where bilinear warping is negligible.
    """
    f_samp = 1000.0
    gen = noise.alpha_noise(f_samp, 0.1, 500.0, alpha=alpha, seed=7)
    series = gen.get_series(2**21)

    level = _two_sided_level(series, f_samp, alpha, band=(1.0, 25.0))
    assert level == pytest.approx(1.0, rel=0.03)


def test_pink_noise_absolute_level():
    """The two-sided PSD of pink_noise is 1/f, i.e. 1.0 at 1 Hz."""
    f_samp = 1000.0
    gen = noise.pink_noise(f_samp, 0.1, 500.0, seed=8)
    series = gen.get_series(2**21)

    level = _two_sided_level(series, f_samp, 1.0, band=(1.0, 25.0))
    assert level == pytest.approx(1.0, rel=0.03)


def test_red_noise_absolute_level():
    """The two-sided PSD of red_noise is 1/f**2, i.e. 1.0 at 1 Hz."""
    f_samp = 1000.0
    gen = noise.red_noise(f_samp, 0.1, seed=9)
    series = gen.get_series(2**21)

    level = _two_sided_level(series, f_samp, 2.0, band=(1.0, 25.0))
    assert level == pytest.approx(1.0, rel=0.03)


def test_red_noise_spectral_slope(n_samples_large):
    """
    Tests that the specialized red_noise generator produces a spectrum with
    a slope of approximately -2 (i.e., 1/f^2).
    """
    f_samp = 10000.0
    f_min = 20.0

    gen = noise.red_noise(f_samp, f_min, seed=222)
    series = gen.get_series(n_samples_large)

    freqs, psd = welch(series, fs=f_samp, nperseg=n_samples_large // 16)

    # Fit the slope above the corner frequency, in the roll-off region
    fit_mask = (freqs > f_min * 2) & (freqs < f_samp / 4) & (psd > 0)

    log_freqs = np.log10(freqs[fit_mask])
    log_psd = np.log10(psd[fit_mask])

    result = linregress(log_freqs, log_psd)

    # Red noise has a 1/f^2 spectrum, so the slope should be -2
    expected_slope = -2.0
    # The new implementation should be more accurate, so we can tighten the tolerance.
    assert result.slope == pytest.approx(expected_slope, abs=0.1)


def _stream_factories():
    """Fresh generators. Colored cases cover both filter-settling choices."""
    factories = [("white", lambda: noise.white_noise(256.0, psd=0.25, seed=123))]
    for init_filter, tag in ((True, "settled"), (False, "cold")):
        factories.append(
            (
                f"red-{tag}",
                lambda init_filter=init_filter: noise.red_noise(
                    256.0, 1.0, init_filter=init_filter, seed=123
                ),
            )
        )
        factories.append(
            (
                f"pink-{tag}",
                lambda init_filter=init_filter: noise.pink_noise(
                    256.0, 1.0, 64.0, init_filter=init_filter, seed=123
                ),
            )
        )
        factories.append(
            (
                f"alpha-{tag}",
                lambda init_filter=init_filter: noise.alpha_noise(
                    256.0, 1.0, 64.0, 1.5, init_filter=init_filter, seed=123
                ),
            )
        )
    return factories


@pytest.mark.parametrize(
    ("name", "make"), _stream_factories(), ids=[name for name, _ in _stream_factories()]
)
def test_mixed_reads_match_one_block(name, make):
    """Scalar and block reads on one generator stay in sample order.

    The reference is one ``get_series`` on a fresh generator with the same
    seed. Equality is sample for sample: both sides draw and filter the
    same stream.
    """
    del name
    length = 8203
    ref = make().get_series(length)

    gen = make()
    parts = [
        np.array([gen.get_sample()]),
        gen.get_series(3),
        np.array([gen.get_sample()]),
        gen.get_series(4091),
        gen.get_series(4096),
    ]
    with pytest.raises(ValueError):
        gen.get_series(-1)
    with pytest.raises(ValueError):
        gen.get_series(int(np.iinfo(np.intp).max) + 1)
    with pytest.raises(TypeError):
        gen.get_series(1.5)
    empty = gen.get_series(0)
    assert empty.shape == (0,)
    assert empty.dtype == np.float64
    parts.append(np.array([gen.get_sample()]))
    parts.append(gen.get_series(10))
    got = np.concatenate(parts)
    np.testing.assert_array_equal(got, ref)

    block = make()
    np.testing.assert_array_equal(
        np.concatenate([block.get_series(3), block.get_series(length - 3)]), ref
    )

    scalar = make()
    np.testing.assert_array_equal(
        np.array([scalar.get_sample() for _ in range(4100)]), ref[:4100]
    )


def test_lfilter_cascade_scipy_parity_and_edge_cases(monkeypatch):
    """SciPy cascade fallback matches the Numba/Python loop and handles edge cases."""
    gen = noise.alpha_noise(
        f_sample=1000.0, f_min=0.1, f_max=400.0, alpha=1.3, init_filter=False, seed=42
    )
    a_c = gen._a_coeffs
    b_c = gen._b_coeffs
    M = a_c.shape[0]
    rng = np.random.default_rng(99)
    samples = rng.standard_normal(4096)
    init_zi = rng.standard_normal((M, 1))

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)

        # Parity against the reference loop (Numba when available, Python otherwise)
        zi_ref = init_zi.copy()
        y_ref, zf_ref = noise._lfilter_cascade_nb(samples, a_c, b_c, zi_ref)

        samples_orig = samples.copy()
        zi_sp = init_zi.copy()
        monkeypatch.setattr(core, "_NUMBA_ENABLED", False)
        y_sp, zf_sp = noise._numba_lfilter_cascade(samples, a_c, b_c, zi_sp)

        # Input untouched, zi_states mutated in place and returned, float64 preserved
        np.testing.assert_array_equal(samples, samples_orig)
        assert zf_sp is zi_sp
        assert y_sp.dtype == np.float64
        y_scale = float(np.max(np.abs(y_ref)))
        zi_scale = float(np.max(np.abs(zf_ref)))
        np.testing.assert_allclose(y_sp, y_ref, rtol=1e-12, atol=1e-12 * y_scale)
        np.testing.assert_allclose(zf_sp, zf_ref, rtol=1e-12, atol=1e-12 * zi_scale)

        # Chunked stateful streaming matches single-call bit-for-bit
        zi_chunk = init_zi.copy()
        parts = []
        pos = 0
        for sz in (1, 2, 17, 1000, 3076):
            yp, zi_chunk = noise._lfilter_cascade_scipy(
                samples[pos : pos + sz], a_c, b_c, zi_chunk
            )
            parts.append(yp)
            pos += sz
        np.testing.assert_array_equal(np.concatenate(parts), y_sp)
        np.testing.assert_array_equal(zi_chunk, zf_sp)

        # Edge cases: M=0, N=0, N=1
        y_m0, zi_m0 = noise._lfilter_cascade_scipy(
            samples[:10],
            np.empty((0, 2), dtype=np.float64),
            np.empty((0, 2), dtype=np.float64),
            np.empty((0, 1), dtype=np.float64),
        )
        np.testing.assert_array_equal(y_m0, samples[:10])
        assert y_m0 is not samples[:10]
        assert zi_m0.shape == (0, 1)

        zi_n0 = init_zi.copy()
        y_n0, zf_n0 = noise._lfilter_cascade_scipy(
            np.empty(0, dtype=np.float64), a_c, b_c, zi_n0
        )
        assert y_n0.shape == (0,) and y_n0.dtype == np.float64
        np.testing.assert_array_equal(zf_n0, init_zi)

        zi_n1_ref = init_zi.copy()
        zi_n1_sp = init_zi.copy()
        y_n1_ref, _ = noise._lfilter_cascade_nb(samples[:1], a_c, b_c, zi_n1_ref)
        y_n1_sp, _ = noise._lfilter_cascade_scipy(samples[:1], a_c, b_c, zi_n1_sp)
        np.testing.assert_allclose(y_n1_sp, y_n1_ref, rtol=1e-13, atol=1e-15)
        np.testing.assert_allclose(zi_n1_sp, zi_n1_ref, rtol=1e-13, atol=1e-15)

        # Non-contiguous samples and zi_states
        strided_samples = rng.standard_normal(200)[::2]
        zi_big_ref = np.zeros((2 * M, 2), dtype=np.float64)
        zi_big_ref[::2, 0] = init_zi[:, 0]
        zi_big_sp = zi_big_ref.copy()
        y_nc_ref, _ = noise._lfilter_cascade_nb(
            strided_samples, a_c, b_c, zi_big_ref[::2, :1]
        )
        y_nc_sp, _ = noise._lfilter_cascade_scipy(
            strided_samples, a_c, b_c, zi_big_sp[::2, :1]
        )
        np.testing.assert_allclose(y_nc_sp, y_nc_ref, rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(
            zi_big_sp[::2, :1], zi_big_ref[::2, :1], rtol=1e-12, atol=1e-14
        )

        # Float32 dtype preservation when all inputs are float32
        y_f32, zi_f32 = noise._lfilter_cascade_scipy(
            samples[:64].astype(np.float32),
            a_c.astype(np.float32),
            b_c.astype(np.float32),
            np.zeros((M, 1), dtype=np.float32),
        )
        assert y_f32.dtype == np.float32
        assert zi_f32.dtype == np.float32

    # Non-finite (+/-Inf) input and unstable-pole overflow match _lfilter_cascade_nb
    a_inf = np.array([[1.0, 1.0]], dtype=np.float64)
    b_inf = np.array([[1.0, -1.0]], dtype=np.float64)
    for sign in (1.0, -1.0):
        x_inf = np.array([sign * np.inf, 1.0, 1.0], dtype=np.float64)
        zi_nb = np.zeros((1, 1), dtype=np.float64)
        zi_sp = np.zeros((1, 1), dtype=np.float64)
        y_nb, zf_nb = noise._lfilter_cascade_nb(x_inf, a_inf, b_inf, zi_nb)
        y_sp, zf_sp = noise._lfilter_cascade_scipy(x_inf, a_inf, b_inf, zi_sp)
        np.testing.assert_array_equal(y_sp, y_nb)
        np.testing.assert_array_equal(zf_sp, zf_nb)

    # Unstable-pole finite overflow: Inf must stay Inf, not turn into NaN
    a_ovf = np.array([[1.0, 0.0]], dtype=np.float64)
    b_ovf = np.array([[1.0, -2.0]], dtype=np.float64)
    x_ovf = np.ones(1100, dtype=np.float64)
    zi_ovf_nb = np.zeros((1, 1), dtype=np.float64)
    zi_ovf_sp = np.zeros((1, 1), dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        y_ovf_nb, zf_ovf_nb = noise._lfilter_cascade_nb(x_ovf, a_ovf, b_ovf, zi_ovf_nb)
        y_ovf_sp, zf_ovf_sp = noise._lfilter_cascade_scipy(
            x_ovf, a_ovf, b_ovf, zi_ovf_sp
        )
    np.testing.assert_array_equal(y_ovf_sp, y_ovf_nb)
    np.testing.assert_array_equal(zf_ovf_sp, zf_ovf_nb)
