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
"""Auto-spectrum ASD deviations and the analytic plot band."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from speckit import SpectrumAnalyzer, compute_spectrum

_FS = 20.0
_N = 8000
_PLAN = {
    "fs": _FS,
    "Jdes": 40,
    "Kdes": 10,
    "win": "kaiser",
    "psll": 200,
    "order": 0,
    "olap": 0.5,
    "scheduler": "vectorized_ltf",
}


def _series(seed: int = 0, scale: float = 1.0) -> np.ndarray:
    return scale * np.random.default_rng(seed).standard_normal(_N)


def _auto_result(x: np.ndarray):
    return SpectrumAnalyzer(x, **_PLAN).compute()


def _segment_count(result) -> np.ndarray:
    return np.fromiter(
        (np.asarray(starts).size for starts in result.D),
        dtype=np.int64,
        count=int(result.nf),
    )


def _analytic_asd_dev(result) -> np.ndarray:
    return result.Gxx_dev / 2 / np.sqrt(np.maximum(result.Gxx, 1e-300))


def _propagated_emp_asd_dev(result) -> np.ndarray:
    return result.Gxx_emp_dev / 2 / np.sqrt(np.maximum(result.Gxx, 1e-300))


def _band_vertices(ax) -> np.ndarray:
    assert ax.collections, "ASD error band was not drawn"
    return np.asarray(ax.collections[0].get_paths()[0].vertices, dtype=np.float64)


def test_asd_dev_matches_first_order_map_on_ordinary_series():
    result = _auto_result(_series())
    expected = _analytic_asd_dev(result)

    assert isinstance(result.asd_dev, np.ndarray)
    assert result.asd_dev.shape == result.f.shape
    assert result.asd_dev.dtype == np.float64
    assert_allclose(result.asd_dev, expected, rtol=0.0, atol=0.0)
    assert result.asd_dev is result.asd_dev
    assert "asd_dev" in dir(result)
    assert "asd_emp_dev" in dir(result)


def test_asd_emp_dev_is_nan_only_where_fewer_than_two_segments():
    result = _auto_result(_series())
    n_real = _segment_count(result)
    emp = result.asd_emp_dev
    propagated = _propagated_emp_asd_dev(result)

    assert isinstance(emp, np.ndarray)
    assert emp.shape == result.f.shape
    assert emp.dtype == np.float64
    assert np.any(n_real < 2)
    assert np.any(n_real >= 2)
    assert_array_equal(n_real, result.navg)
    assert_array_equal(n_real, result.K)

    unavailable = n_real < 2
    assert np.all(np.isnan(emp[unavailable]))
    assert_allclose(emp[~unavailable], propagated[~unavailable], rtol=0.0, atol=0.0)


def test_zero_power_keeps_zero_asd_deviation():
    result = _auto_result(np.zeros(_N, dtype=np.float64))
    n_real = _segment_count(result)

    assert np.all(result.Gxx == 0.0)
    assert np.all(result.asd == 0.0)
    assert np.all(result.asd_dev == 0.0)
    available = n_real >= 2
    assert np.all(result.asd_emp_dev[available] == 0.0)
    assert np.all(np.isnan(result.asd_emp_dev[~available]))


def test_near_zero_power_uses_the_1e_300_floor_only_in_the_square_root():
    result = _auto_result(_series(seed=1, scale=1e-151))
    floor = np.maximum(result.Gxx, 1e-300)

    assert np.all(result.Gxx < 1e-300)
    assert np.all(result.Gxx > 0.0)
    expected = result.Gxx_dev / 2 / np.sqrt(floor)
    unfloored = result.Gxx_dev / 2 / np.sqrt(result.Gxx)
    assert_allclose(result.asd_dev, expected, rtol=0.0, atol=0.0)
    assert np.all(result.asd_dev != unfloored)

    n_real = _segment_count(result)
    emp_expected = result.Gxx_emp_dev / 2 / np.sqrt(floor)
    available = n_real >= 2
    assert_allclose(
        result.asd_emp_dev[available],
        emp_expected[available],
        rtol=0.0,
        atol=0.0,
    )


def test_cross_spectrum_asd_deviations_are_none():
    x = _series(seed=2)
    y = _series(seed=3)
    result = compute_spectrum(np.vstack([x, y]), **_PLAN)

    assert result.iscsd
    assert result.asd is None
    assert result.asd_dev is None
    assert result.asd_emp_dev is None
    assert result.Gxx_dev is not None
    assert result.Gxx_emp_dev is None


def test_single_bin_one_segment_and_many_segments():
    x = _series()
    analyzer = SpectrumAnalyzer(x, **_PLAN)
    full = analyzer.compute()

    one = analyzer.compute_single_bin(float(full.f[0]), L=int(full.L[0]))
    many = analyzer.compute_single_bin(float(full.f[-1]), L=int(full.L[-1]))

    assert one.nf == 1
    assert int(_segment_count(one)[0]) == 1
    assert_allclose(one.asd_dev, _analytic_asd_dev(one), rtol=0.0, atol=0.0)
    assert np.isnan(one.asd_emp_dev[0])
    assert one.Gxx_emp_dev[0] == 0.0

    assert many.nf == 1
    assert int(_segment_count(many)[0]) >= 2
    assert_allclose(many.asd_dev, _analytic_asd_dev(many), rtol=0.0, atol=0.0)
    assert_allclose(
        many.asd_emp_dev,
        _propagated_emp_asd_dev(many),
        rtol=0.0,
        atol=0.0,
    )


def test_asd_plot_band_uses_the_public_asd_dev_array():
    result = _auto_result(_series())
    sigma = 2
    fig, ax = result.plot(which="asd", errors=True, sigma=sigma)
    try:
        verts = _band_vertices(ax)
        n = result.f.size
        lower = verts[1 : n + 1, 1]
        upper = verts[n + 2 : 2 * n + 2, 1][::-1]
        assert_allclose(verts[1 : n + 1, 0], result.f, rtol=0.0, atol=0.0)
        assert_allclose(lower, result.asd - sigma * result.asd_dev, rtol=0.0, atol=0.0)
        assert_allclose(upper, result.asd + sigma * result.asd_dev, rtol=0.0, atol=0.0)

        planted = np.full(result.f.shape, 0.25, dtype=np.float64)
        result._cache["asd_dev"] = planted
        fig2, ax2 = result.plot(which="asd", errors=True, sigma=1)
        try:
            planted_verts = _band_vertices(ax2)
            planted_lower = planted_verts[1 : n + 1, 1]
            planted_upper = planted_verts[n + 2 : 2 * n + 2, 1][::-1]
            assert_allclose(planted_lower, result.asd - planted, rtol=0.0, atol=0.0)
            assert_allclose(planted_upper, result.asd + planted, rtol=0.0, atol=0.0)
        finally:
            plt.close(fig2)
    finally:
        plt.close(fig)


def test_to_dataframe_includes_auto_asd_deviations():
    pytest.importorskip("pandas")
    result = _auto_result(_series())
    frame = result.to_dataframe()

    assert "asd_dev" in frame.columns
    assert "asd_emp_dev" in frame.columns
    assert_allclose(frame["asd_dev"].to_numpy(), result.asd_dev, rtol=0.0, atol=0.0)
    emp = frame["asd_emp_dev"].to_numpy()
    n_real = _segment_count(result)
    assert np.all(np.isnan(emp[n_real < 2]))
    assert_allclose(
        emp[n_real >= 2], result.asd_emp_dev[n_real >= 2], rtol=0.0, atol=0.0
    )


def test_hann_overlap_keeps_empirical_asd_when_nu_over_two_is_below_two():
    rng = np.random.default_rng(4)
    x = rng.standard_normal(8_000)
    result = SpectrumAnalyzer(
        x, 200.0, win="hann", olap=0.75, order=-1, Jdes=40, Kdes=10
    ).compute()
    n_real = _segment_count(result)
    short = (n_real >= 2) & (0.5 * result.nu < 2.0)

    assert np.any(n_real < 2)
    assert np.any(short)
    assert np.all(np.isnan(result.asd_emp_dev[n_real < 2]))
    assert np.all(np.isfinite(result.asd_emp_dev[short]))
    assert_allclose(
        result.asd_emp_dev[n_real >= 2],
        _propagated_emp_asd_dev(result)[n_real >= 2],
        rtol=0.0,
        atol=0.0,
    )
