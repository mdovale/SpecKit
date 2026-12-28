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
"""Numba and NumPy parity for one-sided ASD, widths and band edges."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from speckit import SpectrumAnalyzer, core

_N = 8000
_FS = 20.0
_KW = {
    "Jdes": 40,
    "Kdes": 10,
    "win": "kaiser",
    "psll": 200,
    "order": 0,
    "olap": 0.5,
    "scheduler": "vectorized_ltf",
}
# rtol=1e-9 and atol=1e-11. These bounds belong to this record and its
# scale. Against the committed macOS arm64 Numba reference, f, K, nu and
# the NaN positions matched exactly, and the plan digest matched
# 8d2f75b3afe7c9f90e032e53cf8a4fa5abb659cb717def1325837126e8a93885.
# Largest absolute error, relative error, and fraction of the limit:
# macOS arm64 Numba, Python 3.14.2, NumPy 2.4.6, Numba 0.68.1:
#   0, 0, 0.
# macOS arm64 NumPy fallback, Python 3.14.2, NumPy 2.4.6:
#   1.625422e-12, 9.248024e-12, 0.006267.
# Windows x64 Numba, Python 3.13.14, NumPy 2.5.5, Numba 0.68.1:
#   3.108624e-15, 2.186319e-14, 1.789e-5.
# Windows x64 NumPy fallback, Python 3.13.14, NumPy 2.5.5:
#   1.625367e-12, 9.250169e-12, 0.006268.
# Pyodide 314.0.8 NumPy fallback, Python 3.14.2, NumPy 2.4.6,
# Chromium 150.0.7871.250: 1.624978e-12, 9.253965e-12, 0.006271.
# In-process Numba versus NumPy used 1.625422e-12, 9.248024e-12,
# 0.006267 on macOS arm64 and 1.624700e-12, 9.250334e-12, 0.006268
# on Windows x64.
_RTOL = 1e-9
_ATOL = 1e-11
_DIGEST = "8d2f75b3afe7c9f90e032e53cf8a4fa5abb659cb717def1325837126e8a93885"
_REF_PATH = (
    Path(__file__).resolve().parent / "data" / "asd_parity_macos_arm64_numba.json"
)


def _estimate():
    x = np.random.default_rng(0).standard_normal(_N)
    analyzer = SpectrumAnalyzer(x, fs=_FS, **_KW)
    return analyzer.spectral_plan(), analyzer.compute()


def _curves(result):
    curves = {"asd": result.asd}
    for name in ("asd_dev", "asd_emp_dev"):
        width = getattr(result, name)
        curves[name] = width
        curves[f"{name} lower"] = result.asd - width
        curves[f"{name} upper"] = result.asd + width
    return curves


def _from_hex(values):
    """Return a float64 array from ``float.hex()`` strings, with ``nan`` kept."""
    out = np.empty(len(values), dtype=np.float64)
    for i, text in enumerate(values):
        out[i] = np.nan if text == "nan" else float.fromhex(text)
    return out


def _load_reference():
    """Load the macOS arm64 Numba ASD reference stored as hex float64."""
    with _REF_PATH.open(encoding="utf-8") as handle:
        return json.load(handle)


def _assert_curve_parity(name, actual, expected, freq):
    """Fail with the worst bin when ``actual`` leaves the ASD parity bound."""
    np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected))
    error = np.abs(actual - expected)
    limit = _ATOL + _RTOL * np.abs(expected)
    i = np.nanargmax(error / limit)
    if error[i] > limit[i]:
        relative = error[i] / abs(expected[i]) if expected[i] else np.inf
        pytest.fail(
            f"{name}: bin {i} at {freq[i]:.12g} Hz, "
            f"abs {error[i]:.6e}, rel {relative:.6e}, limit {limit[i]:.6e}"
        )


def test_asd_fixture_arrays():
    """Run on the installed backend, including a Numba-free environment."""
    _, result = _estimate()
    assert result.f.size == 33
    assert result.f[0] == 0.0025
    assert result.K[0] == 1
    for name, values in _curves(result).items():
        assert values.shape == result.f.shape
        assert values.dtype == np.float64
        if name.startswith("asd_emp_dev"):
            np.testing.assert_array_equal(np.isnan(values), result.K < 2)
            values = values[result.K >= 2]
        assert np.isfinite(values).all()


@pytest.mark.skipif(not core._NUMBA_ENABLED, reason="Numba is not loaded")
def test_asd_numba_numpy_parity(monkeypatch):
    """Numba and NumPy ASD arrays agree on the seeded 8000-sample fixture."""
    plan_nb, result_nb = _estimate()

    calls = {"n": 0}
    fallback = core._stats_detrend0_auto_np

    def spy(*args, **kwargs):
        calls["n"] += 1
        return fallback(*args, **kwargs)

    monkeypatch.setattr(core, "_stats_detrend0_auto_np", spy)
    monkeypatch.setattr(core, "_NUMBA_ENABLED", False, raising=True)
    plan_np, result_np = _estimate()
    assert calls["n"] == result_np.f.size
    assert plan_nb.digest() == plan_np.digest()
    np.testing.assert_array_equal(result_nb.f, result_np.f)
    np.testing.assert_array_equal(result_nb.K, result_np.K)
    actual = _curves(result_np)
    for name, expected in _curves(result_nb).items():
        _assert_curve_parity(name, actual[name], expected, result_nb.f)


def test_asd_macos_arm64_reference():
    """Installed-backend ASD arrays match the committed macOS arm64 Numba reference."""
    ref = _load_reference()
    plan, result = _estimate()
    assert result.f.size == 33
    assert ref["n_bins"] == 33
    assert plan.digest() == _DIGEST
    assert ref["digest"] == _DIGEST
    np.testing.assert_array_equal(result.f, _from_hex(ref["f"]))
    np.testing.assert_array_equal(result.K, np.asarray(ref["K"], dtype=result.K.dtype))
    np.testing.assert_array_equal(result.nu, _from_hex(ref["nu"]))
    actual = _curves(result)
    assert ref["arrays"].keys() == actual.keys()
    for name, hex_values in ref["arrays"].items():
        _assert_curve_parity(name, actual[name], _from_hex(hex_values), result.f)
