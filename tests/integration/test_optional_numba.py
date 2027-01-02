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
"""Planning, spectra, and noise with Numba missing or unable to load."""

from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pytest
from numpy.testing import assert_allclose

from speckit import SpectrumAnalyzer, analysis, core, numba_status
from speckit.cli import _thread_count
from speckit.noise import pink_noise

_N = 8000
_FS = 20.0
_KW = {"Jdes": 40, "Kdes": 10, "win": "kaiser", "order": 0, "olap": 0.5}


def _series():
    return np.random.default_rng(0).standard_normal(_N)


def _estimate():
    analyzer = SpectrumAnalyzer(_series(), fs=_FS, **_KW)
    plan = analyzer.spectral_plan()
    result = analyzer.compute()
    index = len(result.f) // 2
    single = analyzer.compute_single_bin(float(result.f[index]), L=int(result.L[index]))
    pink = pink_noise(f_sample=_FS, f_min=0.2, f_max=8.0, seed=1).get_series(2048)
    return {
        "digest": plan.digest(),
        "Gxx": result.Gxx,
        "Gxx_dev": result.Gxx_dev,
        "nu": result.nu,
        "one_Gxx": single.Gxx,
        "one_Gxx_dev": single.Gxx_dev,
        "pink": pink,
    }


@pytest.mark.parametrize("error", ["ModuleNotFoundError", "RuntimeError"])
def test_optional_numba(tmp_path, error):
    """Missing and broken Numba installs must both select the NumPy kernels."""
    # Shadow Numba before the first import of SpecKit in a fresh interpreter.
    (tmp_path / "numba.py").write_text(f"raise {error}('Numba unavailable')\n")
    path = tmp_path / "fallback.npz"
    pythonpath = os.pathsep.join([str(tmp_path), *sys.path])
    subprocess.run(
        [sys.executable, __file__, str(path)],
        env={**os.environ, "PYTHONPATH": pythonpath},
        check=True,
    )
    expected = _estimate()
    with np.load(path) as data:
        assert data["digest"] == expected["digest"]
        assert_allclose(data["pink"], expected["pink"], rtol=1e-12, atol=1e-12)
        assert_allclose(data["nu"], expected["nu"], rtol=1e-14, atol=0)
        for key in ("Gxx", "Gxx_dev", "one_Gxx", "one_Gxx_dev"):
            assert_allclose(data[key], expected[key], rtol=5e-3, atol=5e-12)


def test_numba_status_follows_the_switch(monkeypatch):
    """The status names the load error, or says that Numba was switched off."""
    loaded = core._NUMBA_ERROR is None
    status = numba_status()
    assert status.enabled is core._NUMBA_ENABLED
    assert (status.reason is None) is status.enabled
    monkeypatch.setattr(core, "_NUMBA_ENABLED", False)
    status = numba_status()
    assert status.enabled is False
    assert ("switched off" in status.reason) is loaded


def test_import_with_matplotlib_exports_default_rc():
    """With Matplotlib installed, import speckit still exports default_rc."""
    import sys

    import speckit

    assert "matplotlib" in sys.modules
    assert "default_rc" in speckit.__all__
    assert speckit.default_rc["figure.dpi"] == 150


def test_import_without_matplotlib(tmp_path):
    """Estimates need no Matplotlib; only the plot style reports it missing."""
    # Shadow Matplotlib with a finder that behaves like a missing package.
    (tmp_path / "check.py").write_text(
        "import sys\n"
        "class Block:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name.partition('.')[0] == 'matplotlib':\n"
        "            raise ModuleNotFoundError(f'No module named {name!r}', name=name)\n"
        "sys.meta_path.insert(0, Block())\n"
        "import numpy as np\n"
        "import speckit\n"
        "from speckit import *\n"
        "assert 'matplotlib' not in sys.modules\n"
        "assert 'default_rc' not in speckit.__all__\n"
        "x = np.random.default_rng(0).standard_normal(2000)\n"
        "assert np.isfinite(speckit.compute_spectrum(x, fs=20.0).asd).all()\n"
        "try:\n"
        "    speckit.default_rc\n"
        "except ImportError as error:\n"
        "    assert 'Matplotlib' in str(error)\n"
        "else:\n"
        "    raise AssertionError('default_rc loaded')\n"
        "assert not hasattr(speckit, 'missing_name')\n"
    )
    subprocess.run(
        [sys.executable, str(tmp_path / "check.py")],
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
        check=True,
    )


def test_broken_matplotlib_still_fails_import(tmp_path):
    """An ImportError from Matplotlib is not treated as a missing install."""
    (tmp_path / "matplotlib.py").write_text(
        "raise ImportError('matplotlib is broken')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", "import speckit"],
        env={**os.environ, "PYTHONPATH": os.pathsep.join([str(tmp_path), *sys.path])},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "matplotlib is broken" in proc.stderr


def test_bin_stats_does_not_swallow_kernel_errors(monkeypatch):
    """A Numba kernel error leaves ``_bin_stats``; it does not fall back."""
    if not core._NUMBA_ENABLED:
        pytest.skip("Numba is not loaded")

    def boom(*args, **kwargs):
        raise RuntimeError("kernel compile failed")

    monkeypatch.setattr(core, "_stats_win_only_auto", boom)
    x = np.linspace(-1.0, 1.0, 64)
    starts = np.array([0, 16], dtype=np.int64)
    window = np.hanning(32)
    with pytest.raises(RuntimeError, match="kernel compile failed"):
        core._bin_stats(x, None, starts, 32, window, 0.2, -1, None)


def test_plan_kernel_errors_are_not_swallowed(monkeypatch):
    """A plan-wide kernel error leaves ``compute``; it does not fall back."""
    if not core._plan_kernel_enabled():
        pytest.skip("plan-wide Kaiser kernel needs Numba")

    def boom(*args, **kwargs):
        raise RuntimeError("plan kernel failed")

    monkeypatch.setattr(analysis, "_plan_kaiser_stats", boom)
    analyzer = SpectrumAnalyzer(_series(), fs=_FS, **_KW)
    with pytest.raises(RuntimeError, match="plan kernel failed"):
        analyzer.compute()


if __name__ == "__main__":
    assert not core._NUMBA_ENABLED
    status = numba_status()
    assert not status.enabled
    assert status.reason in (
        "ModuleNotFoundError: Numba unavailable",
        "RuntimeError: Numba unavailable",
    )
    assert _thread_count() == 1
    np.savez(sys.argv[1], **_estimate())
