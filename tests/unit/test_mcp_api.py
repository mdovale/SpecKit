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
"""Plan, archive, probe, and band summaries for the MCP tools."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys

import numpy as np
import pytest

from speckit import SpectrumAnalyzer, compute_single_bin
from speckit import compute_spectrum as library_spectrum
from speckit.mcp_api import compute_spectrum, plan_spectrum, probe_bin, read_spectrum
from speckit.noise import white_noise
from speckit.plan import SpectralPlan
from speckit.spectral import integral_rms

_REPORT_INT = ("nf", "L_min", "L_max", "n_k1", "n_L_at_bound")
_REPORT_FLOAT = ("f_min", "f_max", "K_median", "olap_min", "olap_max")


@pytest.fixture(scope="module")
def white(tmp_path_factory):
    """Seeded white series, its library spectrum, and its plan."""
    folder = tmp_path_factory.mktemp("white")
    series = white_noise(f_sample=10.0, psd=4.0, seed=0).get_series(2**16)
    path = folder / "series.npy"
    np.save(path, series)
    spectrum = library_spectrum(series, 10.0)
    plan = SpectrumAnalyzer(series, 10.0).spectral_plan()
    return {"x": series, "path": path, "sp": spectrum, "plan": plan}


@pytest.fixture(scope="module")
def archive(white, tmp_path_factory):
    """One-sided archive from the white series."""
    folder = tmp_path_factory.mktemp("archive")
    out = folder / "spectrum.npz"
    payload = compute_spectrum(str(white["path"]), 10.0, out=str(out))
    return {"out": out, "payload": payload}


def _float_bytes(array):
    return np.ascontiguousarray(array, dtype=np.float64).tobytes()


def _int_bytes(array):
    return np.ascontiguousarray(array, dtype=np.int64).tobytes()


def _assert_no_bin_array(payload, nf):
    def walk(value):
        assert not isinstance(value, np.ndarray)
        if isinstance(value, dict):
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            assert len(value) != nf
            for item in value:
                walk(item)

    walk(payload)


def test_plan_matches_spectral_plan(white, tmp_path):
    payload = plan_spectrum(str(white["path"]), 10.0)
    facts = white["plan"].report()
    for key in _REPORT_INT:
        assert payload[key] == int(facts[key])
    for key in _REPORT_FLOAT:
        assert payload[key] == float(facts[key])
    expected_work = int((white["plan"].L.astype(object) * white["plan"].K).sum())
    assert payload["work"] == expected_work
    assert payload["work"] == 67821955
    assert payload["nf"] == 255
    assert payload["L_min"] == 97
    assert payload["L_max"] == 65536
    assert payload["K_median"] == 203
    assert payload["n_k1"] == 2
    assert payload["n_L_at_bound"] == 2
    assert payload["plan_sha256"] == white["plan"].digest()
    raw = np.ascontiguousarray(white["x"], dtype="<f8").tobytes()
    assert payload["data_sha256"] == hashlib.sha256(raw).hexdigest()
    assert payload["psd"] == "one-sided"
    json.dumps(payload)
    assert list(tmp_path.glob("*.npz")) == []


def test_plan_does_not_compute(white, monkeypatch):
    def boom(self):
        raise AssertionError("compute")

    monkeypatch.setattr(SpectrumAnalyzer, "compute", boom)
    payload = plan_spectrum(str(white["path"]), 10.0)
    assert payload["plan_sha256"] == white["plan"].digest()


def test_plan_json_round_trip(white, tmp_path):
    dest = tmp_path / "plan.json"
    payload = plan_spectrum(str(white["path"]), 10.0, plan_json=str(dest))
    restored = SpectralPlan.from_json(dest.read_text())
    assert restored.digest() == payload["plan_sha256"]


def test_compute_archive_matches_library(white, archive):
    payload = archive["payload"]
    spectrum = white["sp"]
    with np.load(archive["out"], allow_pickle=False) as saved:
        assert _float_bytes(saved["f"]) == _float_bytes(spectrum.f)
        assert _float_bytes(saved["Gxx"]) == _float_bytes(spectrum.Gxx)
        assert _float_bytes(saved["nu"]) == _float_bytes(spectrum.nu)
        assert _int_bytes(saved["L"]) == _int_bytes(spectrum.L)
        assert _int_bytes(saved["K"]) == _int_bytes(spectrum.K)
        meta = json.loads(saved["meta"].item())
    assert meta["psd"] == "one-sided"
    assert meta["csd"] == "X*conj(Y)"
    assert meta["archive_schema"] == 1
    assert meta["plan_sha256"] == payload["plan_sha256"] == white["plan"].digest()
    raw = np.ascontiguousarray(white["x"], dtype="<f8").tobytes()
    assert meta["data_sha256"] == hashlib.sha256(raw).hexdigest()
    assert payload["out"] == str(archive["out"])
    assert "elapsed_s" in payload
    _assert_no_bin_array(payload, payload["nf"])
    json.dumps(payload)


def test_read_band_and_nearest(white, archive):
    spectrum = white["sp"]
    read = read_spectrum(str(archive["out"]), fmin=1.0, fmax=2.0, freq=1.0)
    assert read["meta"]["plan_sha256"] == archive["payload"]["plan_sha256"]
    freq = np.asarray(spectrum.f, dtype=np.float64)
    gxx = np.asarray(spectrum.Gxx, dtype=np.float64)
    mask = (freq >= 1.0) & (freq <= 2.0)
    assert read["gxx_over_2_median"] == float(np.median(gxx[mask] / 2.0))
    assert read["rms"] == float(integral_rms(freq, np.sqrt(gxx), (1.0, 2.0)))
    index = int(np.argmin(np.abs(freq - 1.0)))
    assert read["nearest"]["f"] == float(freq[index])
    assert read["nearest"]["Gxx"] == float(gxx[index])
    assert "rms" in read


def test_probe_bin_matches_library(white):
    got = probe_bin(str(white["path"]), 10.0, 1.0, L=1000)
    single = compute_single_bin(white["x"], 10.0, freq=1.0, L=1000)
    gxx = float(np.asarray(single.Gxx, dtype=np.float64).reshape(-1)[0])
    assert got["Gxx"] == gxx
    assert got["nu"] == float(np.asarray(single.nu, dtype=np.float64).reshape(-1)[0])
    assert got["L"] == int(np.asarray(single.L).reshape(-1)[0])
    assert got["K"] == int(np.asarray(single.K).reshape(-1)[0])
    assert got["asd"] == float(np.sqrt(np.asarray(gxx)))


def test_nonfinite_raises_and_keeps_archive(tmp_path):
    out = tmp_path / "spectrum.npz"
    out.write_bytes(b"keep")
    series = np.ones(32)
    series[3] = np.nan
    path = tmp_path / "bad.npy"
    np.save(path, series)
    with pytest.raises(ValueError, match="1 non-finite"):
        compute_spectrum(str(path), 10.0, out=str(out))
    assert out.read_bytes() == b"keep"


def test_missing_zero_records_one_replacement(tmp_path):
    series = white_noise(f_sample=10.0, psd=4.0, seed=1).get_series(2**12).copy()
    series[4] = np.nan
    path = tmp_path / "nan.npy"
    np.save(path, series)
    out = tmp_path / "spectrum.npz"
    payload = compute_spectrum(str(path), 10.0, out=str(out), missing="zero")
    assert payload["n_replaced"] == 1
    with np.load(out, allow_pickle=False) as saved:
        assert np.isfinite(saved["Gxx"]).all()
        meta = json.loads(saved["meta"].item())
    assert meta["n_replaced"] == 1


def test_two_channels(tmp_path):
    x_series = white_noise(f_sample=10.0, psd=4.0, seed=0).get_series(2**12)
    y_series = white_noise(f_sample=10.0, psd=4.0, seed=1).get_series(2**12)
    both = np.vstack([x_series, y_series])
    wide = tmp_path / "wide.npy"
    tall = tmp_path / "tall.npy"
    np.save(wide, both)
    np.save(tall, both.T)
    wide_plan = plan_spectrum(str(wide), 10.0, layout="channels")
    tall_plan = plan_spectrum(str(tall), 10.0, layout="channels")
    assert wide_plan["channels"] == 2
    assert wide_plan["plan_sha256"] == tall_plan["plan_sha256"]
    assert wide_plan["data_sha256"] == tall_plan["data_sha256"]
    spectrum = library_spectrum(both, 10.0)
    out = tmp_path / "cross.npz"
    compute_spectrum(str(wide), 10.0, out=str(out), layout="channels")
    with np.load(out, allow_pickle=False) as saved:
        assert _float_bytes(saved["Gyy"]) == _float_bytes(spectrum.Gyy)
        got = np.ascontiguousarray(saved["Gxy"], dtype=np.complex128)
        expected = np.ascontiguousarray(spectrum.Gxy, dtype=np.complex128)
        assert got.tobytes() == expected.tobytes()
    read = read_spectrum(str(out), fmin=1.0, fmax=2.0)
    assert "rms" not in read
    assert "gxy_re_median" in read
    assert "gxy_im_median" in read
    got = probe_bin(str(wide), 10.0, 1.0, L=200, layout="channels")
    single = compute_single_bin(both, 10.0, freq=1.0, L=200)
    assert got["Gxx"] == float(np.asarray(single.Gxx, dtype=np.float64).reshape(-1)[0])
    assert "Gxy_re" in got
    assert "Gxy_im" in got


def test_two_columns_without_layout_names_shapes(tmp_path):
    path = tmp_path / "two.npy"
    np.save(path, np.zeros((8, 2)))
    with pytest.raises(ValueError, match=r"\(2, N\)"):
        plan_spectrum(str(path), 10.0)


def test_import_speckit_does_not_load_mcp():
    script = (
        "import speckit, sys\n"
        "assert 'speckit.mcp_api' not in sys.modules\n"
        "assert 'speckit.mcp_server' not in sys.modules\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, proc.stderr


def test_mcp_api_does_not_import_mcp():
    script = (
        "import speckit.mcp_api, sys\n"
        "names = [name for name in sys.modules if name == 'mcp'\n"
        "        or name.startswith('mcp.')]\n"
        "assert names == []\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, proc.stderr


def test_main_names_the_extra_when_mcp_is_missing():
    script = (
        "import builtins\n"
        "real = builtins.__import__\n"
        "def guard(name, globals=None, locals=None, fromlist=(), level=0):\n"
        "    if name == 'mcp' or name.startswith('mcp.'):\n"
        "        raise ImportError('blocked')\n"
        "    return real(name, globals, locals, fromlist, level)\n"
        "builtins.__import__ = guard\n"
        "from speckit.mcp_server import main\n"
        "raise SystemExit(main())\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 1
    assert "speckit[mcp]" in proc.stderr
