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
"""Command-line spectrum archive, picture, and refusals."""

from __future__ import annotations

import hashlib
import io
import json
import signal
import subprocess
import sys

import numpy as np
import pytest

from speckit import SpectrumAnalyzer, compute_spectrum
from speckit.cli import main
from speckit.noise import white_noise
from speckit.plan import SpectralPlan


@pytest.fixture(scope="module")
def white(tmp_path_factory):
    """Seeded white series and the library spectrum it must match."""
    folder = tmp_path_factory.mktemp("white")
    series = white_noise(f_sample=10.0, psd=4.0, seed=0).get_series(2**16)
    path = folder / "series.npy"
    np.save(path, series)
    spectrum = compute_spectrum(series, 10.0)
    digest = SpectrumAnalyzer(series, 10.0).spectral_plan().digest()
    return {"x": series, "path": path, "sp": spectrum, "digest": digest}


def _float_bytes(array):
    return np.ascontiguousarray(array, dtype=np.float64).tobytes()


def _int_bytes(array):
    return np.ascontiguousarray(array, dtype=np.int64).tobytes()


def test_subprocess_archive_matches_compute_spectrum(white, tmp_path):
    out = tmp_path / "spectrum.npz"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "speckit",
            "spectrum",
            str(white["path"]),
            "--fs",
            "10",
            "--out",
            str(out),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout == f"{out}\n"
    assert proc.stderr == ""
    with np.load(out, allow_pickle=False) as archive:
        assert _float_bytes(archive["f"]) == _float_bytes(white["sp"].f)
        assert _float_bytes(archive["Gxx"]) == _float_bytes(white["sp"].Gxx)
        assert _float_bytes(archive["nu"]) == _float_bytes(white["sp"].nu)
        assert _int_bytes(archive["L"]) == _int_bytes(white["sp"].L)
        assert _int_bytes(archive["K"]) == _int_bytes(white["sp"].K)
        meta = json.loads(archive["meta"].item())
    assert meta["plan_sha256"] == white["digest"]
    raw = np.ascontiguousarray(white["x"], dtype="<f8").tobytes()
    assert meta["data_sha256"] == hashlib.sha256(raw).hexdigest()
    assert meta["psd"] == "one-sided"


def test_plan_json_round_trip(white, tmp_path):
    path = tmp_path / "plan.json"
    code = main(
        [
            "spectrum",
            str(white["path"]),
            "--fs",
            "10",
            "--dry-run",
            "--plan-json",
            str(path),
        ]
    )
    assert code == 0
    restored = SpectralPlan.from_json(path.read_text(encoding="utf-8"))
    assert restored.digest() == white["digest"]


def test_stdout_table_matches_bytes(white, capsys):
    code = main(["spectrum", str(white["path"]), "--fs", "10", "--out", "-"])
    assert code == 0
    captured = capsys.readouterr()
    loaded = np.loadtxt(io.StringIO(captured.out))
    assert _float_bytes(loaded[:, 0]) == _float_bytes(white["sp"].f)
    assert _float_bytes(loaded[:, 1]) == _float_bytes(white["sp"].Gxx)
    assert _float_bytes(loaded[:, 2]) == _float_bytes(white["sp"].nu)


def test_dry_run_prints_digest_and_writes_nothing(white, tmp_path, capsys):
    out = tmp_path / "spectrum.npz"
    code = main(
        ["spectrum", str(white["path"]), "--fs", "10", "--dry-run", "--out", str(out)]
    )
    assert code == 0
    captured = capsys.readouterr()
    assert captured.out == white["digest"] + "\n"
    assert not out.exists()


def test_view_blocks_fit_eighty_columns(white, capsys, monkeypatch):
    monkeypatch.setenv("COLUMNS", "80")
    code = main(["spectrum", str(white["path"]), "--fs", "10", "--view"])
    assert code == 0
    err = capsys.readouterr().err
    assert "L=" in err
    assert "one-sided" in err
    assert white["digest"][:12] in err
    assert err.index("L=") < err.index("one-sided")
    assert "\x1b" not in err
    for line in err.splitlines():
        assert len(line) <= 80


def test_ascii_view_encodes(white, capsys, monkeypatch):
    monkeypatch.setenv("COLUMNS", "80")
    code = main(["spectrum", str(white["path"]), "--fs", "10", "--view", "--ascii"])
    assert code == 0
    capsys.readouterr().err.encode("ascii")


def test_nan_refuses_and_keeps_the_archive(white, tmp_path, capsys):
    series = white["x"].copy()
    series[3] = np.nan
    path = tmp_path / "nan.npy"
    np.save(path, series)
    out = tmp_path / "spectrum.npz"
    payload = b"keep-me"
    out.write_bytes(payload)
    code = main(["spectrum", str(path), "--fs", "10", "--out", str(out)])
    assert code == 1
    assert "1 non-finite" in capsys.readouterr().err
    assert out.read_bytes() == payload


def test_missing_zero_records_the_replacement(white, tmp_path):
    series = white["x"].copy()
    series[3] = np.nan
    path = tmp_path / "nan.npy"
    np.save(path, series)
    out = tmp_path / "spectrum.npz"
    code = main(
        [
            "spectrum",
            str(path),
            "--fs",
            "10",
            "--missing",
            "zero",
            "--out",
            str(out),
        ]
    )
    assert code == 0
    with np.load(out, allow_pickle=False) as archive:
        assert np.all(np.isfinite(archive["Gxx"]))
        meta = json.loads(archive["meta"].item())
    assert meta["n_replaced"] == 1


def test_two_columns_name_both_flags(tmp_path, capsys):
    path = tmp_path / "two.txt"
    path.write_text("0 1\n0.1 2\n0.2 3\n", encoding="utf-8")
    out = tmp_path / "spectrum.npz"
    code = main(["spectrum", str(path), "--fs", "10", "--out", str(out)])
    assert code == 2
    err = capsys.readouterr().err
    assert "--time-col" in err
    assert "--layout channels" in err


def test_missing_fs_is_usage():
    assert main(["spectrum", "series.npy"]) == 2


def test_time_column_accepts_a_uniform_grid_and_names_a_gap(tmp_path, capsys):
    n = 40
    fs = 10.0
    times = np.arange(n) / fs
    values = np.linspace(0.0, 1.0, n)
    path = tmp_path / "timed.txt"
    path.write_text(
        "".join(f"{t:.17g} {v:.17g}\n" for t, v in zip(times, values)),
        encoding="utf-8",
    )
    out = tmp_path / "spectrum.npz"
    code = main(
        [
            "spectrum",
            str(path),
            "--fs",
            "10",
            "--time-col",
            "0",
            "--out",
            str(out),
        ]
    )
    assert code == 0
    assert out.is_file()
    kept = [(t, v) for i, (t, v) in enumerate(zip(times, values)) if i != 12]
    path.write_text(
        "".join(f"{t:.17g} {v:.17g}\n" for t, v in kept),
        encoding="utf-8",
    )
    code = main(
        [
            "spectrum",
            str(path),
            "--fs",
            "10",
            "--time-col",
            "0",
            "--out",
            str(out),
        ]
    )
    assert code == 1
    assert "row 12" in capsys.readouterr().err


def test_nothing_to_do_is_usage(monkeypatch):
    monkeypatch.delenv("COLUMNS", raising=False)
    code = main(["spectrum", "series.npy", "--fs", "10"])
    assert code == 2


def test_help_fits_eighty_columns(capsys, monkeypatch):
    monkeypatch.setenv("COLUMNS", "80")
    code = main(["spectrum", "--help"])
    assert code == 0
    out = capsys.readouterr().out
    assert "one-sided" in out
    for line in out.splitlines():
        assert len(line) <= 80


def test_sigint_handler_is_restored(white, tmp_path):
    before = signal.getsignal(signal.SIGINT)
    out = tmp_path / "spectrum.npz"
    code = main(["spectrum", str(white["path"]), "--fs", "10", "--out", str(out)])
    assert code == 0
    assert signal.getsignal(signal.SIGINT) == before


def test_import_speckit_does_not_load_the_cli():
    script = (
        "import speckit, sys\n"
        "assert 'speckit.cli' not in sys.modules\n"
        "assert 'speckit.cli_view' not in sys.modules\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, proc.stderr


def test_command_does_not_import_pandas():
    script = (
        "import sys\n"
        "from speckit.cli import main\n"
        "main(['spectrum', '--help'])\n"
        "assert 'pandas' not in sys.modules\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, proc.stderr


def test_figure_with_two_channels_is_usage(tmp_path, capsys):
    code = main(
        [
            "spectrum",
            "series.npy",
            "--fs",
            "10",
            "--layout",
            "channels",
            "--figure",
            str(tmp_path / "fig.png"),
            "--out",
            str(tmp_path / "spectrum.npz"),
        ]
    )
    assert code == 2
    err = capsys.readouterr().err
    assert "channel 0" in err
