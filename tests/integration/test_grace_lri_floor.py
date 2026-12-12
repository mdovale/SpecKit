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
"""Median ASD of the GRACE-FO LRI record on 1–3 Hz."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat
from scipy.signal.windows import boxcar, hann, kaiser

from speckit import compute_spectrum
from speckit.flattop import HFT248D

_ROOT = Path(__file__).resolve().parents[2]
_CANDIDATES = (
    _ROOT / "notebooks" / "data.mat",
    _ROOT / "data.mat",
    _ROOT / "build" / "paper-data" / "grace_fo_rawphase.mat",
)
_FS = 9.664
_F_LO = 1.0
_F_HI = 3.0
_LEAKAGE = 10.0
_SHARE = 2.0
_WINDOWS = (
    ("boxcar", boxcar),
    ("hann", hann),
    ("kaiser", kaiser),
    ("HFT248D", HFT248D),
)


def _mat_path() -> Path:
    """First candidate whose header is a MAT-file, or raise to skip."""
    for path in _CANDIDATES:
        if not path.is_file():
            continue
        with path.open("rb") as handle:
            if handle.read(6) == b"MATLAB":
                return path
    checked = ", ".join(str(path.relative_to(_ROOT)) for path in _CANDIDATES)
    pytest.skip(f"neither GRACE MAT-file is present: {checked}")


def _median_asd(samples: np.ndarray, window):
    """Median one-sided ASD on 1–3 Hz, and the number of bins there."""
    result = compute_spectrum(
        samples,
        fs=_FS,
        win=window,
        olap=0.75,
        Jdes=1000,
        force_target_nf=True,
        scheduler="vectorized_ltf",
        num_patch_pts=100,
    )
    frequency = np.asarray(result.f, dtype=np.float64)
    band = (frequency >= _F_LO) & (frequency <= _F_HI)
    count = int(np.count_nonzero(band))
    if count == 0:
        raise AssertionError(f"no bins in [{_F_LO}, {_F_HI}] Hz")
    level = np.sqrt(np.asarray(result.Gxx, dtype=np.float64)[band])
    return float(np.median(level)), count


@pytest.mark.slow
def test_grace_lri_floor_rule():
    """Rectangular and Hann floors against the shared low-sidelobe level.

    The series is ``RawPhase[:, 0]`` at ``fs = 9.664``. The medians are
    the one-sided ASD on 1–3 Hz. All three comparisons have to hold:
    boxcar and Hann each more than 10 times ``HFT248D``, and Kaiser
    within a factor of 2 of ``HFT248D``. A missing MAT-file skips.
    """
    path = _mat_path()
    raw = np.asarray(loadmat(path)["RawPhase"], dtype=np.float64)
    samples = raw[:, 0]
    print(f"path={path.relative_to(_ROOT)} N={samples.shape[0]} fs={_FS}")
    medians = {}
    counts = {}
    for name, window in _WINDOWS:
        medians[name], counts[name] = _median_asd(samples, window)
        print(f"  {name} bins={counts[name]} median={medians[name]:.6g}")
    box_ratio = medians["boxcar"] / medians["HFT248D"]
    hann_ratio = medians["hann"] / medians["HFT248D"]
    share = max(medians["kaiser"], medians["HFT248D"]) / min(
        medians["kaiser"], medians["HFT248D"]
    )
    print(f"  A_box/A_hft={box_ratio:.6g}")
    print(f"  A_hann/A_hft={hann_ratio:.6g}")
    print(f"  kaiser/HFT248D={share:.6g}")
    selected = box_ratio > _LEAKAGE and hann_ratio > _LEAKAGE and share < _SHARE
    print("selected" if selected else "selected none")
    assert f"{medians['boxcar']:.6g}" == "0.166543"
    assert f"{medians['hann']:.6g}" == "1.81131e-05"
    assert f"{medians['kaiser']:.6g}" == "1.99795e-10"
    assert f"{medians['HFT248D']:.6g}" == "1.78007e-10"
    assert selected
