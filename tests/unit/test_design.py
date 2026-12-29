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
"""Requirement-driven design against plan diagnostics, without samples."""

from __future__ import annotations

import inspect

import numpy as np
import pytest

from speckit.analysis import SpectrumAnalyzer
from speckit.design import DesignResult, design_spectrum
from speckit.diagnostics import diagnose_plan

_FS = 200.0
_N = 4096
_DEFAULT = {
    "olap": "default",
    "bmin": 1.0,
    "Lmin": 1,
    "Jdes": 500,
    "Kdes": 100,
    "order": 0,
    "psll": 200.0,
    "win": "kaiser",
    "scheduler": "vectorized_ltf",
}


def _replay(settings, n, fs):
    analyzer = SpectrumAnalyzer(np.zeros(n), fs, **settings)
    return analyzer.spectral_plan()


def test_feasible_default_candidate_replays_digest_and_ranks_by_work():
    result = design_spectrum(
        N=1024,
        fs=256.0,
        band=(32.0, 96.0),
        max_relative_psd_std=0.40,
        max_spacing=4.0,
        candidates=[_DEFAULT, dict(_DEFAULT, win="hann", psll=None)],
    )
    assert isinstance(result, DesignResult)
    assert result.recommended is not None
    assert result.recommended.feasible
    assert result.recommended.diagnostics is not None
    assert result.recommended.settings["band"] == (32.0, 96.0)
    plan = _replay(result.recommended.settings, 1024, 256.0)
    assert plan.digest() == result.recommended.digest
    assert plan.digest() == result.recommended.diagnostics.plan.digest()
    works = [
        candidate.diagnostics.work
        for candidate in result.candidates
        if candidate.feasible
    ]
    assert works == sorted(works)
    assert result.recommended.diagnostics.work == min(works)
    assert "global optimum" in " ".join(result.reasons)


def test_infeasible_20hz_spacing_and_scatter_conflict():
    result = design_spectrum(
        N=_N,
        fs=_FS,
        band=(18.0, 22.0),
        max_spacing=0.5,
        max_relative_psd_std=0.10,
        candidates=[_DEFAULT, dict(_DEFAULT, Lmin=400, Kdes=200)],
    )
    assert result.recommended is None
    text = " ".join(result.reasons).lower()
    assert "not a proof" in text
    assert "conflict" in text or "max_spacing" in text
    names = {
        item.name for candidate in result.candidates for item in candidate.violations
    }
    assert "max_spacing" in names or "max_relative_psd_std" in names
    default = diagnose_plan(SpectrumAnalyzer(np.zeros(_N), _FS))
    index = int(np.argmin(np.abs(default.plan.f - 20.0)))
    assert int(default.plan.L[index]) == 332
    assert int(default.plan.K[index]) == 49
    assert default.nu[index] == pytest.approx(88.50, abs=0.005)


def test_generated_search_uses_requested_windows_only_and_stays_bounded():
    result = design_spectrum(
        N=1024,
        fs=256.0,
        band=(40.0, 80.0),
        max_spacing=6.0,
        windows=("kaiser", "hann"),
    )
    windows = {candidate.settings["win"] for candidate in result.candidates}
    assert windows == {"kaiser", "hann"}
    assert any(candidate.settings["psll"] == 200.0 for candidate in result.candidates)
    assert all(candidate.settings["order"] == 0 for candidate in result.candidates)
    assert {4.0, 8.0} <= {candidate.settings["bmin"] for candidate in result.candidates}
    assert len(result.candidates) <= 48
    keys = [
        (
            candidate.settings["win"],
            candidate.settings["Jdes"],
            candidate.settings["Kdes"],
            candidate.settings["Lmin"],
            candidate.settings["bmin"],
            candidate.settings["order"],
            candidate.settings["olap"],
            candidate.settings["psll"],
        )
        for candidate in result.candidates
    ]
    assert len(keys) == len(set(keys))

    hann_only = design_spectrum(
        N=1024,
        fs=256.0,
        band=(40.0, 80.0),
        windows=("hann",),
    )
    assert {candidate.settings["win"] for candidate in hann_only.candidates} == {"hann"}
    assert all(candidate.settings["psll"] is None for candidate in hann_only.candidates)


@pytest.mark.parametrize(
    "kwargs, name",
    [
        ({"max_spacing": 0.2}, "max_spacing"),
        ({"relative_spacing": 0.001}, "relative_spacing"),
        ({"max_enbw": 0.2}, "max_enbw"),
        ({"max_relative_psd_std": 0.01}, "max_relative_psd_std"),
        ({"max_white_bias": 0.0, "band": (0.04, 0.08)}, "max_white_bias"),
        (
            {"max_delay": 0.05, "max_delay_attenuation": 0.0},
            "max_delay_attenuation",
        ),
        ({"max_adjacent_correlation": 0.0}, "max_adjacent_correlation"),
        ({"max_work": 1}, "max_work"),
    ],
)
def test_each_constraint_can_mark_the_default_candidate_infeasible(kwargs, name):
    band = kwargs.pop("band", (10.0, 30.0))
    result = design_spectrum(
        N=_N,
        fs=_FS,
        band=band,
        candidates=[_DEFAULT],
        **kwargs,
    )
    assert result.recommended is None
    candidate = result.candidates[0]
    assert candidate.feasible is False
    assert any(item.name == name for item in candidate.violations)
    if candidate.diagnostics is not None and name != "max_work":
        assert any(
            item.frequency is not None
            for item in candidate.violations
            if item.name == name
        )


def test_low_end_reach_missing_band_and_edges():
    reach = design_spectrum(
        N=_N,
        fs=_FS,
        band=(0.01, 1.0),
        candidates=[_DEFAULT],
    )
    assert reach.recommended is None
    assert any(item.name == "low_end_reach" for item in reach.candidates[0].violations)
    expected = 1.0 * _FS / _N
    assert reach.candidates[0].violations[0].value == pytest.approx(expected)

    missing = design_spectrum(
        N=_N,
        fs=_FS,
        band=(0.01, 0.02),
        candidates=[dict(_DEFAULT, bmin=1.0)],
    )
    names = {item.name for item in missing.candidates[0].violations}
    assert "low_end_reach" in names or "missing_band" in names
    assert missing.candidates[0].diagnostics is None

    edges = design_spectrum(
        N=_N,
        fs=_FS,
        band=(19.0, 21.0),
        max_spacing=0.05,
        candidates=[_DEFAULT],
    )
    edge_names = {item.name for item in edges.candidates[0].violations}
    assert (
        "low_edge" in edge_names
        or "high_edge" in edge_names
        or "max_spacing" in edge_names
    )


def test_invalid_inputs_raise_before_scheduling():
    with pytest.raises(ValueError, match="band"):
        design_spectrum(N=_N, fs=_FS, band=None)
    with pytest.raises(ValueError, match="band"):
        design_spectrum(N=_N, fs=_FS, band=(30.0, 10.0))
    with pytest.raises(ValueError, match="N"):
        design_spectrum(N=0, fs=_FS, band=(10.0, 20.0))
    with pytest.raises(ValueError, match="fs"):
        design_spectrum(N=_N, fs=-1.0, band=(10.0, 20.0))
    with pytest.raises(ValueError, match="bmin"):
        design_spectrum(
            N=_N,
            fs=_FS,
            band=(10.0, 20.0),
            candidates=[dict(_DEFAULT, bmin=0.0)],
        )
    with pytest.raises(ValueError, match="max_delay"):
        design_spectrum(
            N=_N,
            fs=_FS,
            band=(10.0, 20.0),
            max_delay=0.3 / _FS,
            candidates=[_DEFAULT],
        )
    with pytest.raises(ValueError, match="max_delay_attenuation"):
        design_spectrum(
            N=_N,
            fs=_FS,
            band=(10.0, 20.0),
            max_delay_attenuation=0.01,
            candidates=[_DEFAULT],
        )
    with pytest.raises(ValueError, match="windows"):
        design_spectrum(N=_N, fs=_FS, band=(10.0, 20.0), windows=())
    with pytest.raises(TypeError, match="windows"):
        design_spectrum(N=_N, fs=_FS, band=(10.0, 20.0), windows="kaiser")
    with pytest.raises(TypeError, match="N"):
        design_spectrum(N=True, fs=_FS, band=(10.0, 20.0))
    with pytest.raises(ValueError, match="band"):
        design_spectrum(N=_N, fs=_FS, band=(10.0, 20.0, 30.0))
    with pytest.raises(TypeError, match="band"):
        design_spectrum(N=_N, fs=_FS, band="1020")
    with pytest.raises(ValueError, match="Jdes"):
        design_spectrum(
            N=_N,
            fs=_FS,
            band=(10.0, 20.0),
            candidates=[dict(_DEFAULT, Jdes=10**9)],
        )


def test_try_n_replans_after_failure():
    failed = design_spectrum(
        N=_N,
        fs=_FS,
        band=(18.0, 22.0),
        max_spacing=0.5,
        max_relative_psd_std=0.10,
        candidates=[dict(_DEFAULT, Lmin=400)],
    )
    assert failed.recommended is None
    assert failed.extra_verified is None
    retried = design_spectrum(
        N=_N,
        fs=_FS,
        band=(18.0, 22.0),
        max_spacing=0.5,
        max_relative_psd_std=0.10,
        candidates=[dict(_DEFAULT, Lmin=400)],
        try_N=16384,
    )
    assert retried.recommended is None
    assert retried.extra_N == 16384
    assert retried.extra_duration == pytest.approx((16384 - _N) / _FS)
    assert retried.extra_verified in (True, False)
    assert any("Replanning" in reason for reason in retried.reasons)


def test_design_spectrum_has_no_data_argument():
    signature = inspect.signature(design_spectrum)
    assert "data" not in signature.parameters
    assert "x" not in signature.parameters


def test_white_bias_does_not_silently_change_generated_order():
    result = design_spectrum(
        N=1024,
        fs=256.0,
        band=(40.0, 80.0),
        max_white_bias=0.05,
        windows=("hann",),
    )
    assert all(candidate.settings["order"] == 0 for candidate in result.candidates)


def test_explicit_candidate_may_set_order():
    result = design_spectrum(
        N=1024,
        fs=256.0,
        band=(32.0, 96.0),
        candidates=[dict(_DEFAULT, order=-1)],
    )
    assert result.candidates[0].settings["order"] == -1


def test_joint_generated_controls_and_capped_jdes():
    result = design_spectrum(
        N=1024,
        fs=256.0,
        band=(32.0, 96.0),
        relative_spacing=1.0e-6,
        max_spacing=4.0,
        max_relative_psd_std=0.25,
        windows=("hann",),
    )
    assert all(candidate.settings["Jdes"] <= 5000 for candidate in result.candidates)
    joint = [
        candidate
        for candidate in result.candidates
        if candidate.settings["Lmin"] > 1
        and candidate.settings["Kdes"] != 100
        and candidate.settings["olap"] == 0.75
    ]
    assert joint


def test_spacing_finer_than_record_bin_is_infeasible_without_raising():
    result = design_spectrum(
        N=1024,
        fs=256.0,
        band=(32.0, 96.0),
        max_spacing=0.1,
        candidates=[_DEFAULT],
    )
    assert result.recommended is None
    assert any(item.name == "max_spacing" for item in result.candidates[0].violations)
    text = " ".join(result.reasons)
    assert "fs/N" in text or "max_spacing" in text


def test_lpsd_reach_ignores_requested_bmin():
    lpsd = design_spectrum(
        N=_N,
        fs=_FS,
        band=(0.1, 1.0),
        candidates=[dict(_DEFAULT, scheduler="lpsd", bmin=8.0)],
    )
    ltf = design_spectrum(
        N=_N,
        fs=_FS,
        band=(0.1, 1.0),
        candidates=[dict(_DEFAULT, bmin=8.0)],
    )
    lpsd_names = {item.name for item in lpsd.candidates[0].violations}
    ltf_names = {item.name for item in ltf.candidates[0].violations}
    assert "low_end_reach" not in lpsd_names
    assert "low_end_reach" in ltf_names
    reach = next(
        item.value
        for item in ltf.candidates[0].violations
        if item.name == "low_end_reach"
    )
    assert reach == pytest.approx(8.0 * _FS / _N)


def test_tied_sort_accepts_default_and_numeric_overlap():
    result = design_spectrum(
        N=1024,
        fs=256.0,
        band=(32.0, 96.0),
        max_spacing=4.0,
        max_relative_psd_std=0.40,
        candidates=[_DEFAULT, dict(_DEFAULT, olap=0.75)],
    )
    assert len(result.candidates) == 2
    assert all(candidate.digest is not None for candidate in result.candidates)


def test_tiny_seeds_do_not_divide_by_zero_or_overflow():
    jdes = design_spectrum(
        N=1024,
        fs=256.0,
        band=(32.0, 96.0),
        relative_spacing=1.0e-20,
        windows=("hann",),
    )
    assert all(1 <= candidate.settings["Jdes"] <= 5000 for candidate in jdes.candidates)

    kdes = design_spectrum(
        N=1024,
        fs=256.0,
        band=(32.0, 96.0),
        max_relative_psd_std=1.0e-200,
        windows=("hann",),
    )
    assert all(
        1 <= candidate.settings["Kdes"] <= 10000 for candidate in kdes.candidates
    )

    spacing = design_spectrum(
        N=1024,
        fs=256.0,
        band=(32.0, 96.0),
        max_spacing=1.0e-320,
        windows=("hann",),
    )
    assert all(candidate.settings["Lmin"] < 1024 for candidate in spacing.candidates)
    assert spacing.recommended is None


def test_kdes_seed_uses_one_over_eps_squared():
    result = design_spectrum(
        N=1024,
        fs=256.0,
        band=(32.0, 96.0),
        max_relative_psd_std=0.25,
        windows=("hann",),
    )
    assert any(candidate.settings["Kdes"] == 16 for candidate in result.candidates)
    assert all(candidate.settings["Kdes"] != 32 for candidate in result.candidates)


def test_dense_overlap_and_force_target_nf_are_rejected():
    with pytest.raises(ValueError, match="overlap"):
        design_spectrum(
            N=256,
            fs=64.0,
            band=(8.0, 24.0),
            candidates=[dict(_DEFAULT, olap=0.999)],
        )
    with pytest.raises(ValueError, match="overlap"):
        design_spectrum(
            N=256,
            fs=64.0,
            band=(8.0, 24.0),
            candidates=[dict(_DEFAULT, psll=1000.0, olap="default")],
        )
    with pytest.raises(ValueError, match="force_target_nf"):
        design_spectrum(
            N=256,
            fs=64.0,
            band=(8.0, 24.0),
            candidates=[dict(_DEFAULT, force_target_nf=True)],
        )


def test_empty_band_is_missing_band_and_unrelated_errors_propagate():
    missing = design_spectrum(
        N=_N,
        fs=_FS,
        band=(0.01, 0.02),
        candidates=[dict(_DEFAULT, bmin=1.0)],
    )
    names = {item.name for item in missing.candidates[0].violations}
    assert "missing_band" in names or "low_end_reach" in names

    with pytest.raises(ValueError, match="scheduler"):
        design_spectrum(
            N=256,
            fs=64.0,
            band=(8.0, 24.0),
            candidates=[dict(_DEFAULT, scheduler="not-a-scheduler")],
        )
