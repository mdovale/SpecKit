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
"""Public measurement-design import, replay, and hold-out checks."""

from __future__ import annotations

import inspect

import numpy as np
import pytest

import speckit
from speckit import SpectrumAnalyzer, compute_spectrum, design_spectrum
from speckit.experimental import fit_pilot, select_plan

_FS = 200.0
_N = 4096
_SEED = 2026122819
_DEFAULT_DIGEST = "f2f522c887052ee10bc5dc2c3491d1300662633f823b4a46e8973129456a25c5"
_DEFAULT = {
    "olap": "default",
    "bmin": 1.0,
    "Lmin": 1,
    "Jdes": 64,
    "Kdes": 40,
    "order": 0,
    "psll": 200.0,
    "win": "kaiser",
    "scheduler": "vectorized_ltf",
}


def test_public_import_exposes_design_and_keeps_pilot_experimental():
    """``design_spectrum`` is public. Pilot selection stays experimental."""
    assert "design_spectrum" in speckit.__all__
    assert hasattr(speckit, "design_spectrum")
    assert hasattr(SpectrumAnalyzer, "diagnose_plan")
    assert "select_plan" not in speckit.__all__
    assert "fit_pilot" not in speckit.__all__
    assert not hasattr(speckit, "select_plan")
    signature = inspect.signature(design_spectrum)
    assert "data" not in signature.parameters
    assert "x" not in signature.parameters


def test_diagnose_report_matches_default_20hz_row_and_digest():
    """Default diagnostics recover the 20 Hz row, report, and plan digest."""
    analyzer = SpectrumAnalyzer(np.zeros(_N), _FS)
    diagnostics = analyzer.diagnose_plan(adjacent=True, max_delay=4.0 / _FS)
    plan = analyzer.spectral_plan()
    index = int(np.argmin(np.abs(plan.f - 20.0)))
    assert int(plan.L[index]) == 332
    assert int(plan.K[index]) == 49
    assert diagnostics.nu[index] == pytest.approx(88.50, abs=0.005)
    assert plan.digest() == _DEFAULT_DIGEST
    assert diagnostics.plan.digest() == _DEFAULT_DIGEST
    report = diagnostics.report()
    assert report["nf"] == int(plan.f.size)
    assert report["work"] == diagnostics.work
    assert report["adjacent_covariance"] is not None
    assert report["adjacent_covariance"].shape == (plan.f.size - 1,)
    silent = analyzer.diagnose_plan()
    assert silent.report()["adjacent_covariance"] is None


def test_design_report_replays_recommended_digest():
    """A feasible search returns settings that rebuild the same digest."""
    result = design_spectrum(
        N=_N,
        fs=_FS,
        band=(10.0, 40.0),
        max_spacing=2.0,
        max_relative_psd_std=0.25,
    )
    assert result.recommended is not None
    assert result.recommended.feasible
    assert result.reasons
    settings = result.recommended.settings
    replay = SpectrumAnalyzer(np.zeros(_N), _FS, **settings)
    digest = replay.spectral_plan().digest()
    assert digest == result.recommended.digest
    assert digest == result.recommended.diagnostics.plan.digest()
    diagnosed = replay.diagnose_plan()
    assert diagnosed.work == result.recommended.diagnostics.work
    assert float(np.max(diagnosed.plan.r)) <= 2.0 + 1e-12
    assert float(np.max(diagnosed.relative_psd_std)) <= 0.25 + 1e-12


def test_infeasible_20hz_limits_are_reported_without_a_recommendation():
    """Spacing 0.5 Hz and 10% scatter conflict on the 4096-sample record."""
    result = design_spectrum(
        N=_N,
        fs=_FS,
        band=(18.0, 22.0),
        max_spacing=0.5,
        max_relative_psd_std=0.10,
    )
    assert result.recommended is None
    text = " ".join(result.reasons).lower()
    assert "not a proof" in text
    names = {
        item.name for candidate in result.candidates for item in candidate.violations
    }
    assert "max_spacing" in names or "max_relative_psd_std" in names
    longer = SpectrumAnalyzer(np.zeros(_N), _FS, Lmin=400).diagnose_plan(
        band=(18.0, 22.0)
    )
    assert np.all(longer.plan.L >= 400)
    assert np.all(longer.plan.K <= 40)
    assert float(np.max(longer.nominal_relative_psd_std)) > 0.10


def test_holdout_pilot_selection_replays_and_validates_independently():
    """Pilot selection uses one record. The hold-out record checks the plan."""
    rng = np.random.default_rng(_SEED)
    time = np.arange(_N) / _FS
    tone = 1.5 * np.sin(2.0 * np.pi * 17.25 * time)
    pilot_series = rng.standard_normal(_N) + tone
    holdout = rng.standard_normal(_N) + tone
    assert not np.array_equal(pilot_series, holdout)

    design = design_spectrum(
        N=_N,
        fs=_FS,
        band=(8.0, 40.0),
        candidates=[
            dict(_DEFAULT),
            dict(_DEFAULT, win="hann", psll=None, olap=0.5),
            dict(_DEFAULT, Jdes=32, Kdes=20, Lmin=64),
        ],
    )
    assert all(candidate.feasible for candidate in design.candidates)
    pilot = fit_pilot(pilot_series, _FS)
    targets = (12.0, 20.0, 28.0)
    choice = select_plan(design, targets, pilot=pilot)
    assert choice.recommended is not None
    assert choice.warnings
    assert any("not an interval" in text for text in choice.warnings)
    assert choice.sensitivity is not None
    digest = choice.recommended.digest
    replay = SpectrumAnalyzer(holdout, _FS, **choice.recommended.settings)
    assert replay.spectral_plan().digest() == digest

    held = compute_spectrum(holdout, _FS, **choice.recommended.settings)
    assert held.psd is not None
    assert np.all(np.isfinite(held.psd))
    winner = next(score for score in choice.scores if score.candidate.digest == digest)
    for target, prediction in zip(targets, winner.predictions):
        nearest = int(np.argmin(np.abs(held.f - target)))
        assert nearest == prediction.index
        assert abs(float(held.f[nearest]) - target) <= float(
            choice.recommended.diagnostics.plan.r[nearest]
        )
        assert held.psd[nearest] > 0.0

    signature = inspect.signature(select_plan)
    assert "data" not in signature.parameters
    assert "x" not in signature.parameters


def test_default_estimator_plan_is_unchanged_after_design():
    """Design and diagnostics leave the default estimator plan in place."""
    rng = np.random.default_rng(_SEED)
    series = rng.standard_normal(_N)
    before = SpectrumAnalyzer(series, _FS).spectral_plan()
    _ = design_spectrum(N=_N, fs=_FS, band=(10.0, 40.0), max_spacing=2.0)
    _ = SpectrumAnalyzer(series, _FS).diagnose_plan()
    after = compute_spectrum(series, _FS)
    plan = SpectrumAnalyzer(series, _FS).spectral_plan()
    assert before.digest() == _DEFAULT_DIGEST
    assert plan.digest() == _DEFAULT_DIGEST
    np.testing.assert_array_equal(after.f, plan.f)
    index = int(np.argmin(np.abs(plan.f - 20.0)))
    assert int(plan.L[index]) == 332
    assert int(plan.K[index]) == 49
    assert SpectrumAnalyzer(series, _FS).config["Jdes"] == 500
    assert SpectrumAnalyzer(series, _FS).config["Kdes"] == 100
