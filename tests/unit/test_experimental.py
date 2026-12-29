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
"""Fixed-target experimental selection from a pilot or a known continuum."""

from __future__ import annotations

import inspect
from types import SimpleNamespace

import numpy as np
import pytest

import speckit
from speckit.analysis import SpectrumAnalyzer
from speckit.design import design_spectrum
from speckit.diagnostics import diagnose_plan
from speckit.experimental import PilotModel, fit_pilot, select_plan
from speckit.response import BinResponse

_FS = 128.0
_N = 2048
_BAND = (8.0, 40.0)
_TARGETS = (12.0, 20.0, 28.0)
_HANN = {
    "olap": 0.5,
    "bmin": 1.0,
    "Lmin": 1,
    "Jdes": 64,
    "Kdes": 40,
    "order": 0,
    "psll": None,
    "win": "hann",
    "scheduler": "vectorized_ltf",
    "band": _BAND,
}


def _flat(level):
    def spectrum(freq):
        return np.full(np.shape(freq), level, dtype=np.float64)

    return spectrum


def _design(candidates, **kwargs):
    settings = kwargs.pop("settings", [_HANN])
    return design_spectrum(
        N=_N,
        fs=_FS,
        band=_BAND,
        candidates=settings if candidates is None else candidates,
        **kwargs,
    )


def test_white_and_projected_identity():
    """White order -1 returns G. Projected orders return G times white gain."""
    level = 2.0 / _FS
    for order in (-1, 0, 1, 2):
        settings = dict(_HANN, order=order)
        design = _design(None, settings=[settings])
        result = select_plan(design, _TARGETS, spectrum=_flat(level))
        score = result.scores[0]
        diagnostics = design.candidates[0].diagnostics
        assert diagnostics is not None
        for prediction in score.predictions:
            gain = float(diagnostics.white_gain[prediction.index])
            expected = level if order == -1 else level * gain
            assert prediction.continuum == pytest.approx(expected, rel=1e-10)
            assert prediction.leakage == pytest.approx(0.0)
            rel = float(diagnostics.relative_psd_std[prediction.index])
            assert prediction.variance == pytest.approx(
                (rel * prediction.continuum) ** 2, rel=1e-12
            )


def test_exact_tone_response_uses_both_images():
    """Uniform-phase leakage matches both BinResponse images."""
    amplitude = 3.0
    power = 0.5 * amplitude * amplitude
    tone = 17.25
    design = _design(None, settings=[dict(_HANN, order=-1)])
    result = select_plan(
        design,
        _TARGETS,
        spectrum=_flat(2.0 / _FS),
        lines=((tone, power),),
    )
    candidate = design.candidates[0]
    analyzer = SpectrumAnalyzer(np.zeros(_N), _FS, **candidate.settings)
    plan = candidate.diagnostics.plan
    for prediction in result.scores[0].predictions:
        length = int(plan.L[prediction.index])
        window, _s1, s2 = analyzer._window_powers(length)
        response = BinResponse(window, _FS, prediction.frequency, order=-1)
        href = abs(response.coefficient(tone)) ** 2
        himage = abs(response.coefficient(-tone)) ** 2
        expected = power * (href + himage) / (_FS * s2)
        assert prediction.leakage == pytest.approx(expected, rel=1e-12, abs=1e-18)
        assert prediction.mean == pytest.approx(
            prediction.continuum + prediction.leakage, rel=1e-12
        )


def test_fixed_targets_use_nearest_row_and_record_offset():
    """Every candidate is scored at the same physical targets."""
    coarse = dict(_HANN, Jdes=16, Lmin=32)
    fine = dict(_HANN, Jdes=128, Lmin=64)
    design = _design(None, settings=[coarse, fine])
    result = select_plan(design, _TARGETS, spectrum=_flat(2.0 / _FS))
    assert len(result.scores) == 2
    for score in result.scores:
        plan = score.candidate.diagnostics.plan
        assert tuple(item.target for item in score.predictions) == _TARGETS
        for prediction, target in zip(score.predictions, _TARGETS):
            nearest = int(np.argmin(np.abs(plan.f - target)))
            assert prediction.index == nearest
            assert prediction.frequency == pytest.approx(float(plan.f[nearest]))
            assert prediction.offset == pytest.approx(plan.f[nearest] - target)
            assert abs(prediction.offset) <= float(plan.r[nearest]) + 1e-12
            assert score.indices[list(_TARGETS).index(target)] == nearest
            assert score.offsets[list(_TARGETS).index(target)] == pytest.approx(
                prediction.offset
            )


def test_distinct_targets_can_share_one_reported_row():
    design = _design(None)
    row = float(design.candidates[0].diagnostics.plan.f[1])
    targets = (row, np.nextafter(row, np.inf))
    choice = select_plan(design, targets, spectrum=_flat(1.0))
    assert choice.scores[0].indices == (1, 1)
    assert any("share a reported row" in message for message in choice.warnings)
    with pytest.raises(ValueError, match="no feasible plan"):
        select_plan(design, (np.nextafter(_BAND[0], 0.0),), spectrum=_flat(1.0))


def test_rescaling_continuum_and_weights_preserves_relative_risk():
    design = _design(None)
    reference = select_plan(design, _TARGETS, spectrum=_flat(1.0))
    scaled = select_plan(
        design, _TARGETS, spectrum=_flat(1e-180), weights=[1e308] * len(_TARGETS)
    )
    assert scaled.scores[0].risk == pytest.approx(reference.scores[0].risk, rel=1e-13)


def test_tiny_strain_relative_risk_stays_finite():
    """A 1e-21 continuum keeps finite positive predictions and risk."""
    rng = np.random.default_rng(20261228)
    strain = 1e-21 * rng.normal(size=_N)
    pilot = fit_pilot(strain, _FS)
    design = _design(None)
    result = select_plan(design, _TARGETS, pilot=pilot)
    assert result.recommended is not None
    for score in result.scores:
        if not score.feasible:
            continue
        assert np.isfinite(score.risk)
        for prediction in score.predictions:
            assert prediction.truth > 0.0
            assert np.isfinite(prediction.mean)
            assert np.isfinite(prediction.risk)
            assert prediction.continuum > 0.0


def test_failing_candidates_are_skipped_and_all_fail_raises():
    """A candidate that misses a target is not recommended."""
    design = _design(None, settings=[_HANN, dict(_HANN, win="kaiser", psll=200.0)])
    with pytest.raises(ValueError, match="no feasible plan"):
        select_plan(design, (12.0, 20.0, 55.0), spectrum=_flat(2.0 / _FS))
    with pytest.raises(ValueError, match="no feasible plan"):
        select_plan(design, (55.0,), spectrum=_flat(2.0 / _FS))

    broken = SimpleNamespace(
        settings=dict(_HANN),
        diagnostics=None,
        feasible=False,
        digest=None,
    )
    good = design.candidates[0]
    mixed = SimpleNamespace(candidates=(broken, good), fs=_FS, N=_N)
    result = select_plan(mixed, _TARGETS, spectrum=_flat(2.0 / _FS))
    assert result.recommended is good
    assert result.scores[0].feasible is False
    assert result.scores[0].predictions == ()


def test_pilot_block_sensitivity_keeps_the_line_list():
    """Block scoring reports winner evidence and keeps the pilot lines."""
    rng = np.random.default_rng(11)
    time = np.arange(_N) / _FS
    series = rng.normal(size=_N) + 2.0 * np.sin(2.0 * np.pi * 17.25 * time)
    pilot = fit_pilot(series, _FS)
    design = _design(None, settings=[_HANN, dict(_HANN, order=-1, Jdes=32)])
    result = select_plan(design, _TARGETS, pilot=pilot)
    assert result.sensitivity is not None
    assert len(result.sensitivity.digests) == pilot.block_continua.shape[0]
    assert 0.0 <= result.sensitivity.agreement <= 1.0
    assert any("noncentral" in text for text in result.warnings)
    if pilot.line_frequencies.size:
        leaked = [item.leakage for item in result.scores[0].predictions]
        assert max(leaked) > 0.0


def test_no_top_level_export_and_stable_import():
    """Selection stays on speckit.experimental."""
    assert "select_plan" not in speckit.__all__
    assert "fit_pilot" not in speckit.__all__
    assert not hasattr(speckit, "select_plan")
    signature = inspect.signature(select_plan)
    assert "data" not in signature.parameters
    assert "x" not in signature.parameters
    assert list(signature.parameters)[:2] == ["design", "targets"]


def test_reproducible_recommendation_and_normalized_weights():
    """The same inputs return the same winner, including weighted scores."""
    design = _design(None, settings=[_HANN, dict(_HANN, order=-1)])
    spectrum = _flat(2.0 / _FS)
    first = select_plan(design, _TARGETS, spectrum=spectrum)
    second = select_plan(design, _TARGETS, spectrum=spectrum)
    assert first.recommended.digest == second.recommended.digest
    assert first.scores[0].risk == pytest.approx(second.scores[0].risk)
    weighted = select_plan(design, _TARGETS, spectrum=spectrum, weights=(1.0, 1.0, 1.0))
    assert weighted.scores[0].risk == pytest.approx(first.scores[0].risk)
    skewed = select_plan(design, _TARGETS, spectrum=spectrum, weights=(8.0, 1.0, 1.0))
    assert np.isfinite(skewed.scores[0].risk)


def test_guards_wrong_rate_nonpositive_floor_and_oracle_lines():
    """Mismatched rates, zero floors, and mixed sources are rejected."""
    design = _design(None)
    rng = np.random.default_rng(3)
    pilot = fit_pilot(rng.normal(size=_N), 64.0)
    with pytest.raises(ValueError, match="does not match"):
        select_plan(design, _TARGETS, pilot=pilot)
    with pytest.raises(ValueError, match="positive"):
        select_plan(design, _TARGETS, spectrum=_flat(0.0))
    with pytest.raises(TypeError, match="exactly one"):
        select_plan(design, _TARGETS)
    with pytest.raises(TypeError, match="exactly one"):
        select_plan(
            design,
            _TARGETS,
            pilot=fit_pilot(rng.normal(size=_N), _FS),
            spectrum=_flat(2.0 / _FS),
        )
    with pytest.raises(TypeError, match="oracle"):
        select_plan(
            design,
            _TARGETS,
            pilot=fit_pilot(rng.normal(size=_N), _FS),
            lines=((10.0, 1.0),),
        )


def test_oracle_and_pilot_entry_points_exist():
    """The stable import exposes fit_pilot, PilotModel, and select_plan."""
    rng = np.random.default_rng(5)
    model = fit_pilot(rng.normal(size=_N), _FS)
    assert isinstance(model, PilotModel)
    design = _design(None)
    result = select_plan(design, _TARGETS, pilot=model)
    assert result.recommended.digest == design.candidates[0].digest
    analyzer = SpectrumAnalyzer(np.zeros(_N), _FS, **result.recommended.settings)
    replay = diagnose_plan(analyzer)
    assert replay.plan.digest() == result.recommended.digest
