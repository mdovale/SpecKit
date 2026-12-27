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
"""The plan-wide Kaiser kernel against the per-bin loop it replaces."""

from __future__ import annotations

import numpy as np
import pytest

from speckit import SpectrumAnalyzer, compute_spectrum, core
from speckit.core import _bin_stats, _build_Q, _overlap_dof

pytestmark = pytest.mark.skipif(
    not core._plan_kernel_enabled(),
    reason="plan-wide Kaiser kernel needs Numba and NumPy's i0 tables",
)

# The series and plan of tests/integration/test_estimator_contract.py. The
# plan has 47 bins with K from 1 to 1026 and L from 17 to 4096, so it runs
# the eight-wide loop, the scalar tail, and both window parities.
_LOCK_N = 4096
_LOCK_FS = 200.0
_LOCK_KW = {"Jdes": 64, "Kdes": 20}
_FIELDS = ("XX", "YY", "XY", "M2", "S12", "S2")


def _locked_series():
    rng = np.random.default_rng(20261025)
    x = rng.standard_normal(_LOCK_N)
    y = np.empty(_LOCK_N)
    y[:3] = rng.standard_normal(3)
    y[3:] = x[:-3]
    return x, np.vstack([x, y])


def _per_bin(analyzer):
    """Return the result fields from a loop over ``_window_powers`` and ``_bin_stats``.

    This is the loop ``SpectrumAnalyzer._lpsd_core`` ran for every window
    before the plan-wide kernel.
    """
    plan = analyzer.plan()
    order = int(analyzer.config["order"])
    x1 = np.ascontiguousarray(analyzer.x1, dtype=np.float64)
    x2 = None
    if analyzer.iscsd:
        x2 = np.ascontiguousarray(analyzer.x2, dtype=np.float64)
    nf = int(plan["nf"])
    out = {name: np.empty(nf) for name in _FIELDS}
    out["XY"] = np.empty(nf, dtype=np.complex128)
    for i in range(nf):
        L = int(plan["L"][i])
        w, s1, s2 = analyzer._window_powers(L)
        omega = 2.0 * np.pi * float(plan["f"][i]) / float(analyzer.fs)
        Q = _build_Q(L, order) if order in (1, 2) else None
        mxx, myy, mu_r, mu_i, m2 = _bin_stats(
            x1, x2, plan["D"][i], L, w, omega, order, Q
        )
        out["XX"][i] = mxx
        out["YY"][i] = myy
        out["XY"][i] = complex(mu_r, mu_i)
        out["M2"][i] = m2
        out["S12"][i] = s1 * s1
        out["S2"][i] = s2
    return out


@pytest.mark.parametrize("channels", [1, 2])
@pytest.mark.parametrize("order", [-1, 0, 1, 2])
def test_kernel_equals_the_per_bin_loop_on_the_lock_series(order, channels):
    """Every bin statistic equals the per-bin loop's bytes.

    A failure names the array that moved when a hash in the 1.0.3 lock fails.
    """
    x, pair = _locked_series()
    data = x if channels == 1 else pair
    result = compute_spectrum(data, _LOCK_FS, order=order, **_LOCK_KW)
    expected = _per_bin(SpectrumAnalyzer(data, _LOCK_FS, order=order, **_LOCK_KW))
    for name in _FIELDS:
        assert np.array_equal(getattr(result, name), expected[name]), name


def test_kernel_bytes_do_not_depend_on_the_thread_count():
    """One thread and the full pool deal the bins differently, same bytes."""
    import numba

    _x, pair = _locked_series()
    full = compute_spectrum(pair, _LOCK_FS, order=0, **_LOCK_KW)
    threads = numba.get_num_threads()
    numba.set_num_threads(1)
    try:
        single = compute_spectrum(pair, _LOCK_FS, order=0, **_LOCK_KW)
    finally:
        numba.set_num_threads(threads)
    for name in (*_FIELDS, "nu"):
        assert np.array_equal(getattr(single, name), getattr(full, name)), name


def test_kernel_nu_matches_overlap_dof_on_the_default_plan():
    """``nu`` equals ``_overlap_dof`` to 1e-14 relative at N = 100 000.

    The kernel allocates each window itself. ``np.dot`` can round the last
    bit differently at a different address, so a few rows differ by about
    2e-16 relative.
    """
    x = np.random.default_rng(0).standard_normal(100_000)
    result = compute_spectrum(x, fs=2.0)
    analyzer = SpectrumAnalyzer(x, 2.0)
    plan = analyzer.plan()
    expected = [
        _overlap_dof(analyzer._window_powers(int(L))[0], starts)
        for L, starts in zip(plan["L"], plan["D"])
    ]
    np.testing.assert_allclose(result.nu, expected, rtol=1e-14, atol=0.0)


def test_kernel_spreads_its_wall_time_over_the_bins():
    """Each ``compute_t`` entry is the kernel time divided by ``nf``."""
    x, _pair = _locked_series()
    result = compute_spectrum(x, _LOCK_FS, **_LOCK_KW)
    times = result.compute_t
    assert times.shape == (result.nf,)
    assert np.all(times == times[0])
    assert times[0] > 0.0


def test_kernel_rejects_out_of_bounds_starts():
    """Numba does not check bounds, so the dispatcher checks every start."""
    x = np.zeros(100)
    beta = 8.0
    with pytest.raises(ValueError, match="out-of-bounds"):
        core._plan_kaiser_stats(
            x, None, [50], [0.1], [np.array([0, 51])], 1.0, -1, beta
        )
    with pytest.raises(ValueError, match="out-of-bounds"):
        core._plan_kaiser_stats(x, None, [50], [0.1], [np.array([-1])], 1.0, -1, beta)
