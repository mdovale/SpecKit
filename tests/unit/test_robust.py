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
"""Identity of repeated replicates, and the gamma median of clean groups."""

from __future__ import annotations

import numpy as np
from scipy.stats import gamma

from speckit.noise import white_noise
from speckit.robust import GROUP_LENGTH, group_means, hann_replicates, robust_level


def test_identical_replicates_return_themselves():
    """Three groups of the same value.

    Sixteen replicates, repeated for two further groups, is 48 copies.
    Every group mean equals that value, so the median equals it too.
    The comparison uses a relative tolerance of 0. A factor of ``ln(2)``
    would move the result.
    """
    value = 4.0
    replicates = np.full(3 * GROUP_LENGTH, value)
    assert GROUP_LENGTH == 16
    assert group_means(replicates).shape == (3,)
    assert np.all(group_means(replicates) == value)
    assert robust_level(replicates) == value


def test_three_group_glitch_keeps_the_repeated_value():
    """Two groups equal to 1 and a third group equal to 100.

    ``numpy.median`` of the three group means is the middle one. The
    robust level equals that middle value, 1. It does not average in
    the group of 100, and it does not divide by ``ln(2)``.
    """
    replicates = np.concatenate(
        [np.full(2 * GROUP_LENGTH, 1.0), np.full(GROUP_LENGTH, 100.0)]
    )
    means = group_means(replicates)
    assert means.shape == (3,)
    assert float(np.median(means)) == 1.0
    assert robust_level(replicates) == 1.0


def test_clean_group_means_match_the_gamma_median():
    """No-overlap Hann periodograms at 16 Hz, scored against the gamma median.

    ``fs = 256``, ``L = 64``, and ``K = 640`` segments that do not
    overlap, so there are 40 groups of 16. The one-sided truth is
    ``2/fs``. Each trial draws ``white_noise(psd=1/fs)`` with seed
    ``20261211 + trial``. The mean of 16 exponential draws is gamma
    with shape 16 and scale ``(2/fs)/16``. The sample mean of the 200
    robust levels has to fall within three standard errors of that
    gamma median. A result on ``2/fs`` would mean the estimator had
    been rescaled, and this check rejects that.
    """
    fs = 256.0
    length = 64
    count = 640
    mu = 2.0 / fs
    starts = np.arange(count, dtype=np.int64) * length
    n = count * length
    assert int(starts[1] - starts[0]) == length
    assert int(starts[-1] + length) == n
    levels = np.empty(200, dtype=np.float64)
    replicates = None
    for trial in range(200):
        series = white_noise(
            f_sample=fs, psd=1.0 / fs, seed=20261211 + trial
        ).get_series(n)
        replicates = hann_replicates(series, fs, 16.0, starts, length, order=-1)
        levels[trial] = robust_level(replicates)
    assert replicates is not None
    assert replicates.shape == (count,)
    assert group_means(replicates).shape == (count // GROUP_LENGTH,)
    assert count // GROUP_LENGTH == 40
    mean = float(np.mean(levels))
    standard_error = float(np.std(levels, ddof=1) / np.sqrt(levels.size))
    predicted = float(gamma.median(GROUP_LENGTH, scale=mu / GROUP_LENGTH))
    assert predicted < mu
    assert abs(mean - predicted) <= 3.0 * standard_error
    assert abs(mean - mu) > 3.0 * standard_error
    print(f"robust mean {mean:.6e}")
    print(f"gamma median {predicted:.6e}")
    print(f"standard error {standard_error:.6e}")
    print(f"one-sided truth {mu:.6e}")
    print(f"groups {count // GROUP_LENGTH}")
