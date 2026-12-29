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
import os

os.environ.setdefault("NUMBA_THREADING_LAYER", "workqueue")
os.environ.setdefault("NUMBA_NUM_THREADS", str(max(1, (os.cpu_count() or 1))))
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from .analysis import (
    SpectrumAnalyzer,
    SpectrumResult,
    compute_single_bin,
    compute_spectrum,
    lpsd,
)
from .core import NumbaStatus, numba_status
from .design import design_spectrum
from .matrix import (
    partial_coherence,
    residual_spectrum,
    shrunk_matrix,
    spectral_matrix,
    whitening_matrix,
)
from .plan import SpectralPlan
from .response import BinResponse

__all__ = [
    "BinResponse",
    "NumbaStatus",
    "SpectralPlan",
    "SpectrumAnalyzer",
    "SpectrumResult",
    "compute_single_bin",
    "compute_spectrum",
    "design_spectrum",
    "lpsd",
    "numba_status",
    "partial_coherence",
    "residual_spectrum",
    "shrunk_matrix",
    "spectral_matrix",
    "whitening_matrix",
]

# Importing the plotting module also applies SpecKit's Matplotlib style.
# Every estimate works without Matplotlib, so a missing one is not an error.
try:
    from .plotting import default_rc  # noqa: F401
except ModuleNotFoundError as error:
    if (error.name or "").partition(".")[0] != "matplotlib":
        raise

    def __getattr__(name):
        if name == "default_rc":
            raise ImportError(
                "speckit.default_rc needs Matplotlib, which is not installed"
            )
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

else:
    __all__.append("default_rc")
