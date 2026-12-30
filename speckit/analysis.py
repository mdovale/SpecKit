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
from __future__ import annotations

import logging
import time
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
)

import numpy as np
from numpy import kaiser as np_kaiser
from numpy.typing import ArrayLike
from scipy.signal.windows import kaiser as sp_kaiser
from scipy.stats import chi2

from speckit.flattop import olap_dict, win_dict
from speckit.plan import SpectralPlan
from speckit.schedulers import lpsd_plan, ltf_plan, new_ltf_plan, vectorized_ltf_plan
from speckit.spectral import integral_rms
from speckit.utils import (
    find_Jdes_binary_search,
    get_key_for_function,
    is_function_in_dict,
    kaiser_alpha,
    kaiser_rov,
    round_half_up,
)

if TYPE_CHECKING:
    import pandas as pd
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from speckit.diagnostics import PlanDiagnostics

from .core import (
    _bin_stats,
    _build_Q,
    _overlap_dof,
    _plan_kaiser_stats,
    _plan_kernel_enabled,
    segment_coefficients,
)
from .matrix import pair_matrix as _pair_matrix
from .matrix import spectral_matrix as _spectral_matrix

logger = logging.getLogger(__name__)


def _resolved_window(
    win_func: Callable, length: int, alpha: float | None
) -> np.ndarray:
    """Return the analysis window samples at segment length ``L``.

    Kaiser windows use ``w(L + 1)[:-1]``, the samples the bin loop
    averages. Other windows are evaluated at length ``L``. The analyzer
    and ``SpectrumResult`` share this construction. A result keeps only
    the last rebuilt window, not one window per plan row.

    Parameters
    ----------
    win_func : callable
        Resolved window function.
    length : int
        Segment length ``L``.
    alpha : float or None
        Kaiser alpha. Required when ``win_func`` is Kaiser.

    Returns
    -------
    (L,) ndarray
        Window samples.

    Raises
    ------
    RuntimeError
        If a Kaiser window has no alpha.
    ValueError
        If the window length is not ``L``.
    """
    length = int(length)
    if win_func in (np_kaiser, sp_kaiser):
        if alpha is None:
            raise RuntimeError("Kaiser window selected but 'alpha' is not set.")
        samples = win_func(length + 1, alpha * np.pi)[:-1]
    else:
        samples = win_func(length)
    window = np.ascontiguousarray(samples, dtype=np.float64)
    if window.shape[0] != length:
        raise ValueError(f"Window length {window.shape[0]} != L {length}.")
    return window


class SpectrumAnalyzer:
    """
    Configures and executes a high-resolution spectral analysis task.

    This class serves as the main configuration object for the speckit library.
    It takes time-series data and a rich set of parameters to define how the
    spectral analysis should be performed. The heavy computation is deferred
    until the `.compute()` method is called.
    """

    def __init__(
        self,
        data: ArrayLike,
        fs: float,
        *,
        olap: str | float = "default",
        bmin: float = 1.0,
        Lmin: int = 1,
        Jdes: int = 500,
        Kdes: int = 100,
        num_patch_pts: int | None = 50,
        order: int = 0,
        psll: float | None = 200,
        win: str | Callable = np_kaiser,
        scheduler: str | Callable = "ltf",
        band: tuple[float, float] | None = None,
        force_target_nf: bool | None = False,
        missing: str = "raise",
        verbose: bool = False,
    ) -> None:
        """
        Initializes the spectral analyzer.

        Parameters
        ----------
        data : array-like
            Input time-series. A 1D array for auto-spectral analysis, a
            2D (2xN or Nx2) array for a cross-spectrum, or
            ``(n_chan, n_time)`` for more than two channels.
        fs : float
            The sampling frequency of the data in Hz (must be > 0).
        olap : str or float, optional
            Desired fractional overlap between segments. Use "default" to
            automatically select an optimal value based on the window function.
            Defaults to "default".
        bmin : float, optional
            Minimum fractional bin number to use, discarding lower bins which may
            be biased. Defaults to 1.0.
        Lmin : int, optional
            The smallest allowable segment length. Useful for mitigating
            time-delay bias in cross-spectra. Defaults to 1.
        Jdes : int, optional
            The desired number of frequency bins in the final spectrum. This is a
            target, and the actual number may vary. Defaults to 500.
        Kdes : int, optional
            The desired number of segments to average. This is a control
            parameter for the scheduler. Defaults to 100.
        num_patch_pts: int, optional
            [new_ltf_plan] Number of lower frequencies to prepend
            to new_ltf_plan scheduler output. Defaults to 50.
        order : int, optional
            Order of polynomial detrending to apply to each segment.
            Allowed values: -1 (window only), 0 (mean removal), 1 (linear), 2 (quadratic).
            Defaults to 0.
        psll : float, optional
            Peak Side-Lobe Level in dB for the Kaiser window. Required if
            `win` is 'kaiser'. Defaults to 200.
        win : str or callable, optional
            Window function to use. Can be a string name (e.g., 'kaiser', 'hann')
            or a callable function. Defaults to `np.kaiser`.
        scheduler : str or callable, optional
            The scheduling algorithm to use ('lpsd', 'ltf', 'vectorized_ltf',
            'new_ltf') or a custom scheduler function.
            Defaults to "ltf", the 2008 LTF recurrence. Pass
            ``"vectorized_ltf"`` to keep the 1.1.0 logarithmic-grid plan.
        band : tuple of (float, float), optional
            Frequency band `(f_min, f_max)` to restrict the analysis to.
            Defaults to None (full band).
        force_target_nf : bool, optional
            If True, performs a search to find the `Jdes` value that
            produces a plan with this target number of frequency bins.
            Defaults to False.
        missing : str, optional
            Policy for non-finite samples. ``"raise"`` (default) raises
            ``ValueError`` and reports how many samples were rejected.
            ``"zero"`` replaces them with 0 and records the count on
            ``n_replaced``. That replacement is the 1.0.3 behavior.
        verbose : bool, optional
            If True, prints progress and diagnostic information. Defaults to False.

        Raises
        ------
        ValueError
            If ``fs`` is not a positive finite float, if ``order`` is not
            -1, 0, 1, or 2, if ``data`` is not 1D, 2xN/Nx2, or
            ``(n_chan, n_time)``, if ``missing``
            is not ``"raise"`` or ``"zero"``, or if ``missing="raise"`` and
            a sample is non-finite.
        """
        # ---- Basic validation -------------------------------------------------
        if not np.isfinite(fs) or fs <= 0:
            raise ValueError(f"`fs` must be a positive finite float, got {fs!r}.")
        if order not in (-1, 0, 1, 2):
            raise ValueError(f"`order` must be one of {{-1, 0, 1, 2}}, got {order!r}.")

        self.fs = float(fs)
        self.verbose = bool(verbose)

        self.config = {
            "olap": olap,
            "bmin": float(bmin),
            "Lmin": int(Lmin),
            "Jdes": int(Jdes),
            "Kdes": int(Kdes),
            "num_patch_pts": None if num_patch_pts is None else int(num_patch_pts),
            "order": int(order),
            "psll": psll,
            "win": win,
            "scheduler": scheduler,
            "band": band,
            "force_target_nf": bool(force_target_nf),
            "missing": missing,
        }
        self.n_replaced = 0

        # --- Process and validate input data ---
        x = np.asarray(data)
        if x.ndim == 2 and (x.shape[0] == 2 or x.shape[1] == 2):
            self.iscsd = True
            # Ensure shape == (2, N)
            if x.shape[0] == 2 and x.shape[1] != 2:
                data_2n = x
            elif x.shape[1] == 2 and x.shape[0] != 2:
                data_2n = x.T
            else:
                data_2n = x if x.shape[0] == 2 else x.T
            self.data = np.ascontiguousarray(data_2n, dtype=np.float64)  # (2, N)
            self._apply_missing_policy()
            self.x1 = self.data[0]
            self.x2 = self.data[1]
            self.channels = self.data
            if self.verbose:
                logger.info(f"Detected two-channel data with N={self.data.shape[1]}")
        elif x.ndim == 1:
            self.iscsd = False
            self.data = np.ascontiguousarray(x, dtype=np.float64)
            self._apply_missing_policy()
            self.x1 = self.data
            self.channels = self.data.reshape(1, -1)
            if self.verbose:
                logger.info(f"Detected single-channel data with N={self.data.shape[0]}")
        elif x.ndim == 2 and x.shape[0] > 2 and x.shape[1] > x.shape[0]:
            self.iscsd = True
            self.data = np.ascontiguousarray(x, dtype=np.float64)
            self._apply_missing_policy()
            self.x1 = self.data[0]
            self.x2 = self.data[1]
            self.channels = self.data
            if self.verbose:
                logger.info(
                    "Detected %s-channel data with N=%s",
                    self.data.shape[0],
                    self.data.shape[1],
                )
        elif x.ndim == 2 and x.shape[0] > 2 and x.shape[1] > 2:
            raise ValueError(
                "For more than two channels, data must have shape (n_chan, n_time)."
            )
        else:
            raise ValueError(
                "Input data must be a 1D array, a 2xN/Nx2 array, "
                "or (n_chan, n_time) for more than two channels."
            )

        self.nx = len(self.x1)
        self.config["N"] = self.nx

        # Resolve dependent config
        self._process_window_config()
        self._process_scheduler_config()

        # Cache for the plan
        self._plan_cache: dict[str, Any] | None = None

        # Concise summary (verbose only)
        if self.verbose:
            win_func = self.config.get("win_func")
            alpha = self.config.get("alpha")
            if win_func in (np_kaiser, sp_kaiser):
                win_name = (
                    f"kaiser(alpha={alpha:.3f})" if alpha is not None else "kaiser"
                )
            elif is_function_in_dict(win_func, win_dict):
                win_name = get_key_for_function(win_func, win_dict)
            else:
                win_name = getattr(win_func, "__name__", "custom_win")

            sched_param = self.config["scheduler"]
            sched_name = (
                sched_param
                if isinstance(sched_param, str)
                else getattr(sched_param, "__name__", "custom_sched")
            )

            logger.info(
                f"SpectrumAnalyzer: fs={self.fs:g} Hz | N={self.nx} | "
                f"mode={'CSD' if self.iscsd else 'auto'} | order={self.config['order']} | "
                f"win={win_name} | olap={self.config.get('final_olap', '?')} | "
                f"scheduler={sched_name}"
            )

    def _apply_missing_policy(self) -> None:
        """Apply ``missing`` to ``self.data``.

        ``"raise"`` rejects any non-finite sample. ``"zero"`` replaces
        those samples with 0 in a copy and stores the count on
        ``n_replaced``. The caller's array is not modified, even when
        ``self.data`` is the same object.

        Raises
        ------
        ValueError
            If ``missing`` is unknown, or if it is ``"raise"`` and a sample
            is non-finite.
        """
        policy = self.config["missing"]
        if policy not in ("raise", "zero"):
            raise ValueError(f"missing must be 'raise' or 'zero', got {policy!r}.")
        n_bad = int(np.size(self.data) - np.count_nonzero(np.isfinite(self.data)))
        self.n_replaced = 0
        if n_bad == 0:
            return
        if policy == "raise":
            raise ValueError(
                f"Input data contains {n_bad} non-finite sample(s). "
                "Pass missing='zero' to replace them with 0."
            )
        logger.warning(
            "Input data contains %s non-finite sample(s); replacing them with 0.",
            n_bad,
        )
        self.data = np.nan_to_num(self.data, copy=True, nan=0.0, posinf=0.0, neginf=0.0)
        self.n_replaced = n_bad

    def _process_window_config(self) -> None:
        """Resolve window function, Kaiser alpha, and default overlap.

        Raises
        ------
        ValueError
            If a Kaiser window has no PSLL, the window name is unknown, or
            ``olap`` is outside ``[0, 1)``.
        TypeError
            If the window is not a string or callable, or ``olap`` is not
            ``"default"`` or a float.
        RuntimeError
            If the Kaiser alpha is missing while resolving the default overlap.
        """
        win_param = self.config["win"]
        psll = self.config["psll"]

        # 1) Resolve window function and human-readable name
        win_name = "custom_win"
        if isinstance(win_param, str):
            w = win_param.lower()
            win_name = w
            if w == "kaiser":
                self.config["win_func"] = np_kaiser
                if psll is None:
                    raise ValueError("PSLL must be specified for the Kaiser window.")
                self.config["alpha"] = kaiser_alpha(psll)
            elif w in ("hann", "hanning"):
                self.config["win_func"] = np.hanning
                self.config["alpha"] = None
            elif win_param in win_dict:
                self.config["win_func"] = win_dict[win_param]
                self.config["alpha"] = None
            else:
                raise ValueError(f"Window function '{win_param}' not recognized.")
        elif callable(win_param):
            # Normalize scipy's kaiser to numpy's for consistent API (expects beta*pi)
            if win_param in (np_kaiser, sp_kaiser):
                self.config["win_func"] = np_kaiser
                win_name = "kaiser"
                if psll is None:
                    raise ValueError("PSLL must be specified for the Kaiser window.")
                self.config["alpha"] = kaiser_alpha(psll)
            else:
                self.config["win_func"] = win_param
                # Try to recover a friendly name if it's one of ours
                if is_function_in_dict(win_param, win_dict):
                    win_name = get_key_for_function(win_param, win_dict)
                self.config["alpha"] = None
        else:
            raise TypeError(
                "Window must be a recognized string or a callable function."
            )

        # 2) Resolve automatic overlap based on the selected window
        olap_req = self.config["olap"]
        if olap_req == "default":
            if self.config["win_func"] is np_kaiser:
                alpha = self.config.get("alpha", None)
                if alpha is None:
                    raise RuntimeError("Internal error: Kaiser 'alpha' missing.")
                self.config["final_olap"] = float(kaiser_rov(alpha))
            elif win_name in olap_dict:
                self.config["final_olap"] = float(olap_dict[win_name])
            else:
                if self.verbose:
                    logger.warning(
                        f"Optimal overlap for window '{win_name}' not found; defaulting to 0.5."
                    )
                self.config["final_olap"] = 0.5
        else:
            # Validate user-provided overlap
            try:
                olap_val = float(olap_req)
            except Exception as exc:
                raise TypeError(
                    f"`olap` must be 'default' or a float in [0,1); got {olap_req!r}"
                ) from exc
            if not np.isfinite(olap_val) or not (0.0 <= olap_val < 1.0):
                raise ValueError(f"`olap` must be in [0, 1); got {olap_val!r}")
            self.config["final_olap"] = olap_val

        # Save a friendly window name for logging/debugging
        self.config["win_name"] = win_name

    def _process_scheduler_config(self) -> None:
        """Resolve scheduler function and store a friendly name.

        Raises
        ------
        ValueError
            If ``scheduler`` is a string that is not a known plan name.
        TypeError
            If ``scheduler`` is neither a known string nor a callable.
        """
        scheduler_param = self.config["scheduler"]
        if isinstance(scheduler_param, str):
            sched_map = {
                "lpsd": lpsd_plan,
                "ltf": ltf_plan,
                "vectorized_ltf": vectorized_ltf_plan,
                "new_ltf": new_ltf_plan,
            }
            try:
                self.config["scheduler_func"] = sched_map[scheduler_param]
            except KeyError as exc:
                raise ValueError(
                    f"Scheduler '{scheduler_param}' not recognized. "
                    f"Available: {list(sched_map.keys())}"
                ) from exc
            self.config["scheduler_name"] = scheduler_param
        elif callable(scheduler_param):
            self.config["scheduler_func"] = scheduler_param
            self.config["scheduler_name"] = getattr(
                scheduler_param, "__name__", "custom_sched"
            )
        else:
            raise TypeError(
                "Scheduler must be a recognized string or a callable function."
            )

    def plan(self) -> dict[str, Any]:
        """
        Generates, caches, and returns the computation plan.

        The plan is a dictionary detailing the segmentation (lengths, overlaps)
        and frequency bins for the analysis. It is generated on the first call
        and cached for subsequent calls unless parameters are changed.

        Returns
        -------
        dict
            A dictionary containing the full computation plan, including arrays
            for frequencies (`f`), segment lengths (`L`), number of averages (`K`),
            per-frequency segment starts (`D`), actual overlaps (`O`), etc.

        Raises
        ------
        RuntimeError
            If ``force_target_nf`` cannot hit the requested bin count, or the
            plan lengths disagree after the band filter.
        ValueError
            If the scheduler output is missing a required key, array lengths
            disagree, a segment start is out of bounds, or the band contains
            no frequencies.
        """
        if self._plan_cache is not None:
            return self._plan_cache

        scheduler_func = self.config["scheduler_func"]
        sched_name = self.config.get(
            "scheduler_name", getattr(scheduler_func, "__name__", "scheduler")
        )

        # ---- Common kwargs for any scheduler (tolerates extra keys) ------------
        common_kwargs = {
            "N": self.nx,
            "fs": self.fs,
            "olap": self.config["final_olap"],
            "bmin": self.config["bmin"],
            "Lmin": self.config["Lmin"],
            "Kdes": self.config["Kdes"],
        }

        # Some schedulers accept 'num_patch_pts' (new_ltf). Detect by name.
        if getattr(scheduler_func, "__name__", "") == "new_ltf_plan":
            common_kwargs["num_patch_pts"] = self.config["num_patch_pts"]

        # ---- Optional: force target nf via Jdes search --------------------------
        if self.config["force_target_nf"]:
            if self.verbose:
                logger.info(
                    f"[plan] Adjusting Jdes to target nf={self.config['Jdes']} using {sched_name}..."
                )
            target_nf = int(self.config["Jdes"])
            solved_Jdes = find_Jdes_binary_search(
                scheduler_func, target_nf, **common_kwargs
            )
            if solved_Jdes is None:
                raise RuntimeError(
                    "Failed to generate plan with forced number of frequencies."
                )
            self.config["Jdes"] = int(solved_Jdes)

        # ---- Generate plan ------------------------------------------------------
        call_kwargs = dict(common_kwargs, Jdes=int(self.config["Jdes"]))
        plan_output = scheduler_func(**call_kwargs)

        # ---- Validate scheduler output ------------------------------------------
        REQUIRED = ("f", "r", "b", "L", "K", "navg", "D", "O")
        for k in REQUIRED:
            if k not in plan_output:
                raise ValueError(f"Scheduler output missing key '{k}'.")

        # Ensure arrays have consistent lengths
        lens = [len(plan_output[k]) for k in ("f", "r", "b", "L", "K", "navg", "O")]
        if not all(L == lens[0] for L in lens):
            raise ValueError(
                "Scheduler arrays have inconsistent lengths: "
                + ", ".join(
                    f"{name}={len(plan_output[name])}"
                    for name in ("f", "r", "b", "L", "K", "navg", "O")
                )
            )
        if (
            not isinstance(plan_output["D"], (list, tuple))
            or len(plan_output["D"]) != lens[0]
        ):
            raise ValueError(
                "Scheduler 'D' must be a list of per-frequency start arrays with matching length."
            )

        nf = int(lens[0])
        plan_output["nf"] = nf

        # ---- Type & contiguity normalization -----------------------------------
        # 1D arrays
        plan_output["f"] = np.ascontiguousarray(plan_output["f"], dtype=np.float64)
        plan_output["r"] = np.ascontiguousarray(plan_output["r"], dtype=np.float64)
        plan_output["b"] = np.ascontiguousarray(plan_output["b"], dtype=np.float64)
        plan_output["L"] = np.ascontiguousarray(plan_output["L"], dtype=np.int64)
        plan_output["K"] = np.ascontiguousarray(plan_output["K"], dtype=np.int64)
        plan_output["navg"] = np.ascontiguousarray(plan_output["navg"], dtype=np.int64)
        plan_output["O"] = np.ascontiguousarray(plan_output["O"], dtype=np.float64)

        # 'D' is ragged: normalize each to int64 arrays and validate bounds
        D_norm = []
        N = self.nx
        for i, d in enumerate(plan_output["D"]):
            arr = np.asarray(d, dtype=np.int64)
            if arr.ndim != 1:
                raise ValueError(f"D[{i}] must be 1D, got shape {arr.shape}.")
            L_i = int(plan_output["L"][i])
            if (L_i < self.config["Lmin"] and scheduler_func != lpsd_plan) or L_i < 1:
                raise ValueError(f"L[{i}]={L_i} invalid (min {self.config['Lmin']}).")
            # bounds: 0 <= start <= N-L
            if arr.size == 0:
                raise ValueError(
                    f"D[{i}] is empty; scheduler produced zero segments for bin {i}."
                )
            if (arr < 0).any() or (arr > (N - L_i)).any():
                raise ValueError(
                    f"D[{i}] contains out-of-bounds starts for L={L_i} and N={N}."
                )
            # K / navg sanity
            K_i = int(plan_output["K"][i])
            if K_i != arr.size:
                raise ValueError(
                    f"K[{i}]={K_i} does not match number of starts D[{i}]={arr.size}."
                )
            D_norm.append(arr)
        plan_output["D"] = D_norm  # keep as list of np.ndarray[int64]

        # ---- Optional band-pass on f -------------------------------------------
        if self.config["band"] is not None:
            fmin, fmax = self.config["band"]
            if not (np.isfinite(fmin) and np.isfinite(fmax) and fmax >= fmin):
                raise ValueError(f"Invalid band (fmin, fmax)={self.config['band']!r}.")
            mask = (plan_output["f"] >= fmin) & (plan_output["f"] <= fmax)
            if not np.any(mask):
                raise ValueError("No frequencies found in the specified band.")
            # apply mask to vector fields
            for key in ("f", "r", "b", "L", "K", "navg", "O"):
                plan_output[key] = plan_output[key][mask]
            # D is ragged -> filter by mask
            plan_output["D"] = [d for d, keep in zip(D_norm, mask) if keep]
            plan_output["nf"] = int(plan_output["f"].shape[0])

        # ---- Final sanity: nf coherence ----------------------------------------
        nf2 = int(plan_output["f"].shape[0])
        if nf2 != len(plan_output["D"]):
            raise RuntimeError(
                "Internal plan error: length mismatch after band filter."
            )
        if self.verbose:
            logger.info(
                f"[plan] {sched_name}: nf={nf2}, "
                f"f∈[{plan_output['f'][0]:.6g}, {plan_output['f'][-1]:.6g}] Hz, "
                f"L∈[{int(np.min(plan_output['L']))}, {int(np.max(plan_output['L']))}], "
                f"K median={int(np.median(plan_output['K']))}"
            )

        self._plan_cache = plan_output
        return self._plan_cache

    def diagnose_plan(
        self,
        *,
        band: tuple[float, float] | None = None,
        max_delay: float | None = None,
        adjacent: bool = False,
    ) -> PlanDiagnostics:
        """Predict the plan's response and scatter without computing a spectrum.

        Parameters
        ----------
        band : tuple of float, optional
            Restrict the existing plan to an inclusive frequency range in Hz.
        max_delay : float, optional
            Evaluate the gain at this delay in seconds (whole samples only).
            This checks one lag, not all smaller lags.
        adjacent : bool, optional
            Calculate correlations between neighboring power estimates.

        Returns
        -------
        PlanDiagnostics
            Bandwidths, white gain, relative PSD scatter and work per plan.
            The exact scatter and correlations assume real Gaussian white
            noise. They are not confidence limits for a colored spectrum.
            ``window_half_width`` is the first-null half-width of the
            plan window, in bins, from ``utils.window_half_width``.
            ``below_half_width`` marks rows whose fractional bin ``b`` is
            below that width. The scheduler default ``bmin = 1`` is
            unchanged.

        Raises
        ------
        ValueError
            If the band is empty or invalid, the delay is invalid, or a
            window or projected response is degenerate.
        TypeError
            If ``adjacent`` is not boolean.
        """
        from speckit.diagnostics import diagnose_plan

        return diagnose_plan(self, band=band, max_delay=max_delay, adjacent=adjacent)

    def spectral_plan(self) -> SpectralPlan:
        """Return the immutable plan beside the dict from ``plan``.

        The dict from ``plan`` is unchanged. Kaiser windows record ``psll``.
        Every other window records ``psll`` as absent. The PSD convention
        on the plan is one-sided and the CSD orientation is ``X*conj(Y)``.

        Returns
        -------
        SpectralPlan
            Validated copy of the cached plan and this analyzer's configuration.
        """
        raw = self.plan()
        psll = self.config["psll"] if self.config["win_name"] == "kaiser" else None
        return SpectralPlan.from_dict(
            raw,
            fs=self.fs,
            N=self.nx,
            olap=float(self.config["final_olap"]),
            bmin=float(self.config["bmin"]),
            Lmin=int(self.config["Lmin"]),
            Jdes=int(self.config["Jdes"]),
            Kdes=int(self.config["Kdes"]),
            scheduler=str(self.config["scheduler_name"]),
            window=str(self.config["win_name"]),
            psll=None if psll is None else float(psll),
            order=int(self.config["order"]),
            missing=str(self.config["missing"]),
            band=self.config["band"],
        )

    def compute_single_bin(
        self,
        freq: float,
        *,
        fres: float | None = None,
        L: int | None = None,
        storage: str = "summary",
    ) -> SpectrumResult:
        """
        Executes spectral analysis for a single, user-defined frequency bin.

        This method is optimized for calculating spectral quantities at one
        specific frequency, defined by either a frequency resolution (`fres`)
        or a segment length (`L`). Returns a SpectrumResult where all arrays
        have length 1 (single-bin). Spectral densities are one-sided.

        Parameters
        ----------
        freq : float
            Fourier frequency in Hz. Must be finite and non-negative.
        fres : float, optional
            Frequency resolution in Hz. Provide this or ``L``, not both.
            Defaults to None.
        L : int, optional
            Segment length in samples. Provide this or ``fres``, not both.
            Defaults to None.
        storage : str, optional
            ``"summary"`` (default) returns the five bin statistics.
            ``"replicates"`` also keeps each segment's direct coefficient
            on ``Xseg`` and, for a cross-spectrum, ``Yseg``. The summary
            statistic is unchanged. An unknown value raises.

        Returns
        -------
        SpectrumResult
            One-bin result. Cross-spectra use ``Pxy = X * conj(Y)``.
            Densities are one-sided.

        Raises
        ------
        ValueError
            If ``freq`` is invalid, both or neither of ``fres`` and ``L``
            are set, the segment length does not fit the series, or
            ``storage`` is not ``"summary"`` or ``"replicates"``.

        Notes
        -----
        - ``Pxy = X * conj(Y)``
          (``Im{Pxy} = i_x*r_y - r_x*i_y``). This product is the
          conjugate of SciPy's product ``conj(X) * Y``.
        """
        import time as _time

        import numpy as _np

        if storage not in ("summary", "replicates"):
            raise ValueError(
                f"storage must be 'summary' or 'replicates', got {storage!r}."
            )

        # -------- Basic validation ----------
        if not _np.isfinite(freq) or freq < 0:
            raise ValueError(
                f"`freq` must be a finite, non-negative float. Got {freq!r}."
            )
        if freq > self.fs * 0.5 + 1e-12:
            logger.warning(
                f"Requested freq={freq:g} Hz exceeds Nyquist ({self.fs / 2:g} Hz). "
                "Proceeding, but results may be meaningless in one-sided interpretation."
            )

        # -------- Segment length & resolution ----------
        if L is not None and fres is not None:
            raise ValueError("Provide only one of `fres` or `L`, not both.")
        if L is not None:
            segL = int(L)
            if segL < 1:
                raise ValueError(f"Invalid segment length segL={segL}.")
            final_fres = float(self.fs) / segL
        elif fres is not None:
            if not _np.isfinite(fres) or fres <= 0:
                raise ValueError(
                    f"`fres` must be a positive finite float. Got {fres!r}."
                )
            final_fres = float(fres)
            segL = round(float(self.fs) / final_fres)
            if segL < 1:
                segL = 1
                final_fres = float(self.fs) / segL
        else:
            raise ValueError("Provide either `fres` or `L`.")

        if segL > self.nx:
            raise ValueError(f"Invalid segment length segL={segL} for N={self.nx}.")

        # -------- Segmentation (starts) ----------
        if self.nx == segL:
            navg = 1
            starts = _np.array([0], dtype=_np.int64)
        else:
            olap = float(self.config["final_olap"])
            navg = int(round_half_up(((self.nx - segL) / (1.0 - olap)) / segL + 1.0))
            if navg <= 1:
                navg = 1
                starts = _np.array([0], dtype=_np.int64)
            else:
                shift = (self.nx - segL) / (navg - 1)
                starts = _np.round(_np.arange(navg) * shift).astype(_np.int64)

        # bounds check to convert segfaults into clear errors
        if (starts < 0).any() or (starts > (self.nx - segL)).any():
            raise ValueError(
                f"Computed segment starts out of bounds for segL={segL}, N={self.nx}."
            )

        # -------- Window (helper) ----------
        def _build_window(win_func, Lint: int, alpha_val):
            if win_func in (np_kaiser, sp_kaiser):
                if alpha_val is None:
                    raise ValueError("Kaiser window selected but 'alpha' is not set.")
                wloc = win_func(Lint + 1, alpha_val * _np.pi)[:-1]
            else:
                wloc = win_func(Lint)
            wloc = _np.asarray(wloc, dtype=_np.float64)
            if wloc.shape[0] != Lint:
                raise ValueError(f"Window length {wloc.shape[0]} != L {Lint}")
            S1loc = float(_np.sum(wloc))
            S2loc = float(_np.sum(wloc * wloc))
            return wloc, S1loc, S2loc

        win_func = self.config["win_func"]
        alpha = self.config.get("alpha", None)
        w, S1, S2 = _build_window(win_func, segL, alpha)

        # -------- Inputs for kernels ----------
        x1 = _np.ascontiguousarray(self.x1, dtype=_np.float64)
        x2 = _np.ascontiguousarray(self.x2, dtype=_np.float64) if self.iscsd else None
        is_cross = self.iscsd
        order = int(self.config.get("order", 0))
        omega = 2.0 * _np.pi * float(freq) / float(self.fs)

        if order not in (-1, 0, 1, 2):
            raise ValueError("order must be one of {-1, 0, 1, 2}.")

        Q = None
        if order in (1, 2):
            Q = _build_Q(segL, order).astype(_np.float64, copy=False)

        # -------- Run kernel ----------
        t0 = _time.perf_counter()
        MXX, MYY, mu_r, mu_i, M2 = _bin_stats(
            x1, x2 if is_cross else None, starts, segL, w, omega, order, Q
        )
        tm = _time.perf_counter() - t0
        nu = _overlap_dof(w, starts)

        # -------- Package SpectrumResult ----------
        m = float(freq) / final_fres
        XY = complex(mu_r, mu_i)

        single_bin_results = {
            "f": _np.array([freq], dtype=_np.float64),
            "r": _np.array([final_fres], dtype=_np.float64),
            "b": _np.array([m], dtype=_np.float64),
            "L": _np.array([segL], dtype=_np.int64),
            "K": _np.array([int(starts.shape[0])], dtype=_np.int64),
            "navg": _np.array([int(starts.shape[0])], dtype=_np.int64),
            "D": _np.array([starts], dtype=object),
            "O": _np.array([self.config["final_olap"]], dtype=_np.float64),
            "i": _np.array([0], dtype=_np.int64),
            "XX": _np.array([float(MXX)], dtype=_np.float64),
            "YY": _np.array([float(MYY)], dtype=_np.float64),
            "XY": _np.array([XY], dtype=_np.complex128),
            "S12": _np.array([S1 * S1], dtype=_np.float64),
            "S2": _np.array([S2], dtype=_np.float64),
            "M2": _np.array([float(M2)], dtype=_np.float64),
            "nu": _np.array([nu], dtype=_np.float64),
            "compute_t": _np.array([float(tm)], dtype=_np.float64),
        }
        if storage == "replicates":
            xseg, yseg = segment_coefficients(
                x1,
                x2 if is_cross else None,
                starts,
                segL,
                w,
                omega,
                order,
                Q,
            )
            single_bin_results["Xseg"] = xseg
            if yseg is not None:
                single_bin_results["Yseg"] = yseg

        return SpectrumResult(single_bin_results, self.config, self.iscsd, self.fs)

    def _window_powers(self, length: int) -> tuple[np.ndarray, float, float]:
        """Return ``(w, S1, S2)`` for the resolved window at length ``L``.

        Kaiser windows use ``w(L + 1)[:-1]``, the same samples the bin
        loop averages. ``S2`` is ``sum(w**2)``.

        Parameters
        ----------
        length : int
            Segment length ``L``.

        Returns
        -------
        w : (L,) ndarray
            Window samples.
        S1, S2 : float
            Sum of ``w``, and sum of ``w**2``.

        Raises
        ------
        RuntimeError
            If a Kaiser window has no alpha.
        ValueError
            If the window length is not ``L``.
        """
        window = _resolved_window(
            self.config["win_func"], length, self.config.get("alpha", None)
        )
        s1 = float(np.sum(window))
        s2 = float(np.sum(window * window))
        return window, s1, s2

    def compute(self) -> SpectrumResult:
        """
        Executes the spectral analysis and returns a SpectrumResult object.

        This method performs the core computation. It uses the generated plan
        to segment the data, apply windowing and Goertzel reductions, and
        average the results. Spectral densities on the result are one-sided.
        Cross-spectra use ``Pxy = X * conj(Y)``.

        Returns
        -------
        SpectrumResult
            An object containing all computed spectral quantities and helper methods.
        """
        plan = self.plan()
        nf = int(plan["nf"])

        if self.verbose:
            logger.info(f"Computing {nf} frequencies...")

        t0 = time.perf_counter()
        # Single chunk path (kept simple & explicit)
        results_list = [self._lpsd_core(np.arange(nf, dtype=np.int64))]
        t_total = time.perf_counter() - t0

        if self.verbose:
            logger.info(f"Computation completed in {t_total:.2f} seconds.")

        # Collect into contiguous arrays
        XX = np.empty(nf, dtype=np.float64)
        YY = np.empty(nf, dtype=np.float64)
        XY = np.empty(nf, dtype=np.complex128)
        S12 = np.empty(nf, dtype=np.float64)
        S2 = np.empty(nf, dtype=np.float64)
        M2 = np.empty(nf, dtype=np.float64)
        tms = np.empty(nf, dtype=np.float64)
        nus = np.empty(nf, dtype=np.float64)

        for chunk in results_list:
            for i, xy, mxx, myy, s12, s2, m2, tm, nu in chunk:
                XX[int(i)] = mxx
                YY[int(i)] = myy
                XY[int(i)] = xy
                S12[int(i)] = s12
                S2[int(i)] = s2
                M2[int(i)] = m2
                tms[int(i)] = tm
                nus[int(i)] = nu

        n_chan = int(self.channels.shape[0])
        if n_chan == 1:
            matrix = _pair_matrix(XX, S2, float(self.fs))
        elif n_chan == 2:
            matrix = _pair_matrix(XX, S2, float(self.fs), yy=YY, xy=XY)
        else:
            order = int(self.config["order"])
            windows: dict[int, np.ndarray] = {}
            for length in np.unique(np.asarray(plan["L"], dtype=np.int64)):
                weights, _s1, _s2 = self._window_powers(int(length))
                windows[int(length)] = weights
            matrix = _spectral_matrix(
                self.channels, float(self.fs), plan, windows, order=order
            )
        final_results = {
            **plan,
            "XX": XX,
            "YY": YY,
            "XY": XY,
            "S12": S12,
            "S2": S2,
            "M2": M2,
            "nu": nus,
            "compute_t": tms,
            "spectral_matrix": matrix,
        }
        return SpectrumResult(final_results, self.config, self.iscsd, self.fs)

    def _lpsd_core(self, f_indices: np.ndarray) -> list[list[int | complex | float]]:
        """
        Core processing loop for a block of frequency indices.

        Parameters
        ----------
        f_indices : np.ndarray
            Frequency-bin indices into the cached plan.

        Returns
        -------
        list of list
            One row per index: bin index, complex ``X * conj(Y)``, ``MXX``,
            ``MYY``, ``S1**2``, ``S2``, ``M2``, elapsed seconds, and ``nu``.

        Raises
        ------
        ValueError
            If a window length does not equal ``L``, or a segment start is
            out of bounds.

        Notes
        -----
        - ``Pxy = X * conj(Y)``
          (``Im{Pxy} = i_x * r_y - r_x * i_y``). This product is the
          conjugate of SciPy's product ``conj(X) * Y``.
        - With Numba on and the Kaiser window, one call to
          ``speckit.core._plan_kaiser_stats`` computes every bin. It returns
          the same ``MXX``, ``MYY``, ``X * conj(Y)``, ``M2``, ``S1``, and ``S2``
          as the per-bin loop. That call has no per-bin clock, so every
          elapsed entry holds its wall time divided by the number of bins,
          and the entries still sum to the call's time.
        - Otherwise the loop runs bin by bin with ``_bin_stats``, a per-L
          window cache, and a per-(L, order) Q cache. Each elapsed entry is
          the time of its bin before the ``nu`` computation.
        """
        plan = self._plan_cache  # plan() already validated & cached before calling
        assert plan is not None

        if self.config["win_func"] is np_kaiser and _plan_kernel_enabled():
            return self._lpsd_core_kaiser(f_indices)

        results_block: list[list[int | complex | float]] = []

        # Per-L window cache: L -> (w, S1, S2)
        window_cache: dict[int, tuple[np.ndarray, float, float]] = {}
        # Per-(L,order) Q cache
        Q_cache: dict[tuple[int, int], np.ndarray] = {}

        # Contiguous, typed views for kernels
        x1 = np.ascontiguousarray(self.x1, dtype=np.float64)
        x2 = np.ascontiguousarray(self.x2, dtype=np.float64) if self.iscsd else None

        order = int(self.config["order"])
        fs = float(self.fs)
        N = int(self.nx)

        # Import kernels & fallbacks once

        def _build_window(L: int) -> tuple[np.ndarray, float, float]:
            """Return (w, S1, S2) for given L with current window config."""
            if L in window_cache:
                return window_cache[L]
            window_cache[L] = self._window_powers(L)
            return window_cache[L]

        for i in f_indices:
            i = int(i)
            t0 = time.perf_counter()

            L = int(plan["L"][i])
            starts = plan["D"][i]  # np.ndarray[int64] (validated in plan())
            # Optional extra guard (keeps crashes friendly if external schedulers are used)
            if (starts < 0).any() or (starts > (N - L)).any():
                raise ValueError(
                    f"D[{i}] contains out-of-bounds starts for L={L}, N={N}."
                )

            w, S1, S2 = _build_window(L)

            # Use frequency in Hz directly (clearer than b/L; both equivalent)
            f_i = float(plan["f"][i])
            omega = 2.0 * np.pi * f_i / fs

            Q = None
            if order in (1, 2):
                key = (L, order)
                Q = Q_cache.get(key)
                if Q is None:
                    Q = _build_Q(L, order)
                    Q_cache[key] = Q

            MXX, MYY, mu_r, mu_i, M2 = _bin_stats(x1, x2, starts, L, w, omega, order, Q)

            XY = complex(mu_r, mu_i)
            elapsed = time.perf_counter() - t0
            nu = _overlap_dof(w, starts)
            # Append tuple in the order consumed by compute()
            results_block.append(
                [
                    i,
                    XY,
                    float(MXX),
                    float(MYY),
                    float(S1 * S1),
                    float(S2),
                    float(M2),
                    float(elapsed),
                    float(nu),
                ]
            )

        return results_block

    def _lpsd_core_kaiser(
        self, f_indices: np.ndarray
    ) -> list[list[int | complex | float]]:
        """Rows of ``_lpsd_core`` from one plan-wide Kaiser kernel call.

        The window is ``np.kaiser(L + 1, alpha * pi)[:-1]``, built inside the
        kernel. The rows have the layout ``_lpsd_core`` documents.

        Parameters
        ----------
        f_indices : np.ndarray
            Frequency-bin indices into the cached plan.

        Returns
        -------
        list of list
            One row per index, as in ``_lpsd_core``.

        Raises
        ------
        RuntimeError
            If the Kaiser window has no alpha.
        ValueError
            If a segment start is out of bounds.
        """
        plan = self._plan_cache
        assert plan is not None
        alpha = self.config.get("alpha", None)
        if alpha is None:
            raise RuntimeError("Kaiser window selected but 'alpha' is not set.")

        indices = [int(i) for i in f_indices]
        lengths = np.asarray(plan["L"], dtype=np.int64)[indices]
        freqs = np.asarray(plan["f"], dtype=np.float64)[indices]
        starts = [plan["D"][i] for i in indices]
        x2 = self.x2 if self.iscsd else None

        t0 = time.perf_counter()
        stats, s1, s2, nu = _plan_kaiser_stats(
            self.x1,
            x2,
            lengths,
            freqs,
            starts,
            float(self.fs),
            int(self.config["order"]),
            float(alpha * np.pi),
        )
        elapsed = (time.perf_counter() - t0) / max(len(indices), 1)

        return [
            [
                i,
                complex(stats[b, 2], stats[b, 3]),
                float(stats[b, 0]),
                float(stats[b, 1]),
                float(s1[b] * s1[b]),
                float(s2[b]),
                float(stats[b, 4]),
                float(elapsed),
                float(nu[b]),
            ]
            for b, i in enumerate(indices)
        ]


class SpectrumResult:
    """
    An immutable container for the results of a spectral analysis.

    This object holds all computed spectral quantities, such as PSDs, CSDs,
    coherence, and transfer functions, along with their associated uncertainties.
    It provides convenient properties for access and methods for plotting and
    further analysis.

    Attributes
    ----------
    f : np.ndarray
        Array of Fourier frequencies in Hz.
    psd : np.ndarray or None
        One-sided Power Spectral Density (auto-spectrum).
    asd : np.ndarray or None
        One-sided Amplitude Spectral Density (auto-spectrum).
    asd_dev : np.ndarray or None
        Analytic one-sigma ASD deviation on an auto-spectrum, in the
        same units as ``asd``. First-order propagation of ``Gxx_dev``
        through ``asd = sqrt(Gxx)``:
        ``Gxx_dev / 2 / sqrt(max(Gxx, 1e-300))``. The floor applies
        only inside that square root. None on a cross-spectrum.
    asd_emp_dev : np.ndarray or None
        Empirical one-sigma ASD deviation on an auto-spectrum, from the
        same first-order map applied to ``Gxx_emp_dev``. Bins with fewer
        than two segments are ``nan``. That test uses the segment count,
        not ``nu``. None on a cross-spectrum.
    csd : np.ndarray or None
        One-sided Cross Spectral Density. ``Pxy = X * conj(Y)``.
    coh : np.ndarray or None
        Magnitude-squared coherence.
    tf : np.ndarray or None
        Complex transfer function estimate.
    GyyRx, GyySx : np.ndarray or None
        Output PSD with the part coherent with x removed,
        ``Gyy - |Gxy|**2 / Gxx = (1 - coh) * Gyy``, clipped at 0. Same values.
    nu : np.ndarray
        Equivalent degrees of freedom of ``Gxx`` per bin, from the window
        overlap correlation of the actual segment starts (Percival & Walden
        1993, p. 292). ``nu == 2 * navg`` when segments do not overlap.
        Analytic errors and the ``*_emp_*`` errors use ``nu / 2`` as the
        independent-segment count.
    Gxx_dev : np.ndarray or None
        Standard deviation of the PSD estimate, ``Gxx * sqrt(2 / nu)``.
    coh_error : np.ndarray or None
        Normalized random error of the coherence estimate.

    Notes
    -----
    - ``Pxy = X * conj(Y)``. This product is the conjugate of
      SciPy's product ``conj(X) * Y``.
    - This class exposes segment-level sufficient statistics:
      `XX_mean`, `YY_mean`, and `XY_M2`.
      From `XY_M2` it also derives empirical (non-parametric) uncertainties:
      `XY_emp_var`, `XY_emp_dev`, and the scaled spectral deviations
      `Gxx_emp_dev` (auto) / `Gxy_emp_dev` (cross). ``asd_dev`` and
      ``asd_emp_dev`` are the matching auto-spectrum ASD deviations.
    - ``gxx_interval`` is a pointwise interval on the one-sided PSD. The
      default plan method uses the measured-mean law of the analysis taps.
      ``method="overlap"`` keeps the 1.1.0 overlap-corrected chi-square.
      Neither form is a simultaneous band. See the method docstring.
    """

    def __init__(
        self,
        results_dict: dict[str, Any],
        config_dict: dict[str, Any],
        iscsd: bool,
        fs: float,
    ) -> None:
        """Initializes the result object."""
        self._data = dict(results_dict)  # shallow copy to allow normalization
        self._config = config_dict
        self.iscsd = bool(iscsd)
        self.fs = float(fs)
        self._cache: dict[str, Any] = {}
        self._window_length: int | None = None
        self._window_samples: np.ndarray | None = None
        self._plan_quantile_cache: dict[float, tuple[np.ndarray, ...]] = {}
        self._white_gain_cache: np.ndarray | None = None
        xseg = self._data.pop("Xseg", None)
        yseg = self._data.pop("Yseg", None)
        self._Xseg = (
            None if xseg is None else np.ascontiguousarray(xseg, dtype=np.complex128)
        )
        self._Yseg = (
            None if yseg is None else np.ascontiguousarray(yseg, dtype=np.complex128)
        )
        matrix = self._data.pop("spectral_matrix", None)
        self._spectral_matrix = (
            None
            if matrix is None
            else np.ascontiguousarray(matrix, dtype=np.complex128)
        )

        # ---- Normalize shapes/dtypes (robustness) ---------------------------
        # Convert list-valued entries to arrays (preserve ragged D as object)
        for key, value in list(self._data.items()):
            if isinstance(value, list):
                if key == "D":
                    self._data[key] = np.array(value, dtype=object)
                else:
                    self._data[key] = np.asarray(value)

        # Enforce expected dtypes when present
        def _as_float64(name):
            if name in self._data:
                self._data[name] = np.ascontiguousarray(
                    self._data[name], dtype=np.float64
                )

        def _as_complex128(name):
            if name in self._data:
                self._data[name] = np.ascontiguousarray(
                    self._data[name], dtype=np.complex128
                )

        def _as_int64(name):
            if name in self._data:
                self._data[name] = np.ascontiguousarray(
                    self._data[name], dtype=np.int64
                )

        for k in ("f", "r", "b", "S12", "S2", "XX", "YY", "M2", "nu", "O", "compute_t"):
            _as_float64(k)
        for k in ("XY",):
            _as_complex128(k)
        for k in ("L", "K", "navg", "i"):
            _as_int64(k)

        # Normalize ragged D to list[np.ndarray[int64]]
        if "D" in self._data and self._data["D"].dtype == object:
            D_list = []
            for d in self._data["D"]:
                arr = np.asarray(d, dtype=np.int64)
                D_list.append(arr)
            self._data["D"] = np.array(D_list, dtype=object)

        # Convenience: number of frequency bins
        self.nf = int(self._data.get("f", np.array([])).shape[0])

    def __len__(self) -> int:
        """Return the number of frequency bins.

        Returns
        -------
        int
            ``nf``, the length of the frequency grid.
        """
        return self.nf

    def __repr__(self) -> str:
        """Return a short description of the result.

        Returns
        -------
        str
            Mode, bin count, and frequency span.
        """
        mode = "CSD" if self.iscsd else "auto"
        fspan = "∅"
        if self.nf:
            fspan = f"[{self._data['f'][0]:.6g}, {self._data['f'][-1]:.6g}] Hz"
        return f"SpectrumResult(mode={mode}, nf={self.nf}, f={fspan})"

    @property
    def Xseg(self) -> np.ndarray | None:
        """Per-segment direct coefficients of channel 0.

        Set when ``compute_single_bin`` is called with
        ``storage="replicates"``. Each value is
        ``sum y[n] exp(-i omega n)`` after the detrend and the window.
        The mean of ``|Xseg|**2`` is ``XX``. One-sided scaling is not
        applied. The summary path leaves this as None.

        Returns
        -------
        (K,) ndarray or None
            Complex coefficients, one per segment.
        """
        return self._Xseg

    @property
    def Yseg(self) -> np.ndarray | None:
        """Per-segment direct coefficients of channel 1.

        Present for a cross-spectrum computed with
        ``storage="replicates"``. The cross-spectrum mean is
        ``mean(Xseg * conj(Yseg))``, which is ``Pxy = X * conj(Y)``.

        Returns
        -------
        (K,) ndarray or None
            Complex coefficients, one per segment.
        """
        return self._Yseg

    @property
    def spectral_matrix(self) -> np.ndarray | None:
        """One-sided spectral matrix, shape ``(nf, n_chan, n_chan)``.

        Entry ``[j, a, b]`` is ``2 * mean(z_a * conj(z_b)) / (fs * S2)``
        at frequency ``j``. ``z_a`` is the direct coefficient of channel
        ``a``. ``[j, 0, 0]`` is ``Gxx`` of channel 0. ``[j, 0, 1]`` is
        ``Gxy`` with ``Pxy = X * conj(Y)``. The attribute ``G`` is
        unchanged.

        Returns
        -------
        (nf, n_chan, n_chan) ndarray or None
            Complex one-sided matrix. None when the result was built
            without one.
        """
        return self._spectral_matrix

    def __getattr__(self, name: str) -> np.ndarray | None:
        """Lazy computation and caching of spectral properties.

        Parameters
        ----------
        name : str
            Attribute name, such as ``asd`` or ``csd``.

        Returns
        -------
        np.ndarray or None
            The computed quantity, or None when it does not apply.

        Raises
        ------
        AttributeError
            If ``name`` is not a stored or derived quantity.
        """
        if name in self._cache:
            return self._cache[name]

        val: np.ndarray | None = None
        # --- Base Quantities ---
        if name == "Gxx":
            # 2 * XX / (fs * S2)
            XX, S2 = self._data["XX"], self._data["S2"]
            val = np.divide(
                2.0 * XX,
                self.fs * S2,
                out=np.zeros_like(XX),
                where=(S2 != 0),
            )
        elif name == "Gyy":
            if self.iscsd:
                YY, S2 = self._data["YY"], self._data["S2"]
                val = np.divide(
                    2.0 * YY,
                    self.fs * S2,
                    out=np.zeros_like(YY),
                    where=(S2 != 0),
                )
            else:
                val = self.Gxx
        elif name == "Gxy":
            if self.iscsd:
                XY, S2 = self._data["XY"], self._data["S2"]
                # Note: magnitude/phase derived from XY elsewhere; here it's scaled by S2 and fs.
                val = np.divide(
                    2.0 * XY,
                    self.fs * S2,
                    out=np.zeros_like(XY),
                    where=(S2 != 0),
                )
            else:
                val = self.Gxx
        elif name == "ENBW":
            S2, S12 = self._data["S2"], self._data["S12"]
            val = np.divide(
                self.fs * S2,
                S12,
                out=np.zeros_like(S2),
                where=(S12 != 0),
            )

        # --- Derived Auto-Spectral Quantities ---
        elif name in ["psd", "G", "asd", "asd_dev", "asd_emp_dev", "ps"]:
            if self.iscsd:
                val = None
            else:
                if name in ["psd", "G"]:
                    val = self.Gxx
                elif name == "asd":
                    val = np.sqrt(self.psd)
                elif name in ("asd_dev", "asd_emp_dev"):
                    # Propagate the PSD deviation through sqrt(Gxx). The floor
                    # protects only the denominator, not the measured power.
                    empirical = name == "asd_emp_dev"
                    dev = self.Gxx_emp_dev if empirical else self.Gxx_dev
                    val = dev / 2 / np.sqrt(np.maximum(self.Gxx, 1e-300))
                    if empirical:
                        # K counts actual segments; nu/2 adjusts for overlap.
                        val[self.K < 2] = np.nan
                elif name == "ps":
                    val = self.psd * self.ENBW

        # --- Derived Cross-Spectral Quantities ---
        elif name in [
            "csd",
            "Gyx",
            "Hxy",
            "Hyx",
            "coh",
            "ccoh",
            "cs",
            "tf",
            "cf",
            "cf_db",
            "cf_rad",
            "cf_deg",
            "cf_rad_unwrapped",
            "cf_deg_unwrapped",
        ]:
            if not self.iscsd:
                val = None
            else:
                if name == "csd":
                    val = self.Gxy
                elif name == "Gyx":
                    val = np.conj(self.Gxy)
                elif name == "Hxy":
                    # Transfer function estimate conj(XY) / XX
                    val = np.divide(
                        np.conj(self._data["XY"]),
                        self._data["XX"],
                        out=np.zeros_like(self._data["XX"], dtype=complex),
                        where=(self._data["XX"] != 0),
                    )
                elif name == "Hyx":
                    val = np.conj(self.Hxy)
                elif name == "coh":
                    val = np.divide(
                        np.abs(self._data["XY"]) ** 2,
                        self._data["XX"] * self._data["YY"],
                        out=np.zeros_like(self._data["XX"]),
                        where=(self._data["XX"] != 0) & (self._data["YY"] != 0),
                    )
                elif name == "ccoh":
                    val = np.divide(
                        self._data["XY"],
                        np.sqrt(self._data["XX"] * self._data["YY"]),
                        out=np.zeros_like(self._data["XX"], dtype=complex),
                        where=(self._data["XX"] != 0) & (self._data["YY"] != 0),
                    )
                elif name == "cs":
                    val = self.csd * self.ENBW
                elif name == "tf":
                    val = self.Hxy
                elif name == "cf":
                    val = np.abs(self.Hxy)
                elif name == "cf_db":
                    val = 20.0 * np.log10(self.cf)
                elif name == "cf_rad":
                    val = np.angle(self.Hxy)
                elif name == "cf_deg":
                    val = np.angle(self.Hxy, deg=True)
                elif name == "cf_rad_unwrapped":
                    val = np.unwrap(self.cf_rad)
                elif name == "cf_deg_unwrapped":
                    val = np.rad2deg(self.cf_rad_unwrapped)

        # --- Conditional Spectra ---
        elif name in ["GyyCx", "GyyRx", "GyySx"]:
            if not self.iscsd:
                val = None
            else:
                if name == "GyyCx":
                    val = self.coh * self.Gyy
                elif name in ("GyyRx", "GyySx"):
                    # Gyy - |Gxy|^2 / Gxx. Cauchy-Schwarz bounds coh by 1, so a
                    # negative 1 - coh is roundoff (always at navg == 1).
                    val = np.maximum(1 - self.coh, 0.0) * self.Gyy

        # --- Errors and Deviations ---
        # --- Exposed kernel statistics (segment means and scatter) ---
        elif name == "XX_mean":
            val = self._data["XX"]
        elif name == "YY_mean":
            val = self._data["YY"] if self.iscsd else self._data["XX"]
        elif name == "XY_M2":
            val = self._data["M2"]

        elif name == "nu":
            # Results built without a segment layout get the independent limit.
            if "nu" in self._data:
                val = self._data["nu"]
            else:
                val = 2.0 * self._data["navg"].astype(np.float64)

        # --- Empirical (non-parametric) uncertainties from segment scatter ---
        elif name in ("XY_emp_var", "XY_emp_dev", "Gxx_emp_dev", "Gxy_emp_dev"):
            n_d = 0.5 * self.nu
            m2 = self._data["M2"]

            # var of the averaged complex XY over overlapped segments:
            # Var(mean) = M2 / (nu / 2), which is M2 / K without overlap
            if name == "XY_emp_var":
                val = np.divide(m2, n_d, out=np.zeros_like(m2), where=(n_d > 0))

            elif name == "XY_emp_dev":
                tmp = np.divide(m2, n_d, out=np.zeros_like(m2), where=(n_d > 0))
                val = np.sqrt(tmp)

            else:
                # Convert raw std of XY to one-sided spectral units via scale = 2 / (fs*S2)
                S2 = self._data["S2"]
                scale = np.divide(
                    2.0, self.fs * S2, out=np.zeros_like(S2), where=(S2 > 0)
                )
                base = np.sqrt(
                    np.divide(m2, n_d, out=np.zeros_like(m2), where=(n_d > 0))
                )

                if name == "Gxx_emp_dev":
                    val = scale * base if not self.iscsd else None
                elif name == "Gxy_emp_dev":
                    val = scale * base if self.iscsd else None

        # --- Textbook errors and deviations (asymptotic formulas) ---
        elif name.endswith(("_dev", "_error")):
            # Bendat & Piersol's n_d is an independent-segment count; overlapped
            # segments count as nu / 2 of them (nu / 2 == navg without overlap).
            n_d = 0.5 * self.nu
            coh = self.coh if self.iscsd else np.ones_like(n_d)

            # Standard Deviations
            if name == "Gxx_dev":
                val = self.Gxx / np.sqrt(n_d)
            elif name == "Gyy_dev":
                val = self.Gyy / np.sqrt(n_d) if self.iscsd else self.Gxx_dev
            elif name == "Hxy_dev":
                val = (
                    np.abs(self.Hxy) * np.sqrt(np.abs(1 - coh)) / np.sqrt(coh * 2 * n_d)
                    if self.iscsd
                    else None
                )
            elif name == "Gxy_dev":
                val = np.sqrt(np.abs(self.Gxy) ** 2 / coh / n_d) if self.iscsd else None
            elif name == "coh_dev":
                val = (
                    np.sqrt(np.abs((2 * coh / n_d) * (1 - coh) ** 2))
                    if self.iscsd
                    else None
                )

            # Normalized Random Errors
            elif name == "Gxx_error":
                val = 1 / np.sqrt(n_d)
            elif name == "Gyy_error":
                val = 1 / np.sqrt(n_d) if self.iscsd else self.Gxx_error
            elif name == "Gxy_error":
                val = 1 / np.sqrt(coh * n_d) if self.iscsd else None
            elif name == "Hxy_mag_error":
                val = (
                    np.sqrt(np.abs(1 - coh)) / (np.sqrt(coh * 2 * n_d))
                    if self.iscsd
                    else None
                )
            elif name == "Hxy_rad_error":
                # Bendat & Piersol phase s.d. in radians; equals Hxy_mag_error.
                val = (
                    np.sqrt(np.abs(1 - coh)) / np.sqrt(coh * 2 * n_d)
                    if self.iscsd
                    else None
                )
            elif name == "Hxy_deg_error":
                val = np.rad2deg(self.Hxy_rad_error) if self.iscsd else None
            elif name == "coh_error":
                val = (
                    np.sqrt(2) * (1 - coh) / (np.sqrt(coh) * np.sqrt(n_d))
                    if self.iscsd
                    else None
                )

        elif name in self._data:
            val = self._data[name]
        else:
            raise AttributeError(
                f"'{type(self).__name__}' object has no attribute '{name}'"
            )

        self._cache[name] = val
        return val

    def __dir__(self) -> list[str]:
        """Enhances tab-completion to include dynamic attributes.

        Returns
        -------
        list of str
            Stored keys plus the derived spectral names.
        """
        default_attrs = super().__dir__()
        dynamic_attrs = [
            "Gxx",
            "Gyy",
            "Gxy",
            "ENBW",
            "psd",
            "asd",
            "asd_dev",
            "asd_emp_dev",
            "ps",
            "csd",
            "Gyx",
            "Hxy",
            "Hyx",
            "coh",
            "ccoh",
            "cs",
            "tf",
            "cf",
            "cf_db",
            "cf_rad",
            "cf_deg",
            "cf_rad_unwrapped",
            "cf_deg_unwrapped",
            "GyyCx",
            "GyyRx",
            "GyySx",
            "nu",
            "Gxx_dev",
            "Gyy_dev",
            "Gxy_dev",
            "Hxy_dev",
            "coh_dev",
            "Gxx_error",
            "Gyy_error",
            "Gxy_error",
            "Hxy_mag_error",
            "Hxy_rad_error",
            "Hxy_deg_error",
            "coh_error",
            "XX_mean",
            "YY_mean",
            "XY_M2",
            "XY_emp_var",
            "XY_emp_dev",
            "Gxx_emp_dev",
            "Gxy_emp_dev",
        ]
        return sorted(set(default_attrs + list(self._data.keys()) + dynamic_attrs))

    def _result_window(self, length: int) -> np.ndarray:
        """Rebuild the analysis window at segment length ``L``.

        The samples come from ``_resolved_window`` and the stored window
        settings. Only the last rebuilt window is kept. The input series
        is not kept.

        Parameters
        ----------
        length : int
            Segment length ``L``.

        Returns
        -------
        (L,) ndarray
            Window samples.

        Raises
        ------
        RuntimeError
            If a Kaiser window has no alpha.
        ValueError
            If the window length is not ``L``.
        """
        length = int(length)
        if self._window_length == length and self._window_samples is not None:
            return self._window_samples
        window = _resolved_window(
            self._config["win_func"], length, self._config.get("alpha", None)
        )
        self._window_length = length
        self._window_samples = window
        return window

    def _plan_quantiles(
        self, conf: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Gain and measured-mean quantiles of every plan row.

        Each row calls ``diagnostics._row_plan_quantiles`` with the
        rebuilt window, ``fs``, the bin frequency, the detrend order,
        and the integer starts. The returned ``q_low`` and ``q_high``
        are quantiles of ``Gxx`` divided by the measured mean. Results
        are cached on this object for the same ``conf``.

        Parameters
        ----------
        conf : float
            Confidence level in ``(0, 1)``.

        Returns
        -------
        g, q_low, q_high, exact : ndarray
            White gain, equal-tailed measured-mean quantiles, and
            whether each row inverted the exact weighted chi-square law.
        """
        key = float(conf)
        cached = self._plan_quantile_cache.get(key)
        if cached is not None:
            gain, q_low, q_high, exact = cached
            return gain, q_low, q_high, exact
        from speckit.diagnostics import _row_plan_quantiles

        n_bin = int(self.nf)
        gain = np.empty(n_bin, dtype=np.float64)
        q_low = np.empty(n_bin, dtype=np.float64)
        q_high = np.empty(n_bin, dtype=np.float64)
        exact = np.empty(n_bin, dtype=bool)
        order = int(self._config["order"])
        freqs = np.asarray(self.f, dtype=np.float64)
        lengths = np.asarray(self.L, dtype=np.int64)
        starts = self.D
        for index in range(n_bin):
            window = self._result_window(int(lengths[index]))
            law = _row_plan_quantiles(
                window,
                float(self.fs),
                float(freqs[index]),
                order,
                np.asarray(starts[index], dtype=np.int64),
                key,
            )
            gain[index] = float(law.g)
            q_low[index] = float(law.q_low)
            q_high[index] = float(law.q_high)
            exact[index] = bool(law.exact)
        packed = (gain, q_low, q_high, exact)
        self._plan_quantile_cache[key] = packed
        self._white_gain_cache = gain
        return packed

    def _white_gain(self) -> np.ndarray:
        """White gain ``||a||**2 / S2`` of every plan row.

        The gain is the mean of ``Gxx / G0`` for real white noise of
        sample variance such that the interior one-sided level is
        ``G0``. It uses the rebuilt window, the stored detrend order,
        and the stored starts. The input series is not read.

        Returns
        -------
        (nf,) ndarray
            White gain of each row.
        """
        if self._white_gain_cache is not None:
            return self._white_gain_cache
        from speckit.response import BinResponse

        n_bin = int(self.nf)
        gain = np.empty(n_bin, dtype=np.float64)
        order = int(self._config["order"])
        freqs = np.asarray(self.f, dtype=np.float64)
        lengths = np.asarray(self.L, dtype=np.int64)
        for index in range(n_bin):
            window = self._result_window(int(lengths[index]))
            s2 = float(np.dot(window, window))
            tap = BinResponse(
                window, float(self.fs), float(freqs[index]), order=order
            )._tap
            power = float(np.vdot(tap, tap).real)
            gain[index] = power / s2
        self._white_gain_cache = gain
        return gain

    def gxx_interval(
        self,
        conf: float = 0.95,
        *,
        method: str = "plan",
        target: str = "measured",
    ) -> tuple[np.ndarray, np.ndarray]:
        """Pointwise bounds on the one-sided PSD ``Gxx``.

        ``method="plan"`` inverts the white-noise law of the analysis
        taps. For real white noise the measured density relative to the
        interior level is a weighted sum of chi-square variables. The
        gain ``g`` is the mean of that law. Equal-tailed quantiles of
        ``Gxx`` divided by the measured mean come from
        ``diagnostics._row_plan_quantiles``. The exact weighted
        chi-square law is inverted when ``K`` is at most 256 and either
        ``K`` is at most 4 or ``nu*`` and the overlap ``nu`` differ by
        more than 2 percent of ``nu``. Otherwise the quantiles are those
        of a chi-square with ``nu*`` degrees of freedom. The bounds on
        the measured mean are ``Gxx / q_high`` and ``Gxx / q_low``.

        ``method="overlap"`` keeps the 1.1.0 chi-square interval. For a
        Gaussian series whose spectrum is flat across the window, away
        from DC and Nyquist, ``nu * Gxx / G_true`` is treated as
        chi-square with the unrounded overlap-corrected ``nu``. The
        detrend is ignored on that path.

        ``target="measured"`` returns bounds on the expected measured
        density. ``target="white"`` divides those bounds by the white
        gain ``g``, so they refer to the interior one-sided white level.

        The bounds are pointwise: a fraction ``conf`` of bins is not
        claimed to fall inside them together, and neighboring bins are
        not independent. On a cross result the interval is still the
        auto-spectrum of channel 0. The window, starts, and settings
        come from this result. The input series is not stored.

        Parameters
        ----------
        conf : float, optional
            Confidence level in ``(0, 1)``. Defaults to 0.95.
        method : str, optional
            ``"plan"`` (default) or ``"overlap"``.
        target : str, optional
            ``"measured"`` (default) or ``"white"``.

        Returns
        -------
        low, high : ndarray
            Lower and upper bounds in the same units as ``Gxx``.

        Raises
        ------
        ValueError
            If ``conf`` is not in ``(0, 1)``, or if ``method`` or
            ``target`` is not one of the names above.
        """
        if not np.isfinite(conf) or not (0.0 < float(conf) < 1.0):
            raise ValueError(f"conf must be in (0, 1), got {conf!r}.")
        if method not in ("plan", "overlap"):
            raise ValueError(f"method must be 'plan' or 'overlap', got {method!r}.")
        if target not in ("measured", "white"):
            raise ValueError(f"target must be 'measured' or 'white', got {target!r}.")
        gxx = np.asarray(self.Gxx, dtype=np.float64)
        if method == "overlap":
            alpha = 1.0 - float(conf)
            nu = np.asarray(self.nu, dtype=np.float64)
            # S_low divides by the upper chi-square quantile, S_high by the lower.
            low = nu * gxx / chi2.ppf(1.0 - alpha / 2.0, nu)
            high = nu * gxx / chi2.ppf(alpha / 2.0, nu)
        else:
            gain, q_low, q_high, _exact = self._plan_quantiles(float(conf))
            low = np.divide(
                gxx, q_high, out=np.full_like(gxx, np.nan), where=(q_high != 0)
            )
            high = np.divide(
                gxx, q_low, out=np.full_like(gxx, np.nan), where=(q_low != 0)
            )
        if target == "white":
            gain = (
                self._plan_quantiles(float(conf))[0]
                if method == "plan"
                else self._white_gain()
            )
            low = np.divide(low, gain, out=np.full_like(low, np.nan), where=(gain != 0))
            high = np.divide(
                high, gain, out=np.full_like(high, np.nan), where=(gain != 0)
            )
        return low, high

    def get_rms(self, pass_band: tuple[float, float] | None = None) -> float:
        """
        Computes the Root Mean Square (RMS) of the signal by integrating the ASD.

        Parameters
        ----------
        pass_band : tuple of (float, float), optional
            The frequency band `(f_min, f_max)` over which to compute the RMS.
            If None, the entire frequency range is used. Defaults to None.

        Returns
        -------
        float
            The RMS of the one-sided ASD over ``pass_band``, or over the
            whole grid when ``pass_band`` is None.

        Raises
        ------
        NotImplementedError
            If the result is a cross-spectrum.
        ValueError
            If ``pass_band`` is not a pair of finite floats.
        """
        if self.iscsd:
            raise NotImplementedError(
                "RMS calculation is only available for auto-spectra."
            )

        if pass_band is not None:
            try:
                fmin, fmax = float(pass_band[0]), float(pass_band[1])
            except Exception as exc:
                raise ValueError(
                    f"Invalid pass_band {pass_band!r}; expected (f_min, f_max)."
                ) from exc
            if not (np.isfinite(fmin) and np.isfinite(fmax)):
                raise ValueError("pass_band must contain finite floats.")
            if fmax < fmin:
                fmin, fmax = fmax, fmin
            band = (fmin, fmax)
        else:
            band = None

        # integral_rms handles None-band as full span
        return float(integral_rms(self.f, self.asd, band))

    def get_measurement(
        self, freq: ArrayLike, which: str
    ) -> float | complex | np.ndarray:
        """
        Evaluates a spectral quantity at given frequencies via interpolation.

        Parameters
        ----------
        freq : float or np.ndarray
            The frequency or frequencies at which to evaluate the result.
        which : str
            The name of the spectral quantity to retrieve (e.g., 'asd', 'coh').

        Returns
        -------
        float, complex, or np.ndarray
            A scalar when ``freq`` is scalar, otherwise an array. Complex
            quantities stay complex.

        Raises
        ------
        ValueError
            If ``freq`` contains a non-finite value.
        AttributeError
            If ``which`` is not a quantity on this result.

        Notes
        -----
        - Complex quantities are interpolated component-wise (real & imaginary),
        then recombined.
        - Values outside the tabulated frequency range will be extrapolated
        as the boundary values (np.interp behavior).
        """
        target_signal = getattr(self, which)
        f = np.asarray(freq, dtype=float)

        # Handle scalar input path at the end to preserve dtype/shape.
        was_scalar = np.isscalar(freq)

        # Ensure finite frequencies; np.interp will handle monotonic x.
        if not np.all(np.isfinite(f)):
            raise ValueError("`freq` contains non-finite values.")

        if np.iscomplexobj(target_signal):
            real_part = np.interp(f, self.f, np.real(target_signal))
            imag_part = np.interp(f, self.f, np.imag(target_signal))
            out = real_part + 1j * imag_part
        else:
            out = np.interp(f, self.f, target_signal)

        return out.item() if was_scalar else out

    def to_dataframe(self) -> pd.DataFrame:
        """
        Exports all computed spectral quantities to a pandas DataFrame.

        The DataFrame will be indexed by frequency and will contain columns for
        all available spectral estimates and their uncertainties.

        Returns
        -------
        pd.DataFrame
            A DataFrame containing the spectral analysis results.

        Raises
        ------
        ImportError
            If pandas is not installed.
        """
        # Start with frequency as index
        df_dict: dict[str, np.ndarray] = {"f": np.asanyarray(self.f)}
        n = df_dict["f"].shape[0]

        # Enumerate attributes once; filter to ndarray of matching length
        for attr in sorted(set(dir(self)) - {"iscsd", "fs"}):
            if attr.startswith("_"):
                continue
            # Avoid calling methods
            try:
                val = getattr(self, attr)
            except AttributeError:
                continue
            if callable(val):
                continue
            if isinstance(val, np.ndarray) and val.ndim == 1 and val.shape == (n,):
                df_dict[attr] = val

        try:
            import pandas as pd
        except ImportError as exc:
            raise ImportError(
                "to_dataframe needs pandas. Install the io extra: "
                "pip install 'speckit[io]'."
            ) from exc

        df = pd.DataFrame(df_dict).set_index("f")
        return df

    def plot(
        self,
        which: str | None = None,
        *,
        ax: Axes | None = None,
        ylabel: str | None = None,
        dB: bool = False,
        deg: bool = True,
        unwrap: bool = True,
        errors: bool = False,
        sigma: int = 1,
        **kwargs: Any,
    ) -> tuple[Figure, Axes | tuple[Axes, Axes]]:
        """
        A flexible plotting method for various spectral quantities.

        Parameters
        ----------
        which : str, optional
            The quantity to plot. Options include 'asd', 'psd', 'coh', 'csd', 'cf',
            and 'bode'. If None, defaults to 'bode' for cross-spectra and
            'asd' for auto-spectra.
        ax : matplotlib.axes.Axes, optional
            An existing Axes object to plot on. If None, a new Figure and Axes
            are created. Defaults to None.
        ylabel : str, optional
            Custom label for the y-axis. Defaults to None.
        dB : bool, optional
            For 'bode' or 'cf' plots, display magnitude in decibels. Defaults to False.
        deg : bool, optional
            For 'bode' plots, display phase in degrees. If False, uses radians.
            Defaults to True.
        unwrap : bool, optional
            For 'bode' plots, unwrap the phase angle. Defaults to True.
        errors : bool, optional
            If True, plot error bands around the main trace. The ASD band
            uses ``asd_dev``. Defaults to False.
        sigma : int, optional
            The number of standard deviations (sigma) to show in the error band.
            Defaults to 1.
        **kwargs
            Additional keyword arguments passed to the plotting function.

        Returns
        -------
        tuple
            A tuple containing the matplotlib Figure and either a single Axes
            object or a tuple of two Axes objects (for bode plots).

        Raises
        ------
        ValueError
            If ``which`` is unknown, a Bode plot is requested for an
            auto-spectrum, or the selected trace has no finite samples.
        """
        import matplotlib.pyplot as plt

        plot_options = {
            "psd": ("loglog", self.f, self.psd, "Power Spectral Density"),
            "asd": ("loglog", self.f, self.asd, "Amplitude Spectral Density"),
            "coh": ("semilogx", self.f, self.coh, "Coherence"),
            "csd": (
                "loglog",
                self.f,
                np.abs(self.csd) if self.csd is not None else None,
                "|Cross Spectral Density|",
            ),
            "cf": ("loglog", self.f, self.cf, "Coupling Factor Magnitude"),
            "bode": "bode",
        }

        if which is None:
            which = "bode" if self.iscsd else "asd"

        if which not in plot_options:
            raise ValueError(
                f"Plot type '{which}' not recognized. Available: {list(plot_options.keys())}"
            )

        # --- Bode Plot Logic ---
        if which == "bode":
            if not self.iscsd:
                raise ValueError("Bode plot is only available for cross-spectra.")
            fig, (ax_mag, ax_phase) = plt.subplots(2, 1, sharex=True, figsize=(7, 5))

            mag_data = self.cf_db if dB else self.cf
            if mag_data is None:
                raise ValueError("No cross-spectrum data available for 'bode' plot.")

            plot_func_mag = ax_mag.semilogx if dB else ax_mag.loglog
            plot_func_mag(self.f, mag_data, **kwargs)
            ax_mag.set_ylabel(f"Magnitude {'(dB)' if dB else ''}")
            if errors:
                mag_error = self.Hxy_mag_error
                lower = mag_data * (1 - sigma * mag_error)
                upper = mag_data * (1 + sigma * mag_error)
                if dB:
                    # Protect against log of nonpositive
                    lower = 20.0 * np.log10(np.maximum(lower, 1e-300))
                    upper = 20.0 * np.log10(np.maximum(upper, 1e-300))
                ax_mag.fill_between(
                    self.f,
                    lower,
                    upper,
                    alpha=0.3,
                    label=f"±{sigma}σ",
                    color=kwargs.get("color"),
                )
                ax_mag.legend()

            phase_data_rad = np.unwrap(self.cf_rad) if unwrap else self.cf_rad
            phase_data = np.rad2deg(phase_data_rad) if deg else phase_data_rad
            ax_phase.semilogx(self.f, phase_data, **kwargs)
            ax_phase.set_ylabel(f"Phase {'(deg)' if deg else '(rad)'}")
            if errors:
                phase_error = self.Hxy_deg_error if deg else self.Hxy_rad_error
                ax_phase.fill_between(
                    self.f,
                    phase_data - sigma * phase_error,
                    phase_data + sigma * phase_error,
                    alpha=0.3,
                    label=f"±{sigma}σ",
                    color=kwargs.get("color"),
                )
                ax_phase.legend()

            ax_phase.set_xlabel("Frequency (Hz)")
            fig.tight_layout()
            return fig, (ax_mag, ax_phase)

        # --- Single Axis Plot Logic ---
        plot_type, x, y, default_label = plot_options[which]
        if y is None:
            raise ValueError(f"'{which}' is not available for this analysis type.")

        # Drop NaNs/inf quietly to avoid matplotlib warnings
        x = np.asarray(x, dtype=float)
        y = np.asarray(y)
        finite_mask = np.isfinite(x) & np.isfinite(y)
        if not np.any(finite_mask):
            raise ValueError(f"No finite data to plot for '{which}'.")

        x = x[finite_mask]
        y = y[finite_mask]

        fig, ax1 = (ax.get_figure(), ax) if ax is not None else plt.subplots()
        plot_func = getattr(ax1, plot_type)
        plot_func(x, y, **kwargs)
        ax1.set_xlabel("Frequency (Hz)")
        ax1.set_ylabel(ylabel if ylabel is not None else default_label)

        if errors:
            error_map = {
                "asd": self.asd_dev,
                "psd": self.Gxx_dev,
                "coh": self.coh_dev,
                "csd": self.Gxy_dev,
                "cf": self.Hxy_dev,
            }
            err = error_map.get(which)
            if isinstance(err, np.ndarray) and err.shape == self.f.shape:
                err = err[finite_mask]
                ax1.fill_between(
                    x,
                    y - sigma * err,
                    y + sigma * err,
                    alpha=0.3,
                    label=f"±{sigma}σ",
                    color=kwargs.get("color"),
                )
                ax1.legend()

        fig.tight_layout()
        return fig, ax1


def lpsd(data: ArrayLike, fs: float, **kwargs: Any) -> SpectrumResult:
    """Computes one-sided spectral estimates. Same as ``compute_spectrum``.

    Parameters
    ----------
    data : array-like
        Input series. 1D for an auto-spectrum, 2xN or Nx2 for a
        cross-spectrum, or ``(n_chan, n_time)`` for more than two channels.
    fs : float
        Sampling frequency in Hz.
    **kwargs
        Forwarded to ``compute_spectrum``.

    Returns
    -------
    SpectrumResult
        One-sided spectral estimates. Cross-spectra use ``Pxy = X * conj(Y)``.
    """
    return compute_spectrum(data, fs, **kwargs)


def compute_spectrum(data: ArrayLike, fs: float, **kwargs: Any) -> SpectrumResult:
    """
    Computes spectral estimates for one or two time-series in a single call.

    This is the primary high-level function for performing spectral analysis.
    It handles configuration, planning, and computation in one step,
    returning a comprehensive result object. It serves as a convenient
    wrapper around the `SpectrumAnalyzer` and `SpectrumResult` classes.
    Spectral densities are one-sided. Cross-spectra use ``Pxy = X * conj(Y)``.

    Parameters
    ----------
    data : array-like
        Input time-series. A 1D array for auto-spectral analysis, a
        2D (2xN or Nx2) array for a cross-spectrum, or
        ``(n_chan, n_time)`` for more than two channels.
    fs : float
        The sampling frequency of the data in Hz.
    **kwargs :
        Additional keyword arguments to configure the analysis, passed
        directly to the `SpectrumAnalyzer`. Common arguments include:
        - `win` (str or callable): The window function (e.g., 'kaiser').
        - `olap` (str or float): The fractional segment overlap.
        - `Jdes` (int): The desired number of frequency bins.
        - `bmin` (float): Minimum fractional bin number.
        - `Lmin` (int): Minimum segment length.
        - `order` (int): Order of polynomial detrending.
        - `psll` (float): Peak side-lobe level for Kaiser window.
        - `band` (tuple): Frequency band `(f_min, f_max)`.
        - `verbose` (bool): Enable verbose output.
        - `missing` (str): ``"raise"`` (default) or ``"zero"`` for non-finite
          samples. ``"zero"`` is the 1.0.3 replacement with 0.

    Returns
    -------
    SpectrumResult
        An object containing all computed spectral quantities and helper methods.

    Notes
    -----
    ``Gxx``, ``Gyy``, and ``Gxy`` are one-sided densities on ``[0, fs/2]``.
    For a real signal with two-sided density ``S2(f)``, ``Gxx = 2 * S2`` for
    ``0 < f < fs/2``. The `speckit.noise` generators take and produce
    two-sided levels, so a round trip halves ``Gxx``:

    >>> import numpy as np
    >>> from speckit.noise import white_noise
    >>> x = white_noise(f_sample=10.0, psd=4.0, seed=0).get_series(2**20)
    >>> sp = compute_spectrum(x, 10.0, order=0, win="kaiser", psll=200)
    >>> float(np.median(sp.Gxx / 2.0))  # doctest: +SKIP
    4.0
    """
    # 1. Instantiate the analyzer with all provided parameters
    analyzer = SpectrumAnalyzer(data, fs, **kwargs)

    # 2. Immediately call the compute method
    result = analyzer.compute()

    # 3. Return the final result object
    return result


def compute_single_bin(
    data: ArrayLike,
    fs: float,
    freq: float,
    *,
    fres: float | None = None,
    L: int | None = None,
    storage: str = "summary",
    **kwargs: Any,
) -> SpectrumResult:
    """
    Computes spectral estimates for a single frequency bin in one call.

    This high-level function provides a simple one-line interface for
    single-bin analysis.

    Parameters
    ----------
    data : np.ndarray
        Input time-series data.
    fs : float
        The sampling frequency in Hz.
    freq : float
        The target Fourier frequency in Hz for the analysis.
    fres : float, optional
        The desired frequency resolution in Hz. Either `fres` or `L` must
        be provided.
    L : int, optional
        The desired segment length in samples. Either `fres` or `L` must
        be provided.
    storage : str, optional
        ``"summary"`` (default) or ``"replicates"``. Replicates keep the
        per-segment direct coefficients on the result. Densities are
        one-sided either way.
    **kwargs :
        Additional keyword arguments for configuration (e.g., `win`, `olap`),
        passed to the `SpectrumAnalyzer`.

    Returns
    -------
    SpectrumResult
        A result object containing the scalar spectral estimates for the bin.
        Cross-spectra use ``Pxy = X * conj(Y)``.
    """
    # 1. Instantiate the analyzer
    analyzer = SpectrumAnalyzer(data, fs, **kwargs)

    # 2. Call the single-bin computation method
    result = analyzer.compute_single_bin(freq=freq, fres=fres, L=L, storage=storage)

    # 3. Return the result
    return result
