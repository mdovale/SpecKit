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
"""Stdio session: four tools, then one plan digest."""

from __future__ import annotations

import asyncio
import json
import sys

import numpy as np
import pytest

from speckit import SpectrumAnalyzer
from speckit.noise import white_noise

_TOOLS = {"plan_spectrum", "compute_spectrum", "probe_bin", "read_spectrum"}


def _payload(result):
    structured = getattr(result, "structured_content", None)
    if isinstance(structured, dict) and "plan_sha256" in structured:
        return structured
    if isinstance(structured, dict) and isinstance(structured.get("result"), dict):
        return structured["result"]
    text = result.content[0].text
    parsed = json.loads(text)
    if isinstance(parsed, dict) and "plan_sha256" in parsed:
        return parsed
    raise AssertionError(result)


def test_stdio_lists_tools_and_plans(tmp_path):
    pytest.importorskip("mcp")
    from mcp import Client
    from mcp.client.stdio import StdioServerParameters

    series = white_noise(f_sample=10.0, psd=4.0, seed=0).get_series(2**12)
    path = tmp_path / "series.npy"
    np.save(path, series)
    expected = SpectrumAnalyzer(series, 10.0).spectral_plan().digest()
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "speckit.mcp_server"],
    )

    async def run():
        async with Client(params) as client:
            listed = await client.list_tools()
            names = [tool.name for tool in listed.tools]
            assert set(names) == _TOOLS
            assert len(names) == 4
            for tool in listed.tools:
                assert "one-sided" in tool.description
                assert "X * conj(Y)" in tool.description
            return await client.call_tool(
                "plan_spectrum",
                {"path": str(path), "fs": 10.0},
            )

    result = asyncio.run(run())
    assert result.is_error is False
    assert _payload(result)["plan_sha256"] == expected
