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
"""Stdio MCP server for the one-sided spectrum tools.

``import speckit`` does not load this module. The ``mcp`` package is
imported when ``main`` builds the server. Densities are one-sided.
``Gxy = X * conj(Y)``.
"""

from __future__ import annotations

import sys
from typing import Any

from speckit.mcp_api import (
    compute_spectrum,
    plan_spectrum,
    probe_bin,
    read_spectrum,
)

_MISSING = "speckit-mcp: install the extra with pip install 'speckit[mcp]'"
_PLAN = (
    "Plan the frequency schedule and stop before the kernel. "
    "Densities are one-sided. Gxy = X * conj(Y)."
)
_COMPUTE = (
    "Compute the one-sided spectrum and write the .npz archive. "
    "Densities are one-sided. Gxy = X * conj(Y). "
    "The result is a summary. The spectrum stays in the file."
)
_PROBE = (
    "Estimate one bin of a one-sided spectrum. "
    "Densities are one-sided. Gxy = X * conj(Y)."
)
_READ = (
    "Read an archive and summarize one band. "
    "Densities are one-sided. Gxy = X * conj(Y). "
    "The result is a summary. The spectrum stays in the file."
)


def build_server() -> Any:
    """Register the four spectrum tools.

    Returns
    -------
    MCPServer
        A server that speaks stdio when ``run`` is called.

    Raises
    ------
    ImportError
        If the ``mcp`` package is not installed.
    """
    from mcp.server import MCPServer

    server = MCPServer("speckit")
    server.tool(description=_PLAN)(plan_spectrum)
    server.tool(description=_COMPUTE)(compute_spectrum)
    server.tool(description=_PROBE)(probe_bin)
    server.tool(description=_READ)(read_spectrum)
    return server


def main() -> int:
    """Serve the four tools on stdin and stdout.

    Returns
    -------
    int
        ``1`` when the ``mcp`` extra is not installed. ``0`` when the
        client closes the stream.
    """
    try:
        server = build_server()
    except ImportError:
        sys.stderr.write(_MISSING + "\n")
        return 1
    server.run(transport="stdio")
    return 0


if __name__ == "__main__":
    sys.exit(main())
