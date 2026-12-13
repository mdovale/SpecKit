# MCP server

`speckit-mcp` plans a spectrum, runs the public estimator, probes one
bin, and reads an archive. The process stays up, so the Numba kernels
stay compiled. Each tool returns a short JSON object. The samples and
the spectrum stay in files.

`compute_spectrum` spectral densities are one-sided. A noise generator's
`psd` argument is two-sided, so a round trip compares `Gxx / 2` with
`psd`. A cross-spectrum is `Gxy = X * conj(Y)`, with channel 0 as `X`.

## Goal

Give an MCP client the plan before it pays for the kernel, then the
same one-sided archive `speckit spectrum` writes, then one bin or one
band, without a table of every frequency.

## Scope

In: `speckit/mcp_api.py`, the stdio server in `speckit/mcp_server.py`,
the `mcp` extra, and the `speckit-mcp` script.

Out: a fifth tool, a figure, a noise generator, `plan_risk`, the matrix
reductions, text input, and any change to what `speckit spectrum` writes
on stdout. `import speckit` does not load these modules.

## Behavior and conventions

Install the extra on Python 3.10 or newer. That is the floor of the
`mcp` package at 2.3.0. SpecKit itself still supports 3.9, and
`speckit/mcp_api.py` imports there without `mcp`.

```text
pip install 'speckit[mcp]'
speckit-mcp
```

The script speaks stdio and waits for a client. The extra is pinned to
`mcp>=2.3.0,<3`. If that package is missing, the script prints one line
naming `pip install 'speckit[mcp]'` and exits 1.

Input is a `.npy` path, read with `numpy.load(..., allow_pickle=False)`,
and a positive finite `fs`. One array axis is one series. `layout` of
`channels` accepts `(2, N)` or `(N, 2)` and passes `(2, N)` to the
analyzer. Any other shape is an error that names those shapes.

Omitted estimator arguments leave the library defaults: Kaiser with
`psll = 200`, `order = 0`, `Jdes = 500`, `Kdes = 100`, `bmin = 1`,
`Lmin = 1`, no band, `missing = "raise"`, and the `vectorized_ltf`
scheduler. `win` is `kaiser`, `hann`, or a flat-top name such as
`HFT248D`. `scheduler` is `lpsd`, `ltf`, `vectorized_ltf`, or `new_ltf`.

### Tools

`plan_spectrum` builds `SpectralPlan` and does not call `compute`. The
result is `report()` without its `text` field, plus `work` (the sum of
`L * K`), the resolved window settings, `plan_sha256`, `data_sha256`,
`n_replaced`, and `psd` (`one-sided`). It writes no archive.
`plan_json`, when set, writes `SpectralPlan.to_json()` because that file
stores every segment start. The JSON is not the tool result.

`compute_spectrum` requires `out`, a path ending in `.npz`. It runs
`compute` and writes the same archive as the command: float64 `f`,
`Gxx`, and `nu`, int64 `L` and `K`, and `meta`. Two channels add float64
`Gyy` and complex128 `Gxy`. The result adds `elapsed_s`, `out`, and
`meta` to the plan summary. It does not contain a spectral array. A
refusal does not replace an archive already at `out`.

`probe_bin` calls `compute_single_bin` with `freq` and either `fres` or
`L`. `storage` stays `summary`. The result is one bin: `f`, `Gxx`,
`asd` (`sqrt(Gxx)`), `nu`, `L`, and `K`. Two channels add `Gyy`,
`Gxy_re`, and `Gxy_im`.

`read_spectrum` loads an archive with `allow_pickle=False` and
`json.loads` on `meta`. An optional `(fmin, fmax)` keeps bins with
`fmin <= f <= fmax`. For one channel the result adds `n_band`,
`gxx_median`, `gxx_over_2_median`, and `rms` from `integral_rms` of
`sqrt(Gxx)` over that interval. For two channels it adds the medians of
`Gyy` and of the real and imaginary parts of `Gxy`, and it omits `rms`.
An optional `freq` adds `nearest`, the bin with the smallest
`|f - freq|` on the whole grid.

`data_sha256` is the SHA-256 of the samples as little-endian float64,
taken before any `missing="zero"` replacement. Two channels are hashed
in `(2, N)` order. `plan_sha256` is `SpectralPlan.digest()`.

The first call on a machine compiles the kernels. A later call on the
`2**16` white series used by the command line takes about 0.08 s.
`spectral_plan()` itself is a few milliseconds. `work` is the cost of
the kernel that has not run yet.

## Related docs

- [command-line.md](command-line.md) — the archive and the two hashes
- [spectral-contract.md](spectral-contract.md) — one-sided `Gxx` and
  `SpectralPlan.digest`
- [band-rms.md](band-rms.md) — `integral_rms`
