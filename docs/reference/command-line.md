# Command line

`speckit spectrum` estimates one series, or a pair of channels, and can
draw the frequency plan before the spectrum exists. `compute_spectrum`
spectral densities are one-sided. A noise generator's `psd` argument is
two-sided, so a round trip compares `Gxx` with `2 * psd`.

## Goal

Give a person with a series on disk one command that shows the segment
schedule, then the one-sided spectrum that schedule produced, and keeps
a file whose arrays match `compute_spectrum`.

## Scope

In: `speckit spectrum`, the terminal picture in `speckit/cli_view.py`,
and the `.npz` archive that command writes.

Out: a unit string (`docs/handoffs/20261024_spectrum-units.md`), a
progress bar inside the plan-wide Kaiser kernel, and a second verb.
`speckit/__init__.py` does not import the command. `import speckit`
does not load `speckit.cli` or `speckit.cli_view`.

## Behavior and conventions

The script name is `speckit`. `python -m speckit` calls the same
`main`. `speckit --version` prints `speckit 1.1.0`, read from the
installed package metadata. If that metadata is missing it prints
`speckit (version unknown)`.

```text
speckit spectrum series.npy --fs 10 --out spectrum.npz
```

`--fs` is required, and it must be positive and finite. A path that
ends in `.npy` is read with `numpy.load(..., allow_pickle=False)`.
Any other path is text, read with `numpy.loadtxt`. `-` reads that text
from stdin. `--delimiter` and `--skip-rows` are passed through only
when they are set. The command does not guess a separator, and it does
not resample.

One column, or a `.npy` array with one long axis, is one series.
`--layout channels` reads two channels as `(2, N)` or `(N, 2)` and
passes `(2, N)` to the analyzer. Channel 0 is `X`. Two columns without
`--time-col` or `--layout channels` is a usage error. Three or more
channels is a usage error that names `SpectrumResult.spectral_matrix`.

`--time-col` names a text column, counted from 0, that holds time in
seconds. The column is removed before the shape rules. On a `.npy` file
the flag is a usage error. The command checks the stamps and does not
resample.

1. Every step satisfies `abs(dt * fs - 1) <= 0.5`. A dropped sample
   gives `dt * fs = 2` and fails. The message names the first failing
   row and its `dt`.
2. The mean step satisfies
   `abs((t[-1] - t[0]) * fs / (N - 1) - 1) <= 1e-3`.

Each estimator flag maps to one `SpectrumAnalyzer` keyword, and the
command passes that keyword only when the flag was set. Omitted flags
leave the library defaults: Kaiser with `psll = 200`, `order = 0`,
`Jdes = 500`, `Kdes = 100`, `bmin = 1`, `Lmin = 1`, no band,
`missing = "raise"`, and the `ltf` scheduler. The overlap
is the window default, about 0.7658 for Kaiser at 200 dB.
`--win` accepts `kaiser`, `hann`, and the names in `win_dict`, such as
`HFT248D`. `--scheduler` accepts `lpsd`, `ltf`, `vectorized_ltf`, and
`new_ltf`. A wrong name is a usage error that lists the valid names.

### Streams

stdout carries data only. It is the archive path and a newline, or the
text table from `--out -`, or the dry-run digest. A run with none of
those writes nothing to stdout.

stderr carries the picture, the status line, warnings, and errors.
The picture is drawn when stderr is a terminal, or when `--view` is
set. `--quiet` draws nothing. Those two flags cannot be combined. A
pipe with neither a terminal nor `--view` receives no picture.

`--color auto` uses color when stderr is a terminal, `NO_COLOR` is
unset or empty, and `TERM` is not `dumb`. On Windows, `auto` also
requires `WT_SESSION`. `--view` into a pipe with `auto` writes no
escape codes. Color is three foreground colors from the basic eight,
one each for `L`, `K`, and the spectrum, plus bold on the two titles.
A cell that holds both `L` and `K` takes the color of `K`. There is no
background color.

The curve is braille when stderr's encoding can encode U+28FF and
`--ascii` is not set. Otherwise each cell is `*`. The axes are ASCII
in both modes.

Width is `COLUMNS` when that variable is a positive integer. Otherwise
it is the width of the terminal on stderr, or 80 when stderr is not a
terminal. The width is clamped to 60–100 columns. Under 60 columns the
command prints the footers and no panels. With at least 34 lines, or
with no terminal, the plan panel has 8 rows and the spectrum panel has
12. Otherwise the panels have 5 and 8 rows.

The plan block is written when the plan exists. The spectrum block is
written below it when the estimate returns. Nothing already on screen
is redrawn. While `compute` runs on a terminal, one status line is
rewritten once a second, starting at 1 second: `running  7 s`. There
is no percent complete. The first run on a machine spends that time
compiling the kernels. Around `compute`, and only then, the command
installs the default SIGINT handler so Ctrl-C ends the process without
waiting for the kernel. The previous handler is restored afterwards.
`--quiet` also suppresses the status line.

### Archive

`--out FILE.npz` writes `f`, `Gxx`, and `nu` as float64, `L` and `K` as
int64, and `meta`. A cross-spectrum also stores `Gyy` as float64 and
`Gxy` as complex128, with `Gxy = X * conj(Y)`. The archive holds the
one-sided PSD. The terminal's default curve is the ASD, `sqrt(Gxx)`.
`--which psd` draws `Gxx` instead. The spectrum title names the curve
and says that it is one-sided.

`meta` is one JSON object stored as a zero-dimensional string array.
`json.loads(numpy.load(path)["meta"].item())` reads it with
`allow_pickle=False`. Its fields are `archive_schema` (1), `speckit`,
`psd` (`one-sided`), `csd` (`X*conj(Y)`), `channels`, `fs`, `N`,
`window`, `psll`, `olap`, `order`, `scheduler`, `Jdes`, `Kdes`,
`bmin`, `Lmin`, `band`, `missing`, `n_replaced`, `plan_sha256`, and
`data_sha256`. The configuration values come from the `SpectralPlan`,
so `olap` is the resolved overlap. `n_replaced` comes from the analyzer.

`plan_sha256` is `SpectralPlan.digest()`, the SHA-256 of the plan and
the estimator configuration. It does not cover the samples.
`data_sha256` is the SHA-256 of the samples as little-endian float64,
taken before any `missing="zero"` replacement. Two channels are hashed
in `(2, N)` order, channel 0 first. The same float64 values give the
same digest from `.npy` and from text.

`--out -` writes a table to stdout. The first line is
`# f<TAB>Gxx<TAB>nu`. Each value uses `%.17g`. A cross-spectrum adds
`Gyy`, `Gxy_re`, and `Gxy_im`. `numpy.loadtxt` reads the table back.

`--plan-json FILE` writes `SpectralPlan.to_json()`. It is written only
on request, because the JSON is large. `SpectralPlan.from_json` of that
file has the same `digest()` as `plan_sha256`. `--figure FILE` saves
`SpectrumResult.plot` after switching Matplotlib to the Agg backend.
It is accepted for one channel. With `--layout channels` it is a usage
error, because `plot` would draw a Bode figure and the terminal draws
channel 0.

`--dry-run` loads the series, builds the plan, writes the plan block,
prints the 64-character digest on stdout, and stops. It does not call
`compute`, and it does not write an archive or a figure. It still
honors `--plan-json`.

Every output file is written to a temporary name in the destination
directory and moved into place with `os.replace`. A run that fails
leaves an earlier archive as it was. The command checks usage and the
directory of every output path before it loads the series. A run that
would produce nothing is a usage error.

Without `--out`, the last line of the spectrum block is
`saved=nothing (pass --out FILE.npz, or --out -)`.

### Exit codes

| Code | When |
|------|------|
| 0 | the run or the dry run finished, or the reader of `--out -` closed the pipe |
| 1 | the file or the data was refused |
| 2 | usage |
| 130 | `KeyboardInterrupt` outside the kernel |

A refused run prints one line, `speckit spectrum: error: `, followed by
the exception text, and no traceback. A non-finite series with the
default `missing="raise"` includes the count in that text.
`missing="zero"` replaces those samples with 0 and records the count.
That replacement is the 1.0.3 behavior, and it is not the default.
Any other exception keeps its traceback.

### Low-frequency bins of a white series

`white_noise(f_sample=10, psd=4, seed=0)` of length `2**16`, estimated
with the library defaults, has 255 bins from `1.52588e-4` Hz to
`4.91313` Hz. `L` runs from 97 to 65536. The median `K` is 203. Two
bins have `K = 1`, and two bins have `L` at a bound. `sum(K * L)` is
67811871 segment-samples.

The generator level is the two-sided value 4, so the one-sided `Gxx`
is compared with 8 and `Gxx / 2` is compared with 4. The median of
`Gxx / 2` over the 255 bins is 3.985. The first eight bins of
`Gxx / 2` are 1.07, 1.07, 1.64, 1.63, 1.82, 1.83, 3.78, and 6.32.
`K` at the first bins is 1, 1, 2, 3, and 4, and `nu` is 2 at the first
two. The ratio of the upper to the lower 95% pointwise bound on the
ASD from `gxx_interval()` is 14.28 at bin 0, 1.95 at bin 10, 1.38 at bin 40,
and 1.07 at bin
200.

The plan panel puts `K` on the same axis as `L`, so those bins sit
under a segment count of 1. Within about 8 bins of 0 Hz the Kaiser main
lobe reaches 0 Hz, and removing the segment mean removes part of the
noise. The contract for that statement is
[spectral-contract.md](spectral-contract.md). The independent-segment
count is `nu / 2`, which is in the archive. `K` includes overlapped
segments.

When Numba is installed, the first call on a machine compiles the kernels
and can take several seconds. A later call on this series takes about
0.08 s with a warm cache. Without Numba the NumPy kernels run and that
compile step is skipped. `spectral_plan()` itself is a few milliseconds.
The picture of progress is the plan, which exists before `compute`.

## Related docs

- [spectral-contract.md](spectral-contract.md) — one-sided `Gxx`, the
  missing-sample policy, and `SpectralPlan.digest`
- [frequency-scheduling.md](frequency-scheduling.md) — `L`, `K`, and the
  schedulers
- [windows.md](windows.md) — Kaiser, Hann, and the flat-top names
- `docs/handoffs/20261024_spectrum-units.md` — why the title says
  `input units`
