# SpecKit

![Amplitude spectral density of white noise. Welch holds one resolution across the band. SpecKit shortens the segments as frequency rises, so the low-frequency bins stay resolved and the high-frequency bins are averaged. The shaded band is the analytic ±3σ.](images/example.png)

SpecKit estimates a spectrum on a logarithmic frequency axis. Segment length changes with frequency. Low frequencies keep their resolution. High frequencies are averaged down. Each bin carries an analytic error, from the window and the overlap, and an empirical error, from the scatter of the segments.

## Install

```bash
pip install speckit
```

Numba is optional. Install it with `pip install 'speckit[accel]'`.

```bash
conda install -c conda-forge speckit
```

## Reference

The [reference](reference/index.md) records what each public function computes, in which units, and which module owns the formula.

[Repository](https://github.com/mdovale/SpecKit) · [PyPI](https://pypi.org/project/speckit/) · [conda-forge](https://anaconda.org/conda-forge/speckit)
