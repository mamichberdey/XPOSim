# Methods, limitations and reproduction

## Accuracy and comparability

- All output planes must have relative L2 field error (up to a constant phase), intensity error and integrated-power error below 1e−3, and at least eight samples per intensity FWHM. Reference-window truncation is checked separately. Validation uses each solver's **actual output coordinates**; intensities are not fitted or renormalized.
- In experiment 1, all four XPOSim/SRW workflows pass from 2^14 total samples onward. WOFRY passes the five square grids from 128² to 2048². Its tested native `WOLens` fails on seven rectangular grids; these are recorded as `unsupported`, not assigned zero time. Coarser measured grids fail the accuracy or sampling gate.
- In experiment 2, all **20 cases pass**. The largest recorded intensity error is 2.96e−4. The independent SRW CUDA diagnostics record successful cuFFT executions with no reported errors; they are run outside the measured process.
- XPOSim and WOFRY return complex128; SRW returns complex64 and allocates Ex and Ey, with zero input Ey. SRW's native semi-analytical mode changes output bounds while keeping sample counts. At N = 50, its central-plane x-span is about 26.64 µm versus 65.52 µm in XPOSim. Its transmission map is 2048² while the field is 4096². This compares fixed sample counts, not individually optimized meshes at equal error.
- XPOSim uses `CRL.E()` and `Grid2D.propagate_many()`. SRW/WOFRY advance sequentially between observation planes and retain snapshots. SRW's `compute_s` already contains host snapshots, so stage timings are not interchangeable measures of pure GPU kernel time.
- XPOSim is 0.38.0; PyTorch is 2.5.1+cu121; SRW is 4.2.1; WOFRY/wofryimpl are 1.0.36/1.0.40. Python/NumPy are 3.11.17/1.26.4 for XPOSim and 3.12.16/2.5.5 for SRW/WOFRY. CPU and GPU SRW use the same binary in experiment 1 but **different binaries in experiment 2**; the latter ratio does not isolate GPU offloading. Full versions and module hashes are in the raw JSONs. Power state, clocks and full compiler flags were not captured.
- The experiments differ in grid, number of planes and repetition count. Do not append the first experiment's time as an N = 1 point in the second curve. Three/five repetitions characterize these sessions, not a multi-session statistical study.

## Reproduce

Each `scripts/bench_*.py` is standalone and accepts no arguments. Run each in its matching existing environment, sequentially, with consistent power settings. CPU runs, particularly the second SRW series, can take tens of minutes. Every runner prints progress and writes a timestamped JSON and log **beside itself**; those new outputs are git-ignored. No GPU package is a mandatory XPOSim dependency.

```bash
# Examples from the repository root, after activating the matching environment:
python benchmarks/single_lens/scripts/bench_xposim_numpy.py
python benchmarks/crl_stack/scripts/bench_xposim_torch.py
```

Use the corresponding `bench_srw_cpu.py`, `bench_srw_gpu.py`, and (first experiment only) `bench_wofry.py` for the other environments. A CUDA-enabled SRW build is required for SRW GPU; its presence is checked by actual cuFFT calls, not by package installation alone. For a controlled SRW CPU/GPU comparison, run both scripts from the same CUDA-enabled environment; the archived second-series reports retain the user's separate builds.

The first SRW GPU runner discovers a diagnostic at `~/src/SRW-cuda-*/libsrw_cufft_probe.so`. If needed, build it once with a system C compiler (`cc`/`gcc`, e.g. Ubuntu `build-essential`); CUDA SDK headers are not required:

```bash
python benchmarks/tools/build_srw_probe.py
```

The second SRW GPU runner embeds and builds its own diagnostic automatically. Neither uses the diagnostic preload during timing. All nine archived runner files **match the exact SHA-256 recorded in their respective raw reports**, including the second-series files' original missing final newline. Do not format these historical files; use a new protocol/version for changes.

To verify the archive or regenerate English figures and CSVs without rerunning simulations:

```bash
python benchmarks/analyze.py --check       # NumPy only
python benchmarks/analyze.py               # NumPy + Matplotlib
```

Optional plotting dependencies are listed in `requirements-analysis.txt`; they do not change XPOSim's runtime requirements. The archive contains **nine unmodified JSONs and four second-series logs**. SHA-256 checksums and source-to-report mappings are in [provenance.json](provenance.json). Original logs for the first experiment were not supplied and are not synthesized.

## CRL model

Both multi-lens implementations propagate between individual lenslets. This is the established compressed-lens/multi-slice approach, explicitly implemented in SRW by [Celestre et al. (2020), §3.3, Eq. (17), Fig. 3](https://doi.org/10.1107/S1600577519017235). It is not unique to XPOSim. A single summed transmission mask is a thin-stack approximation whose applicability depends on geometry and illumination; it is not universally invalid. See also [Kohn (2022)](https://doi.org/10.1107/S1600577522001345) and [Simons et al. (2017)](https://doi.org/10.1107/S160057751602049X). These benchmarks measure performance of matched lens-by-lens models; they do not introduce a new test of replacing a CRL with one mask.
