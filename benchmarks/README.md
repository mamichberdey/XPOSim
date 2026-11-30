# XPOSim, SRW and WOFRY benchmarks

Two measured native-API workflows on an **Intel Core i5-12450H** and **NVIDIA GeForce RTX 4060 Laptop GPU** (8188 MiB reported VRAM), under WSL2. Eight CPU threads were requested; actual FFT threading depends on the implementation. Results describe this hardware, these builds and these settings.

| Experiment | Transverse samples | Lenslets per CRL | Output fields | Warmups / repeats |
|---|---|---|---:|---:|
| [Single lens](single_lens) | 2^8–2^22 total samples, up to 2048 × 2048 | 1 | 9 | 2 / 5 |
| [Multi-lens CRL](crl_stack) | 4096 × 4096 | 10, 20, 30, 40, 50 | 3 | 1 / 3 |

Each timed repetition recomputes the lens or complete CRL, propagates to the observation planes, waits for GPU completion and returns all complex fields to **CPU memory**. Geometry setup and analytical validation are outside the timer. The implementations use native optical objects and propagators; Gaussian recurrences are untimed references, not replacements for the measured solvers.

Common inputs: wavelength 0.1 nm; δ = 3.35e−6; β = 3.7e−8; curvature radius 6.25 µm; aperture 50 µm; web 2 µm; lenslet period 102 µm. The incident Gaussian amplitude has w = 8 µm and wavefront curvature radius 15 m, with the offsets and tilts recorded in each JSON. The input window is 65.536 µm per axis. For 50 lenslets, the CRL is 5.10 mm long and its reference waist is 16.942 mm **after the exit**.

## Recorded results

Times are medians in seconds; **lower is better**. All entries below pass the common accuracy and sampling checks.

**Single lens, 2048 × 2048, nine fields** (measured 27 November 2026):

| Implementation | Time, s |
|---|---:|
| XPOSim / NumPy, CPU | 3.498 |
| XPOSim / PyTorch, CUDA | 0.324 |
| SRW, CPU | 6.637 |
| SRW, CUDA | 0.455 |
| WOFRY, CPU | 8.767 |

**Multi-lens CRL, 4096 × 4096, three fields** (measured 30 November 2026):

| Lenslets | XPOSim / NumPy | SRW / CPU | XPOSim / PyTorch | SRW / CUDA |
|---:|---:|---:|---:|---:|
| 10 | 23.415 | 71.940 | 1.190 | 1.672 |
| 20 | 41.408 | 123.747 | 1.871 | 2.586 |
| 30 | 59.137 | 175.182 | 2.570 | 3.480 |
| 40 | 77.866 | 227.666 | 3.217 | 4.437 |
| 50 | 95.856 | 277.790 | 3.940 | 5.253 |

In the second experiment, XPOSim was **2.90–3.07× faster on CPU** and **1.33–1.41× faster on GPU** than the tested SRW workflows. XPOSim's NumPy-to-PyTorch speedup was 19.67–24.33×. These are measured workflow ratios, not universal package rankings. WOFRY is included only in the first experiment.

Figures: [single-lens grid sweep](figures/single_lens.svg) · [multi-lens scaling](figures/crl_stack.svg). Only accuracy-qualified cases are plotted; error bars in the second figure show sample quartiles, not confidence intervals. CPU and GPU panels have separate linear time scales starting at zero. CSV summaries retain all cases, including unsupported and under-resolved ones.

## Scope and archive

XPOSim/WOFRY use complex128 and SRW uses complex64; native output bounds differ. The second-series SRW CPU and GPU binaries are different. Interpret the ratios as comparisons of the recorded workflows, not isolated kernel/hardware efficiency. Both multi-lens implementations explicitly propagate between lenslets, an established approach described by [Celestre et al. (2020), §3.3](https://doi.org/10.1107/S1600577519017235).

The archive includes nine original JSONs, four second-series logs and nine standalone runners. Every runner exactly matches the `script_sha256` recorded in its report. Full-resolution/coarse-grid cases and unsupported WOFRY cases remain in the raw data and CSVs.

See [methods and reproduction](METHODS.md) for environment versions, accuracy gates, SRW CUDA diagnostics and timing boundaries. Verify without running simulations:

```bash
python benchmarks/analyze.py --check
```

Run `python benchmarks/analyze.py` with NumPy and Matplotlib to regenerate the English figures, CSVs and [source provenance](provenance.json). No benchmarking dependencies are added to XPOSim's installation requirements.
