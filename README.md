<div align="center">

# 🔭 voidlistener

**C++ / CUDA pulsar search software**

Reads SIGPROC filterbank and PSRFITS search-mode data → GPU preprocessing / RFI
cleaning / dedispersion → periodic, acceleration and single-pulse searches →
candidate analysis and PRESTO `prepfold`-style candidate plots

[![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus&logoColor=white)](https://isocpp.org/)
[![CUDA](https://img.shields.io/badge/CUDA-12%20%2F%2013-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![CMake](https://img.shields.io/badge/CMake-%E2%89%A53.20-064F8C?logo=cmake&logoColor=white)](https://cmake.org/)
[![cfitsio](https://img.shields.io/badge/cfitsio-PSRFITS-orange)](https://heasarc.gsfc.nasa.gov/fitsio/)
[![tests](https://img.shields.io/badge/ctest-3%20%2F%203%20passed-brightgreen)](#tests)

**English** · [中文](README.zh.md)

</div>

---

<p align="center">
  <img src="docs/pipeline_en.png" alt="Processing pipeline" width="92%">
</p>
<p align="center"><i>End-to-end pipeline: data readers → GPU preprocessing → periodic / single-pulse branches → candidate analysis &amp; plotting</i></p>

## Contents

- [✨ Features](#features)
- [📦 Supported data formats](#formats)
- [🚀 Quick start](#quickstart)
- [🛠 Tools](#tools)
  - [voidheader](#voidheader) · [voidprep](#voidprep) · [voidsearch](#voidsearch)
  - [voidcand](#voidcand) · [voidsp](#voidsp) · [voidrfi](#voidrfi)
  - [Plotting scripts](#plotting)
- [🖼 Example figures](#examples)
- [📁 Layout](#layout)
- [🧪 Tests](#tests)
- [🗺 Roadmap & limitations](#roadmap)

---

<a id="features"></a>
## ✨ Features

| | Feature |
|---|---|
| 📡 | **Two input formats**: SIGPROC `.fil` (multi-polarization `nifs` / sub-byte packing) and PSRFITS search mode (SUBINT, scales/weights/offsets) |
| ⚡ | **GPU streaming**: segment streaming with lookahead overlap, per-channel normalization, channel mask, zero-DM, linear-interpolated dedispersion |
| 🧹 | **RFI cleaning**: automatic channel + ~0.5 s time-block MAD masking (`--rfi-clean`), birdie zaplists (`--zap-freq` / `--zaplist`) |
| 🔍 | **Periodic search**: cuFFT + red-noise baseline + harmonic summing + top-k peaks, cross-segment / cross-DM clustering, harmonic dedup, psrcat matching |
| 🌀 | **Acceleration search**: time-domain Doppler resampling with auto trial spacing `c/(fmax·T²)` (`--acc-max`) |
| 💥 | **Single-pulse search**: multi-width boxcar matched filter + DM/time clustering |
| 🎯 | **Candidate analysis**: profile / sub-integrations / frequency-phase fold, DM curve, Period/Pdot χ² grid fit, approximate barycentric folding |
| 🖥 | **PRESTO-compatible output**: binary `.cand` (`fourierprops`), `.bestprof`, colour-coded `prepfold`-style candidate figure |
| 📈 | **Diagnostics**: RFI mask figure, single-pulse diagnostic (SPD) figure, pipeline diagram generator |

---

<a id="formats"></a>
## 📦 Supported data formats

| Format | Support |
|---|---|
| **SIGPROC filterbank** `.fil` | nbits 1/2/4/8/16/32 (32 = float32); `nifs` handled as in dspsr (`1`=Intensity, `2`=PPQQ, `4`=Coherence; layout `[pol][chan]`, sub-byte bits LSB-first, total intensity = pol0 + pol1 matching psrchive `Integration::pscrunch`); table-driven header parser; header byte-order sniffing |
| **PSRFITS search mode** `.fits` / `.sf` | Primary HDU + `SUBINT` binary table; nbits 1/2/4/8/16/32/64; applies `DAT_SCL` / `DAT_OFFS` / `DAT_WTS` / `ZERO_OFF`; averages polarizations to total intensity; reads HDU list and sub-integration metadata |

Both formats implement the same streaming interface `vl::RawDataSource`, which
emits row-major `float32` total-intensity samples `(nsamples × nchan)`; the
format is sniffed from file content.

---

<a id="quickstart"></a>
## 🚀 Quick start

**Dependencies**: CMake ≥ 3.20, C++17 compiler, CUDA Toolkit (with cuFFT),
cfitsio (found via `CFITSIO_DIR` or default paths, e.g. `~/Pulsar/cfitsio`).

```bash
# Build + test
cmake -S . -B build
cmake --build build -j
ctest --test-dir build --output-on-failure

# Typical flow: header → FFT periodic search → candidate analysis + plot
./build/voidheader  obs.fil
./build/voidsearch  obs.fil --dm-range 0:200:0.5 --fmax 2000 --out cands.csv
./build/voidcand    obs.fil --dm 26 --period 0.7145197 --out candidate
python3 scripts/plot_candidate.py candidate.json candidate.png
```

> CUDA architecture defaults to `-DVL_CUDA_ARCH=native`; a specific value such
> as `-DVL_CUDA_ARCH=89` can be given. `-DVL_ENABLE_CUDA=OFF` builds only the
> CPU readers.

---

<a id="tools"></a>
## 🛠 Tools

| Tool | Purpose | Main output |
|---|---|---|
| `voidheader` | Header inspection (PRESTO `readfile`-style) | Terminal info / optional stats |
| `voidprep` | Preprocessing + dedispersion diagnostics | Folded S/N per DM, dedispersed time series |
| `voidsearch` | GPU FFT periodic / acceleration search | Table, CSV, PRESTO `.cand` |
| `voidsp` | GPU multi-width single-pulse search | Table, event CSV |
| `voidcand` | Candidate analysis and parameter fit | JSON, `.bestprof` |
| `voidrfi` | RFI statistics and mask export | RFI JSON |
| `scripts/plot_candidate.py` | Candidate plot (`prepfold`-style) | PNG |
| `scripts/plot_spd.py` | Single-pulse diagnostic (SPD) plot | PNG |
| `scripts/plot_rfi.py` | RFI diagnostic plot | PNG |

---

<a id="voidheader"></a>
### 📋 voidheader — inspect a file (PRESTO `readfile`-style)

```bash
./build/voidheader <file.fil | file.fits> [--stats] [--max-samples N]
```

Prints Telescope / Observer / Source / Backend / obs date / MJD / RA-Dec
(sexagesimal) / polarization type and count / sample time / central frequency /
channel range and bandwidth / beam / subint and file duration / bits / bytes &
samples per spectrum / zero offset / header bytes / PSRFITS-specific info
(HDUs, FITS typecode, DATA column, scaling flags). `--stats` adds bandpass
statistics.

<a id="voidprep"></a>
### 🧪 voidprep — GPU preprocessing + dedispersion diagnostics

Streams the file in segments: per-channel RMS normalization, channel mask
(`--zap` + zero-variance auto-zap), optional zero-DM, automatic RFI masking,
DM trial generation, linear-interpolated incoherent dedispersion, folded
profile accumulation.

```bash
./build/voidprep <file> --dm-range 0:60:1 --fold-period 0.25 --bins 512 --top 10
./build/voidprep <file> --dm 30 --dump-dm 30 --dump-tim out.tim
```

<details>
<summary>Options</summary>

`--zap 0,5,10:20`  `--mask rfi_report.json`  `--no-normalize`  `--zero-dm`  `--rfi-clean`  `--rfi-sigma S`  `--segment N`  `--profile-out p.csv`

</details>

<a id="voidsearch"></a>
### 🔍 voidsearch — GPU FFT periodic search

Streams in FFT-sized segments: dedisperses each DM trial (zero-padded to
`--fft-size`) → cuFFT R2C → power spectrum → block-mean red-noise baseline →
optional birdie frequency zapping → harmonic summing → top-K peaks per DM per
segment → cross-segment merge → cross-DM clustering → harmonic dedup → optional
psrcat known-pulsar matching.

```bash
# Periodic search
./build/voidsearch <file> --dm-range 0:200:0.5 --fmin 0.05 --fmax 2000 \
    --harmonics 4 --min-snr 6 --top-k 3 --out cands.csv --top 20

# Binary Doppler acceleration search
./build/voidsearch <file> --dm-range 0:200:0.5 --fmax 2000 --acc-max 100

# Write PRESTO binary .cand (fourierprops array, 88 bytes/record)
./build/voidsearch <file> --dm-range 0:200:0.5 --cand-out cands.cand

# Known-pulsar annotation
./build/voidsearch <file> ... --psrcat $HOME/Pulsar/psrcat/psrcat.db [--remove-known]
```

- **CSV columns**: `dm, dm_err, dm_min, dm_max, acc_mps2, period_s, freq_hz, snr_max, snr_sum, segments, ndm, known`
- **DM estimate**: `dm` is the S/N-weighted mean over contributing DM trials, `dm_err` the weighted std (large when the DM curve is flat), `dm_min`–`dm_max` the detected DM range
- **Cross-DM clustering**: same frequency (±2 df) and acceleration → merged (`ndm` = contributing DM trials, `--min-dms` filter)
- **Harmonic dedup**: `f = h·f_lo` (h=2..8, nearby DM range, S/N ≥ 25% of fundamental) removed (`--keep-harmonics` keeps all)
- **Acceleration search**: resample `t + ½(a/c)t²` before FFT; trial spacing `c/(fmax·T²)`; trial count bounded by `--acc-max`
- **Automatic RFI cleaning**: `--rfi-clean` per ~0.5 s time blocks, MAD detection of anomalous channels/blocks; `--zap-freq` / `--zaplist` suppress birdie lines

<details>
<summary>Options</summary>

`--fft-size N` (power of 2)  `--zap`  `--mask rfi_report.json`  `--no-normalize`  `--zero-dm`  `--rfi-clean`  `--rfi-sigma S`
`--zap-freq f1,f2`  `--zaplist file`  `--min-segments`  `--min-dms`  `--keep-harmonics`
`--acc-max <m/s²>`  `--acc-step <m/s²>`  `--psr-period-tol <frac>`  `--out csv`  `--cand-out file`  `--top K`

</details>

<a id="voidcand"></a>
### 🎯 voidcand — candidate analysis (JSON + `.bestprof` + candidate plot)

One GPU pass produces: per-channel folding (frequency vs phase), dumped
dedispersed time series, folded S/N and reduced-χ² curves across DM, and a local
Period/Pdot folding grid.

```bash
./build/voidcand <file> --dm 26 --period 0.7145197 --bins 64 --subints 16 \
    --out candidate
python3 scripts/plot_candidate.py candidate.json candidate.png

# Barycentric folding (approximate Roemer delay)
./build/voidcand <file> --dm 26 --period 0.7145197 --bary \
    --ra 53.24754 --dec 54.57870 --out candidate
```

- **PRESTO-formula fold statistics**: `data_avg/std`, `profile_avg/std`, `redchi`, `subint_redchi`, per-DM `redchi`; `Prob(Noise)` and equivalent Gaussian sigma
- **P / Pdot fit**: parabolic fit of the reduced-χ² peak gives `P_topo`, `P'_topo` and 1σ errors (Δχ²=1); profile is re-folded with fitted parameters, falling back to the input period if robust folded S/N drops > 2%
- **Barycentric folding** `--bary`: low-precision Roemer delay (elliptical Earth orbit + observatory diurnal term; built-in Parkes/Arecibo/GBT/Effelsberg/MeerKAT/FAST/VLA/Jodrell/LOFAR/GMRT sites), outputs `Epoch_bary`, `P_bary`; not a replacement for TEMPO2 timing (no Einstein/Shapiro delay or JPL ephemeris)
- **PRESTO-compatible `.bestprof`**: same fields as `prepfold` `write_bestprof`
- JSON additionally carries scan grids, fold statistics and subint data for plotting

<details>
<summary>Candidate plot layout (PRESTO <code>prepfold</code>-style)</summary>

- **top-left** `2 Pulses of Best Profile`: 2-period folded profile, dashed average line, ±1σ error bar, bottom total time-resolution error bar
- **top-middle** Candidate / Folding info: source, telescope, Epoch_topo/Epoch_bary, T_sample, Data/Profile statistics
- **top-right** `Search Information`: RA/DEC, DOF_eff, χ²_red, P(Noise), DM, P_topo/P'_topo ± errors, barycentric values, binary placeholders
- **middle-left** `Profiles vs Time` (time-phase waterfall)
- **narrow column** `Reduced χ² vs Time` (right axis: Fraction of Observation)
- **middle-right** `Sub-bands` (frequency-phase; left sub-band axis + right MHz axis)
- **bottom-middle** `DM vs Reduced χ²`
- **right column** `P-dot vs χ²`, `Period vs χ²`, `Period-Pdot` χ² map (Anti-Rainbow colormap, fitted-point error cross, Freq/F-dot secondary axes)
- Colour-coded: blue (profile/candidate info), green (search info / sub-bands), purple (time waterfall), orange (χ²-time), teal (DM curve), red (right-hand diagnostics)

</details>

<details>
<summary>Options</summary>

`--dm-range a:b:s`  `--no-pd-search`  `--rfi-clean`  `--rfi-sigma S`  `--mask rfi_report.json`  `--zap`  `--no-normalize`
`--zero-dm`  `--segment N`  `--bary`  `--ra/--dec`  `--site-lat/--site-lon/--site-height`

</details>

<a id="voidsp"></a>
### 💥 voidsp — GPU single-pulse search

Per-segment, per-DM dedispersion followed by multi-width boxcar matched filters
(widths 1, 2, 4, … ≤ `--max-width`), event extraction above threshold, and
DM/time clustering.

```bash
./build/voidsp <file> --dm-range 0:200:0.5 --min-snr 6 --max-width 32 \
    --top-events 5 --time-tol 0.02 --out events.csv --top 20
```

- **CSV columns**: `time_s, dm, snr, width_samples, ndm`

<details>
<summary>Options</summary>

`--min-dms`  `--rfi-clean`  `--rfi-sigma`  `--mask rfi_report.json`  `--zap`  `--no-normalize`  `--zero-dm`  `--segment`

</details>

<a id="voidrfi"></a>
### 🧹 voidrfi — RFI diagnostic export

Uses the same channel + time-block statistics as `--rfi-clean` and exports
per-channel, per-time-block RMS and mask matrices (JSON) for plotting.

```bash
./build/voidrfi <file> --out rfi_report [--rfi-sigma 5] [--zap 0,5] \
    [--segment N] [--max-blocks 1500]
python3 scripts/plot_rfi.py rfi_report.json rfi_report.png
```

The generated `rfi_report.json` can be applied by every processing tool via
`--mask` (zeros masked channels / channel-time blocks of the input before
preprocessing; can be combined with `--rfi-clean`):

```bash
./build/voidsearch <file> ... --mask rfi_report.json
./build/voidprep   <file> ... --mask rfi_report.json
./build/voidcand   <file> ... --mask rfi_report.json
./build/voidsp     <file> ... --mask rfi_report.json
```

<a id="plotting"></a>
### 📊 Plotting scripts

| Script | Input | Output / contents |
|---|---|---|
| `scripts/plot_candidate.py` | `voidcand` JSON | PRESTO `prepfold`-style candidate figure (colour-coded sections, aligned text, scientific notation) |
| `scripts/plot_spd.py events.csv` | `voidsp` CSV | SPD figure: S/N-time, DM-time, S/N-DM, parameter box, DM histogram |
| `scripts/plot_rfi.py rfi_report.json` | `voidrfi` JSON | RFI figure: channel RMS, time-frequency mask map (red overlay), masked fraction curve |
| `scripts/make_pipeline_diagram.py` | — | Regenerates `docs/pipeline_zh.png` / `docs/pipeline_en.png` |

---

<a id="examples"></a>
## 🖼 Example figures

### Candidate plot

`voidcand` + `scripts/plot_candidate.py` (subband3.fil, J0332+5434, DM=26,
P=714.5197 ms, with `--bary` barycentric folding)

<img src="docs/example_candidate.png" alt="Candidate plot example" width="900">

### RFI diagnostic plot

`voidrfi` + `scripts/plot_rfi.py` (subband3.fil; red marks masked
channel-time blocks)

<img src="docs/example_rfi.png" alt="RFI diagnostic example" width="900">

### Single-pulse diagnostic plot

`voidsp` + `scripts/plot_spd.py` (tutorial.fil)

<img src="docs/example_spd.png" alt="Single-pulse diagnostic example" width="900">

---

<a id="layout"></a>
## 📁 Layout

```text
include/voidlistener/
  io/        raw_header.hpp  data_source.hpp  sigproc_reader.hpp  fits_reader.hpp
  core/      gpu_processor.hpp  barycentric.hpp
src/io/      SIGPROC / PSRFITS reader implementations, format-sniffing factory
src/core/    gpu_processor.cu (CUDA preprocessing/dedispersion/FFT/fold/SPS kernels)
             barycentric.cpp (low-precision Roemer barycentric delay model)
apps/        voidheader  voidprep  voidsearch  voidcand  voidsp  voidrfi
scripts/     plot_candidate.py  plot_spd.py  plot_rfi.py  make_pipeline_diagram.py
tests/       test_io.cpp  test_gpu.cpp  test_barycentric.cpp
docs/        pipeline_zh.png  pipeline_en.png
             example_candidate.png  example_rfi.png  example_spd.png
```

---

<a id="tests"></a>
## 🧪 Tests

| Test | Coverage |
|---|---|
| `test_io` | Synthetic SIGPROC/PSRFITS round-trips (multi-polarization, sub-byte packing) + peasoup `tutorial.fil` fixture |
| `test_gpu` | Synthetic dispersed pulse folding, dedispersed time-series dump, per-channel fold phase alignment, RFI masking, periodic / acceleration (8000 m/s²) / single-pulse search |
| `test_barycentric` | Roemer delay annual amplitude, diurnal term, period-factor consistency |

```bash
ctest --test-dir build --output-on-failure
```

---

<a id="roadmap"></a>
## 🗺 Roadmap & limitations

- ✅ Format readers (`.fil`, PSRFITS search mode, PRESTO-style header output)
- ✅ GPU preprocessing / dedispersion, automatic RFI mask + zaplist, RFI diagnostic plot
- ✅ FFT periodic search, Doppler acceleration search, cross-segment/cross-DM clustering, harmonic dedup, psrcat matching
- ✅ PRESTO `.cand` / `.bestprof` output, candidate analysis and PRESTO-style candidate plot
- ✅ Single-pulse search and SPD plot, approximate barycentric folding, P/Pdot fit with errors
- 🚧 Planned: jerk (second derivative) search, TEMPO2-accurate barycentric timing, PSRFITS folded-mode reading, multi-file stitching and resume/checkpointing, richer RFI statistics visualisation
