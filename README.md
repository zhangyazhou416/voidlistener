# voidlistener

C++/CUDA pulsar search software.

Current scope (stage 1): format readers for

- SIGPROC filterbank (`.fil`) — nbits 1/2/4/8/16/32 (32 = float32);
  multi-polarization data via `nifs` handled as in dspsr
  (`nifs=1` Intensity, `2` PPQQ, `4` Coherence; samples are `[pol][chan]`,
  sub-byte bits LSB-first; total intensity = pol0 + pol1 for PPQQ/Coherence,
  matching psrchive `Integration::pscrunch`)
- PSRFITS search mode (`.fits` / `.sf`) — primary HDU + `SUBINT` binary table,
  nbits 1/2/4/8/16/32/64, `DAT_SCL` / `DAT_OFFS` / `DAT_WTS` / `ZERO_OFF`
  applied, polarizations averaged to total intensity

Both readers expose the same streaming interface (`vl::RawDataSource`) that
emits row-major `float32` samples of shape `(nsamples x nchan)`.

## Layout

```
include/voidlistener/io/
  raw_header.hpp      format-independent metadata
  data_source.hpp     streaming reader interface + format-sniffing factory
  sigproc_reader.hpp  SIGPROC filterbank reader
  fits_reader.hpp     PSRFITS search-mode reader
src/io/               implementations
apps/voidheader.cpp    inspect a file (header + optional bandpass stats)
tests/test_io.cpp     synthetic round-trip tests + peasoup tutorial.fil fixture
```

## Build

Dependencies: CMake >= 3.20, C++17 compiler, cfitsio (found via `CFITSIO_DIR` or
default locations; on this machine `~/Pulsar/cfitsio`). CUDA is detected
automatically if `nvcc` is present (no GPU kernels yet in stage 1).

```bash
cmake -S . -B build
cmake --build build -j
ctest --test-dir build --output-on-failure
```

## Usage

```bash
./build/voidheader <file.fil | file.fits> [--stats] [--max-samples N]
```

## Tools

### voidheader — inspect a file (PRESTO `readfile`-style output)

```bash
./build/voidheader <file.fil | file.fits> [--stats] [--max-samples N]
```

### voidprep — GPU preprocessing + dedispersion diagnostic

Streams a file in segments through the GPU: per-channel rms normalization,
channel mask (user `--zap` + zero-variance auto-zap), optional zero-DM removal,
DM trial generation, linear-interpolated incoherent dedispersion, and folded
profile accumulation. Prints S/N vs DM for a test period (useful for validating
a known pulsar) and can dump the dedispersed time series.

```bash
# Fold at a known period over a DM range and report the best DM
./build/voidprep <file> --dm-range 0:60:1 --fold-period 0.25 --bins 512 --top 10

# Write dedispersed float32 time series for one DM
./build/voidprep <file> --dm 30 --dump-dm 30 --dump-tim out.tim

# Options: --zap 0,5,10:20  --no-normalize  --zero-dm  --rfi-clean  --rfi-sigma S
#          --segment N  --profile-out p.csv
```

## Tools

### voidsearch — GPU FFT periodic search

Streams the file through the GPU in FFT-sized segments: dedisperses every DM
trial (zero-padded to `--fft-size`), cuFFT R2C, power spectrum, block-mean
red-noise baseline removal, harmonic summing (`--harmonics`), top-K peak
extraction per DM per segment, and merging of peaks across segments.

```bash
./build/voidsearch <file> --dm-range 0:200:0.5 --fmin 0.05 --fmax 2000 \
    --harmonics 4 --min-snr 6 --top-k 3 --out cands.csv --top 20
# Binary (Doppler) acceleration search:
./build/voidsearch <file> --dm-range 0:200:0.5 --fmax 2000 --acc-max 100
# Write PRESTO binary (fourierprops) candidates for prepfold:
./build/voidsearch <file> --dm-range 0:200:0.5 --cand-out cands.cand
# Options: --fft-size N (power of 2), --zap, --no-normalize, --zero-dm,
#          --rfi-clean, --rfi-sigma S, --zap-freq f1,f2 --zaplist file
#          --min-segments, --min-dms, --acc-max <m/s^2>, --acc-step <m/s^2>
#          --psrcat <psrcat.db> [--psr-period-tol 0.001] [--remove-known]
```

Candidate output CSV columns: `dm, acc_mps2, period_s, freq_hz, snr_max, snr_sum, segments, ndm, known`.
Peaks detected across adjacent DM trials at the same frequency are clustered into
one candidate (`ndm` = number of DM trials, `--min-dms` to filter). With
`--psrcat` the candidate list is matched against known pulsar periods/DMs
(`PSRJ` + `P0` or `F0`, `DM`; `known` column) and `--remove-known` drops them.
Harmonically related candidates (f = h*f_lo, h = 2..8, nearby DM, comparable
S/N) are removed automatically (`--keep-harmonics` to keep all).
`--cand-out` writes an array of PRESTO `fourierprops` structs (binary `.cand`,
88 bytes each) compatible with `prepfold -accelcand` indexing.
With `--acc-max`, each DM trial is searched over a symmetric grid of
line-of-sight accelerations using time-domain Doppler resampling before the
FFT (trial spacing chosen so the phase drift at `--fmax` stays below ~1/4 turn
per segment; override with `--acc-step`).
Automatic RFI cleaning (`--rfi-clean`): per-segment block statistics detect
high-variance / dead channels and anomalous ~0.5 s time blocks (MAD threshold
`--rfi-sigma`), zero them, and normalize using the remaining data. Birdie /
known RFI lines can be suppressed in all power spectra with `--zap-freq` or a
`--zaplist` file (one frequency in Hz per line, `#` comments allowed).

### voidcand — candidate diagnostics + plot

Folds the observation at a candidate DM/period in one GPU pass and exports a
JSON bundle: folded profile, sub-integrations, per-channel (frequency vs phase)
profiles, and a DM–S/N curve around the candidate DM. A matplotlib script turns
the JSON into a multi-panel candidate figure.

```bash
./build/voidcand <file> --dm 26 --period 0.7145197 --bins 64 --subints 16 \
    --out cand_prefix
python3 scripts/plot_candidate.py cand_prefix.json cand_prefix.png
# Options: --dm-range a:b:s, --zap, --no-normalize, --zero-dm, --segment N
```

`voidcand` also writes a PRESTO `prepfold`-compatible `.bestprof` file
(`<prefix>.bestprof`, same comment header fields and profile table).

Candidate optimization (`--no-pd-search` disables): the local Period/P-dot fold
grid is also used to fit a best-fit `P_topo` and `P'_topo` with 1-sigma errors
from the reduced-chi2 peak curvature.  The candidate profile is re-folded with
the fitted parameters; if that lowers the robust folded S/N by more than 2%
relative to the input period, the fit is rejected and the input period is kept.
Fitted values/errors are written to JSON, `.bestprof` and the candidate plot
(dashed markers on the Period/Pdot panels and error-bar cross on the P-Pdot map).

Barycentric folding (`--bary`): uses a low-precision Roemer delay model
(Earth elliptical orbit + observatory diurnal term, built-in site table or
`--site-lat/--site-lon/--site-height`, source coordinates from header or
`--ra/--dec`) to fold in barycentric time; reports `Epoch_bary`, `P_bary`
(JSON `barycentric` block, `.bestprof`, and the candidate plot). Not a
replacement for TEMPO2 timing (no Einstein/Shapiro delay or JPL ephemeris).

The plot follows PRESTO's classic `prepfold` candidate layout: "2 Pulses of
Best Profile" with average line and 1-sigma error bar, Candidate/Telescope/
Epoch and folding statistics text, "Search Information" (RA/DEC, DOF_eff,
reduced chi-square, P(Noise), DM, P_topo, binary placeholders), "Profiles vs
Time", "Reduced chi2 vs Time" (with Fraction of Observation), "Sub-bands"
(frequency vs phase), "DM vs Reduced chi2", and (when the Period/P-dot fold
grid is computed) the right-side PRESTO search panels: Period vs Reduced chi2,
P-dot vs Reduced chi2, and the Period-P-dot chi2 map with dual Freq/F-dot axes. The JSON also carries
PRESTO-compatible fold statistics (`data_avg/std`, `profile_avg/std`,
`redchi`, `subint_redchi`, and per-DM `redchi`).

### voidsp — GPU single-pulse search

Per-segment, per-DM dedispersion followed by multi-width boxcar matched filters
(widths 1, 2, 4, ... <= `--max-width`), peak extraction above `--min-snr`, and
DM/time clustering of events.

```bash
./build/voidsp <file> --dm-range 0:200:0.5 --min-snr 6 --max-width 32 \
    --top-events 5 --time-tol 0.02 --out events.csv --top 20
# Preprocessing options: --zap, --no-normalize, --zero-dm, --rfi-clean, --rfi-sigma
```

CSV columns: `time_s, dm, snr, width_samples, ndm`.

### scripts/plot_spd.py — single-pulse diagnostic plot

```bash
python3 scripts/plot_spd.py events.csv events.png [--select 1] [--dpi 120]
```

Panels: S/N vs Time (stems + markers, selected event marked), DM vs Time scatter
(marker size/colour scale with S/N, top events numbered, selected event
circled), S/N vs DM scatter, selected-event parameter box and an events-per-DM-
trial histogram.

## Roadmap

1. Readers (done): `.fil` + PSRFITS search mode; PRESTO-style header dump
2. GPU preprocessing + dedispersion (done): `voidprep`
3. GPU FFT periodic search + harmonic summing + peak finder (done): `voidsearch`
   (with optional Doppler acceleration search)
4. Candidate folding / diagnostics / plotting (done): `voidcand` + `scripts/plot_candidate.py`
5. Acceleration search (done), auto RFI mask + zaplist (done),
   harmonic dedup + PRESTO `.cand`/`.bestprof` output (done);
   cross-DM candidate clustering + psrcat known-pulsar matching (done);
   single-pulse search (done): `voidsp`; single-pulse diagnostic plot
   (done): `scripts/plot_spd.py`;
   approximate barycentric folding (done); remaining: TEMPO2-accurate
   barycentering, more RFI/plot refinements
