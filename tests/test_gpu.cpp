// GPU preprocessing + dedispersion + folding test with a synthetic
// dispersed broadband pulsar injected into white noise.

#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <vector>

#include "voidlistener/core/gpu_processor.hpp"

namespace {

int g_failures = 0;

#define CHECK(cond)                                                              \
  do {                                                                           \
    if (!(cond)) {                                                               \
      std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << ": " #cond << "\n"; \
      ++g_failures;                                                              \
    }                                                                            \
  } while (0)

struct FoldStat {
  double snr;
  int peak_bin;
};

FoldStat profile_snr(const std::vector<float>& profiles, size_t dm_index, int bins) {
  const float* p = profiles.data() + dm_index * static_cast<size_t>(bins);
  double sum = 0.0, peak = -1e300;
  int peak_bin = 0;
  for (int b = 0; b < bins; ++b) {
    sum += p[b];
    if (p[b] > peak) {
      peak = p[b];
      peak_bin = b;
    }
  }
  const double mean = sum / bins;
  double var = 0.0;
  for (int b = 0; b < bins; ++b) {
    const double d = p[b] - mean;
    var += d * d;
  }
  var /= bins;
  const double sd = std::sqrt(std::max(var, 0.0));
  return {sd > 0.0 ? (peak - mean) / sd : 0.0, peak_bin};
}

}  // namespace

int main() {
  const int nchan = 16;
  const double tsamp = 1e-4;          // 100 us
  const double fch1 = 400.0;          // MHz
  const double foff = -1.0;           // MHz
  const size_t nsamples = 131072;     // 13.1 s
  const double dm_true = 10.0;
  // Choose a period that divides the FFT window (20 whole rotations) so the
  // pulse train is strictly periodic within the transform.
  const int fft_size = 131072;
  const double period = static_cast<double>(fft_size) * tsamp / 20.0;  // 0.65536 s
  const int bins = 128;
  const double t0 = 0.1;              // pulse time origin [s]
  const double fref = fch1;           // highest frequency channel
  const double amplitude = 12.0;

  std::vector<double> freqs(static_cast<size_t>(nchan));
  for (int c = 0; c < nchan; ++c) freqs[static_cast<size_t>(c)] = fch1 + c * foff;

  // Build sample-major synthetic data with dispersed pulses every period.
  std::mt19937_64 rng(12345);
  std::normal_distribution<float> noise(0.0f, 1.0f);
  std::vector<float> data(nsamples * static_cast<size_t>(nchan));
  for (auto& v : data) v = noise(rng);

  const size_t n_pulses = static_cast<size_t>(nsamples * tsamp / period) + 1;
  for (size_t k = 0; k < n_pulses; ++k) {
    for (int c = 0; c < nchan; ++c) {
      const double delay =
          vl::dispersion_delay_seconds(dm_true, freqs[static_cast<size_t>(c)], fref);
      const double pos = (t0 + k * period + delay) / tsamp;
      if (pos < 0.0) continue;
      const size_t idx = static_cast<size_t>(std::floor(pos));
      const double frac = pos - idx;
      if (idx < nsamples) data[idx * nchan + c] += static_cast<float>(amplitude * (1.0 - frac));
      if (idx + 1 < nsamples) {
        data[(idx + 1) * nchan + c] += static_cast<float>(amplitude * frac);
      }
    }
  }

  const std::vector<double> dms = {0.0, 5.0, 10.0, 15.0, 20.0};

  vl::GpuProcessor proc(nchan, freqs, tsamp);
  proc.set_dm_trials(dms);
  proc.set_fold(period, bins);
  vl::PreprocessOptions opts;
  opts.zap_channels = {0};

  const size_t produced = proc.process_segment(data.data(), nsamples, 0, opts);
  CHECK(produced == nsamples - proc.lookahead_samples());
  CHECK(produced > 0);

  const auto mask = proc.last_channel_mask();
  CHECK(mask.size() == static_cast<size_t>(nchan));
  if (!mask.empty()) CHECK(mask[0] == 0);  // user-zapped channel
  for (int c = 1; c < nchan; ++c) CHECK(mask[static_cast<size_t>(c)] == 1);

  const auto profiles = proc.profiles();
  CHECK(profiles.size() == dms.size() * static_cast<size_t>(bins));
  if (profiles.size() == dms.size() * static_cast<size_t>(bins)) {
    std::vector<FoldStat> stats(dms.size());
    for (size_t d = 0; d < dms.size(); ++d) stats[d] = profile_snr(profiles, d, bins);
    size_t best = 0;
    for (size_t d = 1; d < dms.size(); ++d) {
      if (stats[d].snr > stats[best].snr) best = d;
    }
    std::cout << "SNR per DM:";
    for (size_t d = 0; d < dms.size(); ++d) {
      std::cout << "  dm=" << dms[d] << ":" << stats[d].snr;
    }
    std::cout << "  best=" << dms[best] << "\n";
    CHECK(best == 2);  // dm_true == 10
    CHECK(stats[2].snr > 8.0);
    CHECK(stats[2].snr > 1.5 * stats[0].snr);
    const int expected_bin =
        static_cast<int>(std::fmod(t0, period) / period * bins + 1e-9);
    CHECK(std::abs(stats[2].peak_bin - expected_bin) <= 0);
  }

  // Dump path: dedispersed time series for DM=10 should peak near pulse times.
  {
    vl::GpuProcessor dump_proc(nchan, freqs, tsamp);
    dump_proc.set_dm_trials({dm_true});
    dump_proc.set_dump_dm(dm_true);
    vl::PreprocessOptions o2;
    o2.zap_channels = {0};
    const size_t n = dump_proc.process_segment(data.data(), nsamples, 0, o2);
    const auto& ts = dump_proc.dumped_timeseries();
    CHECK(ts.size() == n);
    if (ts.size() == n && n > 0) {
      // First pulse at t0 -> sample index t0/tsamp
      const size_t pidx = static_cast<size_t>(std::llround(t0 / tsamp));
      const size_t window = 20;
      size_t argmax = 0;
      double vmax = -1e300;
      for (size_t i = 0; i < n; ++i) {
        if (ts[i] > vmax) {
          vmax = ts[i];
          argmax = i;
        }
      }
      CHECK(argmax + window >= pidx && argmax <= pidx + window);
    }
  }

  // Auto-zap: a channel that is constant (rms == 0) must be masked.
  {
    std::vector<float> flat = data;
    for (size_t s = 0; s < nsamples; ++s) flat[s * nchan + 2] = 0.0f;
    vl::GpuProcessor p2(nchan, freqs, tsamp);
    p2.set_dm_trials({dm_true});
    vl::PreprocessOptions o3;
    CHECK(p2.process_segment(flat.data(), nsamples, 0, o3) > 0);
    const auto m2 = p2.last_channel_mask();
    CHECK(m2[2] == 0);
    CHECK(m2[3] == 1);
  }

  // Periodic FFT search: a pure sinusoid on one Fourier bin (k=655),
  // dispersed with DM = 10, injected into white noise. The chosen bin index
  // is not divisible by 2, 3 or 4 so harmonic summing creates no aliases.
  {
    constexpr double kPi = 3.14159265358979323846;
    const int k0 = 655;
    const double df = 1.0 / (static_cast<double>(fft_size) * tsamp);
    const double f0 = k0 * df;
    const double amp = 2.0;
    std::mt19937_64 rng2(777);
    std::normal_distribution<float> noise2(0.0f, 1.0f);
    std::vector<float> sdata(nsamples * static_cast<size_t>(nchan));
    for (size_t s = 0; s < nsamples; ++s) {
      for (int c = 0; c < nchan; ++c) {
        const double delay =
            vl::dispersion_delay_seconds(dm_true, freqs[static_cast<size_t>(c)], fref);
        const double t = static_cast<double>(s) * tsamp - delay;
        sdata[s * nchan + c] =
            noise2(rng2) + static_cast<float>(amp * std::sin(2.0 * kPi * f0 * t));
      }
    }

    vl::GpuProcessor sp(nchan, freqs, tsamp);
    sp.set_dm_trials(dms);
    vl::PeriodicSearchOptions sopts;
    sopts.fft_size = fft_size;
    sopts.fmin_hz = 30.0;
    sopts.fmax_hz = 70.0;
    sopts.min_snr = 5.0;
    sopts.harmonics = 4;
    sopts.top_k = 2;
    vl::PreprocessOptions so;
    so.zap_channels = {0};
    const auto cands = sp.search_segment(sdata.data(), nsamples, 0, so, sopts, 0);
    std::cout << "Periodic candidates: " << cands.size() << "\n";
    float best_snr = -1.0f;
    double best_freq = 0.0, best_dm = 0.0;
    for (const auto& c : cands) {
      if (c.snr > best_snr) {
        best_snr = c.snr;
        best_freq = c.freq_hz;
        best_dm = c.dm;
      }
    }
    std::cout << "Best periodic candidate: dm=" << best_dm << " freq=" << best_freq
              << " Hz (true " << f0 << ") snr=" << best_snr << " df=" << df << "\n";
    CHECK(!cands.empty());
    CHECK(best_dm == dm_true);
    CHECK(std::fabs(best_freq - f0) <= 1.5 * df);
    CHECK(best_snr > 8.0f);

    // Per-channel folding: after dispersion correction the sinusoid has the
    // same phase bin in every unzapped channel; zapped channel stays zero.
    vl::GpuProcessor cp(nchan, freqs, tsamp);
    cp.set_dm_trials({dm_true});
    cp.set_channel_fold(dm_true, 1.0 / f0, 32);
    vl::PreprocessOptions co;
    co.zap_channels = {0};
    CHECK(cp.process_segment(sdata.data(), nsamples, 0, co) > 0);
    const auto cprof = cp.channel_profiles();
    CHECK(cprof.size() == static_cast<size_t>(nchan) * 32);
    if (cprof.size() == static_cast<size_t>(nchan) * 32) {
      // Circular mean phase of the folded sinusoid should agree across channels
      // once the dispersion delay is removed.
      double ref_phase = 0.0;
      bool aligned = true;
      for (int c = 1; c < nchan; ++c) {
        double re = 0.0, im = 0.0;
        for (int b = 0; b < 32; ++b) {
          const double v = cprof[static_cast<size_t>(c) * 32 + b];
          const double a = 2.0 * 3.14159265358979323846 * b / 32.0;
          re += v * std::cos(a);
          im += v * std::sin(a);
        }
        const double phase = std::atan2(im, re);
        if (c == 1) {
          ref_phase = phase;
        } else {
          double d = std::fabs(phase - ref_phase);
          if (d > 3.14159265) d = 2.0 * 3.14159265 - d;
          if (d > 0.3) aligned = false;
        }
      }
      CHECK(aligned);
      double zsum = 0.0;
      for (int b = 0; b < 32; ++b) zsum += std::fabs(cprof[b]);
      CHECK(zsum == 0.0);  // zapped channel
    }
  }

  // Automatic RFI masking: one high-variance channel + a short broadband
  // burst should both be masked while the pulse train is still detected.
  {
    std::vector<float> rfi_data = data;
    std::mt19937_64 rng4(999);
    std::normal_distribution<float> noise4(0.0f, 50.0f);
    for (size_t s = 0; s < nsamples; ++s) {
      rfi_data[s * nchan + 3] = noise4(rng4);
    }
    const size_t burst_start = nsamples / 2;
    for (size_t s = burst_start; s < burst_start + 150; ++s) {
      for (int c = 5; c <= 10; ++c) rfi_data[s * nchan + c] += 500.0f;
    }
    vl::GpuProcessor rp(nchan, freqs, tsamp);
    rp.set_dm_trials({dm_true});
    rp.set_fold(period, bins);
    vl::PreprocessOptions ro;
    ro.zap_channels = {0};
    ro.rfi_clean = true;
    ro.rfi_sigma = 5.0;
    const size_t produced_rfi = rp.process_segment(rfi_data.data(), nsamples, 0, ro);
    CHECK(produced_rfi > 0);
    const auto rmask = rp.last_channel_mask();
    CHECK(rmask[0] == 0);  // user zap
    CHECK(rmask[3] == 0);  // auto channel zap (high variance)
    CHECK(rmask[2] == 1);
    const auto bmask = rp.last_block_mask();
    CHECK(!bmask.empty());
    size_t n_masked_blocks = 0;
    for (auto v : bmask)
      if (!v) ++n_masked_blocks;
    CHECK(n_masked_blocks > 0);  // burst blocks masked
    const auto rprof = rp.profiles();
    if (rprof.size() == static_cast<size_t>(bins)) {
      const FoldStat st = profile_snr(rprof, 0, bins);
      std::cout << "RFI-cleaned fold: snr=" << st.snr << " masked blocks=" << n_masked_blocks
                << "/" << bmask.size() << "\n";
      CHECK(st.snr > 5.0);
    }
  }

  // Acceleration (Doppler) search: sinusoid at ~1000 Hz accelerated at
  // 8000 m/s^2, dispersed at DM = 10.
  {
    constexpr double kPi = 3.14159265358979323846;
    constexpr double kC = 299792458.0;
    const int k0 = 13111;  // not divisible by 2/3/4
    const double df = 1.0 / (static_cast<double>(fft_size) * tsamp);
    const double f0 = k0 * df;
    const double a_true = 8000.0;
    const double amp = 0.02;
    std::mt19937_64 rng3(4242);
    std::normal_distribution<float> noise3(0.0f, 1.0f);
    std::vector<float> adata(nsamples * static_cast<size_t>(nchan));
    for (size_t s = 0; s < nsamples; ++s) {
      for (int c = 0; c < nchan; ++c) {
        const double delay =
            vl::dispersion_delay_seconds(dm_true, freqs[static_cast<size_t>(c)], fref);
        const double te = static_cast<double>(s) * tsamp - delay;
        const double ph = 2.0 * kPi * f0 * (te + 0.5 * (a_true / kC) * te * te);
        adata[s * nchan + c] = noise3(rng3) + static_cast<float>(amp * std::sin(ph));
      }
    }

    vl::GpuProcessor ap(nchan, freqs, tsamp);
    ap.set_dm_trials(dms);
    vl::PeriodicSearchOptions aso;
    aso.fft_size = fft_size;
    aso.fmin_hz = 900.0;
    aso.fmax_hz = 1200.0;
    aso.min_snr = 5.0;
    aso.harmonics = 4;
    aso.top_k = 2;
    aso.acc_max_mps2 = a_true;
    aso.acc_step_mps2 = 0.0;
    vl::PreprocessOptions ao;
    ao.zap_channels = {0};
    const auto acands = ap.search_segment(adata.data(), nsamples, 0, ao, aso, 0);
    const double T = static_cast<double>(fft_size) * tsamp;
    const double acc_step = kC / (aso.fmax_hz * T * T);
    float best_snr = -1.0f;
    double best_freq = 0.0, best_dm = -1.0, best_acc = 0.0;
    for (const auto& c : acands) {
      if (c.snr > best_snr) {
        best_snr = c.snr;
        best_freq = c.freq_hz;
        best_dm = c.dm;
        best_acc = c.acc_mps2;
      }
    }
    std::cout << "Acceleration search: candidates=" << acands.size() << " best dm=" << best_dm
              << " f=" << best_freq << " (true " << f0 << ") acc=" << best_acc
              << " (true " << a_true << ", step " << acc_step << ") snr=" << best_snr << "\n";
    CHECK(!acands.empty());
    CHECK(best_dm == dm_true);
    CHECK(std::fabs(best_freq - f0) <= 2.0 * df);
    CHECK(std::fabs(best_acc - a_true) <= acc_step + 1.0);
    CHECK(best_snr > 8.0f);
  }

  // Single-pulse search: a dispersed delta pulse at DM=10, t0=5 s should be
  // detected at the right time and DM with a narrow boxcar width.
  {
    const double t0_sp = 5.0;
    const double amp_sp = 5.0;
    std::mt19937_64 rng5(2024);
    std::normal_distribution<float> noise5(0.0f, 1.0f);
    std::vector<float> spdata(nsamples * static_cast<size_t>(nchan));
    for (auto& v : spdata) v = noise5(rng5);
    for (int c = 0; c < nchan; ++c) {
      const double delay =
          vl::dispersion_delay_seconds(dm_true, freqs[static_cast<size_t>(c)], fref);
      const double pos = (t0_sp + delay) / tsamp;
      const size_t idx = static_cast<size_t>(std::floor(pos));
      const double frac = pos - idx;
      if (idx < nsamples) spdata[idx * nchan + c] += static_cast<float>(amp_sp * (1.0 - frac));
      if (idx + 1 < nsamples) {
        spdata[(idx + 1) * nchan + c] += static_cast<float>(amp_sp * frac);
      }
    }
    vl::GpuProcessor spp(nchan, freqs, tsamp);
    spp.set_dm_trials(dms);
    vl::SinglePulseOptions spo;
    spo.min_snr = 5.0;
    spo.max_width = 8;
    spo.top_events = 2;
    spo.time_tol_s = 0.02;
    vl::PreprocessOptions spo_opts;
    spo_opts.zap_channels = {0};
    const auto sevents =
        spp.single_pulse_segment(spdata.data(), nsamples, 0, spo_opts, spo, 0);
    std::cout << "Single-pulse events: " << sevents.size() << "\n";
    float best_snr = -1.0f;
    double best_dm = -1.0, best_time = 0.0;
    int best_width = 0;
    for (const auto& e : sevents) {
      if (e.snr > best_snr) {
        best_snr = e.snr;
        best_dm = e.dm;
        best_time = e.time_s;
        best_width = e.width;
      }
    }
    std::cout << "Best single pulse: dm=" << best_dm << " t=" << best_time << " (true "
              << t0_sp << ") snr=" << best_snr << " width=" << best_width << "\n";
    CHECK(!sevents.empty());
    CHECK(best_dm == dm_true);
    CHECK(std::fabs(best_time - t0_sp) <= 5.0 * tsamp);
    CHECK(best_snr > 8.0f);
    CHECK(best_width >= 1 && best_width <= 4);
  }

  if (g_failures) {
    std::cerr << g_failures << " check(s) failed\n";
    return 1;
  }
  std::cout << "All GPU tests passed\n";
  return 0;
}
