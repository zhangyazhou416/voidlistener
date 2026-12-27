#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include "voidlistener/core/gpu_processor.hpp"
#include "voidlistener/core/rfi_mask.hpp"
#include "voidlistener/io/data_source.hpp"

namespace {

void print_usage(const char* prog) {
  std::cout
      << "Usage: " << prog << " <file> [options]\n"
      << "  GPU FFT periodic search over a DM trial range.\n\n"
      << "  DM trials (one required):\n"
      << "    --dm <value>                    single DM trial [pc/cm^3]\n"
      << "    --dm-range <start:end:step>     linear DM trials (inclusive)\n"
      << "  Search:\n"
      << "    --fft-size <N>                  FFT length (power of two; default auto)\n"
      << "    --harmonics <H>                 harmonic summing order (default 4)\n"
      << "    --min-snr <S>                   per-segment peak threshold (default 6.0)\n"
      << "    --top-k <K>                     peaks kept per DM per segment (default 3)\n"
      << "    --fmin <Hz>                     minimum search frequency (default 0.05)\n"
      << "    --fmax <Hz>                     maximum search frequency (default Nyquist)\n"
      << "    --acc-max <m/s^2>               max |acceleration| for binary (Doppler) search (default 0)\n"
      << "    --acc-step <m/s^2>              acceleration trial spacing (default auto)\n"
      << "    --min-segments <N>              only keep candidates seen in >= N segments (default 1)\n"
      << "    --min-dms <N>                   only keep candidates seen in >= N DM trials (default 1)\n"
      << "    --psrcat <psrcat.db>            annotate/mark candidates matching known pulsars\n"
      << "    --psr-period-tol <frac>         known-pulsar period tolerance (default 0.001)\n"
      << "    --remove-known                  drop candidates matching known pulsars\n"
      << "    --out <file.csv>                write merged candidate list as CSV\n"
      << "    --top <K>                       show top K candidates (default 20)\n"
      << "    --keep-harmonics                keep harmonically related candidates\n"
      << "    --cand-out <file.cand>          write PRESTO binary (fourierprops) candidate file\n"
      << "  Preprocessing:\n"
      << "    --zap <list>                    channels to zap, e.g. 0,5,10:20\n"
      << "    --no-normalize                  disable per-channel mean/rms normalization\n"
      << "    --zero-dm                       enable zero-DM subtraction\n"
      << "    --rfi-clean                     enable automatic RFI channel/time-block masking\n"
      << "    --rfi-sigma <S>                 RFI outlier threshold in MAD (default 5.0)\n"
      << "    --mask <rfi_report.json>        apply RFI mask from voidrfi report\n"
      << "    --zap-freq <f1,f2,...>          birdie/RFI frequencies to suppress (Hz)\n"
      << "    --zaplist <file>                file with one birdie frequency per line (Hz)\n";
}

std::vector<int> parse_int_list(const std::string& spec) {
  std::vector<int> out;
  size_t pos = 0;
  while (pos <= spec.size()) {
    size_t comma = spec.find(',', pos);
    if (comma == std::string::npos) comma = spec.size();
    const std::string item = spec.substr(pos, comma - pos);
    if (!item.empty()) {
      const size_t c1 = item.find(':');
      if (c1 == std::string::npos) {
        out.push_back(std::atoi(item.c_str()));
      } else {
        const int a = std::atoi(item.substr(0, c1).c_str());
        const size_t c2 = item.find(':', c1 + 1);
        const int b = (c2 == std::string::npos)
                          ? std::atoi(item.substr(c1 + 1).c_str())
                          : std::atoi(item.substr(c1 + 1, c2 - c1 - 1).c_str());
        const int step = (c2 == std::string::npos)
                             ? 1
                             : std::atoi(item.substr(c2 + 1).c_str());
        if (step > 0) {
          for (int c = a; c <= b; c += step) out.push_back(c);
        }
      }
    }
    pos = comma + 1;
  }
  return out;
}

bool parse_dm_range(const std::string& spec, std::vector<double>& dms) {
  const size_t c1 = spec.find(':');
  if (c1 == std::string::npos) return false;
  const size_t c2 = spec.find(':', c1 + 1);
  if (c2 == std::string::npos) return false;
  const double start = std::atof(spec.substr(0, c1).c_str());
  const double end = std::atof(spec.substr(c1 + 1, c2 - c1 - 1).c_str());
  const double step = std::atof(spec.substr(c2 + 1).c_str());
  if (!(step > 0.0) || end < start) return false;
  dms.clear();
  const size_t n = static_cast<size_t>(std::floor((end - start) / step + 1e-9)) + 1;
  for (size_t i = 0; i < n; ++i) dms.push_back(start + static_cast<double>(i) * step);
  return true;
}

size_t next_pow2(size_t x) {
  size_t p = 1;
  while (p < x) p <<= 1;
  return p;
}

struct MergedCandidate {
  double dm = 0.0;       // weighted mean DM across contributing DM trials
  double dm_err = 0.0;   // weighted std of DM across contributing DM trials
  double dm_min = 0.0;
  double dm_max = 0.0;
  double dm_wsum = 0.0;  // weighted DM sum (weight = per-DM max S/N)
  double dm_wsum2 = 0.0; // weighted DM^2 sum
  double dm_wtot = 0.0;  // total weight
  double acc_mps2 = 0.0;
  double freq_hz = 0.0;
  double period_s = 0.0;
  float snr_max = 0.0f;
  double snr_sum = 0.0;
  int segments = 0;
  int ndm = 1;
  std::string known;

  void init_dm_weight() {
    const double w = std::max<double>(snr_max, 1e-6);
    dm_wsum = w * dm;
    dm_wsum2 = w * dm * dm;
    dm_wtot = w;
  }
  void update_dm_stats() {
    if (dm_wtot > 0.0) {
      dm = dm_wsum / dm_wtot;
      double var = dm_wsum2 / dm_wtot - dm * dm;
      if (var < 0.0) var = 0.0;
      dm_err = std::sqrt(var);
    }
  }
  void merge_dm(const MergedCandidate& o) {
    if (o.snr_max > snr_max) {
      snr_max = o.snr_max;
      freq_hz = o.freq_hz;
      period_s = o.period_s;
      acc_mps2 = o.acc_mps2;
    }
    // Weighted DM statistics: weight each contributing DM trial by its max S/N.
    const double w = std::max<double>(o.snr_max, 1e-6);
    dm_wsum += w * o.dm_min;
    dm_wsum2 += w * o.dm_min * o.dm_min;
    dm_wtot += w;
    update_dm_stats();
    snr_sum += o.snr_sum;
    segments = std::max(segments, o.segments);
    dm_min = std::min(dm_min, o.dm_min);
    dm_max = std::max(dm_max, o.dm_max);
    ndm += o.ndm;
  }
};

struct KnownPulsar {
  std::string name;
  double p0 = 0.0;   // rotation period [s]
  double f0 = 0.0;   // rotation frequency [Hz] (used if P0 is absent)
  double dm = 0.0;
  bool has_dm = false;
};

// Minimal psrcat.db parser: blocks separated by lines starting with '@';
// keys "PSRJ", "P0" and "DM" are extracted.
std::vector<KnownPulsar> load_psrcat(const std::string& path) {
  std::vector<KnownPulsar> out;
  std::ifstream f(path);
  if (!f) {
    throw std::runtime_error("cannot open psrcat database: " + path);
  }
  KnownPulsar cur;
  bool have = false;
  auto flush = [&]() {
    if (cur.p0 <= 0.0 && cur.f0 > 0.0) cur.p0 = 1.0 / cur.f0;
    if (have && !cur.name.empty() && cur.p0 > 0.0) out.push_back(cur);
    cur = KnownPulsar();
    have = false;
  };
  std::string line;
  while (std::getline(f, line)) {
    if (!line.empty() && line[0] == '@') {
      flush();
      continue;
    }
    if (line.empty() || line[0] == '#') continue;
    std::istringstream iss(line);
    std::string key, val;
    if (!(iss >> key >> val)) continue;
    if (key == "PSRJ") {
      if (have) flush();
      cur.name = val;
      have = true;
    } else if (key == "P0") {
      cur.p0 = std::atof(val.c_str());
    } else if (key == "F0") {
      cur.f0 = std::atof(val.c_str());
    } else if (key == "DM") {
      cur.dm = std::atof(val.c_str());
      cur.has_dm = true;
    }
  }
  flush();
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    print_usage(argv[0]);
    return 1;
  }

  std::string path;
  std::vector<double> dms;
  int fft_size = 0;
  int harmonics = 4;
  double min_snr = 6.0;
  int top_k = 3;
  double fmin = 0.05;
  double fmax = 0.0;
  double acc_max = 0.0;
  double acc_step = 0.0;
  int min_segments = 1;
  int min_dms = 1;
  std::string psrcat_path;
  double psr_period_tol = 0.001;
  bool remove_known = false;
  std::string out_csv;
  std::string cand_out;
  bool keep_harmonics = false;
  int top_show = 20;
  std::vector<int> zap_list;
  bool normalize = true;
  bool zero_dm = false;
  bool rfi_clean = false;
  double rfi_sigma = 5.0;
  std::string mask_path;
  std::vector<double> zap_freqs;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto need = [&](const char* name) -> std::string {
      if (i + 1 >= argc) {
        std::cerr << "Missing value for " << name << "\n";
        std::exit(1);
      }
      return argv[++i];
    };
    if (arg == "-h" || arg == "--help") {
      print_usage(argv[0]);
      return 0;
    } else if (arg == "--dm") {
      dms.push_back(std::atof(need("--dm").c_str()));
    } else if (arg == "--dm-range") {
      if (!parse_dm_range(need("--dm-range"), dms)) {
        std::cerr << "Invalid --dm-range (expected start:end:step)\n";
        return 1;
      }
    } else if (arg == "--fft-size") {
      fft_size = std::atoi(need("--fft-size").c_str());
    } else if (arg == "--harmonics") {
      harmonics = std::atoi(need("--harmonics").c_str());
    } else if (arg == "--min-snr") {
      min_snr = std::atof(need("--min-snr").c_str());
    } else if (arg == "--top-k") {
      top_k = std::atoi(need("--top-k").c_str());
    } else if (arg == "--fmin") {
      fmin = std::atof(need("--fmin").c_str());
    } else if (arg == "--fmax") {
      fmax = std::atof(need("--fmax").c_str());
    } else if (arg == "--acc-max") {
      acc_max = std::atof(need("--acc-max").c_str());
    } else if (arg == "--acc-step") {
      acc_step = std::atof(need("--acc-step").c_str());
    } else if (arg == "--min-segments") {
      min_segments = std::atoi(need("--min-segments").c_str());
    } else if (arg == "--min-dms") {
      min_dms = std::atoi(need("--min-dms").c_str());
    } else if (arg == "--psrcat") {
      psrcat_path = need("--psrcat");
    } else if (arg == "--psr-period-tol") {
      psr_period_tol = std::atof(need("--psr-period-tol").c_str());
    } else if (arg == "--remove-known") {
      remove_known = true;
    } else if (arg == "--out") {
      out_csv = need("--out");
    } else if (arg == "--cand-out") {
      cand_out = need("--cand-out");
    } else if (arg == "--keep-harmonics") {
      keep_harmonics = true;
    } else if (arg == "--top") {
      top_show = std::atoi(need("--top").c_str());
    } else if (arg == "--zap") {
      const auto v = parse_int_list(need("--zap"));
      zap_list.insert(zap_list.end(), v.begin(), v.end());
    } else if (arg == "--no-normalize") {
      normalize = false;
    } else if (arg == "--zero-dm") {
      zero_dm = true;
    } else if (arg == "--rfi-clean") {
      rfi_clean = true;
    } else if (arg == "--rfi-sigma") {
      rfi_sigma = std::atof(need("--rfi-sigma").c_str());
    } else if (arg == "--mask") {
      mask_path = need("--mask");
    } else if (arg == "--zap-freq") {
      const std::string spec = need("--zap-freq");
      size_t pos = 0;
      while (pos <= spec.size()) {
        size_t comma = spec.find(',', pos);
        if (comma == std::string::npos) comma = spec.size();
        const std::string item = spec.substr(pos, comma - pos);
        if (!item.empty()) zap_freqs.push_back(std::atof(item.c_str()));
        pos = comma + 1;
      }
    } else if (arg == "--zaplist") {
      const std::string fname = need("--zaplist");
      std::ifstream zf(fname);
      if (!zf) {
        std::cerr << "Error: cannot open zaplist " << fname << "\n";
        return 1;
      }
      std::string line;
      while (std::getline(zf, line)) {
        const size_t hash = line.find('#');
        if (hash != std::string::npos) line = line.substr(0, hash);
        const size_t first = line.find_first_not_of(" \t\r\n");
        if (first == std::string::npos) continue;
        zap_freqs.push_back(std::atof(line.c_str() + first));
      }
    } else if (!arg.empty() && arg[0] != '-') {
      path = arg;
    } else {
      std::cerr << "Unknown option: " << arg << "\n";
      print_usage(argv[0]);
      return 1;
    }
  }

  if (path.empty()) {
    print_usage(argv[0]);
    return 1;
  }
  if (dms.empty()) {
    std::cerr << "Error: specify --dm <value> or --dm-range start:end:step\n";
    return 1;
  }
  if (harmonics < 1 || top_k < 1) {
    std::cerr << "Error: --harmonics and --top-k must be >= 1\n";
    return 1;
  }

  try {
    auto reader = vl::open_raw_data(path);
    const vl::RawHeader& h = reader->header();
    const int nchan = h.nchan;
    std::vector<double> freqs = h.chan_freqs;
    if (static_cast<int>(freqs.size()) != nchan) {
      freqs.resize(static_cast<size_t>(nchan));
      for (int c = 0; c < nchan; ++c) freqs[static_cast<size_t>(c)] = h.fch1 + c * h.foff;
    }

    if (fft_size == 0) {
      size_t target = static_cast<size_t>(h.nsamples);
      const size_t cap = 1u << 20;
      if (target > cap) target = cap;
      fft_size = static_cast<int>(next_pow2(std::max<size_t>(target, 1024)));
    }
    if (fft_size < 16 || (fft_size & (fft_size - 1)) != 0) {
      std::cerr << "Error: --fft-size must be a power of two >= 16\n";
      return 1;
    }

    vl::RfiMask rfi_mask;
    bool have_mask = false;
    if (!mask_path.empty()) {
      rfi_mask = vl::RfiMask::load_json(mask_path);
      if (rfi_mask.nchan() != nchan) {
        throw std::runtime_error("mask nchan (" + std::to_string(rfi_mask.nchan()) +
                                 ") does not match file nchan (" + std::to_string(nchan) + ")");
      }
      rfi_mask.add_zapped_channels(zap_list);
      have_mask = true;
    }
    vl::GpuProcessor proc(nchan, freqs, h.tsamp);
    if (have_mask) {
      vl::ExternalRfiMask em;
      em.nchan = rfi_mask.nchan();
      em.ntime = rfi_mask.ntime();
      em.block_dur_s = rfi_mask.block_duration_s();
      em.block_times_s = rfi_mask.block_times_s();
      em.chan_keep = rfi_mask.chan_keep();
      em.time_chan_keep = rfi_mask.time_chan_keep();
      em.t0_s = em.block_times_s.empty() ? 0.0 : em.block_times_s.front();
      proc.set_external_mask(em);
    }
    proc.set_dm_trials(dms);

    const size_t lookahead = proc.lookahead_samples();
    if (static_cast<size_t>(fft_size) < lookahead + 2) {
      std::cerr << "Error: --fft-size too small for the maximum DM delay (need >= "
                << (lookahead + 2) << ")\n";
      return 1;
    }
    const size_t segment = static_cast<size_t>(fft_size);
    const size_t cap = segment + lookahead;

    vl::PeriodicSearchOptions sopts;
    sopts.fft_size = fft_size;
    sopts.fmin_hz = fmin;
    sopts.fmax_hz = fmax;
    sopts.min_snr = min_snr;
    sopts.harmonics = harmonics;
    sopts.top_k = top_k;
    sopts.acc_max_mps2 = acc_max;
    sopts.acc_step_mps2 = acc_step;
    sopts.zap_freqs_hz = zap_freqs;

    vl::PreprocessOptions opts = [&] {
      vl::PreprocessOptions o;
      o.zap_channels = zap_list;
      o.normalize = normalize;
      o.zero_dm = zero_dm;
      o.rfi_clean = rfi_clean;
      o.rfi_sigma = rfi_sigma;
      return o;
    }();

    const double df = 1.0 / (static_cast<double>(fft_size) * h.tsamp);
    const double nyq = 0.5 / h.tsamp;
    std::cout << "File        : " << path << "\n";
    std::cout << "Channels    : " << nchan << ", tsamp = " << std::setprecision(9) << h.tsamp
              << " s, band " << h.fch_bottom << "-" << h.fch_top << " MHz\n";
    std::cout << "DM trials   : " << dms.size() << " (" << std::setprecision(4) << dms.front()
              << " .. " << dms.back() << ")\n";
    std::cout << "FFT size    : " << fft_size << " (" << std::setprecision(6)
              << fft_size * h.tsamp << " s/segment, df = " << df << " Hz)\n";
    std::cout << "Search      : f = " << fmin << " .. " << (fmax > 0 ? fmax : nyq)
              << " Hz, harmonics = " << harmonics << ", min S/N = " << min_snr
              << ", top-k = " << top_k << "\n";
    if (!zap_freqs.empty()) {
      std::cout << "Zap freqs   : " << zap_freqs.size() << " birdie line(s)\n";
    }
    if (acc_max > 0.0) {
      const double Tseg = static_cast<double>(fft_size) * h.tsamp;
      const double f_hi = fmax > 0.0 ? fmax : nyq;
      const double step = acc_step > 0.0 ? acc_step : 299792458.0 / (f_hi * Tseg * Tseg);
      const int ntr = 2 * static_cast<int>(std::floor(acc_max / step + 1e-12)) + 1;
      std::cout << "Acceleration: +-" << acc_max << " m/s^2, step " << step << " (" << ntr
                << " trials per DM)\n";
    }
    std::cout << std::flush;

    std::vector<float> buf(cap * static_cast<size_t>(nchan));
    size_t fill = reader->read(buf.data(), cap);
    uint64_t global = 0;
    int seg_index = 0;
    std::vector<vl::PeriodicCandidate> all_cands;
    const auto t_begin = std::chrono::steady_clock::now();

    while (fill > lookahead) {
      const size_t out_len = std::min(segment, fill - lookahead);
      auto cands = proc.search_segment(buf.data(), out_len + lookahead, global, opts, sopts,
                                       seg_index);
      all_cands.insert(all_cands.end(), cands.begin(), cands.end());
      global += out_len;
      ++seg_index;
      const size_t remain = fill - out_len;
      if (remain > 0) {
        std::memmove(buf.data(), buf.data() + out_len * static_cast<size_t>(nchan),
                     remain * static_cast<size_t>(nchan) * sizeof(float));
      }
      fill = remain + reader->read(buf.data() + remain * static_cast<size_t>(nchan),
                                   cap - remain);
    }
    const auto t_end = std::chrono::steady_clock::now();
    const double elapsed = std::chrono::duration<double>(t_end - t_begin).count();

    std::cout << "Processed   : " << global << " samples (" << std::setprecision(6)
              << global * h.tsamp << " s) in " << seg_index << " segment(s), " << elapsed
              << " s wall (" << (global * h.tsamp / std::max(elapsed, 1e-9))
              << " s data/s)\n";
    if (rfi_clean) {
      const auto mask = proc.last_channel_mask();
      size_t zapped = 0;
      for (auto v : mask)
        if (!v) ++zapped;
      const auto bm = proc.last_block_mask();
      size_t masked = 0;
      for (auto v : bm)
        if (!v) ++masked;
      std::cout << "RFI mask    : " << zapped << " / " << mask.size()
                << " channels zapped, " << (bm.empty() ? 0.0 : 100.0 * masked / bm.size())
                << "% time blocks masked (last segment)\n";
    }
    std::cout << "Candidates  : " << all_cands.size() << " raw peaks above S/N " << min_snr
              << "\n";

    // Merge candidates across segments: same DM trial and frequency within
    // 2 frequency bins (the peak can land in an adjacent bin between segments).
    std::sort(all_cands.begin(), all_cands.end(),
              [](const vl::PeriodicCandidate& a, const vl::PeriodicCandidate& b) {
                return a.snr > b.snr;
              });
    const double merge_tol = 2.0 * df;
    std::vector<MergedCandidate> merged;
    for (const auto& c : all_cands) {
      bool found = false;
      for (auto& m : merged) {
        if (std::fabs(m.dm - c.dm) <= 1e-6 &&
            std::fabs(m.acc_mps2 - c.acc_mps2) <= 1e-3 * std::max(1.0, std::fabs(c.acc_mps2)) &&
            std::fabs(m.freq_hz - c.freq_hz) <= merge_tol) {
          m.snr_sum += c.snr;
          ++m.segments;
          if (c.snr > m.snr_max) {
            m.snr_max = c.snr;
            m.freq_hz = c.freq_hz;
            m.period_s = c.period_s;
            m.dm_wtot = std::max<double>(m.snr_max, 1e-6);
            m.dm_wsum = m.dm_wtot * m.dm;
            m.dm_wsum2 = m.dm_wtot * m.dm * m.dm;
          }
          found = true;
          break;
        }
      }
      if (!found) {
        MergedCandidate m;
        m.dm = c.dm;
        m.dm_min = c.dm;
        m.dm_max = c.dm;
        m.acc_mps2 = c.acc_mps2;
        m.freq_hz = c.freq_hz;
        m.period_s = c.period_s;
        m.snr_max = c.snr;
        m.snr_sum = c.snr;
        m.segments = 1;
        m.ndm = 1;
        m.init_dm_weight();
        merged.push_back(m);
      }
    }

    // Cluster candidates across adjacent DM trials: same frequency/acceleration
    // within a few FFT bins -> one candidate detected in multiple DMs.
    {
      std::sort(merged.begin(), merged.end(), [](const MergedCandidate& a,
                                                 const MergedCandidate& b) {
        return a.snr_max > b.snr_max;
      });
      std::vector<MergedCandidate> clustered;
      for (const auto& m : merged) {
        bool found = false;
        for (auto& c : clustered) {
          const double acc_tol = 1e-3 * std::max(1.0, std::fabs(m.acc_mps2));
          if (std::fabs(c.acc_mps2 - m.acc_mps2) <= acc_tol &&
              std::fabs(c.freq_hz - m.freq_hz) <= merge_tol) {
            c.merge_dm(m);
            found = true;
            break;
          }
        }
        if (!found) clustered.push_back(m);
      }
      merged.swap(clustered);
      std::sort(merged.begin(), merged.end(), [](const MergedCandidate& a,
                                                 const MergedCandidate& b) {
        return a.snr_max > b.snr_max;
      });
    }
    merged.erase(std::remove_if(merged.begin(), merged.end(),
                                [&](const MergedCandidate& m) {
                                  return m.segments < min_segments || m.ndm < min_dms;
                                }),
                 merged.end());

    // Remove candidates that are harmonics (f/h, h=2..8) of another candidate
    // at a nearby DM with comparable significance (PRESTO sifting-style).
    if (!keep_harmonics && merged.size() > 1) {
      double dm_step = 0.0;
      {
        std::vector<double> sorted_dm = dms;
        std::sort(sorted_dm.begin(), sorted_dm.end());
        double best = 1e30;
        for (size_t i = 1; i < sorted_dm.size(); ++i) {
          const double diff = sorted_dm[i] - sorted_dm[i - 1];
          if (diff > 1e-9 && diff < best) best = diff;
        }
        dm_step = (best < 1e29) ? best : 0.0;
      }
      std::vector<bool> harmonic(merged.size(), false);
      for (size_t i = 0; i < merged.size(); ++i) {
        if (merged[i].freq_hz <= 0.0) continue;
        const double dm_tol = std::max(3.0 * dm_step, 0.02 * std::fabs(merged[i].dm));
        for (size_t j = 0; j < merged.size(); ++j) {
          if (i == j || harmonic[j]) continue;
          if (merged[j].freq_hz <= 0.0 || merged[j].freq_hz >= merged[i].freq_hz) continue;
          const double dm_gap = std::max(0.0, std::max(merged[i].dm_min, merged[j].dm_min) -
                                                  std::min(merged[i].dm_max, merged[j].dm_max));
          if (dm_gap > dm_tol) continue;
          // Only treat j as the fundamental if it is reasonably strong and
          // comparably persistent across segments (avoids weak/spurious
          // sub-harmonics killing a bright real candidate).
          if (merged[j].snr_max < 0.35f * merged[i].snr_max) continue;
          if (merged[j].segments * 2 < merged[i].segments) continue;
          const double ratio = merged[i].freq_hz / merged[j].freq_hz;
          const int h = static_cast<int>(std::llround(ratio));
          if (h < 2 || h > 8) continue;
          const double ftol = std::max(2.0 * df, 0.001 * merged[i].freq_hz);
          if (std::fabs(merged[i].freq_hz - h * merged[j].freq_hz) <= ftol) {
            harmonic[i] = true;
            break;
          }
        }
      }
      size_t n_harm = 0;
      std::vector<MergedCandidate> kept;
      kept.reserve(merged.size());
      for (size_t i = 0; i < merged.size(); ++i) {
        if (harmonic[i]) {
          ++n_harm;
        } else {
          kept.push_back(merged[i]);
        }
      }
      merged.swap(kept);
      std::cout << "Harmonic dedup: removed " << n_harm
                << " harmonic candidate(s) (use --keep-harmonics to keep)\n";
    }

    // Annotate candidates with known pulsars (period + DM match).
    if (!psrcat_path.empty()) {
      const auto known = load_psrcat(psrcat_path);
      size_t n_matched = 0;
      for (auto& m : merged) {
        for (const auto& k : known) {
          if (k.p0 <= 0.0) continue;
          if (std::fabs(m.period_s - k.p0) / k.p0 > psr_period_tol) continue;
          if (k.has_dm) {
            const double dm_tol = std::max(0.1 * k.dm, 5.0);
            if (k.dm < m.dm_min - dm_tol || k.dm > m.dm_max + dm_tol) continue;
          }
          m.known = k.name;
          ++n_matched;
          break;
        }
      }
      std::cout << "Known PSRs  : loaded " << known.size() << " pulsars, matched "
                << n_matched << " candidate(s)\n";
      if (remove_known) {
        merged.erase(std::remove_if(merged.begin(), merged.end(),
                                    [](const MergedCandidate& m) {
                                      return !m.known.empty();
                                    }),
                     merged.end());
      }
    }

    std::cout << "Merged      : " << merged.size() << " candidate(s) (min segments = "
              << min_segments << ", min DMs = " << min_dms << ")\n";
    const size_t show = top_show <= 0 ? merged.size()
                                      : std::min<size_t>(static_cast<size_t>(top_show),
                                                         merged.size());
    if (show > 0) {
      std::cout << "\nTop candidates (sorted by max S/N):\n";
      std::cout << std::setw(6) << "#" << std::setw(20) << "DM (weighted +-err)"
                << std::setw(13) << "DM range" << std::setw(14) << "acc(m/s2)" << std::setw(16)
                << "period(ms)" << std::setw(16) << "freq(Hz)" << std::setw(10) << "SNRmax"
                << std::setw(10) << "SNRsum" << std::setw(8) << "nseg" << std::setw(7)
                << "nDM" << std::setw(12) << "known\n";
      std::cout << std::fixed;
      for (size_t i = 0; i < show; ++i) {
        const auto& m = merged[i];
        std::ostringstream dmstr;
        dmstr << std::fixed << std::setprecision(2) << m.dm << "+-" << std::setprecision(2)
              << m.dm_err;
        std::ostringstream dmrange;
        dmrange << std::fixed << std::setprecision(1) << m.dm_min << "-" << m.dm_max;
        std::cout << std::setw(6) << (i + 1) << std::setw(20) << dmstr.str()
                  << std::setw(13) << dmrange.str()
                  << std::setw(14) << std::setprecision(4) << m.acc_mps2
                  << std::setw(16) << std::setprecision(6) << m.period_s * 1000.0
                  << std::setw(16) << std::setprecision(6) << m.freq_hz << std::setw(10)
                  << std::setprecision(2) << m.snr_max << std::setw(10) << std::setprecision(2)
                  << m.snr_sum << std::setw(8) << m.segments << std::setw(7) << m.ndm
                  << std::setw(12) << (m.known.empty() ? "-" : m.known) << "\n";
      }
    }

    if (!cand_out.empty()) {
      // PRESTO fourierprops binary candidate format (array of structs, no header).
      struct PrestoFourierProps {
        double r;      // Fourier frequency (bins) at start of observation
        float rerr;    // error in r
        double z;      // Fourier frequency derivative (bins) = T^2 * fdot
        float zerr;    // error in z
        double w;      // 2nd Fourier derivative (jerk)
        float werr;    // error in w
        float pow;     // normalized power
        float powerr;  // error in power
        float sig;     // significance (sigma)
        float rawpow;  // raw power
        float phs;
        float phserr;
        float cen;
        float cenerr;
        float pur;
        float purerr;
        float locpow;
      };
      static_assert(sizeof(PrestoFourierProps) == 88,
                    "PRESTO fourierprops struct size mismatch");
      std::ofstream cf(cand_out, std::ios::binary);
      if (!cf) throw std::runtime_error("cannot open candidate file: " + cand_out);
      const double T_obs = static_cast<double>(fft_size) * h.tsamp;
      for (const auto& m : merged) {
        PrestoFourierProps fp{};
        fp.r = m.freq_hz * T_obs;
        fp.rerr = 0.5f;
        // Doppler: fdot = a * f / c  =>  z = T^2 * fdot
        const double fdot = m.acc_mps2 * m.freq_hz / 299792458.0;
        fp.z = fdot * T_obs * T_obs;
        fp.zerr = 1.0f;
        fp.w = 0.0;
        fp.werr = 0.0f;
        fp.pow = m.snr_max;
        fp.powerr = 0.0f;
        fp.sig = m.snr_max;
        fp.rawpow = m.snr_max;
        fp.phs = 0.0f;
        fp.phserr = 0.0f;
        fp.cen = 0.0f;
        fp.cenerr = 0.0f;
        fp.pur = 0.0f;
        fp.purerr = 0.0f;
        fp.locpow = 1.0f;
        cf.write(reinterpret_cast<const char*>(&fp), sizeof(fp));
      }
      std::cout << "Wrote       : " << merged.size()
                << " PRESTO binary candidates to " << cand_out << "\n";
    }

    if (!out_csv.empty()) {
      std::ofstream out(out_csv);
      if (!out) throw std::runtime_error("cannot open output file: " + out_csv);
      out << "dm,dm_err,dm_min,dm_max,acc_mps2,period_s,freq_hz,snr_max,snr_sum,segments,ndm,known\n";
      out << std::setprecision(10);
      for (const auto& m : merged) {
        out << m.dm << "," << m.dm_err << "," << m.dm_min << "," << m.dm_max << ","
            << m.acc_mps2 << "," << m.period_s << "," << m.freq_hz << "," << m.snr_max << ","
            << m.snr_sum << "," << m.segments << "," << m.ndm << "," << m.known << "\n";
      }
      std::cout << "Wrote       : " << merged.size() << " candidates to " << out_csv << "\n";
    }
  } catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << "\n";
    return 1;
  }
  return 0;
}
