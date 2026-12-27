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
      << "  GPU preprocessing + dedispersion diagnostic tool.\n\n"
      << "  DM trials (one required):\n"
      << "    --dm <value>                    single DM trial [pc/cm^3]\n"
      << "    --dm-range <start:end:step>     linear DM trials (inclusive)\n"
      << "  Folding / dumping:\n"
      << "    --fold-period <sec>             fold dedispersed data at this topocentric period\n"
      << "    --bins <N>                      profile bins (default 64)\n"
      << "    --dump-tim <path>               write dedispersed float32 time series\n"
      << "    --dump-dm <value>               DM used for --dump-tim (default first DM trial)\n"
      << "    --profile-out <path>            write best-DM folded profile as CSV\n"
      << "    --top <K>                       show top K DM trials (default 10, 0 = all)\n"
      << "  Preprocessing:\n"
      << "    --zap <list>                    channels to zap, e.g. 0,5,10:20\n"
      << "    --no-normalize                  disable per-channel mean/rms normalization\n"
      << "    --zero-dm                       enable zero-DM subtraction\n"
      << "    --rfi-clean                     enable automatic RFI channel/time-block masking\n"
      << "    --rfi-sigma <S>                 RFI outlier threshold in MAD (default 5.0)\n"
      << "    --mask <rfi_report.json>        apply RFI mask from voidrfi report\n"
      << "    --segment <N>                   samples per GPU segment (default 1048576)\n";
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

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    print_usage(argv[0]);
    return 1;
  }

  std::string path;
  std::vector<double> dms;
  double fold_period = 0.0;
  int bins = 64;
  std::vector<int> zap_list;
  bool normalize = true;
  bool zero_dm = false;
  bool rfi_clean = false;
  double rfi_sigma = 5.0;
  std::string mask_path;
  size_t segment = 1u << 20;
  std::string dump_path;
  bool have_dump_dm = false;
  double dump_dm = 0.0;
  std::string profile_out;
  int top_k = 10;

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
    } else if (arg == "--fold-period" || arg == "--period") {
      fold_period = std::atof(need(arg.c_str()).c_str());
    } else if (arg == "--bins") {
      bins = std::atoi(need("--bins").c_str());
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
    } else if (arg == "--segment") {
      segment = static_cast<size_t>(std::strtoull(need("--segment").c_str(), nullptr, 10));
    } else if (arg == "--dump-tim") {
      dump_path = need("--dump-tim");
    } else if (arg == "--dump-dm") {
      dump_dm = std::atof(need("--dump-dm").c_str());
      have_dump_dm = true;
    } else if (arg == "--profile-out") {
      profile_out = need("--profile-out");
    } else if (arg == "--top") {
      top_k = std::atoi(need("--top").c_str());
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
  if (bins <= 0) {
    std::cerr << "Error: --bins must be > 0\n";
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
    const bool do_fold = fold_period > 0.0;
    if (do_fold) proc.set_fold(fold_period, bins);
    const bool do_dump = !dump_path.empty();
    if (do_dump) {
      if (!have_dump_dm) dump_dm = dms.front();
      proc.set_dump_dm(dump_dm);
    }

    const size_t lookahead = proc.lookahead_samples();
    if (segment < lookahead + 2) segment = lookahead + 2;
    const size_t cap = segment + lookahead;

    std::cout << "File        : " << path << "\n";
    std::cout << "Channels    : " << nchan << ", tsamp = " << std::setprecision(9) << h.tsamp
              << " s, band " << h.fch_bottom << "-" << h.fch_top << " MHz\n";
    std::cout << "DM trials   : " << dms.size() << " (" << std::setprecision(4) << dms.front()
              << " .. " << dms.back() << ")\n";
    std::cout << "Lookahead   : " << lookahead << " samples ("
              << lookahead * h.tsamp * 1e3 << " ms)\n";
    std::cout << "Segment     : " << segment << " valid samples (" << cap << " with lookahead)\n";
    if (do_fold) {
      std::cout << "Folding     : period = " << std::setprecision(9) << fold_period
                << " s, bins = " << bins << "\n";
    }
    if (do_dump) std::cout << "Dump DM     : " << dump_dm << " -> " << dump_path << "\n";
    std::cout << std::flush;

    const vl::PreprocessOptions opts = [&] {
      vl::PreprocessOptions o;
      o.zap_channels = zap_list;
      o.normalize = normalize;
      o.zero_dm = zero_dm;
      o.rfi_clean = rfi_clean;
      o.rfi_sigma = rfi_sigma;
      return o;
    }();

    std::vector<float> buf(cap * static_cast<size_t>(nchan));
    size_t fill = reader->read(buf.data(), cap);
    uint64_t global = 0;
    int segments_done = 0;
    const auto t_begin = std::chrono::steady_clock::now();

    while (fill > lookahead) {
      const size_t out_len = std::min(segment, fill - lookahead);
      const size_t produced = proc.process_segment(buf.data(), out_len + lookahead, global, opts);
      if (produced == 0) break;
      global += produced;
      ++segments_done;
      const size_t remain = fill - produced;
      if (remain > 0) {
        std::memmove(buf.data(), buf.data() + produced * static_cast<size_t>(nchan),
                     remain * static_cast<size_t>(nchan) * sizeof(float));
      }
      fill = remain + reader->read(buf.data() + remain * static_cast<size_t>(nchan),
                                   cap - remain);
    }

    const auto t_end = std::chrono::steady_clock::now();
    const double elapsed = std::chrono::duration<double>(t_end - t_begin).count();

    // Channel mask summary from the last segment
    {
      const auto mask = proc.last_channel_mask();
      size_t zapped = 0;
      for (auto m : mask) {
        if (!m) ++zapped;
      }
      std::cout << "Channel mask: " << (mask.size() - zapped) << " active, " << zapped
                << " zapped\n";
      if (rfi_clean) {
        const auto bm = proc.last_block_mask();
        if (!bm.empty()) {
          size_t masked = 0;
          for (auto v : bm)
            if (!v) ++masked;
          std::cout << "RFI blocks  : " << masked << " / " << bm.size() << " ("
                    << std::fixed << std::setprecision(2)
                    << (100.0 * masked / bm.size()) << "%) time blocks masked\n";
        }
      }
    }
    std::cout << "Processed   : " << global << " samples (" << std::setprecision(6)
              << global * h.tsamp << " s) in " << segments_done << " segment(s), " << elapsed
              << " s wall\n";
    if (elapsed > 0.0) {
      std::cout << "Throughput  : " << (global * h.tsamp / elapsed) << " s of data per s ("
                << (static_cast<double>(global) * nchan * dms.size() / elapsed / 1e9)
                << " G-sample-DM/s)\n";
    }

    if (do_dump) {
      const auto& ts = proc.dumped_timeseries();
      std::ofstream out(dump_path, std::ios::binary);
      if (!out) throw std::runtime_error("cannot open dump file: " + dump_path);
      out.write(reinterpret_cast<const char*>(ts.data()),
                static_cast<std::streamsize>(ts.size() * sizeof(float)));
      std::cout << "Wrote       : " << ts.size() << " float32 dedispersed samples (DM " << dump_dm
                << ") to " << dump_path << "\n";
    }

    if (do_fold) {
      const auto raw_profiles = proc.profiles();
      const size_t ndm = dms.size();
      struct Stat {
        double dm;
        double snr;
        int peak_bin;
        double peak;
        size_t index;
      };
      auto median_of = [](std::vector<double> v) -> double {
        if (v.empty()) return 0.0;
        const size_t n = v.size();
        std::nth_element(v.begin(), v.begin() + static_cast<long>(n / 2), v.end());
        double m = v[n / 2];
        if (n % 2 == 0) {
          std::nth_element(v.begin(), v.begin() + static_cast<long>(n / 2 - 1), v.end());
          m = 0.5 * (m + v[n / 2 - 1]);
        }
        return m;
      };
      std::vector<Stat> stats;
      stats.reserve(ndm);
      for (size_t d = 0; d < ndm; ++d) {
        const float* p = raw_profiles.data() + d * static_cast<size_t>(bins);
        // Robust off-pulse statistics: median + MAD to identify the on-pulse
        // bins, then mean/rms from the remaining off-pulse bins.
        std::vector<double> vals(static_cast<size_t>(bins));
        double peak = -std::numeric_limits<double>::infinity();
        int peak_bin = 0;
        for (int b = 0; b < bins; ++b) {
          vals[static_cast<size_t>(b)] = p[b];
          if (p[b] > peak) {
            peak = p[b];
            peak_bin = b;
          }
        }
        const double med = median_of(vals);
        std::vector<double> devs(static_cast<size_t>(bins));
        for (int b = 0; b < bins; ++b) devs[static_cast<size_t>(b)] = std::fabs(vals[static_cast<size_t>(b)] - med);
        const double mad = 1.4826 * median_of(devs);
        double sum = 0.0, sumsq = 0.0;
        size_t nused = 0;
        for (int b = 0; b < bins; ++b) {
          const double v = vals[static_cast<size_t>(b)];
          if (mad > 0.0 && v > med + 3.0 * mad) continue;  // on-pulse bin(s)
          sum += v;
          sumsq += v * v;
          ++nused;
        }
        if (nused < static_cast<size_t>(bins) / 2) {
          // Fallback: use all bins if the robust cut removed too much.
          sum = sumsq = 0.0;
          nused = static_cast<size_t>(bins);
          for (int b = 0; b < bins; ++b) {
            const double v = vals[static_cast<size_t>(b)];
            sum += v;
            sumsq += v * v;
          }
        }
        const double mean = sum / static_cast<double>(nused);
        double var = sumsq / static_cast<double>(nused) - mean * mean;
        if (!(var > 0.0)) var = 0.0;
        const double std = std::sqrt(var);
        const double snr = std > 0.0 ? (peak - mean) / std : 0.0;
        stats.push_back({dms[d], snr, peak_bin, peak, d});
      }
      std::vector<Stat> sorted = stats;
      std::sort(sorted.begin(), sorted.end(),
                [](const Stat& a, const Stat& b) { return a.snr > b.snr; });

      std::cout << "\nTop DM trials by folded profile S/N (period " << std::setprecision(9)
                << fold_period << " s, " << bins << " bins):\n";
      std::cout << std::setw(14) << "DM" << std::setw(12) << "SNR" << std::setw(12) << "peak_bin"
                << std::setw(16) << "peak\n";
      const size_t show = (top_k <= 0) ? sorted.size()
                                       : std::min<size_t>(static_cast<size_t>(top_k),
                                                          sorted.size());
      std::cout << std::fixed << std::setprecision(3);
      for (size_t i = 0; i < show; ++i) {
        std::cout << std::setw(14) << sorted[i].dm << std::setw(12) << sorted[i].snr
                  << std::setw(12) << sorted[i].peak_bin << std::setw(16) << sorted[i].peak
                  << "\n";
      }
      const Stat& best = sorted.front();
      std::cout << "Best        : DM = " << best.dm << ", S/N = " << best.snr
                << ", peak bin = " << best.peak_bin << "\n";

      if (!profile_out.empty()) {
        std::ofstream out(profile_out);
        if (!out) throw std::runtime_error("cannot open profile output: " + profile_out);
        out << "# dm=" << best.dm << " snr=" << best.snr << " period=" << fold_period
            << " nbins=" << bins << " peak_bin=" << best.peak_bin << "\n";
        out << "bin,value\n";
        const float* p = raw_profiles.data() + best.index * static_cast<size_t>(bins);
        for (int b = 0; b < bins; ++b) out << b << "," << p[b] << "\n";
        std::cout << "Wrote       : best-DM folded profile to " << profile_out << "\n";
      }
    }
  } catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << "\n";
    return 1;
  }
  return 0;
}
