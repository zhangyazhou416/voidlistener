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
#include <sstream>
#include <string>
#include <vector>

#include "voidlistener/core/gpu_processor.hpp"
#include "voidlistener/core/rfi_mask.hpp"
#include "voidlistener/io/data_source.hpp"

namespace {

void print_usage(const char* prog) {
  std::cout
      << "Usage: " << prog << " <file> [options]\n"
      << "  GPU single-pulse search: per-DM dedispersion + multi-width boxcar\n"
      << "  matched filter + DM/time event clustering.\n\n"
      << "  DM trials (one required):\n"
      << "    --dm <value>                    single DM trial [pc/cm^3]\n"
      << "    --dm-range <start:end:step>     linear DM trials (inclusive)\n"
      << "  Search:\n"
      << "    --min-snr <S>                   event threshold (default 6.0)\n"
      << "    --max-width <W>                 max boxcar width in samples (default 32; widths 1,2,4,...)\n"
      << "    --top-events <K>                events kept per DM per segment (default 5)\n"
      << "    --time-tol <sec>                event clustering/masking window (default 0.02)\n"
      << "    --min-dms <N>                   min DM trials per clustered event (default 1)\n"
      << "    --out <file.csv>                write clustered events as CSV\n"
      << "    --top <K>                       show top K events (default 20)\n"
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

struct ClusteredEvent {
  double time_s = 0.0;
  double dm = 0.0;
  double dm_min = 0.0;
  double dm_max = 0.0;
  float snr = 0.0f;
  int width = 1;
  int ndm = 1;
};

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    print_usage(argv[0]);
    return 1;
  }

  std::string path;
  std::vector<double> dms;
  double min_snr = 6.0;
  int max_width = 32;
  int top_events = 5;
  double time_tol = 0.02;
  int min_dms = 1;
  std::string out_csv;
  int top_show = 20;
  size_t segment = 1u << 20;
  std::vector<int> zap_list;
  bool normalize = true;
  bool zero_dm = false;
  bool rfi_clean = false;
  double rfi_sigma = 5.0;
  std::string mask_path;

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
    } else if (arg == "--min-snr") {
      min_snr = std::atof(need("--min-snr").c_str());
    } else if (arg == "--max-width") {
      max_width = std::atoi(need("--max-width").c_str());
    } else if (arg == "--top-events") {
      top_events = std::atoi(need("--top-events").c_str());
    } else if (arg == "--time-tol") {
      time_tol = std::atof(need("--time-tol").c_str());
    } else if (arg == "--min-dms") {
      min_dms = std::atoi(need("--min-dms").c_str());
    } else if (arg == "--out") {
      out_csv = need("--out");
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
    } else if (arg == "--segment") {
      segment = static_cast<size_t>(std::strtoull(need("--segment").c_str(), nullptr, 10));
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
  if (max_width < 1 || top_events < 1) {
    std::cerr << "Error: --max-width and --top-events must be >= 1\n";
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
    const size_t lookahead = proc.lookahead_samples();
    if (segment < lookahead + 2) segment = lookahead + 2;
    const size_t cap = segment + lookahead;

    vl::PreprocessOptions opts;
    opts.zap_channels = zap_list;
    opts.normalize = normalize;
    opts.zero_dm = zero_dm;
    opts.rfi_clean = rfi_clean;
    opts.rfi_sigma = rfi_sigma;

    vl::SinglePulseOptions sp;
    sp.min_snr = min_snr;
    sp.max_width = max_width;
    sp.top_events = top_events;
    sp.time_tol_s = time_tol;

    std::cout << "File        : " << path << "\n";
    std::cout << "Channels    : " << nchan << ", tsamp = " << std::setprecision(9) << h.tsamp
              << " s, band " << h.fch_bottom << "-" << h.fch_top << " MHz\n";
    std::cout << "DM trials   : " << dms.size() << " (" << std::setprecision(4) << dms.front()
              << " .. " << dms.back() << ")\n";
    std::cout << "SPS         : min S/N = " << min_snr << ", widths 1.." << max_width
              << " (x2), top events = " << top_events << ", time tol = " << time_tol
              << " s\n";
    std::cout << std::flush;

    std::vector<float> buf(cap * static_cast<size_t>(nchan));
    size_t fill = reader->read(buf.data(), cap);
    uint64_t global = 0;
    int seg_index = 0;
    std::vector<vl::SinglePulseEvent> events;
    const auto t_begin = std::chrono::steady_clock::now();
    while (fill > lookahead) {
      const size_t out_len = std::min(segment, fill - lookahead);
      auto evs = proc.single_pulse_segment(buf.data(), out_len + lookahead, global, opts, sp,
                                           seg_index);
      events.insert(events.end(), evs.begin(), evs.end());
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
              << " s wall\n";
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
    std::cout << "Events      : " << events.size() << " raw single-pulse peaks above S/N "
              << min_snr << "\n";

    // Cluster events in DM/time: same pulse seen across adjacent DM trials and
    // boxcar widths. Greedy clustering on S/N-sorted events.
    std::sort(events.begin(), events.end(),
              [](const vl::SinglePulseEvent& a, const vl::SinglePulseEvent& b) {
                return a.snr > b.snr;
              });
    double dm_step = 0.0;
    {
      std::vector<double> sd = dms;
      std::sort(sd.begin(), sd.end());
      double best = 1e30;
      for (size_t i = 1; i < sd.size(); ++i) {
        const double diff = sd[i] - sd[i - 1];
        if (diff > 1e-9 && diff < best) best = diff;
      }
      dm_step = (best < 1e29) ? best : 0.0;
    }
    std::vector<ClusteredEvent> clusters;
    for (const auto& e : events) {
      bool found = false;
      for (auto& c : clusters) {
        const double dm_tol = std::max(3.0 * dm_step, 0.15 * c.dm);
        if (std::fabs(e.time_s - c.time_s) <= time_tol &&
            e.dm >= c.dm_min - dm_tol && e.dm <= c.dm_max + dm_tol) {
          if (e.snr > c.snr) {
            c.snr = e.snr;
            c.time_s = e.time_s;
            c.dm = e.dm;
            c.width = e.width;
          }
          c.dm_min = std::min(c.dm_min, e.dm);
          c.dm_max = std::max(c.dm_max, e.dm);
          ++c.ndm;
          found = true;
          break;
        }
      }
      if (!found) {
        ClusteredEvent c;
        c.time_s = e.time_s;
        c.dm = e.dm;
        c.dm_min = e.dm;
        c.dm_max = e.dm;
        c.snr = e.snr;
        c.width = e.width;
        c.ndm = 1;
        clusters.push_back(c);
      }
    }
    clusters.erase(std::remove_if(clusters.begin(), clusters.end(),
                                  [&](const ClusteredEvent& c) { return c.ndm < min_dms; }),
                   clusters.end());
    std::sort(clusters.begin(), clusters.end(),
              [](const ClusteredEvent& a, const ClusteredEvent& b) { return a.snr > b.snr; });

    std::cout << "Clustered   : " << clusters.size() << " event(s) (min DMs = " << min_dms
              << ")\n";
    const size_t show = top_show <= 0
                            ? clusters.size()
                            : std::min<size_t>(static_cast<size_t>(top_show), clusters.size());
    if (show > 0) {
      std::cout << "\nTop single-pulse events (sorted by S/N):\n";
      std::cout << std::setw(6) << "#" << std::setw(16) << "time(s)" << std::setw(12) << "DM"
                << std::setw(10) << "SNR" << std::setw(8) << "width" << std::setw(7)
                << "nDM\n";
      std::cout << std::fixed;
      for (size_t i = 0; i < show; ++i) {
        const auto& c = clusters[i];
        std::cout << std::setw(6) << (i + 1) << std::setw(16) << std::setprecision(6)
                  << c.time_s << std::setw(12) << std::setprecision(4) << c.dm << std::setw(10)
                  << std::setprecision(2) << c.snr << std::setw(8) << c.width << std::setw(7)
                  << c.ndm << "\n";
      }
    }
    if (!out_csv.empty()) {
      std::ofstream out(out_csv);
      if (!out) throw std::runtime_error("cannot open output file: " + out_csv);
      out << "time_s,dm,snr,width_samples,ndm\n";
      out << std::setprecision(10);
      for (const auto& c : clusters) {
        out << c.time_s << "," << c.dm << "," << c.snr << "," << c.width << "," << c.ndm
            << "\n";
      }
      std::cout << "Wrote       : " << clusters.size() << " events to " << out_csv << "\n";
    }
  } catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << "\n";
    return 1;
  }
  return 0;
}
