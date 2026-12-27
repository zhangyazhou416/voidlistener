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
#include <sstream>
#include <string>
#include <vector>

#include "voidlistener/core/gpu_processor.hpp"
#include "voidlistener/io/data_source.hpp"

namespace {

void print_usage(const char* prog) {
  std::cout
      << "Usage: " << prog << " <file> [options]\n"
      << "  RFI diagnostics: streams a file through the GPU RFI statistics\n"
      << "  (automatic channel + time-block masking) and exports the per-channel,\n"
      << "  per-time-block RMS / mask matrices as JSON for plotting.\n\n"
      << "  Options:\n"
      << "    --out <prefix>          output prefix (default: rfi_report)\n"
      << "    --rfi-sigma <S>         MAD outlier threshold (default 5.0)\n"
      << "    --zap <list>            extra channels to zap, e.g. 0,5,10:20\n"
      << "    --segment <N>           samples per GPU segment (default 1048576)\n"
      << "    --max-blocks <N>        cap on exported time blocks (default 1500)\n";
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

double median_of(std::vector<double> v) {
  if (v.empty()) return 0.0;
  const size_t n = v.size();
  std::nth_element(v.begin(), v.begin() + static_cast<long>(n / 2), v.end());
  double m = v[n / 2];
  if (n % 2 == 0) {
    std::nth_element(v.begin(), v.begin() + static_cast<long>(n / 2 - 1), v.end());
    m = 0.5 * (m + v[n / 2 - 1]);
  }
  return m;
}

std::string json_escape(const std::string& s) {
  std::string out;
  for (char c : s) {
    if (c == '"' || c == '\\') {
      out.push_back('\\');
      out.push_back(c);
    } else if (c == '\n') {
      out += "\\n";
    } else {
      out.push_back(c);
    }
  }
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    print_usage(argv[0]);
    return 1;
  }

  std::string path;
  std::string out_prefix = "rfi_report";
  double rfi_sigma = 5.0;
  size_t segment = 1u << 20;
  size_t max_blocks = 1500;
  std::vector<int> zap_list;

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
    } else if (arg == "--out") {
      out_prefix = need("--out");
    } else if (arg == "--rfi-sigma") {
      rfi_sigma = std::atof(need("--rfi-sigma").c_str());
    } else if (arg == "--zap") {
      const auto v = parse_int_list(need("--zap"));
      zap_list.insert(zap_list.end(), v.begin(), v.end());
    } else if (arg == "--segment") {
      segment = static_cast<size_t>(std::strtoull(need("--segment").c_str(), nullptr, 10));
    } else if (arg == "--max-blocks") {
      max_blocks = static_cast<size_t>(std::strtoull(need("--max-blocks").c_str(), nullptr, 10));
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

  try {
    auto reader = vl::open_raw_data(path);
    const vl::RawHeader& h = reader->header();
    const int nchan = h.nchan;
    std::vector<double> freqs = h.chan_freqs;
    if (static_cast<int>(freqs.size()) != nchan) {
      freqs.resize(static_cast<size_t>(nchan));
      for (int c = 0; c < nchan; ++c) freqs[static_cast<size_t>(c)] = h.fch1 + c * h.foff;
    }

    vl::GpuProcessor proc(nchan, freqs, h.tsamp);
    proc.set_dm_trials({});
    const size_t lookahead = proc.lookahead_samples();
    if (segment < lookahead + 2) segment = lookahead + 2;
    const size_t cap = segment + lookahead;

    vl::PreprocessOptions opts;
    opts.zap_channels = zap_list;
    opts.normalize = true;
    opts.zero_dm = false;
    opts.rfi_clean = true;
    opts.rfi_sigma = rfi_sigma;

    std::vector<float> buf(cap * static_cast<size_t>(nchan));
    size_t fill = reader->read(buf.data(), cap);
    uint64_t global = 0;
    int seg_count = 0;
    std::vector<double> block_times;
    std::vector<double> rms_matrix;     // [timeblock][nchan]
    std::vector<unsigned char> mask_matrix;  // [timeblock][nchan]
    std::vector<unsigned char> last_chan_mask;
    double block_dur_est = 0.0;
    const auto t_begin = std::chrono::steady_clock::now();

    while (fill > lookahead) {
      const size_t out_len = std::min(segment, fill - lookahead);
      const size_t nsamp_in = out_len + lookahead;
      const size_t produced = proc.process_segment(buf.data(), nsamp_in, global, opts);
      if (produced == 0) break;
      const auto chan_mask = proc.last_channel_mask();
      const auto bmask = proc.last_block_mask();
      const auto brms = proc.last_block_rms();
      if (nchan > 0 && !bmask.empty()) {
        const int nblocks = static_cast<int>(bmask.size() / static_cast<size_t>(nchan));
        const double seg_block = static_cast<double>(nsamp_in) / nblocks * h.tsamp;
        if (block_dur_est <= 0.0) block_dur_est = seg_block;
        for (int b = 0; b < nblocks; ++b) {
          if (block_times.size() >= max_blocks) break;
          block_times.push_back((static_cast<double>(global) + b * (static_cast<double>(nsamp_in) / nblocks)) *
                                h.tsamp);
          for (int c = 0; c < nchan; ++c) {
            const size_t idx = static_cast<size_t>(c) * nblocks + b;
            rms_matrix.push_back(idx < brms.size() ? brms[idx] : 0.0);
            mask_matrix.push_back(bmask[idx]);
          }
        }
      }
      last_chan_mask = chan_mask;
      global += produced;
      ++seg_count;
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
    const size_t ntb = block_times.size();

    // Per-channel and per-time-block summaries.
    std::vector<double> chan_rms_med(static_cast<size_t>(nchan), 0.0);
    std::vector<double> chan_masked_frac(static_cast<size_t>(nchan), 0.0);
    std::vector<unsigned char> chan_zapped(static_cast<size_t>(nchan), 0);
    size_t n_zapped = 0;
    for (int c = 0; c < nchan; ++c) {
      std::vector<double> vals(ntb);
      size_t masked = 0;
      for (size_t b = 0; b < ntb; ++b) {
        vals[b] = rms_matrix[b * static_cast<size_t>(nchan) + static_cast<size_t>(c)];
        if (!mask_matrix[b * static_cast<size_t>(nchan) + static_cast<size_t>(c)]) ++masked;
      }
      chan_rms_med[static_cast<size_t>(c)] = median_of(vals);
      chan_masked_frac[static_cast<size_t>(c)] =
          ntb ? static_cast<double>(masked) / ntb : 0.0;
      const bool z = (c < static_cast<int>(last_chan_mask.size())) &&
                     (last_chan_mask[static_cast<size_t>(c)] == 0);
      chan_zapped[static_cast<size_t>(c)] = z ? 1 : 0;
      if (z) ++n_zapped;
    }
    std::vector<double> time_frac_masked(ntb, 0.0);
    size_t total_masked = 0;
    for (size_t b = 0; b < ntb; ++b) {
      size_t masked = 0;
      for (int c = 0; c < nchan; ++c) {
        if (!mask_matrix[b * static_cast<size_t>(nchan) + static_cast<size_t>(c)]) ++masked;
      }
      time_frac_masked[b] = nchan ? static_cast<double>(masked) / nchan : 0.0;
      total_masked += masked;
    }
    const double masked_frac =
        (ntb * static_cast<size_t>(nchan)) ? static_cast<double>(total_masked) / (ntb * nchan)
                                           : 0.0;

    std::cout << "File        : " << path << "\n";
    std::cout << "Channels    : " << nchan << ", band " << h.fch_bottom << "-" << h.fch_top
              << " MHz\n";
    std::cout << "Processed   : " << global * h.tsamp << " s in " << seg_count
              << " segment(s), " << elapsed << " s wall\n";
    std::cout << "Time blocks : " << ntb << " (~" << block_dur_est << " s each)\n";
    std::cout << "RFI mask    : " << n_zapped << " / " << nchan << " channels zapped, "
              << std::fixed << std::setprecision(2) << 100.0 * masked_frac
              << "% channel-time blocks masked\n";

    const std::string json_path = out_prefix + ".json";
    std::ofstream jf(json_path);
    if (!jf) throw std::runtime_error("cannot open output file: " + json_path);
    jf << std::setprecision(8);
    jf << "{\n";
    jf << "  \"header\": {\n";
    jf << "    \"filename\": \"" << json_escape(h.filename) << "\",\n";
    jf << "    \"source_name\": \"" << json_escape(h.source_name) << "\",\n";
    jf << "    \"telescope\": \"" << json_escape(h.telescope) << "\",\n";
    jf << "    \"mjd\": " << h.tstart_mjd << ",\n";
    jf << "    \"tsamp\": " << h.tsamp << ",\n";
    jf << "    \"duration_s\": " << global * h.tsamp << ",\n";
    jf << "    \"nchan\": " << nchan << ",\n";
    jf << "    \"fch1\": " << h.fch1 << ",\n";
    jf << "    \"foff\": " << h.foff << ",\n";
    jf << "    \"fch_top\": " << h.fch_top << ",\n";
    jf << "    \"fch_bottom\": " << h.fch_bottom << "\n";
    jf << "  },\n";
    jf << "  \"rfi\": {\n";
    jf << "    \"sigma\": " << rfi_sigma << ",\n";
    jf << "    \"n_time_blocks\": " << ntb << ",\n";
    jf << "    \"block_time_s\": " << block_dur_est << ",\n";
    jf << "    \"n_zapped_channels\": " << n_zapped << ",\n";
    jf << "    \"masked_fraction\": " << masked_frac << ",\n";
    jf << "    \"zapped_channels\": [";
    bool first = true;
    for (int c = 0; c < nchan; ++c) {
      if (!chan_zapped[static_cast<size_t>(c)]) continue;
      if (!first) jf << ", ";
      jf << c;
      first = false;
    }
    jf << "]\n  },\n";
    jf << "  \"chan_freqs\": [";
    for (int c = 0; c < nchan; ++c) {
      if (c) jf << ", ";
      jf << freqs[static_cast<size_t>(c)];
    }
    jf << "],\n";
    jf << "  \"chan_rms_median\": [";
    for (int c = 0; c < nchan; ++c) {
      if (c) jf << ", ";
      jf << chan_rms_med[static_cast<size_t>(c)];
    }
    jf << "],\n";
    jf << "  \"chan_masked_fraction\": [";
    for (int c = 0; c < nchan; ++c) {
      if (c) jf << ", ";
      jf << chan_masked_frac[static_cast<size_t>(c)];
    }
    jf << "],\n";
    jf << "  \"chan_zapped\": [";
    for (int c = 0; c < nchan; ++c) {
      if (c) jf << ", ";
      jf << static_cast<int>(chan_zapped[static_cast<size_t>(c)]);
    }
    jf << "],\n";
    jf << "  \"block_times_s\": [";
    for (size_t b = 0; b < ntb; ++b) {
      if (b) jf << ", ";
      jf << block_times[b];
    }
    jf << "],\n";
    jf << "  \"time_masked_fraction\": [";
    for (size_t b = 0; b < ntb; ++b) {
      if (b) jf << ", ";
      jf << time_frac_masked[b];
    }
    jf << "],\n";
    jf << "  \"rms_matrix\": [\n";
    for (size_t b = 0; b < ntb; ++b) {
      jf << "    [";
      for (int c = 0; c < nchan; ++c) {
        if (c) jf << ", ";
        jf << rms_matrix[b * static_cast<size_t>(nchan) + static_cast<size_t>(c)];
      }
      jf << "]" << (b + 1 < ntb ? "," : "") << "\n";
    }
    jf << "  ],\n";
    jf << "  \"mask_matrix\": [\n";
    for (size_t b = 0; b < ntb; ++b) {
      jf << "    [";
      for (int c = 0; c < nchan; ++c) {
        if (c) jf << ", ";
        jf << static_cast<int>(mask_matrix[b * static_cast<size_t>(nchan) + static_cast<size_t>(c)]);
      }
      jf << "]" << (b + 1 < ntb ? "," : "") << "\n";
    }
    jf << "  ]\n";
    jf << "}\n";
    jf.close();
    std::cout << "Wrote       : " << json_path << "\n";
    std::cout << "Plot with   : python3 scripts/plot_rfi.py " << json_path << " " << out_prefix
              << ".png\n";
  } catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << "\n";
    return 1;
  }
  return 0;
}
