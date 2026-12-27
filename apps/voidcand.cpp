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

#include "voidlistener/core/barycentric.hpp"
#include "voidlistener/core/gpu_processor.hpp"
#include "voidlistener/core/rfi_mask.hpp"
#include "voidlistener/io/data_source.hpp"

namespace {

void print_usage(const char* prog) {
  std::cout
      << "Usage: " << prog << " <file> --dm <dm> --period <s> [options]\n"
      << "  Fold a candidate and export diagnostic data (JSON) for plotting.\n\n"
      << "  Required:\n"
      << "    --dm <value>            candidate DM [pc/cm^3]\n"
      << "    --period <sec>          candidate topocentric period [s]\n"
      << "  Options:\n"
      << "    --bins <N>              phase bins (default 64)\n"
      << "    --subints <N>           number of time sub-integrations (default 32)\n"
      << "    --dm-range <a:b:s>      DM grid for the DM-SNR curve (default auto)\n"
      << "    --no-pd-search          skip local Period/P-dot fold grid (right-side panels)\n"
      << "    --out <prefix>          output prefix (default: candidate)\n"
      << "    --segment <N>           samples per GPU segment (default 1048576)\n"
      << "    --zap <list>            channels to zap, e.g. 0,5,10:20\n"
      << "    --no-normalize          disable per-channel mean/rms normalization\n"
      << "    --zero-dm               enable zero-DM subtraction\n"
      << "    --rfi-clean             enable automatic RFI channel/time-block masking\n"
      << "    --rfi-sigma <S>         RFI outlier threshold in MAD (default 5.0)\n"
      << "    --mask <rfi_report.json>        apply RFI mask from voidrfi report\n"
      << "  Barycentric folding (approximate Roemer delay):\n"
      << "    --bary                  fold using barycentric arrival times\n"
      << "    --ra <deg> --dec <deg>  source coordinates (default: file header)\n"
      << "    --site-lat <deg> --site-lon <deg> [--site-height <m>]  site override\n";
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

bool parse_range(const std::string& spec, std::vector<double>& out) {
  const size_t c1 = spec.find(':');
  if (c1 == std::string::npos) return false;
  const size_t c2 = spec.find(':', c1 + 1);
  if (c2 == std::string::npos) return false;
  const double start = std::atof(spec.substr(0, c1).c_str());
  const double end = std::atof(spec.substr(c1 + 1, c2 - c1 - 1).c_str());
  const double step = std::atof(spec.substr(c2 + 1).c_str());
  if (!(step > 0.0) || end < start) return false;
  out.clear();
  const size_t n = static_cast<size_t>(std::floor((end - start) / step + 1e-9)) + 1;
  for (size_t i = 0; i < n; ++i) out.push_back(start + static_cast<double>(i) * step);
  return true;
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

// Robust off-pulse S/N of a folded profile.
struct ProfileStats {
  double snr = 0.0;
  double peak = 0.0;
  double median = 0.0;
  double rms_off = 0.0;
  int peak_bin = 0;
  int width_bins = 0;
};

ProfileStats profile_stats(const double* p, int bins) {
  ProfileStats out;
  if (bins <= 0) return out;
  std::vector<double> vals(p, p + bins);
  out.peak = vals[0];
  out.peak_bin = 0;
  for (int b = 0; b < bins; ++b) {
    if (vals[static_cast<size_t>(b)] > out.peak) {
      out.peak = vals[static_cast<size_t>(b)];
      out.peak_bin = b;
    }
  }
  out.median = median_of(vals);
  std::vector<double> devs(static_cast<size_t>(bins));
  for (int b = 0; b < bins; ++b) devs[static_cast<size_t>(b)] = std::fabs(vals[static_cast<size_t>(b)] - out.median);
  const double mad = 1.4826 * median_of(devs);
  double sum = 0.0, sumsq = 0.0;
  size_t nused = 0;
  int width = 0;
  for (int b = 0; b < bins; ++b) {
    const double v = vals[static_cast<size_t>(b)];
    const bool on_pulse = mad > 0.0 && v > out.median + 3.0 * mad;
    if (on_pulse) ++width;
    if (on_pulse) continue;
    sum += v;
    sumsq += v * v;
    ++nused;
  }
  if (nused < static_cast<size_t>(bins) / 2) {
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
  out.rms_off = std::sqrt(var);
  out.snr = out.rms_off > 0.0 ? (out.peak - mean) / out.rms_off : 0.0;
  out.width_bins = width;
  return out;
}

// PRESTO-style reduced chi-square of a folded profile (profile bins are sums):
//   prof_var = data_var * nsamp / bins   (variance of one folded bin sum)
//   redchi   = sum_b (p_b - prof_avg)^2 / (prof_var * (bins - 1))
double presto_redchi(const double* p, int bins, double data_var, size_t nsamp) {
  if (bins <= 1 || !(data_var > 0.0) || nsamp == 0) return 0.0;
  double avg = 0.0;
  for (int b = 0; b < bins; ++b) avg += p[b];
  avg /= bins;
  double chi = 0.0;
  for (int b = 0; b < bins; ++b) {
    const double d = p[b] - avg;
    chi += d * d;
  }
  const double prof_var =
      data_var * static_cast<double>(nsamp) / static_cast<double>(bins);
  return chi / (prof_var * static_cast<double>(bins - 1));
}

// log P(chi2_dof > chi), robust in the far tail (for PRESTO-style Prob(Noise)).
double log_chi2_sf(double chi, double dof) {
  constexpr double kPi = 3.14159265358979323846;
  if (!(chi > 0.0) || !(dof > 0.0)) return 0.0;
  const double a = 0.5 * dof;
  const double x = 0.5 * chi;
  if (x < a + 10.0) {
    const double z = (std::pow(chi / dof, 1.0 / 3.0) - (1.0 - 2.0 / (9.0 * dof))) /
                     std::sqrt(2.0 / (9.0 * dof));
    const double p = 0.5 * std::erfc(z / std::sqrt(2.0));
    return p > 0.0 ? std::log(p) : -1e300;
  }
  double term = 1.0, series = 1.0;
  for (int k = 1; k < 40; ++k) {
    term *= (a - k) / x;
    series += term;
    if (std::fabs(term) < 1e-13 * std::fabs(series)) break;
  }
  if (series <= 0.0) series = 1.0 + (a - 1.0) / x;
  if (series <= 0.0) series = 1.0;
  (void)kPi;
  return (a - 1.0) * std::log(x) - x - std::lgamma(a) + std::log(series);
}

double sigma_from_logp(double logp) {
  constexpr double kPi = 3.14159265358979323846;
  double sigma = std::sqrt(std::max(0.0, -2.0 * logp));
  for (int i = 0; i < 8; ++i) {
    const double denom =
        logp + std::log(std::max(sigma, 1e-12)) + 0.5 * std::log(kPi / 2.0);
    if (denom >= 0.0) break;
    const double ns = std::sqrt(-2.0 * denom);
    if (std::fabs(ns - sigma) < 1e-6 * std::max(1.0, sigma)) {
      sigma = ns;
      break;
    }
    sigma = ns;
  }
  return sigma;
}

// Parabolic fit of the reduced-chi2 PEAK around grid index i0 (PRESTO's reduced
// chi-square is a detection statistic: larger = better profile).  Returns the
// offset of the maximum and the 1-sigma error where chi2 drops by 1, scaled by
// grid @step.
void parabolic_fit_peak(const std::vector<double>& chi, int i0, double step,
                        double& best_offset, double& err) {
  best_offset = 0.0;
  err = step;
  if (i0 <= 0 || i0 + 1 >= static_cast<int>(chi.size())) return;
  const double c0 = chi[static_cast<size_t>(i0 - 1)];
  const double c1 = chi[static_cast<size_t>(i0)];
  const double c2 = chi[static_cast<size_t>(i0 + 1)];
  const double d2 = c0 - 2.0 * c1 + c2;
  if (!(d2 < 0.0)) return;
  const double off_steps = 0.5 * (c0 - c2) / d2;
  best_offset = off_steps * step;
  err = std::sqrt(2.0 / (-d2)) * step;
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
  double cand_dm = -1.0;
  double period = 0.0;
  int bins = 64;
  int subints = 32;
  std::string dm_range_spec;
  bool pd_search = true;
  std::string out_prefix = "candidate";
  size_t segment = 1u << 20;
  std::vector<int> zap_list;
  bool normalize = true;
  bool zero_dm = false;
  bool rfi_clean = false;
  double rfi_sigma = 5.0;
  std::string mask_path;
  bool use_bary = false;
  bool have_ra = false, have_dec = false;
  double ra_cli = 0.0, dec_cli = 0.0;
  bool have_site = false;
  double site_lat = 0.0, site_lon = 0.0, site_height = 0.0;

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
      cand_dm = std::atof(need("--dm").c_str());
    } else if (arg == "--period") {
      period = std::atof(need("--period").c_str());
    } else if (arg == "--bins") {
      bins = std::atoi(need("--bins").c_str());
    } else if (arg == "--subints") {
      subints = std::atoi(need("--subints").c_str());
    } else if (arg == "--dm-range") {
      dm_range_spec = need("--dm-range");
    } else if (arg == "--no-pd-search") {
      pd_search = false;
    } else if (arg == "--out") {
      out_prefix = need("--out");
    } else if (arg == "--segment") {
      segment = static_cast<size_t>(std::strtoull(need("--segment").c_str(), nullptr, 10));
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
    } else if (arg == "--bary") {
      use_bary = true;
    } else if (arg == "--ra") {
      ra_cli = std::atof(need("--ra").c_str());
      have_ra = true;
    } else if (arg == "--dec") {
      dec_cli = std::atof(need("--dec").c_str());
      have_dec = true;
    } else if (arg == "--site-lat") {
      site_lat = std::atof(need("--site-lat").c_str());
      have_site = true;
    } else if (arg == "--site-lon") {
      site_lon = std::atof(need("--site-lon").c_str());
      have_site = true;
    } else if (arg == "--site-height") {
      site_height = std::atof(need("--site-height").c_str());
    } else if (!arg.empty() && arg[0] != '-') {
      path = arg;
    } else {
      std::cerr << "Unknown option: " << arg << "\n";
      print_usage(argv[0]);
      return 1;
    }
  }

  if (path.empty() || cand_dm < 0.0 || !(period > 0.0)) {
    std::cerr << "Error: <file>, --dm and --period are required\n";
    print_usage(argv[0]);
    return 1;
  }
  if (bins <= 0 || subints <= 0) {
    std::cerr << "Error: --bins and --subints must be > 0\n";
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

    // DM grid for the DM-SNR curve (always includes the candidate DM).
    std::vector<double> dm_scan;
    if (!dm_range_spec.empty()) {
      if (!parse_range(dm_range_spec, dm_scan)) {
        std::cerr << "Invalid --dm-range (expected start:end:step)\n";
        return 1;
      }
    } else {
      const double half = std::max(1.0, 0.3 * cand_dm);
      const double start = std::max(0.0, cand_dm - half);
      const double end = cand_dm + half;
      const double step = (end - start) / 10.0;
      for (int i = 0; i <= 10; ++i) dm_scan.push_back(start + i * step);
    }
    dm_scan.push_back(cand_dm);
    std::sort(dm_scan.begin(), dm_scan.end());
    dm_scan.erase(std::unique(dm_scan.begin(), dm_scan.end(),
                              [](double a, double b) { return std::fabs(a - b) < 1e-9; }),
                  dm_scan.end());
    size_t cand_index = 0;
    for (size_t i = 0; i < dm_scan.size(); ++i) {
      if (std::fabs(dm_scan[i] - cand_dm) < 1e-9) {
        cand_index = i;
        break;
      }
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
    proc.set_dm_trials(dm_scan);
    proc.set_fold(period, bins);
    proc.set_dump_dm(cand_dm);
    proc.set_channel_fold(cand_dm, period, bins);

    const size_t lookahead = proc.lookahead_samples();
    if (segment < lookahead + 2) segment = lookahead + 2;
    const size_t cap = segment + lookahead;

    vl::PreprocessOptions opts;
    opts.zap_channels = zap_list;
    opts.normalize = normalize;
    opts.zero_dm = zero_dm;
    opts.rfi_clean = rfi_clean;
    opts.rfi_sigma = rfi_sigma;

    // Barycentric correction setup (source coordinates + observatory site).
    bool bary_active = false;
    double bary_ra = 0.0, bary_dec = 0.0;
    vl::ObservatorySite bary_site;
    std::string bary_site_name = "geocenter";
    double delay_start = 0.0, delay_end = 0.0, p_bary = period, epoch_bary = 0.0;
    double bary_factor = 1.0;
    if (use_bary) {
      bary_ra = have_ra ? ra_cli : h.ra_deg;
      bary_dec = have_dec ? dec_cli : h.dec_deg;
      const bool have_coords = (have_ra && have_dec) || (h.ra_deg != 0.0 || h.dec_deg != 0.0);
      if (!have_coords) {
        std::cerr << "Warning: --bary requested but no source coordinates (header or --ra/--dec);"
                  << " continuing without barycentric correction\n";
      } else {
        bary_active = true;
        bary_site = vl::lookup_site(h.telescope);
        if (have_site) {
          bary_site.lat_deg = site_lat;
          bary_site.lon_deg = site_lon;
          bary_site.height_m = site_height;
          bary_site.valid = true;
          bary_site_name = "user";
        } else if (bary_site.valid) {
          bary_site_name = h.telescope;
        }
      }
    }

    std::cout << "File        : " << path << "\n";
    std::cout << "Candidate   : DM = " << cand_dm << ", period = " << std::setprecision(9)
              << period << " s, freq = " << (1.0 / period) << " Hz\n";
    std::cout << "Folding     : " << bins << " bins, " << subints << " subints, DM grid "
              << dm_scan.size() << " points\n";


    std::vector<float> buf(cap * static_cast<size_t>(nchan));
    size_t fill = reader->read(buf.data(), cap);
    uint64_t global = 0;
    int seg_count = 0;
    const auto t_begin = std::chrono::steady_clock::now();
    while (fill > lookahead) {
      const size_t out_len = std::min(segment, fill - lookahead);
      const size_t produced = proc.process_segment(buf.data(), out_len + lookahead, global, opts);
      if (produced == 0) break;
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

    // Fold the dumped dedispersed series into sub-integrations + profile and
    // collect PRESTO-style folding statistics.
    const auto& ts = proc.dumped_timeseries();
    const size_t nsamp = ts.size();
    const int nsub = static_cast<int>(std::min<size_t>(static_cast<size_t>(subints),
                                                       std::max<size_t>(1, nsamp / 10)));

    // Quick data statistics (needed for the chi2 curves and P/Pdot fit).
    double dsum_pre = 0.0, dsumsq_pre = 0.0;
    for (size_t i = 0; i < nsamp; ++i) {
      const double v = ts[i];
      dsum_pre += v;
      dsumsq_pre += v * v;
    }
    const double data_var_pre =
        nsamp > 1 ? std::max(0.0, (dsumsq_pre - dsum_pre * dsum_pre / static_cast<double>(nsamp)) /
                                      static_cast<double>(nsamp - 1))
                  : 0.0;

    // Local Period / P-dot fold grid around the candidate (for the PRESTO
    // right-hand panels and best-fit P/Pdot + chi2 errors).
    const int nper = 21;
    const int npdot = 11;
    std::vector<double> period_ms_grid;  // offsets from candidate period [ms]
    std::vector<double> pdot_grid;
    std::vector<double> period_chi, pdot_chi, ppdot_chi;
    double p_fit = period;
    double p_fit_err = 0.0;
    double pdot_fit = 0.0;
    double pdot_fit_err = 0.0;
    if (pd_search && nsamp > 1) {
      const double T = static_cast<double>(nsamp) * h.tsamp;
      const double P = period;
      const double dp_half = 5.0 * (P * P) / (T * bins);
      const double pdot_half = 10.0 * (P * P) / (T * T * bins);
      std::vector<double> periods(static_cast<size_t>(nper));
      pdot_grid.resize(static_cast<size_t>(npdot));
      period_ms_grid.resize(static_cast<size_t>(nper));
      for (int i = 0; i < nper; ++i) {
        const double off = -dp_half + (2.0 * dp_half) * i / (nper - 1);
        periods[static_cast<size_t>(i)] = P + off;
        period_ms_grid[static_cast<size_t>(i)] = off * 1000.0;
      }
      for (int j = 0; j < npdot; ++j) {
        pdot_grid[static_cast<size_t>(j)] = -pdot_half + (2.0 * pdot_half) * j / (npdot - 1);
      }
      ppdot_chi = proc.fold_grid_redchi(periods, pdot_grid, bins, data_var_pre);
      const int ip0 = nper / 2;
      const int ipd0 = npdot / 2;
      period_chi.resize(static_cast<size_t>(nper));
      for (int i = 0; i < nper; ++i) {
        period_chi[static_cast<size_t>(i)] = ppdot_chi[static_cast<size_t>(ipd0 * nper + i)];
      }
      pdot_chi.resize(static_cast<size_t>(npdot));
      for (int j = 0; j < npdot; ++j) {
        pdot_chi[static_cast<size_t>(j)] = ppdot_chi[static_cast<size_t>(j * nper + ip0)];
      }

      // Best-fit period and Pdot = peak of reduced chi2 (detection statistic).
      const double dof = static_cast<double>(std::max(1, bins - 1));
      int ipmin = 0, jdmin = 0;
      for (int i = 1; i < nper; ++i) {
        if (period_chi[static_cast<size_t>(i)] > period_chi[static_cast<size_t>(ipmin)]) ipmin = i;
      }
      for (int j = 1; j < npdot; ++j) {
        if (pdot_chi[static_cast<size_t>(j)] > pdot_chi[static_cast<size_t>(jdmin)]) jdmin = j;
      }
      std::vector<double> pchi2(static_cast<size_t>(nper)), pdchi2(static_cast<size_t>(npdot));
      for (int i = 0; i < nper; ++i) pchi2[static_cast<size_t>(i)] = period_chi[static_cast<size_t>(i)] * dof;
      for (int j = 0; j < npdot; ++j) pdchi2[static_cast<size_t>(j)] = pdot_chi[static_cast<size_t>(j)] * dof;
      const double dp_step_ms = (nper > 1) ? (period_ms_grid.back() - period_ms_grid.front()) / (nper - 1) : 0.0;
      const double dpdot_step = (npdot > 1) ? (pdot_grid.back() - pdot_grid.front()) / (npdot - 1) : 0.0;
      double p_off = 0.0, p_err = 0.0, pd_off = 0.0, pd_err = 0.0;
      parabolic_fit_peak(pchi2, ipmin, dp_step_ms, p_off, p_err);
      parabolic_fit_peak(pdchi2, jdmin, dpdot_step, pd_off, pd_err);
      p_fit = P + (period_ms_grid[static_cast<size_t>(ipmin)] + p_off) / 1000.0;
      p_fit_err = p_err / 1000.0;
      pdot_fit = pdot_grid[static_cast<size_t>(jdmin)] + pd_off;
      pdot_fit_err = pd_err;
    }
    if (bary_active) {
      const double dur_s = static_cast<double>(nsamp) * h.tsamp;
      delay_start = vl::barycentric_delay_seconds(h.tstart_mjd, bary_ra, bary_dec, bary_site);
      delay_end = vl::barycentric_delay_seconds(h.tstart_mjd + dur_s / 86400.0, bary_ra,
                                                bary_dec, bary_site);
      const double factor = 1.0 + (delay_end - delay_start) / std::max(dur_s, 1e-9);
      bary_factor = factor;
      p_bary = p_fit * factor;
      epoch_bary = h.tstart_mjd + delay_start / 86400.0;
    }
    std::vector<double> delay_grid;
    size_t delay_step = 1;
    if (bary_active) {
      delay_step = std::max<size_t>(1, nsamp / 4096);
      const size_t ngrid = nsamp / delay_step + 2;
      delay_grid.resize(ngrid);
      for (size_t g = 0; g < ngrid; ++g) {
        const double tt = static_cast<double>(g * delay_step) * h.tsamp;
        delay_grid[g] = vl::barycentric_delay_seconds(h.tstart_mjd + tt / 86400.0, bary_ra,
                                                      bary_dec, bary_site);
      }
    }
    struct FoldOutput {
      std::vector<double> profile, sub_data, sub_dsum, sub_dsumsq;
      std::vector<size_t> sub_counts;
      double dsum = 0.0, dsumsq = 0.0;
    };
    auto do_fold = [&](double fp_period, double fp_pdot) {
      FoldOutput out;
      out.profile.assign(static_cast<size_t>(bins), 0.0);
      out.sub_data.assign(static_cast<size_t>(nsub) * bins, 0.0);
      out.sub_counts.assign(static_cast<size_t>(nsub), 0);
      out.sub_dsum.assign(static_cast<size_t>(nsub), 0.0);
      out.sub_dsumsq.assign(static_cast<size_t>(nsub), 0.0);
      const double f0 = 1.0 / fp_period;
      const double fdot = -fp_pdot / (fp_period * fp_period);
      for (size_t i = 0; i < nsamp; ++i) {
        double t = static_cast<double>(i) * h.tsamp;
        if (bary_active) {
          const size_t g = i / delay_step;
          const double frac = static_cast<double>(i - g * delay_step) /
                              static_cast<double>(delay_step);
          const size_t g1 = std::min(g + 1, delay_grid.size() - 1);
          t += delay_grid[g] * (1.0 - frac) + delay_grid[g1] * frac;
        }
        const double cycles = f0 * t + 0.5 * fdot * t * t;
        double ph = cycles - std::floor(cycles);
        int bin = static_cast<int>(ph * bins);
        if (bin < 0) bin = 0;
        if (bin >= bins) bin = bins - 1;
        const int si = static_cast<int>((static_cast<double>(i) * nsub) /
                                        static_cast<double>(nsamp));
        const int s = std::min(nsub - 1, std::max(0, si));
        const double v = ts[i];
        out.profile[static_cast<size_t>(bin)] += v;
        out.sub_data[static_cast<size_t>(s) * bins + static_cast<size_t>(bin)] += v;
        out.sub_counts[static_cast<size_t>(s)] += 1;
        out.sub_dsum[static_cast<size_t>(s)] += v;
        out.sub_dsumsq[static_cast<size_t>(s)] += v * v;
        out.dsum += v;
        out.dsumsq += v * v;
      }
      return out;
    };
    const double fold_period_fit = bary_active ? p_bary : p_fit;
    FoldOutput fo = do_fold(fold_period_fit, pdot_fit);
    ProfileStats pst = profile_stats(fo.profile.data(), bins);
    bool fit_rejected = false;
    if (pd_search && (p_fit != period || pdot_fit != 0.0)) {
      FoldOutput fo_in = do_fold(bary_active ? period * bary_factor : period, 0.0);
      const ProfileStats pst_in = profile_stats(fo_in.profile.data(), bins);
      if (pst_in.snr > 1.02f * pst.snr) {
        fo = std::move(fo_in);
        pst = pst_in;
        p_fit = period;
        pdot_fit = 0.0;
        p_fit_err = 0.0;
        pdot_fit_err = 0.0;
        p_bary = period * bary_factor;
        fit_rejected = true;
      }
    }
    std::vector<double> profile = std::move(fo.profile);
    std::vector<double> sub_data = std::move(fo.sub_data);
    std::vector<size_t> sub_counts = std::move(fo.sub_counts);
    std::vector<double> sub_dsum = std::move(fo.sub_dsum);
    std::vector<double> sub_dsumsq = std::move(fo.sub_dsumsq);
    const double dsum = fo.dsum, dsumsq = fo.dsumsq;
    const double data_avg = nsamp ? dsum / static_cast<double>(nsamp) : 0.0;
    const double data_var =
        nsamp > 1 ? std::max(0.0, (dsumsq - dsum * dsum / static_cast<double>(nsamp)) /
                                      static_cast<double>(nsamp - 1))
                  : 0.0;
    double profile_avg = 0.0;
    for (int b = 0; b < bins; ++b) profile_avg += profile[static_cast<size_t>(b)];
    profile_avg /= bins;
    const double profile_std =
        std::sqrt(std::max(data_var * (nsamp ? static_cast<double>(nsamp) / bins : 0.0), 0.0));
    const double profile_redchi = presto_redchi(profile.data(), bins, data_var, nsamp);

    // Per-subint PRESTO-style reduced chi-square, then normalize each subint
    // to its number of samples (mean profile per subint) for plotting.
    std::vector<double> subint_redchi(static_cast<size_t>(nsub), 0.0);
    for (int s = 0; s < nsub; ++s) {
      const size_t n = sub_counts[static_cast<size_t>(s)];
      double var_s = 0.0;
      if (n > 1) {
        const double sum = sub_dsum[static_cast<size_t>(s)];
        var_s = std::max(0.0,
                         (sub_dsumsq[static_cast<size_t>(s)] - sum * sum / static_cast<double>(n)) /
                             static_cast<double>(n - 1));
      }
      subint_redchi[static_cast<size_t>(s)] =
          presto_redchi(sub_data.data() + static_cast<size_t>(s) * bins, bins, var_s, n);
      const double cnt = n > 0 ? static_cast<double>(n) / bins : 1.0;
      for (int b = 0; b < bins; ++b) sub_data[static_cast<size_t>(s) * bins + b] /= cnt;
    }

    // DM-SNR curve and DM-reduced-chi-square curve from GPU-folded profiles.
    const auto dm_profiles = proc.profiles();
    std::vector<double> dm_curve_snr(dm_scan.size(), 0.0);
    std::vector<double> dm_curve_redchi(dm_scan.size(), 0.0);
    for (size_t d = 0; d < dm_scan.size(); ++d) {
      std::vector<double> p(static_cast<size_t>(bins));
      for (int b = 0; b < bins; ++b) {
        p[static_cast<size_t>(b)] =
            dm_profiles[d * static_cast<size_t>(bins) + static_cast<size_t>(b)];
      }
      dm_curve_snr[d] = profile_stats(p.data(), bins).snr;
      dm_curve_redchi[d] = presto_redchi(p.data(), bins, data_var, nsamp);
    }
    const auto chan_prof = proc.channel_profiles();

    const double elapsed = std::chrono::duration<double>(t_end - t_begin).count();
    std::cout << "Processed   : " << nsamp << " samples (" << std::setprecision(6)
              << nsamp * h.tsamp << " s) in " << seg_count << " segment(s), " << elapsed
              << " s wall\n";
    if (bary_active) {
      std::cout << "Barycentric : RA = " << std::setprecision(5) << bary_ra
                << " deg, Dec = " << bary_dec << " deg, site = " << bary_site_name
                << ", P_bary = " << std::setprecision(9) << p_bary * 1000.0 << " ms\n";
    }
    if (fit_rejected) {
      std::cout << "Best fit    : candidate fit rejected (lower folded S/N than input period)"
                << "; using input period\n";
    } else if (pd_search) {
      std::cout << "Best fit    : P = " << std::setprecision(9) << p_fit * 1000.0 << " +/- "
                << std::setprecision(3) << p_fit_err * 1000.0 << " ms, Pdot = "
                << std::scientific << std::setprecision(3) << pdot_fit << " +/- "
                << pdot_fit_err << " s/s\n"
                << std::defaultfloat;
    }
    std::cout << "Folded S/N  : " << std::setprecision(4) << pst.snr << " (peak bin "
              << pst.peak_bin << ", width " << pst.width_bins << " bins)\n";
    std::cout << "DM curve    : " << dm_scan.size() << " points, S/N range "
              << *std::min_element(dm_curve_snr.begin(), dm_curve_snr.end()) << " .. "
              << *std::max_element(dm_curve_snr.begin(), dm_curve_snr.end()) << "\n";

    // ---- JSON export ----
    const std::string json_path = out_prefix + ".json";
    std::ofstream jf(json_path);
    if (!jf) throw std::runtime_error("cannot open output file: " + json_path);
    jf << std::setprecision(9);
    jf << "{\n";
    jf << "  \"header\": {\n";
    jf << "    \"filename\": \"" << json_escape(h.filename) << "\",\n";
    jf << "    \"source_name\": \"" << json_escape(h.source_name) << "\",\n";
    jf << "    \"telescope\": \"" << json_escape(h.telescope) << "\",\n";
    jf << "    \"ra_deg\": " << h.ra_deg << ",\n";
    jf << "    \"dec_deg\": " << h.dec_deg << ",\n";
    jf << "    \"mjd\": " << h.tstart_mjd << ",\n";
    jf << "    \"tsamp\": " << h.tsamp << ",\n";
    jf << "    \"nchan\": " << h.nchan << ",\n";
    jf << "    \"fch1\": " << h.fch1 << ",\n";
    jf << "    \"foff\": " << h.foff << ",\n";
    jf << "    \"fch_top\": " << h.fch_top << ",\n";
    jf << "    \"fch_bottom\": " << h.fch_bottom << ",\n";
    jf << "    \"duration_s\": " << nsamp * h.tsamp << "\n";
    jf << "  },\n";
    jf << "  \"barycentric\": {\n";
    jf << "    \"enabled\": " << (bary_active ? "true" : "false") << ",\n";
    jf << "    \"ra_deg\": " << (bary_active ? bary_ra : h.ra_deg) << ",\n";
    jf << "    \"dec_deg\": " << (bary_active ? bary_dec : h.dec_deg) << ",\n";
    jf << "    \"site\": \"" << json_escape(bary_active ? bary_site_name : "none") << "\",\n";
    jf << "    \"delay_start_s\": " << delay_start << ",\n";
    jf << "    \"delay_end_s\": " << delay_end << ",\n";
    jf << "    \"epoch_bary_mjd\": " << epoch_bary << ",\n";
    jf << "    \"p_topo_s\": " << period << ",\n";
    jf << "    \"p_bary_s\": " << p_bary << "\n";
    jf << "  },\n";
    jf << "  \"candidate\": {\n";
    jf << "    \"dm\": " << cand_dm << ",\n";
    jf << "    \"period_s\": " << period << ",\n";
    jf << "    \"period_fit_s\": " << p_fit << ",\n";
    jf << "    \"period_fit_err_s\": " << p_fit_err << ",\n";
    jf << "    \"pdot_fit\": " << pdot_fit << ",\n";
    jf << "    \"pdot_fit_err\": " << pdot_fit_err << ",\n";
    jf << "    \"freq_hz\": " << 1.0 / period << ",\n";
    jf << "    \"snr\": " << pst.snr << ",\n";
    jf << "    \"peak_bin\": " << pst.peak_bin << ",\n";
    jf << "    \"width_bins\": " << pst.width_bins << ",\n";
    jf << "    \"nbins\": " << bins << ",\n";
    jf << "    \"nsub\": " << nsub << ",\n";
    jf << "    \"subint_time_s\": " << (nsamp * h.tsamp / nsub) << "\n";
    jf << "  },\n";

    jf << "  \"stats\": {\n";
    jf << "    \"data_avg\": " << data_avg << ",\n";
    jf << "    \"data_std\": " << std::sqrt(data_var) << ",\n";
    jf << "    \"profile_avg\": " << profile_avg << ",\n";
    jf << "    \"profile_std\": " << profile_std << ",\n";
    jf << "    \"redchi\": " << profile_redchi << ",\n";
    jf << "    \"dof\": " << (bins - 1) << "\n";
    jf << "  },\n";

    jf << "  \"subint_redchi\": [";
    for (int s = 0; s < nsub; ++s) {
      if (s) jf << ", ";
      jf << subint_redchi[static_cast<size_t>(s)];
    }
    jf << "],\n";

    jf << "  \"profile\": [";
    for (int b = 0; b < bins; ++b) {
      if (b) jf << ", ";
      jf << profile[static_cast<size_t>(b)];
    }
    jf << "],\n";

    jf << "  \"subints\": [\n";
    for (int s = 0; s < nsub; ++s) {
      jf << "    [";
      for (int b = 0; b < bins; ++b) {
        if (b) jf << ", ";
        jf << sub_data[static_cast<size_t>(s) * bins + b];
      }
      jf << "]" << (s + 1 < nsub ? "," : "") << "\n";
    }
    jf << "  ],\n";

    jf << "  \"chan_freqs\": [";
    for (int c = 0; c < nchan; ++c) {
      if (c) jf << ", ";
      jf << freqs[static_cast<size_t>(c)];
    }
    jf << "],\n";

    jf << "  \"freq_profile\": [\n";
    const bool have_chan_prof = chan_prof.size() == static_cast<size_t>(nchan) * bins;
    for (int c = 0; c < nchan; ++c) {
      jf << "    [";
      for (int b = 0; b < bins; ++b) {
        if (b) jf << ", ";
        jf << (have_chan_prof ? chan_prof[static_cast<size_t>(c) * bins + b] : 0.0f);
      }
      jf << "]" << (c + 1 < nchan ? "," : "") << "\n";
    }
    jf << "  ],\n";

    if (!ppdot_chi.empty()) {
      jf << "  \"period_scan\": {\n";
      jf << "    \"period_offset_ms\": [";
      for (int i = 0; i < nper; ++i) {
        if (i) jf << ", ";
        jf << period_ms_grid[static_cast<size_t>(i)];
      }
      jf << "],\n";
      jf << "    \"redchi\": [";
      for (int i = 0; i < nper; ++i) {
        if (i) jf << ", ";
        jf << period_chi[static_cast<size_t>(i)];
      }
      jf << "]\n  },\n";

      jf << "  \"pdot_scan\": {\n";
      jf << "    \"pdot\": [";
      for (int j = 0; j < npdot; ++j) {
        if (j) jf << ", ";
        jf << pdot_grid[static_cast<size_t>(j)];
      }
      jf << "],\n";
      jf << "    \"redchi\": [";
      for (int j = 0; j < npdot; ++j) {
        if (j) jf << ", ";
        jf << pdot_chi[static_cast<size_t>(j)];
      }
      jf << "]\n  },\n";

      jf << "  \"ppdot_scan\": {\n";
      jf << "    \"period_offset_ms\": [";
      for (int i = 0; i < nper; ++i) {
        if (i) jf << ", ";
        jf << period_ms_grid[static_cast<size_t>(i)];
      }
      jf << "],\n";
      jf << "    \"pdot\": [";
      for (int j = 0; j < npdot; ++j) {
        if (j) jf << ", ";
        jf << pdot_grid[static_cast<size_t>(j)];
      }
      jf << "],\n";
      jf << "    \"redchi\": [\n";
      for (int j = 0; j < npdot; ++j) {
        jf << "      [";
        for (int i = 0; i < nper; ++i) {
          if (i) jf << ", ";
          jf << ppdot_chi[static_cast<size_t>(j * nper + i)];
        }
        jf << "]" << (j + 1 < npdot ? "," : "") << "\n";
      }
      jf << "    ]\n  },\n";
    }

    jf << "  \"dm_curve\": {\n";
    jf << "    \"dm\": [";
    for (size_t d = 0; d < dm_scan.size(); ++d) {
      if (d) jf << ", ";
      jf << dm_scan[d];
    }
    jf << "],\n";
    jf << "    \"snr\": [";
    for (size_t d = 0; d < dm_scan.size(); ++d) {
      if (d) jf << ", ";
      jf << dm_curve_snr[d];
    }
    jf << "],\n";
    jf << "    \"redchi\": [";
    for (size_t d = 0; d < dm_scan.size(); ++d) {
      if (d) jf << ", ";
      jf << dm_curve_redchi[d];
    }
    jf << "]\n";
    jf << "  }\n";
    jf << "}\n";
    jf.close();
    std::cout << "Wrote       : " << json_path << "\n";

    // PRESTO prepfold-compatible .bestprof file
    {
      const std::string bp_path = out_prefix + ".bestprof";
      std::ofstream bp(bp_path);
      if (!bp) throw std::runtime_error("cannot open bestprof file: " + bp_path);
      const double chi = profile_redchi * static_cast<double>(bins - 1);
      const double logp = log_chi2_sf(chi, static_cast<double>(bins - 1));
      const double prob = (logp < -700.0) ? 0.0 : std::exp(logp);
      const double sigma = sigma_from_logp(logp);
      bp << std::setprecision(15);
      bp << "# Input file       =  " << h.filename << "\n";
      bp << "# Candidate        =  " << (h.source_name.empty() ? out_prefix : h.source_name)
         << "\n";
      bp << "# Telescope        =  " << h.telescope << "\n";
      bp << "# Epoch_topo       =  " << std::setprecision(12) << h.tstart_mjd << "\n";
      if (bary_active) {
        bp << "# Epoch_bary (MJD) =  " << std::setprecision(12) << epoch_bary << "\n";
      } else {
        bp << "# Epoch_bary       =  N/A\n";
      }
      bp << "# T_sample         =  " << std::setprecision(6) << h.tsamp << "\n";
      bp << "# Data Folded      =  " << std::fixed << std::setprecision(0) << nsamp << "\n";
      bp << std::setprecision(15) << std::defaultfloat;
      bp << "# Data Avg         =  " << data_avg << "\n";
      bp << "# Data StdDev      =  " << std::sqrt(data_var) << "\n";
      bp << "# Profile Bins     =  " << bins << "\n";
      bp << "# Profile Avg      =  " << profile_avg << "\n";
      bp << "# Profile StdDev   =  " << profile_std << "\n";
      bp << "# Reduced chi-sqr  =  " << std::setprecision(3) << profile_redchi << "\n";
      bp << std::setprecision(3) << std::scientific;
      bp << "# Prob(Noise)      <  " << prob << "   (~" << std::fixed << std::setprecision(1)
         << sigma << " sigma)\n";
      bp << std::defaultfloat << std::setprecision(15);
      bp << "# Best DM          =  " << std::setprecision(3) << cand_dm << "\n";
      bp << "# P_topo (ms)      =  " << std::setprecision(15) << p_fit * 1000.0
         << " +/- " << std::setprecision(3) << p_fit_err * 1000.0 << "\n";
      bp << "# P'_topo (s/s)    =  " << std::scientific << std::setprecision(6) << pdot_fit
         << " +/- " << std::setprecision(3) << pdot_fit_err << "\n"
         << std::defaultfloat << std::setprecision(15);
      bp << "# P''_topo (s/s^2) =  N/A\n";
      if (bary_active) {
        bp << "# P_bary (ms)      =  " << std::setprecision(15) << p_bary * 1000.0
           << " +/- " << std::setprecision(3) << p_fit_err * 1000.0 << "\n";
        bp << "# P'_bary (s/s)    =  " << std::scientific << std::setprecision(6) << pdot_fit
           << " +/- " << std::setprecision(3) << pdot_fit_err << "\n"
           << std::defaultfloat << std::setprecision(15);
      } else {
        bp << "# P_bary (ms)      =  N/A\n";
        bp << "# P'_bary (s/s)    =  N/A\n";
      }
      bp << "# P''_bary (s/s^2) =  N/A\n";
      bp << "# P_orb (s)        =  N/A\n";
      bp << "# asin(i)/c (s)    =  N/A\n";
      bp << "# eccentricity     =  N/A\n";
      bp << "# w (rad)          =  N/A\n";
      bp << "# T_peri           =  N/A\n";
      bp << "######################################################\n";
      bp << std::setprecision(7);
      for (int b = 0; b < bins; ++b) {
        bp << std::setw(4) << b << "  " << profile[static_cast<size_t>(b)] << "\n";
      }
      std::cout << "Best profile is in  '" << bp_path << "'.\n";
    }

    std::cout << "Plot with   : python3 scripts/plot_candidate.py " << json_path << " "
              << out_prefix << ".png\n";
    (void)cand_index;
  } catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << "\n";
    return 1;
  }
  return 0;
}
