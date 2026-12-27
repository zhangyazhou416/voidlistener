#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "voidlistener/io/data_source.hpp"

namespace {

void print_usage(const char* prog) {
  std::cout << "Usage: " << prog << " <file> [--stats] [--max-samples N]\n"
            << "  Inspect a SIGPROC filterbank (.fil) or PSRFITS search-mode file.\n"
            << "  Prints detailed header information in a PRESTO readfile-like layout.\n"
            << "  --stats          compute bandpass statistics by streaming all samples\n"
            << "  --max-samples N  limit number of samples read with --stats\n";
}

std::string num_str(double v, int precision = 15) {
  std::ostringstream os;
  os << std::setprecision(precision) << v;
  return os.str();
}

// PRESTO-style right-aligned "label = value" line.
void pline(const char* label, const std::string& value) {
  std::cout << std::setw(29) << std::right << label << " = " << value << "\n";
}

void rline(const char* label, const std::string& value) {
  std::cout << std::setw(29) << std::right << label << " = " << std::left << value << "\n";
}

void pline_num(const char* label, double v) { pline(label, num_str(v)); }
void rline_num(const char* label, double v) { rline(label, num_str(v)); }

std::string ra_to_hms(double ra_deg) {
  double h = ra_deg / 15.0;
  if (h < 0) h += 24.0;
  int hh = static_cast<int>(std::floor(h));
  double rem = (h - hh) * 60.0;
  int mm = static_cast<int>(std::floor(rem));
  double ss = (rem - mm) * 60.0;
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%02d:%02d:%07.4f", hh, mm, ss);
  return buf;
}

std::string dec_to_dms(double dec_deg) {
  const char sign = dec_deg < 0 ? '-' : '+';
  double a = std::fabs(dec_deg);
  int dd = static_cast<int>(std::floor(a));
  double rem = (a - dd) * 60.0;
  int mm = static_cast<int>(std::floor(rem));
  double ss = (rem - mm) * 60.0;
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%c%02d:%02d:%07.4f", sign, dd, mm, ss);
  return buf;
}

// MJD -> "YYYY-MM-DDThh:mm:ss.sss" (UTC, ignores leap seconds).
std::string mjd_to_date(double mjd) {
  if (!(mjd > 0.0)) return "";
  const double jd = mjd + 2400000.5;
  const long long Z = static_cast<long long>(std::floor(jd + 0.5));
  const double F = jd + 0.5 - static_cast<double>(Z);
  long long A = Z;
  if (Z >= 2299161) {
    const long long alpha = static_cast<long long>(std::floor((Z - 1867216.25) / 36524.25));
    A = Z + 1 + alpha - alpha / 4;
  }
  const long long B = A + 1524;
  const long long C = static_cast<long long>(std::floor((B - 122.1) / 365.25));
  const long long D = static_cast<long long>(std::floor(365.25 * C));
  const long long E = static_cast<long long>(std::floor((B - D) / 30.6001));
  const int day = static_cast<int>(B - D - static_cast<long long>(std::floor(30.6001 * E)));
  const int month = static_cast<int>((E < 14) ? E - 1 : E - 13);
  const int year = static_cast<int>((month > 2) ? C - 4716 : C - 4715);
  double hours = F * 24.0;
  int hh = static_cast<int>(std::floor(hours));
  double mins = (hours - hh) * 60.0;
  int mm = static_cast<int>(std::floor(mins));
  double ss = (mins - mm) * 60.0;
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%04d-%02d-%02dT%02d:%02d:%06.3f", year, month, day, hh, mm,
                ss);
  return buf;
}

void print_header(const vl::RawHeader& h) {
  if (h.format == vl::DataFormat::Sigproc) {
    std::cout << "Assuming the data is a SIGPROC filterbank file.\n\n";
  } else if (h.format == vl::DataFormat::Psrfits) {
    std::cout << "Assuming the data is a PSRFITS file.\n\n";
  }

  std::cout << "From the " << vl::to_string(h.format) << " file '" << h.filename << "':\n";

  if (!h.telescope.empty()) rline("Telescope", h.telescope);
  if (!h.observer.empty()) rline("Observer", h.observer);
  if (!h.source_name.empty()) rline("Source Name", h.source_name);
  if (!h.frontend.empty()) rline("Frontend", h.frontend);
  if (!h.backend.empty()) rline("Backend", h.backend);
  if (!h.project_id.empty()) rline("Project ID", h.project_id);
  {
    std::string date = h.date_obs.empty() ? mjd_to_date(h.tstart_mjd) : h.date_obs;
    if (!date.empty()) rline("Obs Date String", date);
  }
  std::cout << std::setw(29) << std::right << "MJD start time" << " = " << std::setprecision(15)
            << h.tstart_mjd << "\n";
  std::cout << std::setprecision(6);
  rline("RA J2000", ra_to_hms(h.ra_deg));
  rline_num("RA J2000 (deg)", h.ra_deg);
  rline("Dec J2000", dec_to_dms(h.dec_deg));
  rline_num("Dec J2000 (deg)", h.dec_deg);
  rline("Tracking?", h.tracking ? "True" : "False");
  rline_num("Azimuth (deg)", h.azimuth_deg);
  rline_num("Zenith Ang (deg)", h.zenith_deg);
  if (!h.pol_type.empty()) rline("Polarization type", h.pol_type);
  if (h.npol >= 2) {
    pline("Number of polns", std::to_string(h.npol) + " (summed to total intensity)");
  } else {
    pline("Number of polns", "1");
  }
  if (!h.pol_order.empty()) rline("Polarization order", h.pol_order);
  if (!h.obs_mode.empty()) rline("Obs mode", h.obs_mode);

  rline_num("Sample time (us)", h.tsamp * 1e6);
  const double fctr = h.nchan > 1 ? h.fch1 + 0.5 * h.foff * (h.nchan - 1) : h.fch1;
  rline_num("Central freq (MHz)", fctr);
  rline_num("Low channel (MHz)", h.fch_bottom);
  rline_num("High channel (MHz)", h.fch_top);
  rline_num("Channel width (MHz)", std::fabs(h.foff));
  pline("Number of channels", std::to_string(h.nchan));
  rline_num("Total Bandwidth (MHz)", std::fabs(h.foff) * h.nchan);
  pline("Beam", std::to_string(h.ibeam) + " of " + std::to_string(h.nbeams));

  const double bytes_per_spectrum =
      std::ceil(static_cast<double>(h.npol) * h.nchan * h.nbits / 8.0);
  const double samples_per_spectrum = static_cast<double>(h.npol) * h.nchan;
  if (h.spectra_per_subint > 0) {
    pline("Spectra per subint", std::to_string(h.spectra_per_subint));
  }
  if (h.nsubints > 0) pline("Subints per file", std::to_string(h.nsubints));
  pline("Spectra per file", std::to_string(h.nsamples));
  if (h.time_per_subint > 0.0) rline_num("Time per subint (sec)", h.time_per_subint);
  rline_num("Time per file (sec)", static_cast<double>(h.nsamples) * h.tsamp);
  pline("bits per sample", std::to_string(h.nbits));
  if (h.nbits == 8) rline("Are bytes signed?", h.signed_data ? "True" : "False");
  rline_num("bytes per spectra", bytes_per_spectrum);
  rline_num("samples per spectra", samples_per_spectrum);
  if (h.spectra_per_subint > 0) {
    rline_num("bytes per subint", bytes_per_spectrum * h.spectra_per_subint);
    rline_num("samples per subint", samples_per_spectrum * h.spectra_per_subint);
  }
  rline_num("zero offset", h.zero_offset);
  rline("Invert the band?", h.foff > 0.0 ? "True" : "False");
  if (h.header_bytes > 0) pline("bytes in file header", std::to_string(h.header_bytes));

  if (h.format == vl::DataFormat::Psrfits) {
    std::cout << "  PSRFITS Specific info:\n";
    pline("HDUs", h.fits_hdu_names);
    pline("FITS typecode", std::to_string(h.fits_data_typecode));
    pline("DATA column", std::to_string(h.fits_data_col));
    rline("Apply scaling?", h.fits_apply_scales ? "True" : "False");
    rline("Apply offsets?", h.fits_apply_offsets ? "True" : "False");
    rline("Apply weights?", h.fits_apply_weights ? "True" : "False");
  }
  rline_num("first channel (MHz)", h.chan_freqs.empty() ? h.fch1 : h.chan_freqs.front());
  rline_num("last channel (MHz)", h.chan_freqs.empty() ? h.fch1 : h.chan_freqs.back());
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    print_usage(argv[0]);
    return 1;
  }

  std::string path;
  bool stats = false;
  uint64_t max_samples = 0;  // 0 = all

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "-h" || arg == "--help") {
      print_usage(argv[0]);
      return 0;
    } else if (arg == "--stats") {
      stats = true;
    } else if (arg == "--max-samples" && i + 1 < argc) {
      max_samples = std::strtoull(argv[++i], nullptr, 10);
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

    print_header(h);

    if (stats) {
      const int nchan = h.nchan;
      std::vector<double> sum(static_cast<size_t>(nchan), 0.0);
      std::vector<double> sumsq(static_cast<size_t>(nchan), 0.0);
      uint64_t count = 0;
      double gmin = std::numeric_limits<double>::infinity();
      double gmax = -std::numeric_limits<double>::infinity();

      const size_t chunk = 65536;
      std::vector<float> buf(chunk * static_cast<size_t>(nchan));
      const uint64_t limit = (max_samples == 0 || max_samples > h.nsamples)
                                 ? h.nsamples
                                 : max_samples;
      while (count < limit) {
        const size_t want =
            static_cast<size_t>(std::min<uint64_t>(chunk, limit - count));
        const size_t got = reader->read(buf.data(), want);
        if (got == 0) break;
        for (size_t s = 0; s < got; ++s) {
          for (int c = 0; c < nchan; ++c) {
            const float v = buf[s * static_cast<size_t>(nchan) + static_cast<size_t>(c)];
            if (v < gmin) gmin = v;
            if (v > gmax) gmax = v;
            sum[static_cast<size_t>(c)] += v;
            sumsq[static_cast<size_t>(c)] += static_cast<double>(v) * v;
          }
        }
        count += got;
      }

      std::cout << "\n-- stats over " << count << " samples --\n";
      std::cout << "Global min/max: " << gmin << " / " << gmax << "\n";
      const int show = std::min(nchan, 8);
      std::cout << "Channel bandpass (mean rms):\n";
      for (int c = 0; c < show; ++c) {
        const double mean = count ? sum[static_cast<size_t>(c)] / count : 0.0;
        const double var = count ? sumsq[static_cast<size_t>(c)] / count - mean * mean : 0.0;
        std::cout << "  ch " << std::setw(4) << c << " @ " << std::setprecision(3)
                  << h.chan_freqs[static_cast<size_t>(c)] << " MHz : " << std::setprecision(4)
                  << mean << "  " << std::sqrt(std::max(var, 0.0)) << "\n";
      }
      if (nchan > show) std::cout << "  ... (" << (nchan - show) << " more channels)\n";
    }
  } catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << "\n";
    return 1;
  }
  return 0;
}
