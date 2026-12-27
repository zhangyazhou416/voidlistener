#include "voidlistener/io/fits_reader.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <stdexcept>

#include <fitsio.h>

namespace vl {
namespace {

void check_fits(int status, const std::string& context) {
  if (status == 0) return;
  char msg[FLEN_STATUS] = {0};
  ffgerr(status, msg);
  std::string text = context + ": cfitsio error " + std::to_string(status) + " (" + msg + ")";
  char emsg[FLEN_ERRMSG];
  while (ffgmsg(emsg) != 0) {
    text += " | ";
    text += emsg;
  }
  throw std::runtime_error(text);
}

bool read_key_double(fitsfile* f, const char* name, double& out) {
  int status = 0;
  double v = 0.0;
  if (ffgky(f, TDOUBLE, name, &v, nullptr, &status) == 0) {
    out = v;
    return true;
  }
  return false;
}

bool read_key_int(fitsfile* f, const char* name, long& out) {
  int status = 0;
  long v = 0;
  if (ffgky(f, TLONG, name, &v, nullptr, &status) == 0) {
    out = v;
    return true;
  }
  return false;
}

bool read_key_string(fitsfile* f, const char* name, std::string& out) {
  int status = 0;
  char buf[FLEN_VALUE] = {0};
  if (ffgky(f, TSTRING, name, buf, nullptr, &status) == 0) {
    // Trim trailing spaces.
    std::string s(buf);
    while (!s.empty() && s.back() == ' ') s.pop_back();
    out = s;
    return true;
  }
  return false;
}

}  // namespace

struct FitsReader::Impl {
  fitsfile* f = nullptr;
  std::string path;

  long nrows = 0;
  int col_data = -1;
  int col_tsubint = -1;
  int col_freq = -1;
  int col_wts = -1;
  int col_offs = -1;
  int col_scl = -1;

  int data_type = 0;
  LONGLONG data_repeat = 0;

  int nchan = 0;
  int npol = 1;
  int nbits = 0;
  double tbin = 0.0;
  double zero_off = 0.0;

  std::vector<uint64_t> row_nsamp;  // samples in each SUBINT row

  // Decoded subint buffer for the current row.
  std::vector<float> buffer;
  size_t buffer_samples = 0;
  size_t buffer_pos = 0;
  long cur_row = -1;

  // Scratch buffers reused when loading rows.
  std::vector<double> raw_vals;
  std::vector<uint8_t> raw_bytes;
  std::vector<int8_t> raw_sbytes;
  std::vector<double> scl;
  std::vector<double> offs;
  std::vector<double> wts;

  ~Impl() {
    if (f) {
      int status = 0;
      ffclos(f, &status);
      f = nullptr;
    }
  }

  int find_col(const char* name) {
    int status = 0;
    int col = 0;
    if (ffgcno(f, CASESEN, const_cast<char*>(name), &col, &status) == 0) return col;
    // Some files use lowercase column names; try case-insensitive template.
    status = 0;
    std::string lower(name);
    for (char& ch : lower) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    if (ffgcno(f, CASESEN, const_cast<char*>(lower.c_str()), &col, &status) == 0) return col;
    return -1;
  }

  void read_double_col(int col, long row0, std::vector<double>& out) {
    out.clear();
    if (col < 0) return;
    int status = 0;
    int typecode = 0;
    LONGLONG repeat = 0, width = 0;
    ffgtclll(f, col, &typecode, &repeat, &width, &status);
    check_fits(status, "ffgtclll");
    out.resize(static_cast<size_t>(repeat));
    int anynul = 0;
    ffgcv(f, TDOUBLE, col, static_cast<LONGLONG>(row0) + 1, 1, repeat, nullptr,
          out.data(), &anynul, &status);
    check_fits(status, "read column");
  }

  void load_row(long row0) {
    if (row0 < 0 || row0 >= nrows) throw std::runtime_error("FitsReader: row out of range");
    const size_t nsamp = static_cast<size_t>(row_nsamp[static_cast<size_t>(row0)]);

    read_double_col(col_scl, row0, scl);
    read_double_col(col_offs, row0, offs);
    read_double_col(col_wts, row0, wts);

    const size_t nvals = nsamp * static_cast<size_t>(npol) * static_cast<size_t>(nchan);
    raw_vals.resize(nvals);

    if (nbits < 8) {
      // Packed samples: the column holds bytes, MSB-first within each byte.
      const LONGLONG nbytes = data_repeat;
      raw_bytes.resize(static_cast<size_t>(nbytes));
      int status = 0;
      int anynul = 0;
      if (data_type == TSBYTE) {
        raw_sbytes.resize(static_cast<size_t>(nbytes));
        ffgcv(f, TSBYTE, col_data, static_cast<LONGLONG>(row0) + 1, 1, nbytes, nullptr,
              raw_sbytes.data(), &anynul, &status);
        check_fits(status, "read packed DATA column");
        for (LONGLONG i = 0; i < nbytes; ++i) {
          raw_bytes[static_cast<size_t>(i)] = static_cast<uint8_t>(raw_sbytes[i]);
        }
      } else {
        ffgcv(f, TBYTE, col_data, static_cast<LONGLONG>(row0) + 1, 1, nbytes, nullptr,
              raw_bytes.data(), &anynul, &status);
        check_fits(status, "read packed DATA column");
      }

      const int per_byte = 8 / nbits;
      const unsigned mask = (1u << nbits) - 1u;
      const size_t unpacked = static_cast<size_t>(nbytes) * static_cast<size_t>(per_byte);
      if (unpacked < nvals) {
        throw std::runtime_error("FitsReader: not enough packed data in SUBINT row");
      }
      // Order: [sample][pol][bin=0][chan], channel fastest.
      for (size_t i = 0; i < nvals; ++i) {
        const size_t byte_idx = i / static_cast<size_t>(per_byte);
        const int sub = static_cast<int>(i % static_cast<size_t>(per_byte));
        const int shift = 8 - nbits * (sub + 1);
        raw_vals[i] = static_cast<double>((raw_bytes[byte_idx] >> shift) & mask);
      }
    } else {
      raw_vals.resize(static_cast<size_t>(data_repeat));
      int status = 0;
      int anynul = 0;
      ffgcv(f, TDOUBLE, col_data, static_cast<LONGLONG>(row0) + 1, 1, data_repeat, nullptr,
            raw_vals.data(), &anynul, &status);
      check_fits(status, "read DATA column");
      if (raw_vals.size() < nvals) {
        throw std::runtime_error("FitsReader: DATA column shorter than TSUBINT/TBIN implies");
      }
    }

    auto scl_at = [this](int pol, int chan) -> double {
      if (scl.empty()) return 1.0;
      const size_t n = scl.size();
      const size_t pn = static_cast<size_t>(pol) * nchan + static_cast<size_t>(chan);
      if (n == static_cast<size_t>(npol * nchan)) return scl[pn];
      if (n == static_cast<size_t>(nchan)) return scl[static_cast<size_t>(chan)];
      return scl[pn % n];
    };
    auto offs_at = [this](int pol, int chan) -> double {
      if (offs.empty()) return 0.0;
      const size_t n = offs.size();
      const size_t pn = static_cast<size_t>(pol) * nchan + static_cast<size_t>(chan);
      if (n == static_cast<size_t>(npol * nchan)) return offs[pn];
      if (n == static_cast<size_t>(nchan)) return offs[static_cast<size_t>(chan)];
      return offs[pn % n];
    };
    auto wts_at = [this](int pol, int chan) -> double {
      if (wts.empty()) return 1.0;
      const size_t n = wts.size();
      const size_t pn = static_cast<size_t>(pol) * nchan + static_cast<size_t>(chan);
      if (n == static_cast<size_t>(npol * nchan)) return wts[pn];
      if (n == static_cast<size_t>(nchan)) return wts[static_cast<size_t>(chan)];
      return wts[static_cast<size_t>(chan) % n];
    };

    buffer.resize(nsamp * static_cast<size_t>(nchan));
    for (size_t s = 0; s < nsamp; ++s) {
      for (int c = 0; c < nchan; ++c) {
        double sum = 0.0;
        for (int p = 0; p < npol; ++p) {
          const size_t idx = ((s * static_cast<size_t>(npol)) + static_cast<size_t>(p)) *
                                 static_cast<size_t>(nchan) +
                             static_cast<size_t>(c);
          double v = raw_vals[idx] + zero_off;
          v = v * scl_at(p, c) + offs_at(p, c);
          v = v * wts_at(p, c);
          sum += v;
        }
        buffer[s * static_cast<size_t>(nchan) + static_cast<size_t>(c)] =
            static_cast<float>(sum / npol);
      }
    }
    buffer_samples = nsamp;
    buffer_pos = 0;
    cur_row = row0;
  }
};

FitsReader::FitsReader(const std::string& path) : impl_(std::make_unique<Impl>()) {
  hdr_.filename = path;
  hdr_.format = DataFormat::Psrfits;
  impl_->path = path;

  int status = 0;
  ffopen(&impl_->f, path.c_str(), READONLY, &status);
  check_fits(status, "open PSRFITS file " + path);

  // ---- Primary header ----
  long nchan = 0, npol = 1, nbits = 0;
  read_key_int(impl_->f, "OBSNCHAN", nchan);
  read_key_int(impl_->f, "NPOL", npol);
  read_key_int(impl_->f, "NBITS", nbits);
  if (npol <= 0) npol = 1;

  double tbin = 0.0, mjd = 0.0, obs_freq = 0.0, obs_bw = 0.0;
  read_key_double(impl_->f, "TBIN", tbin);
  read_key_double(impl_->f, "MJD", mjd);
  if (mjd == 0.0) read_key_double(impl_->f, "MJDREF", mjd);
  const bool have_obs_freq = read_key_double(impl_->f, "OBSFREQ", obs_freq);
  const bool have_obs_bw = read_key_double(impl_->f, "OBSBW", obs_bw);
  read_key_double(impl_->f, "ZERO_OFF", impl_->zero_off);
  read_key_string(impl_->f, "TELESCOP", hdr_.telescope);
  read_key_string(impl_->f, "OBSERVER", hdr_.observer);
  read_key_string(impl_->f, "OBS_MODE", hdr_.obs_mode);
  read_key_string(impl_->f, "FRONTEND", hdr_.frontend);
  if (!read_key_string(impl_->f, "BACKEND", hdr_.backend)) {
    read_key_string(impl_->f, "INSTRUME", hdr_.backend);
  }
  read_key_string(impl_->f, "PROJID", hdr_.project_id);
  read_key_string(impl_->f, "DATE-OBS", hdr_.date_obs);
  read_key_string(impl_->f, "POL_TYPE", hdr_.pol_type);
  read_key_string(impl_->f, "POLN_ORDER", hdr_.pol_order);
  read_key_double(impl_->f, "AZIMUTH", hdr_.azimuth_deg);
  if (!read_key_double(impl_->f, "ZA_START", hdr_.zenith_deg)) {
    read_key_double(impl_->f, "ZENITH_ANG", hdr_.zenith_deg);
  }
  {
    std::string trk;
    if (read_key_string(impl_->f, "TRK_MODE", trk)) {
      hdr_.tracking = (trk.rfind("TRACK", 0) == 0 || trk == "TR" || trk == "T");
    }
  }
  {
    long v = 1;
    if (read_key_int(impl_->f, "IBEAM", v)) hdr_.ibeam = static_cast<int>(v);
    v = 1;
    if (read_key_int(impl_->f, "NBEAMS", v)) hdr_.nbeams = static_cast<int>(v);
  }
  if (!read_key_string(impl_->f, "TARGNAME", hdr_.source_name)) {
    read_key_string(impl_->f, "SRC_NAME", hdr_.source_name);
  }
  double ra = 0.0, dec = 0.0;
  const bool have_ra = read_key_double(impl_->f, "RA", ra);
  const bool have_dec = read_key_double(impl_->f, "DEC", dec);
  hdr_.ra_deg = ra;
  hdr_.dec_deg = dec;
  hdr_.has_coords = have_ra && have_dec;
  hdr_.tstart_mjd = mjd;

  // ---- Enumerate HDUs (PRESTO-style info) ----
  {
    int numhdus = 0;
    status = 0;
    if (ffthdu(impl_->f, &numhdus, &status) == 0 && numhdus > 0) {
      hdr_.fits_hdu_names = "primary";
      for (int hdu = 2; hdu <= numhdus; ++hdu) {
        int exttype = 0;
        status = 0;
        if (ffmahd(impl_->f, hdu, &exttype, &status) != 0) {
          status = 0;
          hdr_.fits_hdu_names += ", HDU" + std::to_string(hdu);
          continue;
        }
        std::string extname;
        if (!read_key_string(impl_->f, "EXTNAME", extname) || extname.empty()) {
          extname = "HDU" + std::to_string(hdu);
        }
        hdr_.fits_hdu_names += ", " + extname;
      }
    }
  }

  // ---- Move to SUBINT binary table ----
  status = 0;
  if (ffmnhd(impl_->f, BINARY_TBL, const_cast<char*>("SUBINT"), 0, &status) != 0) {
    status = 0;
    int exttype = 0;
    ffmahd(impl_->f, 2, &exttype, &status);
    check_fits(status, "move to SUBINT HDU");
  }

  ffgnrw(impl_->f, &impl_->nrows, &status);
  check_fits(status, "read NAXIS2");
  if (impl_->nrows <= 0) {
    throw std::runtime_error("FitsReader: SUBINT table has no rows: " + path);
  }

  if (tbin == 0.0) read_key_double(impl_->f, "TBIN", tbin);

  impl_->col_data = impl_->find_col("DATA");
  impl_->col_tsubint = impl_->find_col("TSUBINT");
  impl_->col_freq = impl_->find_col("DAT_FREQ");
  impl_->col_wts = impl_->find_col("DAT_WTS");
  impl_->col_offs = impl_->find_col("DAT_OFFS");
  impl_->col_scl = impl_->find_col("DAT_SCL");
  if (impl_->col_data < 0) throw std::runtime_error("FitsReader: SUBINT has no DATA column");
  if (impl_->col_tsubint < 0) {
    throw std::runtime_error("FitsReader: SUBINT has no TSUBINT column");
  }

  status = 0;
  {
    int t = 0;
    LONGLONG rep = 0, width = 0;
    ffgtclll(impl_->f, impl_->col_data, &t, &rep, &width, &status);
    check_fits(status, "inspect DATA column");
    impl_->data_type = t;
    impl_->data_repeat = rep;
  }

  hdr_.fits_data_typecode = impl_->data_type;
  hdr_.fits_data_col = impl_->col_data;
  hdr_.fits_apply_scales = impl_->col_scl >= 0;
  hdr_.fits_apply_offsets = impl_->col_offs >= 0;
  hdr_.fits_apply_weights = impl_->col_wts >= 0;

  if (nbits <= 0) {
    switch (impl_->data_type) {
      case TSBYTE:
      case TBYTE: nbits = 8; break;
      case TSHORT:
      case TUSHORT: nbits = 16; break;
      case TINT:
      case TUINT:
      case TFLOAT: nbits = 32; break;
      case TDOUBLE: nbits = 64; break;
      default: nbits = 8; break;
    }
  }
  if (nbits != 1 && nbits != 2 && nbits != 4 && nbits != 8 && nbits != 16 && nbits != 32 &&
      nbits != 64) {
    throw std::runtime_error("FitsReader: unsupported NBITS=" + std::to_string(nbits));
  }

  // ---- Channel count and frequencies ----
  if (nchan <= 0 && impl_->col_freq >= 0) {
    int t = 0;
    LONGLONG rep = 0, width = 0;
    status = 0;
    ffgtclll(impl_->f, impl_->col_freq, &t, &rep, &width, &status);
    check_fits(status, "inspect DAT_FREQ column");
    nchan = static_cast<long>(rep);
  }
  if (nchan <= 0) {
    throw std::runtime_error("FitsReader: cannot determine number of channels");
  }
  impl_->nchan = static_cast<int>(nchan);

  if (impl_->col_freq >= 0) {
    impl_->read_double_col(impl_->col_freq, 0, hdr_.chan_freqs);
    if (static_cast<int>(hdr_.chan_freqs.size()) < nchan) {
      throw std::runtime_error("FitsReader: DAT_FREQ has fewer entries than OBSNCHAN");
    }
    hdr_.chan_freqs.resize(static_cast<size_t>(nchan));
    hdr_.fch1 = hdr_.chan_freqs[0];
    hdr_.foff = nchan > 1 ? hdr_.chan_freqs[1] - hdr_.chan_freqs[0] : 0.0;
    hdr_.fch_top = *std::max_element(hdr_.chan_freqs.begin(), hdr_.chan_freqs.end());
    hdr_.fch_bottom = *std::min_element(hdr_.chan_freqs.begin(), hdr_.chan_freqs.end());
  } else {
    if (!have_obs_freq || !have_obs_bw) {
      throw std::runtime_error(
          "FitsReader: neither DAT_FREQ nor OBSFREQ/OBSBW present for channel frequencies");
    }
    const double bw = std::fabs(obs_bw);
    const double df = bw / static_cast<double>(nchan);
    hdr_.chan_freqs.resize(static_cast<size_t>(nchan));
    // Convention: top channel (descending frequencies) first.
    hdr_.fch1 = obs_freq + 0.5 * bw - 0.5 * df;
    hdr_.foff = -df;
    for (int c = 0; c < nchan; ++c) {
      hdr_.chan_freqs[static_cast<size_t>(c)] = hdr_.fch1 + c * hdr_.foff;
    }
    hdr_.fch_top = obs_freq + 0.5 * bw;
    hdr_.fch_bottom = obs_freq - 0.5 * bw;
  }

  // ---- Per-row sample counts from TSUBINT / TBIN ----
  if (tbin <= 0.0) throw std::runtime_error("FitsReader: missing/invalid TBIN");
  std::vector<double> tsubint(static_cast<size_t>(impl_->nrows));
  {
    int anynul = 0;
    ffgcv(impl_->f, TDOUBLE, impl_->col_tsubint, 1, 1, static_cast<LONGLONG>(impl_->nrows),
          nullptr, tsubint.data(), &anynul, &status);
    check_fits(status, "read TSUBINT column");
  }

  impl_->npol = static_cast<int>(npol);
  impl_->nbits = static_cast<int>(nbits);
  impl_->tbin = tbin;

  int nbin_detected = 0;
  impl_->row_nsamp.resize(static_cast<size_t>(impl_->nrows));
  uint64_t total = 0;
  for (long r = 0; r < impl_->nrows; ++r) {
    const uint64_t nsamp =
        static_cast<uint64_t>(std::llround(tsubint[static_cast<size_t>(r)] / tbin));
    if (nsamp == 0) {
      throw std::runtime_error("FitsReader: TSUBINT/TBIN gives zero samples in row " +
                               std::to_string(r));
    }
    impl_->row_nsamp[static_cast<size_t>(r)] = nsamp;
    total += nsamp;

    const uint64_t per_sample_values =
        nsamp * static_cast<uint64_t>(npol) * static_cast<uint64_t>(std::max<long>(nchan, 1));
    if (nbits < 8) {
      const uint64_t bits_per_sample = static_cast<uint64_t>(npol) *
                                       static_cast<uint64_t>(std::max<long>(nchan, 1)) *
                                       static_cast<uint64_t>(nbits);
      const uint64_t bytes_per_sample = (bits_per_sample + 7) / 8;
      const uint64_t expected = nsamp * bytes_per_sample;
      if (static_cast<uint64_t>(impl_->data_repeat) != expected) {
        throw std::runtime_error(
            "FitsReader: packed DATA size does not match nchan/npol/nbits/nsamp in row " +
            std::to_string(r));
      }
    } else {
      const uint64_t repeat = static_cast<uint64_t>(impl_->data_repeat);
      if (repeat != per_sample_values) {
        if (repeat % per_sample_values == 0) {
          const uint64_t nbin = repeat / per_sample_values;
          if (nbin > 1) {
            throw std::runtime_error(
                "FitsReader: folded PSRFITS data (NBIN=" + std::to_string(nbin) +
                ") is not supported; only search mode (single phase bin) is implemented");
          }
        }
        throw std::runtime_error(
            "FitsReader: DATA size does not match nchan/npol/nsamp in row " +
            std::to_string(r));
      }
    }
    (void)nbin_detected;
  }

  hdr_.nchan = static_cast<int>(nchan);
  hdr_.npol = static_cast<int>(npol);
  hdr_.nbits = static_cast<int>(nbits);
  if (npol == 1) hdr_.pol_state = "Intensity";
  else if (npol == 2) hdr_.pol_state = "PPQQ";
  else if (npol == 4) hdr_.pol_state = "Coherence";
  else hdr_.pol_state = "Multiple";
  if (hdr_.pol_type.empty()) hdr_.pol_type = hdr_.pol_state;
  hdr_.tsamp = tbin;
  hdr_.nsamples = total;
  hdr_.zero_offset = impl_->zero_off;
  hdr_.spectra_per_subint = static_cast<int64_t>(impl_->row_nsamp[0]);
  hdr_.nsubints = impl_->nrows;
  hdr_.time_per_subint = tsubint[0];
}

FitsReader::~FitsReader() = default;

size_t FitsReader::read(float* out, size_t nsamples) {
  Impl& im = *impl_;
  if (nsamples == 0) return 0;
  size_t produced = 0;
  while (produced < nsamples) {
    if (im.buffer_pos >= im.buffer_samples) {
      const long next_row = im.cur_row + 1;
      if (next_row >= im.nrows) break;
      im.load_row(next_row);
      if (im.buffer_samples == 0) break;
    }
    const size_t avail = im.buffer_samples - im.buffer_pos;
    const size_t n = std::min(avail, nsamples - produced);
    std::memcpy(out + produced * static_cast<size_t>(im.nchan),
                im.buffer.data() + im.buffer_pos * static_cast<size_t>(im.nchan),
                n * static_cast<size_t>(im.nchan) * sizeof(float));
    im.buffer_pos += n;
    produced += n;
  }
  return produced;
}

void FitsReader::rewind() {
  impl_->cur_row = -1;
  impl_->buffer_samples = 0;
  impl_->buffer_pos = 0;
}

}  // namespace vl
