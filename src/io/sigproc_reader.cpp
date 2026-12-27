#include "voidlistener/io/sigproc_reader.hpp"

#include <cmath>
#include <cstring>
#include <stdexcept>
#include <unordered_map>

namespace vl {
namespace {

enum class KeyType { Str, Int, Double, Byte };

const std::unordered_map<std::string, KeyType>& sigproc_key_types() {
  static const std::unordered_map<std::string, KeyType> table = {
      // strings
      {"filename", KeyType::Str},
      {"rawdatafile", KeyType::Str},
      {"source_name", KeyType::Str},
      {"telescope", KeyType::Str},
      {"obs_date", KeyType::Str},
      {"obs_time", KeyType::Str},
      // integers (int32)
      {"telescope_id", KeyType::Int},
      {"machine_id", KeyType::Int},
      {"data_type", KeyType::Int},
      {"nbits", KeyType::Int},
      {"nchans", KeyType::Int},
      {"nifs", KeyType::Int},
      {"npol", KeyType::Int},
      {"nsamples", KeyType::Int},
      {"nbeams", KeyType::Int},
      {"ibeam", KeyType::Int},
      {"barycentric", KeyType::Int},
      {"pulsarcentric", KeyType::Int},
      {"nbins", KeyType::Int},
      {"npuls", KeyType::Int},
      {"hdrlen", KeyType::Int},
      {"orig_hdrlen", KeyType::Int},
      {"new_hdrlen", KeyType::Int},
      {"sampsize", KeyType::Int},
      // doubles
      {"az_start", KeyType::Double},
      {"za_start", KeyType::Double},
      {"src_raj", KeyType::Double},
      {"src_dej", KeyType::Double},
      {"tstart", KeyType::Double},
      {"tsamp", KeyType::Double},
      {"fch1", KeyType::Double},
      {"foff", KeyType::Double},
      {"fchannel", KeyType::Double},
      {"refdm", KeyType::Double},
      {"flux", KeyType::Double},
      {"period", KeyType::Double},
      {"pb", KeyType::Double},
      {"ecc", KeyType::Double},
      {"asini", KeyType::Double},
      {"bandwidth", KeyType::Double},
      {"fbottom", KeyType::Double},
      {"ftop", KeyType::Double},
      {"accel", KeyType::Double},
      // 1-byte flags
      {"signed", KeyType::Byte},
  };
  return table;
}

// Telescope ID -> name table (from SIGPROC aliases.c, as used by dspsr).
std::string sigproc_telescope_name(int id) {
  switch (id) {
    case 0: return "Fake";
    case 1: return "Arecibo";
    case 2: return "Ooty";
    case 3: return "Nancay";
    case 4: return "Parkes";
    case 5: return "Jodrell";
    case 6: return "GBT";
    case 7: return "GMRT";
    case 8: return "Effelsberg";
    case 10: return "SRT";
    case 11: return "LOFAR";
    case 12: return "VLA";
    case 64: return "MeerKAT";
    default: return "";
  }
}

std::string sigproc_machine_name(int id, bool parkes) {
  switch (id) {
    case 0: return "FAKE";
    case 1: return "PSPM";
    case 2: return "WAPP";
    case 3: return "AOFTM";
    case 4: return "BPP";
    case 5: return "OOTY";
    case 6: return "SCAMP";
    case 7: return "GMRTFB";
    case 8: return "PULSAR2000";
    case 10: return parkes ? "BPSR" : "ARTEMIS";
    case 11: return "COBALT";
    case 83: return "ROACH";
    default: return "";
  }
}

inline int32_t load_i32(const unsigned char* p, bool swap) {
  int32_t v = 0;
  std::memcpy(&v, p, 4);
  if (swap) v = __builtin_bswap32(static_cast<uint32_t>(v));
  return v;
}

inline double load_f64(const unsigned char* p, bool swap) {
  uint64_t bits = 0;
  std::memcpy(&bits, p, 8);
  if (swap) bits = __builtin_bswap64(bits);
  double v = 0.0;
  std::memcpy(&v, &bits, 8);
  return v;
}

}  // namespace

SigprocReader::SigprocReader(const std::string& path) {
  hdr_.filename = path;
  hdr_.format = DataFormat::Sigproc;
  stream_.open(path, std::ios::binary);
  if (!stream_) {
    throw std::runtime_error("SigprocReader: cannot open file: " + path);
  }
  parse_header();
}

SigprocReader::~SigprocReader() = default;

void SigprocReader::parse_header() {
  bool swap = false;

  auto read_exact = [this](void* dst, size_t n) {
    stream_.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(n));
    if (static_cast<size_t>(stream_.gcount()) != n) {
      throw std::runtime_error("SigprocReader: unexpected end of file while reading header: " +
                               hdr_.filename);
    }
  };

  auto read_string = [&]() -> std::string {
    unsigned char len_buf[4];
    read_exact(len_buf, 4);
    int32_t len = load_i32(len_buf, swap);
    if (len <= 0 || len > 80) {
      throw std::runtime_error("SigprocReader: malformed string length in header");
    }
    std::string s(static_cast<size_t>(len), '\0');
    read_exact(s.data(), static_cast<size_t>(len));
    return s;
  };

  // First key must be HEADER_START; sniff byte order here.
  unsigned char len_buf[4];
  read_exact(len_buf, 4);
  int32_t first_len = load_i32(len_buf, false);
  if (first_len != 12) {
    int32_t swapped = load_i32(len_buf, true);
    if (swapped == 12) {
      swap = true;
    } else {
      throw std::runtime_error("SigprocReader: file does not start with HEADER_START");
    }
  }
  {
    std::string s(12, '\0');
    read_exact(s.data(), 12);
    if (s != "HEADER_START") {
      throw std::runtime_error("SigprocReader: file does not start with HEADER_START");
    }
  }

  const auto& types = sigproc_key_types();
  int telescope_id = 0;
  int machine_id = 0;
  int nifs = 1;
  int npol_key = 0;  // non-standard explicit "npol" key, if present

  while (true) {
    std::string key = read_string();
    if (key == "HEADER_END") break;

    auto it = types.find(key);
    if (it == types.end()) {
      throw std::runtime_error("SigprocReader: unsupported header key '" + key + "'");
    }

    switch (it->second) {
      case KeyType::Str: {
        std::string val = read_string();
        if (key == "source_name") hdr_.source_name = val;
        else if (key == "telescope") hdr_.telescope = val;
        break;
      }
      case KeyType::Int: {
        unsigned char buf[4];
        read_exact(buf, 4);
        const int32_t v = load_i32(buf, swap);
        if (key == "nchan" || key == "nchans") hdr_.nchan = v;
        else if (key == "nbits") hdr_.nbits = v;
        else if (key == "nsamples") hdr_.nsamples = static_cast<uint64_t>(std::max(v, 0));
        else if (key == "nifs") nifs = v;
        else if (key == "npol") npol_key = v;
        else if (key == "telescope_id") telescope_id = v;
        else if (key == "machine_id") machine_id = v;
        else if (key == "nbeams") hdr_.nbeams = v;
        else if (key == "ibeam") hdr_.ibeam = v;
        break;
      }
      case KeyType::Double: {
        unsigned char buf[8];
        read_exact(buf, 8);
        const double v = load_f64(buf, swap);
        if (key == "tsamp") hdr_.tsamp = v;
        else if (key == "tstart") hdr_.tstart_mjd = v;
        else if (key == "fch1") hdr_.fch1 = v;
        else if (key == "foff") hdr_.foff = v;
        else if (key == "az_start") hdr_.azimuth_deg = v;
        else if (key == "za_start") hdr_.zenith_deg = v;
        else if (key == "src_raj") {
          // SIGPROC coords are hhmmss.ss / ddmmss.ss; convert to degrees.
          const double sign = v < 0 ? -1.0 : 1.0;
          const double a = std::fabs(v);
          const double hh = std::floor(a / 10000.0);
          const double mm = std::floor((a - hh * 10000.0) / 100.0);
          const double ss = a - hh * 10000.0 - mm * 100.0;
          hdr_.ra_deg = sign * (hh + mm / 60.0 + ss / 3600.0) * 15.0;
        } else if (key == "src_dej") {
          const double sign = v < 0 ? -1.0 : 1.0;
          const double a = std::fabs(v);
          const double dd = std::floor(a / 10000.0);
          const double mm = std::floor((a - dd * 10000.0) / 100.0);
          const double ss = a - dd * 10000.0 - mm * 100.0;
          hdr_.dec_deg = sign * (dd + mm / 60.0 + ss / 3600.0);
        }
        break;
      }
      case KeyType::Byte: {
        unsigned char buf[1];
        read_exact(buf, 1);
        if (key == "signed") signed8_ = (buf[0] != 0);
        break;
      }
    }
  }

  hdr_.header_bytes = static_cast<size_t>(stream_.tellg());
  if (hdr_.telescope.empty()) hdr_.telescope = sigproc_telescope_name(telescope_id);
  hdr_.backend = sigproc_machine_name(machine_id, hdr_.telescope == "Parkes");
  hdr_.signed_data = signed8_;
  if (hdr_.nbeams <= 0) hdr_.nbeams = 1;
  if (hdr_.ibeam <= 0) hdr_.ibeam = 1;

  // dspsr-style interpretation: nifs is the number of polarizations/IFs.
  hdr_.npol = (npol_key > 0) ? npol_key : std::max(nifs, 1);
  if (hdr_.npol == 1) hdr_.pol_state = "Intensity";
  else if (hdr_.npol == 2) hdr_.pol_state = "PPQQ";
  else if (hdr_.npol == 4) hdr_.pol_state = "Coherence";
  else hdr_.pol_state = "Multiple";
  hdr_.pol_type = hdr_.pol_state;

  if (hdr_.nchan <= 0 || hdr_.nbits <= 0 || hdr_.tsamp <= 0.0) {
    throw std::runtime_error(
        "SigprocReader: header incomplete (need nchans, nbits, tsamp): " + hdr_.filename);
  }
  if (hdr_.nbits != 1 && hdr_.nbits != 2 && hdr_.nbits != 4 && hdr_.nbits != 8 &&
      hdr_.nbits != 16 && hdr_.nbits != 32) {
    throw std::runtime_error("SigprocReader: unsupported nbits=" + std::to_string(hdr_.nbits));
  }

  stride_ = (static_cast<size_t>(hdr_.npol) * static_cast<size_t>(hdr_.nchan) *
                 static_cast<size_t>(hdr_.nbits) +
             7) /
            8;

  if (hdr_.nsamples == 0) {
    stream_.seekg(0, std::ios::end);
    const auto file_size = static_cast<uint64_t>(stream_.tellg());
    if (file_size <= hdr_.header_bytes) {
      throw std::runtime_error("SigprocReader: no data after header: " + hdr_.filename);
    }
    hdr_.nsamples = (file_size - hdr_.header_bytes) / stride_;
    stream_.seekg(static_cast<std::streamoff>(hdr_.header_bytes), std::ios::beg);
  }

  hdr_.fch_top = hdr_.fch1;
  hdr_.fch_bottom = hdr_.fch1;
  if (hdr_.nchan > 1) {
    const double f_last = hdr_.fch1 + (hdr_.nchan - 1) * hdr_.foff;
    hdr_.fch_top = std::max(hdr_.fch1, f_last);
    hdr_.fch_bottom = std::min(hdr_.fch1, f_last);
  }
  hdr_.chan_freqs.resize(hdr_.nchan);
  for (int c = 0; c < hdr_.nchan; ++c) {
    hdr_.chan_freqs[c] = hdr_.fch1 + c * hdr_.foff;
  }
  hdr_.has_coords = true;
}

void SigprocReader::unpack(const unsigned char* bytes, size_t nsamples, float* out) const {
  const int nchan = hdr_.nchan;
  const int npol = hdr_.npol;
  const int nbits = hdr_.nbits;

  // dspsr / psrchive convention (Integration::pscrunch): for PPQQ (2 pols)
  // and Coherence (4 pols, AABB[CRCI]) Stokes I = pol0 + pol1.  For any
  // other multi-pol layout, sum all polarizations.  Intensity = pol0.
  const int npol_used = (npol == 4) ? 2 : npol;

  // Extract raw value at index k (k = pol*nchan + chan) of a sample row,
  // then sum the polarizations that contribute to total intensity.
  if (nbits == 1 || nbits == 2 || nbits == 4) {
    // SIGPROC/dspsr bit order: LSB-first within each byte; the bit stream
    // runs over [pol][chan] values sequentially for each time sample.
    const int per_byte = 8 / nbits;
    const unsigned mask = (1u << nbits) - 1u;
    for (size_t s = 0; s < nsamples; ++s) {
      const unsigned char* row = bytes + s * stride_;
      float* o = out + s * static_cast<size_t>(nchan);
      for (int c = 0; c < nchan; ++c) {
        float acc = 0.0f;
        for (int p = 0; p < npol_used; ++p) {
          const int k = p * nchan + c;
          const int byte_idx = k / per_byte;
          const int shift = (k % per_byte) * nbits;
          acc += static_cast<float>((row[byte_idx] >> shift) & mask);
        }
        o[c] = acc;
      }
    }
  } else if (nbits == 8) {
    for (size_t s = 0; s < nsamples; ++s) {
      const unsigned char* row = bytes + s * stride_ * 1;
      float* o = out + s * static_cast<size_t>(nchan);
      for (int c = 0; c < nchan; ++c) {
        float acc = 0.0f;
        for (int p = 0; p < npol_used; ++p) {
          const int k = p * nchan + c;
          acc += signed8_ ? static_cast<float>(static_cast<int8_t>(row[k]))
                          : static_cast<float>(row[k]);
        }
        o[c] = acc;
      }
    }
  } else if (nbits == 16) {
    for (size_t s = 0; s < nsamples; ++s) {
      const unsigned char* row = bytes + s * stride_;
      float* o = out + s * static_cast<size_t>(nchan);
      for (int c = 0; c < nchan; ++c) {
        float acc = 0.0f;
        for (int p = 0; p < npol_used; ++p) {
          const int k = p * nchan + c;
          int16_t v = 0;
          std::memcpy(&v, row + 2 * static_cast<size_t>(k), 2);
          acc += static_cast<float>(v);
        }
        o[c] = acc;
      }
    }
  } else {  // nbits == 32: SIGPROC filterbanks store float32
    for (size_t s = 0; s < nsamples; ++s) {
      const unsigned char* row = bytes + s * stride_;
      float* o = out + s * static_cast<size_t>(nchan);
      for (int c = 0; c < nchan; ++c) {
        float acc = 0.0f;
        for (int p = 0; p < npol_used; ++p) {
          const int k = p * nchan + c;
          float v = 0.0f;
          std::memcpy(&v, row + 4 * static_cast<size_t>(k), 4);
          acc += v;
        }
        o[c] = acc;
      }
    }
  }
}

size_t SigprocReader::read(float* out, size_t nsamples) {
  if (nsamples == 0 || !stream_) return 0;

  const size_t nbytes = nsamples * stride_;
  raw_buf_.resize(nbytes);
  stream_.read(reinterpret_cast<char*>(raw_buf_.data()),
               static_cast<std::streamsize>(nbytes));
  const size_t got_bytes = static_cast<size_t>(stream_.gcount());
  const size_t got_samples = got_bytes / stride_;
  if (got_samples == 0) return 0;

  unpack(raw_buf_.data(), got_samples, out);
  return got_samples;
}

void SigprocReader::rewind() {
  stream_.clear();
  stream_.seekg(static_cast<std::streamoff>(hdr_.header_bytes), std::ios::beg);
}

}  // namespace vl
