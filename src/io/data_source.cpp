#include "voidlistener/io/data_source.hpp"

#include <cstring>
#include <fstream>
#include <stdexcept>

#include "voidlistener/io/fits_reader.hpp"
#include "voidlistener/io/sigproc_reader.hpp"

namespace vl {

const char* to_string(DataFormat fmt) {
  switch (fmt) {
    case DataFormat::Sigproc: return "SIGPROC filterbank";
    case DataFormat::Psrfits: return "PSRFITS";
    default: return "unknown";
  }
}

std::unique_ptr<RawDataSource> open_raw_data(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) {
    throw std::runtime_error("cannot open file: " + path);
  }

  unsigned char magic[16] = {0};
  f.read(reinterpret_cast<char*>(magic), sizeof(magic));
  const size_t got = static_cast<size_t>(f.gcount());

  // SIGPROC: int32 length prefix (12) followed by "HEADER_START".
  if (got >= 16) {
    int32_t len = 0;
    std::memcpy(&len, magic, sizeof(len));
    int32_t len_swapped = __builtin_bswap32(len);
    auto is_header_start = [](const unsigned char* p) {
      return std::memcmp(p, "HEADER_START", 12) == 0;
    };
    if ((len == 12 || len_swapped == 12) && is_header_start(magic + 4)) {
      f.close();
      return std::make_unique<SigprocReader>(path);
    }
  }

  // FITS: first 8 bytes are "SIMPLE  " for a conforming primary HDU.
  if (got >= 8 && std::memcmp(magic, "SIMPLE  ", 8) == 0) {
    f.close();
    return std::make_unique<FitsReader>(path);
  }

  throw std::runtime_error("unrecognized data format (expected SIGPROC filterbank or PSRFITS): " +
                           path);
}

}  // namespace vl
