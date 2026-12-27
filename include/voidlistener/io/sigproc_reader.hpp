#pragma once

#include <fstream>
#include <string>
#include <vector>

#include "voidlistener/io/data_source.hpp"

namespace vl {

/// Reader for SIGPROC filterbank files (data_type == 1).
///
/// Supports nbits = 1, 2, 4, 8, 16 and 32 (float32). Byte order is assumed
/// little-endian (same as PRESTO, heimdall, peasoup on x86).
///
/// Header "nifs" is interpreted as the number of polarizations (npol), as
/// done by dspsr (SigProcObservation: nifs=1 -> Intensity, nifs=2 -> PPQQ,
/// nifs=4 -> Coherence). Samples are stored as [sample][pol][chan] with
/// channel varying fastest; sub-byte samples are packed LSB-first within
/// each byte (SIGPROC / dspsr convention). Total intensity is pol0 + pol1
/// for PPQQ/Coherence (psrchive Integration::pscrunch), or the single pol
/// for Intensity.
class SigprocReader : public RawDataSource {
 public:
  explicit SigprocReader(const std::string& path);
  ~SigprocReader() override;

  size_t read(float* out, size_t nsamples) override;
  void rewind() override;

 private:
  void parse_header();
  void unpack(const unsigned char* bytes, size_t nsamples, float* out) const;

  std::ifstream stream_;
  size_t stride_ = 0;       // bytes per time sample (all channels)
  bool signed8_ = false;    // SIGPROC "signed" key for 8-bit data
  std::vector<unsigned char> raw_buf_;
};

}  // namespace vl
