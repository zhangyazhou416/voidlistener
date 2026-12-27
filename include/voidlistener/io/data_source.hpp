#pragma once

#include <memory>
#include <string>

#include "voidlistener/io/raw_header.hpp"

namespace vl {

/// Streaming, format-independent reader of raw pulsar data.
///
/// The reader delivers total-intensity samples as float32. Data are
/// row-major: sample-major, channel-minor (nsamples x nchan).
class RawDataSource {
 public:
  virtual ~RawDataSource() = default;

  const RawHeader& header() const { return hdr_; }

  /// Read up to @p nsamples time samples into @p out (size >= nsamples*nchan).
  /// Returns the number of samples actually read; 0 at end of data.
  virtual size_t read(float* out, size_t nsamples) = 0;

  /// Go back to the first sample.
  virtual void rewind() = 0;

 protected:
  RawHeader hdr_;
};

/// Sniff the file format (by content, not extension) and return the matching
/// reader. Throws std::runtime_error on unsupported / malformed input.
std::unique_ptr<RawDataSource> open_raw_data(const std::string& path);

}  // namespace vl
