#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "voidlistener/io/data_source.hpp"

namespace vl {

/// Reader for PSRFITS search-mode files (primary HDU + SUBINT binary table).
///
/// Supports nbits = 1, 2, 4, 8, 16, 32 (and float columns). Applies
/// DAT_SCL / DAT_OFFS / DAT_WTS / ZERO_OFF and averages over polarizations
/// to return total intensity. Only search-mode data (one phase bin per
/// sample) are supported.
class FitsReader : public RawDataSource {
 public:
  explicit FitsReader(const std::string& path);
  ~FitsReader() override;

  FitsReader(const FitsReader&) = delete;
  FitsReader& operator=(const FitsReader&) = delete;

  size_t read(float* out, size_t nsamples) override;
  void rewind() override;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace vl
