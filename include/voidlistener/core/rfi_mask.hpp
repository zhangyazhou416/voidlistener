#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace vl {

/// RFI mask loaded from a `voidrfi` JSON report (rfi_report.json).
///
/// Provides the zapped-channel list and the channel-time-block mask so that
/// other tools can zero masked samples of host segments before processing.
class RfiMask {
 public:
  /// Parse a `voidrfi` JSON report. Throws std::runtime_error on failure.
  static RfiMask load_json(const std::string& path);

  int nchan() const { return nchan_; }
  int ntime() const { return ntime_; }
  double block_duration_s() const { return block_dur_s_; }

  /// Append zapped channel indices (from the report) to @p zap_list.
  void add_zapped_channels(std::vector<int>& zap_list) const;

  /// Number of channel-time blocks masked (excluding zapped channels).
  size_t masked_block_count() const { return masked_blocks_; }

  /// Zero masked samples in a host buffer (sample-major [nsamples][nchan]);
  /// the first sample corresponds to global sample index @p global_offset.
  void apply(float* data, size_t nsamples, uint64_t global_offset, double tsamp) const;

  const std::vector<unsigned char>& chan_keep() const { return chan_keep_; }
  const std::vector<double>& block_times_s() const { return block_times_s_; }
  /// Flat [ntime][nchan] keep mask (1 = keep, 0 = masked).
  std::vector<unsigned char> time_chan_keep() const;

 private:
  int nchan_ = 0;
  int ntime_ = 0;
  double block_dur_s_ = 0.0;
  std::vector<unsigned char> chan_keep_;  // [nchan]
  std::vector<double> block_times_s_;     // [ntime]
  std::vector<std::vector<int>> masked_channels_per_block_;
  size_t masked_blocks_ = 0;
};

}  // namespace vl
