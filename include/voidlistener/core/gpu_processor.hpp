#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace vl {

/// Dispersion delay (seconds) of a signal at @freq_mhz relative to @fref_mhz.
inline double dispersion_delay_seconds(double dm, double freq_mhz, double fref_mhz) {
  constexpr double kDm = 4.148808e3;  // MHz^2 pc^-1 cm^3 s
  const double f2 = freq_mhz * freq_mhz;
  const double fr2 = fref_mhz * fref_mhz;
  return kDm * dm * (1.0 / f2 - 1.0 / fr2);
}

struct PreprocessOptions {
  std::vector<int> zap_channels;  // channels to zero-weight
  bool normalize = true;          // per-channel subtract mean, divide by rms
  bool zero_dm = false;           // subtract per-sample mean over active channels
};

/// GPU workspace that preprocesses and dedisperses time segments.
///
/// Input segments are host buffers in the same layout produced by
/// vl::RawDataSource: sample-major float32 [nsamples][nchan].
/// Internally data are transposed on the GPU to channel-major [nchan][nsamples],
/// normalized, optionally zero-DM removed, then dedispersed for every DM trial
/// with linear interpolation between samples. Dedispersed series can be folded
/// into profiles (accumulated across segments) and/or dumped for one DM.
class GpuProcessor {
 public:
  /// @param chan_freqs_mhz  per-channel center frequencies in file order
  /// @param tsamp_seconds   sample time [s]
  GpuProcessor(int nchan, const std::vector<double>& chan_freqs_mhz, double tsamp_seconds);
  ~GpuProcessor();

  GpuProcessor(const GpuProcessor&) = delete;
  GpuProcessor& operator=(const GpuProcessor&) = delete;

  /// Set the DM trial list (recomputes per-channel sample shifts and lookahead).
  void set_dm_trials(const std::vector<double>& dms);

  /// Enable folding of the dedispersed series into nbins profiles per DM trial.
  /// Calling this resets any accumulated profiles.
  void set_fold(double period_seconds, int nbins);

  /// Enable dumping the dedispersed time series for a specific DM value.
  void set_dump_dm(double dm);

  /// Number of extra samples (beyond the valid output count) that each segment
  /// must carry at its end: ceil(max channel shift) + interpolation margin.
  size_t lookahead_samples() const;

  /// Process one segment.
  /// @param host_input   sample-major [nsamples][nchan] host buffer
  /// @param nsamples     samples in host_input (must be > lookahead_samples())
  /// @param global_offset sample index of host_input[0] in the observation
  /// @return number of valid (dedispersed) samples produced, == nsamples - lookahead
  size_t process_segment(const float* host_input, size_t nsamples, uint64_t global_offset,
                         const PreprocessOptions& opts);

  /// Accumulated folded profiles, layout [ndm][nbins], float32.
  std::vector<float> profiles() const;

  /// Channel mask (1 = active, 0 = zapped) computed from the last processed segment.
  std::vector<unsigned char> last_channel_mask() const;

  /// Host copy of the dedispersed time series for the dump DM (all segments).
  const std::vector<float>& dumped_timeseries() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace vl
