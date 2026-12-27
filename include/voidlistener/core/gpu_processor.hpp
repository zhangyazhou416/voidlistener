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

/// External RFI mask (e.g. loaded from a voidrfi report) applied on the GPU
/// after normalization / zero-DM; masked samples are zeroed before dedispersion.
struct ExternalRfiMask {
  int nchan = 0;
  int ntime = 0;
  double block_dur_s = 0.0;
  double t0_s = 0.0;
  std::vector<double> block_times_s;           // [ntime] block start times [s]
  std::vector<unsigned char> chan_keep;        // [nchan] 1 keep, 0 masked
  std::vector<unsigned char> time_chan_keep;   // [ntime*nchan] 1 keep, 0 masked
};

struct PreprocessOptions {
  std::vector<int> zap_channels;  // channels to zero-weight
  bool normalize = true;          // per-channel subtract mean, divide by rms
  bool zero_dm = false;           // subtract per-sample mean over active channels
  bool rfi_clean = false;         // automatic channel + time-block RFI masking
  double rfi_sigma = 5.0;         // MAD threshold for RFI outliers
};

struct PeriodicSearchOptions {
  double fmin_hz = 0.05;
  double fmax_hz = 0.0;  // <= 0: Nyquist frequency
  double min_snr = 6.0;
  int harmonics = 4;     // harmonic summing order (1 = fundamental only)
  int top_k = 3;         // peaks kept per DM trial per segment
  int fft_size = 0;      // power of two; must be >= valid samples of the segment
  double acc_max_mps2 = 0.0;   // max |line-of-sight acceleration| to search [m/s^2]
  double acc_step_mps2 = 0.0;  // acceleration trial spacing (0 = auto)
  std::vector<double> zap_freqs_hz;  // birdie / RFI frequencies to suppress (Hz)
};

struct PeriodicCandidate {
  double dm = 0.0;
  double freq_hz = 0.0;
  double period_s = 0.0;
  double acc_mps2 = 0.0;
  float snr = 0.0f;
  int segment = 0;
};

struct SinglePulseOptions {
  double min_snr = 6.0;
  int max_width = 32;      // samples; boxcar widths 1,2,4,... <= max_width
  int top_events = 5;      // events kept per DM trial per segment
  double time_tol_s = 0.02;  // event masking / clustering tolerance
};

struct SinglePulseEvent {
  double dm = 0.0;
  double time_s = 0.0;
  float snr = 0.0f;
  int width = 1;  // boxcar width in samples
  int segment = 0;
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

  /// Single-pulse search of one segment: preprocess, dedisperse each DM trial,
  /// apply boxcar matched filters of width 1,2,4,... <= sp.max_width, and keep
  /// the strongest peaks above sp.min_snr per DM trial.
  std::vector<SinglePulseEvent> single_pulse_segment(const float* host_input,
                                                     size_t nsamples,
                                                     uint64_t global_offset,
                                                     const PreprocessOptions& opts,
                                                     const SinglePulseOptions& sp,
                                                     int segment_index);

  /// Set the DM trial list (recomputes per-channel sample shifts and lookahead).
  void set_dm_trials(const std::vector<double>& dms);

  /// Enable folding of the dedispersed series into nbins profiles per DM trial.
  /// Calling this resets any accumulated profiles.
  void set_fold(double period_seconds, int nbins);

  /// Enable dumping the dedispersed time series for a specific DM value.
  void set_dump_dm(double dm);

  /// Apply an external RFI mask (channel + time-block) after normalization.
  void set_external_mask(const ExternalRfiMask& mask);

  /// Enable per-channel folding at @dm and @period_seconds into nbins phase
  /// profiles (for frequency-vs-phase candidate diagnostics). Resets previous
  /// accumulators.
  void set_channel_fold(double dm, double period_seconds, int nbins);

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

  /// Periodic (FFT) search of one segment: preprocess like process_segment, then
  /// for every DM trial dedisperse the segment (zero-padded to fft_size), FFT,
  /// remove the red-noise baseline, optionally sum harmonics, and extract the
  /// strongest @sopts.top_k peaks above @sopts.min_snr. Returns candidates.
  std::vector<PeriodicCandidate> search_segment(const float* host_input, size_t nsamples,
                                                uint64_t global_offset,
                                                const PreprocessOptions& opts,
                                                const PeriodicSearchOptions& sopts,
                                                int segment_index);

  /// Accumulated folded profiles, layout [ndm][nbins], float32.
  std::vector<float> profiles() const;

  /// Per-channel folded profiles from set_channel_fold, layout [nchan][nbins].
  std::vector<float> channel_profiles() const;

  /// Fold the dumped dedispersed time series (set_dump_dm) over a grid of
  /// periods and period derivatives and return the PRESTO-style reduced
  /// chi-square at each trial. Layout: [n_pdot][n_period] row-major.
  std::vector<double> fold_grid_redchi(const std::vector<double>& periods_s,
                                       const std::vector<double>& pdots, int nbins,
                                       double data_var);

  /// Channel mask (1 = active, 0 = zapped) computed from the last processed segment.
  std::vector<unsigned char> last_channel_mask() const;

  /// Per-channel time-block RFI mask from the last processed segment,
  /// layout [nchan][nblocks] (empty if rfi_clean was not enabled).
  std::vector<unsigned char> last_block_mask() const;

  /// Per-channel time-block RMS from the last processed segment,
  /// layout [nchan][nblocks] (empty if rfi_clean was not enabled).
  std::vector<double> last_block_rms() const;

  /// Host copy of the dedispersed time series for the dump DM (all segments).
  const std::vector<float>& dumped_timeseries() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace vl
