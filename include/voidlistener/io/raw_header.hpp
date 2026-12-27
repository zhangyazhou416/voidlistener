#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace vl {

enum class DataFormat {
  Unknown,
  Sigproc,  // SIGPROC filterbank (.fil)
  Psrfits,  // PSRFITS search-mode (.fits / .sf)
};

const char* to_string(DataFormat fmt);

/// Format-independent metadata for a raw pulsar data file.
struct RawHeader {
  std::string filename;
  DataFormat format = DataFormat::Unknown;

  std::string source_name;
  std::string telescope;
  std::string observer;
  std::string frontend;
  std::string backend;
  std::string project_id;
  std::string date_obs;
  std::string obs_mode;  // e.g. "SEARCH" (PSRFITS)

  std::string pol_type;   // e.g. "PPQQ", "AABBCRCI"
  std::string pol_order;  // PSRFITS POLN_ORDER

  int nchan = 0;
  int npol = 1;
  int nbits = 0;
  std::string pol_state;  // "Intensity", "PPQQ", "Coherence", ...

  double tsamp = 0.0;        // sample time [s]
  double tstart_mjd = 0.0;   // MJD of first sample

  double fch1 = 0.0;         // center frequency of channel 0 in file order [MHz]
  double foff = 0.0;         // signed channel spacing [MHz] (negative = descending)
  double fch_top = 0.0;      // highest channel frequency [MHz]
  double fch_bottom = 0.0;   // lowest channel frequency [MHz]

  double ra_deg = 0.0;       // J2000 right ascension [deg]
  double dec_deg = 0.0;      // J2000 declination [deg]
  bool has_coords = false;

  double azimuth_deg = 0.0;  // telescope azimuth [deg]
  double zenith_deg = 0.0;   // zenith angle [deg]
  bool tracking = true;
  double zero_offset = 0.0;  // additive offset applied before scaling
  bool signed_data = false;  // signed 8-bit samples (SIGPROC "signed" flag)
  int nbeams = 1;
  int ibeam = 1;

  // Sub-integration layout (PSRFITS includes this; SIGPROC leaves 0 unless known)
  int64_t spectra_per_subint = 0;
  int64_t nsubints = 0;
  double time_per_subint = 0.0;  // [s]

  uint64_t nsamples = 0;     // number of time samples per channel
  size_t header_bytes = 0;   // size of the header in the file [bytes]

  // PSRFITS-specific details
  std::string fits_hdu_names;   // e.g. "primary, SUBINT"
  int fits_data_typecode = 0;   // cfitsio typecode of DATA column
  int fits_data_col = 0;        // 1-based column number of DATA
  bool fits_apply_scales = false;
  bool fits_apply_offsets = false;
  bool fits_apply_weights = false;

  std::vector<double> chan_freqs;  // per-channel center frequency [MHz], file order
  std::vector<double> chan_bw;     // per-channel bandwidth [MHz], optional
};

}  // namespace vl
