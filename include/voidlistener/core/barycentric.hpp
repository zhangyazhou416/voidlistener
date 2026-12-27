#pragma once

#include <string>

namespace vl {

struct ObservatorySite {
  double lat_deg = 0.0;   // geodetic latitude (north positive)
  double lon_deg = 0.0;   // east longitude
  double height_m = 0.0;
  bool valid = false;
};

/// Look up observatory coordinates from a telescope name (case-insensitive).
ObservatorySite lookup_site(const std::string& telescope);

/// Low-precision Roemer delay in seconds between the observatory and the solar
/// system barycentre for a source at (ra_deg, dec_deg) at UTC MJD @mjd_utc.
/// Includes the Earth orbital (elliptical, ecliptic) term and, when
/// @site.valid, the observatory diurnal term.  Suitable for phase folding over
/// hours (shifts of a few ms); not a replacement for TEMPO2 timing analysis
/// (no Einstein/Shapiro delay, precession or JPL ephemeris).
double barycentric_delay_seconds(double mjd_utc, double ra_deg, double dec_deg,
                                 const ObservatorySite& site);

/// Average d(t_bary)/d(t_topo) over [mjd_start, mjd_start + duration_s].
double barycentric_period_factor(double mjd_start, double duration_s, double ra_deg,
                                 double dec_deg, const ObservatorySite& site);

}  // namespace vl
