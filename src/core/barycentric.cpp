#include "voidlistener/core/barycentric.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>

namespace vl {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kDeg2Rad = kPi / 180.0;
constexpr double kSecondsPerDay = 86400.0;
constexpr double kLightSecondsPerAu = 499.004783836;  // AU / c [s]
constexpr double kEarthRadiusLightSeconds = 6371.0e3 / 299792458.0;
constexpr double kMjdJ2000 = 51544.5;

std::string lower_copy(std::string s) {
  for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

}  // namespace

ObservatorySite lookup_site(const std::string& telescope) {
  const std::string t = lower_copy(telescope);
  ObservatorySite s;
  if (t.find("parkes") != std::string::npos) {
    s = {-32.9999, 148.2636, 392.0, true};
  } else if (t.find("arecibo") != std::string::npos) {
    s = {18.3442, -66.7528, 497.0, true};
  } else if (t.find("gbt") != std::string::npos || t.find("green bank") != std::string::npos) {
    s = {38.4331, -79.8398, 807.0, true};
  } else if (t.find("effelsberg") != std::string::npos) {
    s = {50.5247, 6.8836, 319.0, true};
  } else if (t.find("meerkat") != std::string::npos) {
    s = {-30.7139, 21.4431, 1035.0, true};
  } else if (t.find("fast") != std::string::npos) {
    s = {25.6529, 106.8565, 1110.0, true};
  } else if (t.find("vla") != std::string::npos || t.find("evla") != std::string::npos) {
    s = {34.0784, -107.6184, 2124.0, true};
  } else if (t.find("jodrell") != std::string::npos || t.find("lovell") != std::string::npos) {
    s = {53.2367, -2.3086, 76.0, true};
  } else if (t.find("lofar") != std::string::npos) {
    s = {52.9089, 6.8689, 20.0, true};
  } else if (t.find("gmrt") != std::string::npos) {
    s = {19.0965, 74.0497, 400.0, true};
  }
  return s;
}

double barycentric_delay_seconds(double mjd_utc, double ra_deg, double dec_deg,
                                 const ObservatorySite& site) {
  // Days since J2000.0 (UTC, negligible difference for low precision).
  const double d = mjd_utc - kMjdJ2000;

  // Low-precision solar coordinates (Meeus, Astronomical Algorithms ch. 25).
  const double L = 280.460 + 0.9856474 * d;          // mean longitude [deg]
  const double g = (357.528 + 0.9856003 * d) * kDeg2Rad;  // mean anomaly [rad]
  const double lambda = (L + 1.915 * std::sin(g) + 0.020 * std::sin(2.0 * g)) * kDeg2Rad;
  const double eps = (23.439 - 0.0000004 * d) * kDeg2Rad;
  const double R = 1.00014 - 0.01671 * std::cos(g) - 0.00014 * std::cos(2.0 * g);  // AU

  // Earth position relative to the Sun in equatorial J2000, in light-seconds.
  // lambda is the Sun's geocentric ecliptic longitude, so Sun->Earth is -r_sun.
  const double xs = R * kLightSecondsPerAu * std::cos(lambda);
  const double ys = R * kLightSecondsPerAu * std::sin(lambda) * std::cos(eps);
  const double zs = R * kLightSecondsPerAu * std::sin(lambda) * std::sin(eps);

  const double ra = ra_deg * kDeg2Rad;
  const double dec = dec_deg * kDeg2Rad;
  const double nx = std::cos(dec) * std::cos(ra);
  const double ny = std::cos(dec) * std::sin(ra);
  const double nz = std::sin(dec);

  // Roemer delay = (r_telescope_from_SSB . n) / c; r in light-seconds.
  double delay = -(xs * nx + ys * ny + zs * nz);

  if (site.valid) {
    // Greenwich mean sidereal time [deg] (IAU 1982 approximation).
    const double gmst =
        280.46061837 + 360.98564736629 * d;
    const double lst = (gmst + site.lon_deg) * kDeg2Rad;
    const double lat = site.lat_deg * kDeg2Rad;
    const double r_site = kEarthRadiusLightSeconds + site.height_m / 299792458.0;
    const double sx = r_site * std::cos(lat) * std::cos(lst);
    const double sy = r_site * std::cos(lat) * std::sin(lst);
    const double sz = r_site * std::sin(lat);
    delay += sx * nx + sy * ny + sz * nz;
  }
  return delay;
}

double barycentric_period_factor(double mjd_start, double duration_s, double ra_deg,
                                 double dec_deg, const ObservatorySite& site) {
  if (!(duration_s > 0.0)) return 1.0;
  const double d0 = barycentric_delay_seconds(mjd_start, ra_deg, dec_deg, site);
  const double d1 = barycentric_delay_seconds(mjd_start + duration_s / kSecondsPerDay, ra_deg,
                                              dec_deg, site);
  return 1.0 + (d1 - d0) / duration_s;
}

}  // namespace vl
