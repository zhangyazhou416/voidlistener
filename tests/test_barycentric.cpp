// Sanity tests for the low-precision barycentric (Roemer) delay model.
#include <cmath>
#include <iostream>
#include <string>

#include "voidlistener/core/barycentric.hpp"

namespace {
int g_failures = 0;
#define CHECK(cond)                                                              \
  do {                                                                           \
    if (!(cond)) {                                                               \
      std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << ": " #cond << "\n"; \
      ++g_failures;                                                              \
    }                                                                            \
  } while (0)
}  // namespace

int main() {
  const double ra = 53.2475;    // J0332+5434
  const double dec = 54.5787;
  const auto parkes = vl::lookup_site("Parkes");
  CHECK(parkes.valid);
  const auto unknown = vl::lookup_site("UnknownTelescope");
  CHECK(!unknown.valid);

  // Annual Roemer amplitude is bounded by the light travel time of 1 AU.
  for (double mjd = 59000.0; mjd < 59400.0; mjd += 37.0) {
    const double d = vl::barycentric_delay_seconds(mjd, ra, dec, parkes);
    CHECK(std::fabs(d) < 520.0);
    CHECK(std::isfinite(d));
  }

  // Six months apart the orbital delay changes sign / differs by ~ up to 1000 s.
  const double dw = vl::barycentric_delay_seconds(60000.0, 0.0, 0.0, unknown);
  const double ds = vl::barycentric_delay_seconds(60182.6, 0.0, 0.0, unknown);
  CHECK(std::fabs(dw - ds) > 100.0);
  CHECK(std::fabs(dw - ds) < 1000.0);

  // Diurnal site term amplitude <= Earth radius / c (~21.3 ms).
  const double d_geo = vl::barycentric_delay_seconds(60190.5, ra, dec, unknown);
  const double d_site = vl::barycentric_delay_seconds(60190.5, ra, dec, parkes);
  CHECK(std::fabs(d_site - d_geo) <= 0.022);
  // ... and changes over 6 hours by an observable amount.
  const double d_site6 = vl::barycentric_delay_seconds(60190.75, ra, dec, parkes);
  const double d_geo6 = vl::barycentric_delay_seconds(60190.75, ra, dec, unknown);
  const double diff1 = d_site - d_geo;
  const double diff2 = d_site6 - d_geo6;
  CHECK(std::fabs(diff1 - diff2) > 0.001);

  // Barycentric period factor over 300 s is within +-1e-4 and matches the
  // delay difference divided by the duration.
  const double dur = 300.0;
  const double f = vl::barycentric_period_factor(60190.506, dur, ra, dec, parkes);
  CHECK(std::fabs(f - 1.0) < 1.2e-4);
  const double d0 = vl::barycentric_delay_seconds(60190.506, ra, dec, parkes);
  const double d1 = vl::barycentric_delay_seconds(60190.506 + dur / 86400.0, ra, dec, parkes);
  CHECK(std::fabs(f - (1.0 + (d1 - d0) / dur)) < 1e-12);

  if (g_failures) {
    std::cerr << g_failures << " check(s) failed\n";
    return 1;
  }
  std::cout << "All barycentric tests passed\n";
  return 0;
}
