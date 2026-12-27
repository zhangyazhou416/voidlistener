// Round-trip and fixture tests for the SIGPROC and PSRFITS readers.
//
// Synthetic files are written by the test itself (SIGPROC by hand, PSRFITS
// with cfitsio) and read back through vl::open_raw_data.

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include <unistd.h>

#include <fitsio.h>

#include "voidlistener/io/data_source.hpp"

namespace {

int g_failures = 0;

#define CHECK(cond)                                                              \
  do {                                                                           \
    if (!(cond)) {                                                               \
      std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << ": " #cond << "\n"; \
      ++g_failures;                                                              \
    }                                                                            \
  } while (0)

#define CHECK_NEAR(a, b, tol)                                                           \
  do {                                                                                  \
    const double _a = (a), _b = (b);                                                    \
    if (std::fabs(_a - _b) > (tol)) {                                                   \
      std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << ": " #a "=" << _a          \
                << " vs " #b "=" << _b << " (tol " << (tol) << ")\n";                   \
      ++g_failures;                                                                     \
    }                                                                                   \
  } while (0)

std::string temp_path(const std::string& name) {
  return (std::filesystem::temp_directory_path() /
          ("vl_test_" + std::to_string(::getpid()) + "_" + name))
      .string();
}

// ---------------- SIGPROC writer helpers ----------------

void put_i32(std::ofstream& f, int32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); }
void put_f64(std::ofstream& f, double v) { f.write(reinterpret_cast<const char*>(&v), 8); }
void put_str(std::ofstream& f, const std::string& s) {
  put_i32(f, static_cast<int32_t>(s.size()));
  f.write(s.data(), static_cast<std::streamsize>(s.size()));
}
void put_key_str(std::ofstream& f, const std::string& k, const std::string& v) {
  put_str(f, k);
  put_str(f, v);
}
void put_key_int(std::ofstream& f, const std::string& k, int32_t v) {
  put_str(f, k);
  put_i32(f, v);
}
void put_key_dbl(std::ofstream& f, const std::string& k, double v) {
  put_str(f, k);
  put_f64(f, v);
}

void write_sigproc_header(std::ofstream& f, int nchan, int nbits, double tsamp, double fch1,
                          double foff, int nifs = 1) {
  put_str(f, "HEADER_START");
  put_key_int(f, "data_type", 1);
  put_key_int(f, "nchans", nchan);
  put_key_int(f, "nbits", nbits);
  put_key_int(f, "nifs", nifs);
  put_key_dbl(f, "tsamp", tsamp);
  put_key_dbl(f, "fch1", fch1);
  put_key_dbl(f, "foff", foff);
  put_key_dbl(f, "tstart", 50000.5);
  put_key_str(f, "source_name", "TESTPSR");
  put_str(f, "HEADER_END");
}

// ---------------- SIGPROC tests ----------------

void test_sigproc_16bit() {
  const std::string path = temp_path("roundtrip16.fil");
  const int nchan = 4;
  const int nsamp = 10;
  std::vector<int16_t> data(static_cast<size_t>(nchan * nsamp));
  for (int s = 0; s < nsamp; ++s)
    for (int c = 0; c < nchan; ++c) data[static_cast<size_t>(s * nchan + c)] = s * 100 + c - 50;

  {
    std::ofstream f(path, std::ios::binary);
    write_sigproc_header(f, nchan, 16, 1e-4, 400.0, -1.0);
    f.write(reinterpret_cast<const char*>(data.data()),
            static_cast<std::streamsize>(data.size() * sizeof(int16_t)));
  }

  auto r = vl::open_raw_data(path);
  const auto& h = r->header();
  CHECK(h.format == vl::DataFormat::Sigproc);
  CHECK(h.nchan == nchan);
  CHECK(h.nbits == 16);
  CHECK(h.npol == 1);
  CHECK_NEAR(h.tsamp, 1e-4, 1e-12);
  CHECK_NEAR(h.fch1, 400.0, 1e-9);
  CHECK_NEAR(h.foff, -1.0, 1e-9);
  CHECK_NEAR(h.fch_top, 400.0, 1e-9);
  CHECK_NEAR(h.fch_bottom, 397.0, 1e-9);
  CHECK_NEAR(h.tstart_mjd, 50000.5, 1e-9);
  CHECK(h.source_name == "TESTPSR");
  CHECK(h.nsamples == static_cast<uint64_t>(nsamp));

  std::vector<float> out(static_cast<size_t>(nchan * nsamp));
  const size_t got = r->read(out.data(), nsamp);
  CHECK(got == static_cast<size_t>(nsamp));
  for (size_t i = 0; i < out.size(); ++i) {
    CHECK_NEAR(out[i], static_cast<float>(data[i]), 1e-6);
  }
  CHECK(r->read(out.data(), 1) == 0);  // EOF

  r->rewind();
  std::vector<float> chunk(static_cast<size_t>(nchan * 3));
  CHECK(r->read(chunk.data(), 3) == 3);
  CHECK_NEAR(chunk[0], static_cast<float>(data[0]), 1e-6);
  CHECK_NEAR(chunk[nchan], static_cast<float>(data[nchan]), 1e-6);
  std::filesystem::remove(path);
}

void test_sigproc_2bit() {
  const std::string path = temp_path("roundtrip2bit.fil");
  const int nchan = 8;
  const int nsamp = 3;
  const size_t stride = static_cast<size_t>(nchan) * 2 / 8;  // 2 bytes per sample
  std::vector<unsigned char> bytes(static_cast<size_t>(nsamp) * stride, 0);
  std::vector<int> expected(static_cast<size_t>(nsamp * nchan));
  for (int s = 0; s < nsamp; ++s) {
    unsigned char* row = bytes.data() + static_cast<size_t>(s) * stride;
    for (int c = 0; c < nchan; ++c) {
      const int v = (s * 3 + c) % 4;
      expected[static_cast<size_t>(s * nchan + c)] = v;
      // SIGPROC / dspsr packing: LSB-first within each byte.
      const int byte_idx = c / 4;
      const int sub = c % 4;
      row[byte_idx] |= static_cast<unsigned char>(v << (2 * sub));
    }
  }
  {
    std::ofstream f(path, std::ios::binary);
    write_sigproc_header(f, nchan, 2, 0.00032, 1510.0, -1.09);
    f.write(reinterpret_cast<const char*>(bytes.data()),
            static_cast<std::streamsize>(bytes.size()));
  }
  auto r = vl::open_raw_data(path);
  CHECK(r->header().nbits == 2);
  CHECK(r->header().nchan == nchan);
  CHECK(r->header().nsamples == static_cast<uint64_t>(nsamp));
  std::vector<float> out(static_cast<size_t>(nsamp * nchan));
  CHECK(r->read(out.data(), static_cast<size_t>(nsamp)) == static_cast<size_t>(nsamp));
  for (size_t i = 0; i < out.size(); ++i) {
    CHECK_NEAR(out[i], static_cast<float>(expected[i]), 1e-6);
  }
  std::filesystem::remove(path);
}

// dspsr-style nifs=2 (PPQQ): per-sample layout [pol][chan], total = pol0+pol1.
void test_sigproc_nifs2_16bit() {
  const std::string path = temp_path("nifs2_16bit.fil");
  const int nchan = 4;
  const int nifs = 2;
  const int nsamp = 5;
  std::vector<int16_t> data(static_cast<size_t>(nsamp * nifs * nchan));
  for (int s = 0; s < nsamp; ++s)
    for (int p = 0; p < nifs; ++p)
      for (int c = 0; c < nchan; ++c)
        data[static_cast<size_t>((s * nifs + p) * nchan + c)] =
            static_cast<int16_t>(s * 100 + p * 1000 + c - 500);

  {
    std::ofstream f(path, std::ios::binary);
    write_sigproc_header(f, nchan, 16, 3.2e-5, 1475.5, -1.0, nifs);
    f.write(reinterpret_cast<const char*>(data.data()),
            static_cast<std::streamsize>(data.size() * sizeof(int16_t)));
  }

  auto r = vl::open_raw_data(path);
  const auto& h = r->header();
  CHECK(h.npol == 2);
  CHECK(h.pol_state == "PPQQ");
  CHECK(h.nchan == nchan);
  CHECK(h.nsamples == static_cast<uint64_t>(nsamp));

  std::vector<float> out(static_cast<size_t>(nsamp * nchan), -999.0f);
  CHECK(r->read(out.data(), static_cast<size_t>(nsamp)) == static_cast<size_t>(nsamp));
  for (int s = 0; s < nsamp; ++s)
    for (int c = 0; c < nchan; ++c) {
      const size_t i0 = static_cast<size_t>((s * nifs + 0) * nchan + c);
      const size_t i1 = static_cast<size_t>((s * nifs + 1) * nchan + c);
      const double expected = static_cast<double>(data[i0]) + static_cast<double>(data[i1]);
      CHECK_NEAR(out[static_cast<size_t>(s * nchan + c)], expected, 1e-3);
    }
  std::filesystem::remove(path);
}

// dspsr-style nifs=2 with 2-bit packing: bit stream runs over [pol][chan],
// LSB-first within bytes, two bytes per time sample here.
void test_sigproc_nifs2_2bit() {
  const std::string path = temp_path("nifs2_2bit.fil");
  const int nchan = 4;
  const int nifs = 2;
  const int nsamp = 4;
  const size_t stride = static_cast<size_t>(nifs * nchan * 2) / 8;  // 2 bytes
  std::vector<unsigned char> bytes(static_cast<size_t>(nsamp) * stride, 0);
  std::vector<int> vals(static_cast<size_t>(nsamp * nifs * nchan));
  for (int s = 0; s < nsamp; ++s) {
    unsigned char* row = bytes.data() + static_cast<size_t>(s) * stride;
    for (int p = 0; p < nifs; ++p)
      for (int c = 0; c < nchan; ++c) {
        const int k = p * nchan + c;
        const int v = (s + p * 2 + c) % 4;
        vals[static_cast<size_t>(s * nifs * nchan + k)] = v;
        row[k / 4] |= static_cast<unsigned char>(v << (2 * (k % 4)));
      }
  }
  {
    std::ofstream f(path, std::ios::binary);
    write_sigproc_header(f, nchan, 2, 1e-4, 400.0, -1.0, nifs);
    f.write(reinterpret_cast<const char*>(bytes.data()),
            static_cast<std::streamsize>(bytes.size()));
  }
  auto r = vl::open_raw_data(path);
  CHECK(r->header().npol == 2);
  CHECK(r->header().nsamples == static_cast<uint64_t>(nsamp));
  std::vector<float> out(static_cast<size_t>(nsamp * nchan), -999.0f);
  CHECK(r->read(out.data(), static_cast<size_t>(nsamp)) == static_cast<size_t>(nsamp));
  for (int s = 0; s < nsamp; ++s)
    for (int c = 0; c < nchan; ++c) {
      const int p0 = vals[static_cast<size_t>((s * nifs + 0) * nchan + c)];
      const int p1 = vals[static_cast<size_t>((s * nifs + 1) * nchan + c)];
      CHECK_NEAR(out[static_cast<size_t>(s * nchan + c)], static_cast<float>(p0 + p1), 1e-6);
    }
  std::filesystem::remove(path);
}

// dspsr-style nifs=4 (Coherence, e.g. AABB): total intensity = pol0 + pol1 only.
void test_sigproc_nifs4_coherence() {
  const std::string path = temp_path("nifs4_8bit.fil");
  const int nchan = 2;
  const int nifs = 4;
  const int nsamp = 3;
  std::vector<unsigned char> data(static_cast<size_t>(nsamp * nifs * nchan));
  for (int s = 0; s < nsamp; ++s)
    for (int p = 0; p < nifs; ++p)
      for (int c = 0; c < nchan; ++c)
        data[static_cast<size_t>((s * nifs + p) * nchan + c)] =
            static_cast<unsigned char>(10 + s * 10 + p * 3 + c);
  {
    std::ofstream f(path, std::ios::binary);
    write_sigproc_header(f, nchan, 8, 1e-4, 400.0, -1.0, nifs);
    f.write(reinterpret_cast<const char*>(data.data()),
            static_cast<std::streamsize>(data.size()));
  }
  auto r = vl::open_raw_data(path);
  CHECK(r->header().npol == 4);
  CHECK(r->header().pol_state == "Coherence");
  std::vector<float> out(static_cast<size_t>(nsamp * nchan), -999.0f);
  CHECK(r->read(out.data(), static_cast<size_t>(nsamp)) == static_cast<size_t>(nsamp));
  for (int s = 0; s < nsamp; ++s)
    for (int c = 0; c < nchan; ++c) {
      const int p0 = data[static_cast<size_t>((s * nifs + 0) * nchan + c)];
      const int p1 = data[static_cast<size_t>((s * nifs + 1) * nchan + c)];
      CHECK_NEAR(out[static_cast<size_t>(s * nchan + c)], static_cast<float>(p0 + p1), 1e-6);
    }
  std::filesystem::remove(path);
}

// ---------------- PSRFITS writer helpers (cfitsio) ----------------

void require_fits(int status, const std::string& ctx) {
  if (status != 0) {
    char msg[FLEN_STATUS] = {0};
    ffgerr(status, msg);
    throw std::runtime_error("cfitsio[" + ctx + "]: " + msg);
  }
}

void fits_wkey_str(fitsfile* f, const char* key, const char* val) {
  int status = 0;
  char buf[80];
  std::strncpy(buf, val, sizeof(buf) - 1);
  buf[sizeof(buf) - 1] = '\0';
  ffpky(f, TSTRING, key, buf, nullptr, &status);
  require_fits(status, key);
}
void fits_wkey_int(fitsfile* f, const char* key, int val) {
  int status = 0;
  ffpky(f, TINT, key, &val, nullptr, &status);
  require_fits(status, key);
}
void fits_wkey_dbl(fitsfile* f, const char* key, double val) {
  int status = 0;
  ffpky(f, TDOUBLE, key, &val, nullptr, &status);
  require_fits(status, key);
}

// Write a PSRFITS search-mode file with 16-bit integer DATA, npol=1.
void write_psrfits_16bit(const std::string& path, int nchan, int nsamp_per_row, int nrows,
                         double tbin, double zero_off, double scl, double offs, double wts) {
  fitsfile* f = nullptr;
  int status = 0;
  ffinit(&f, path.c_str(), &status);
  require_fits(status, "ffinit");
  ffcrim(f, BYTE_IMG, 0, nullptr, &status);
  require_fits(status, "create primary");
  fits_wkey_str(f, "TELESCOP", "FAKE");
  fits_wkey_str(f, "TARGNAME", "TESTPSR");
  fits_wkey_dbl(f, "RA", 180.0);
  fits_wkey_dbl(f, "DEC", -30.0);
  fits_wkey_dbl(f, "OBSFREQ", 300.0);
  fits_wkey_dbl(f, "OBSBW", static_cast<double>(nchan));
  fits_wkey_int(f, "OBSNCHAN", nchan);
  fits_wkey_int(f, "NPOL", 1);
  fits_wkey_int(f, "NBITS", 16);
  fits_wkey_dbl(f, "TBIN", tbin);
  fits_wkey_dbl(f, "MJD", 58000.25);
  fits_wkey_dbl(f, "ZERO_OFF", zero_off);
  fits_wkey_str(f, "OBS_MODE", "SEARCH");

  const int nfields = 7;
  std::string data_form = std::to_string(nsamp_per_row * nchan) + "I";
  std::string s_freq = std::to_string(nchan) + "D";
  std::string s_1e = std::to_string(nchan) + "E";
  char* ttype[] = {const_cast<char*>("TSUBINT"), const_cast<char*>("OFFSET"),
                   const_cast<char*>("DAT_FREQ"), const_cast<char*>("DAT_WTS"),
                   const_cast<char*>("DAT_OFFS"), const_cast<char*>("DAT_SCL"),
                   const_cast<char*>("DATA")};
  char* tform[] = {const_cast<char*>("1D"), const_cast<char*>("1D"),
                   const_cast<char*>(s_freq.c_str()), const_cast<char*>(s_1e.c_str()),
                   const_cast<char*>(s_1e.c_str()), const_cast<char*>(s_1e.c_str()),
                   const_cast<char*>(data_form.c_str())};

  ffcrtb(f, BINARY_TBL, nrows, nfields, ttype, tform, nullptr, "SUBINT", &status);
  require_fits(status, "create SUBINT");

  int col_tsub = 0, col_off = 0, col_freq = 0, col_wts = 0, col_offs = 0, col_scl = 0,
      col_data = 0;
  ffgcno(f, CASESEN, const_cast<char*>("TSUBINT"), &col_tsub, &status);
  ffgcno(f, CASESEN, const_cast<char*>("OFFSET"), &col_off, &status);
  ffgcno(f, CASESEN, const_cast<char*>("DAT_FREQ"), &col_freq, &status);
  ffgcno(f, CASESEN, const_cast<char*>("DAT_WTS"), &col_wts, &status);
  ffgcno(f, CASESEN, const_cast<char*>("DAT_OFFS"), &col_offs, &status);
  ffgcno(f, CASESEN, const_cast<char*>("DAT_SCL"), &col_scl, &status);
  ffgcno(f, CASESEN, const_cast<char*>("DATA"), &col_data, &status);
  require_fits(status, "column lookup");

  long dims[4] = {nchan, 1, 1, nsamp_per_row};
  ffptdm(f, col_data, 4, dims, &status);
  require_fits(status, "TDIM");

  std::vector<double> freqs(static_cast<size_t>(nchan));
  std::vector<float> wtsv(static_cast<size_t>(nchan), static_cast<float>(wts));
  std::vector<float> offsv(static_cast<size_t>(nchan), static_cast<float>(offs));
  std::vector<float> sclv(static_cast<size_t>(nchan), static_cast<float>(scl));
  for (int c = 0; c < nchan; ++c) {
    freqs[static_cast<size_t>(c)] = 300.0 + 0.5 - c;  // descending
  }
  std::vector<short> row_data(static_cast<size_t>(nsamp_per_row * nchan));

  for (int r = 0; r < nrows; ++r) {
    const LONGLONG row = r + 1;
    double tsub = tbin * nsamp_per_row;
    double offset = tbin * nsamp_per_row * r;
    for (int s = 0; s < nsamp_per_row; ++s)
      for (int c = 0; c < nchan; ++c)
        row_data[static_cast<size_t>(s * nchan + c)] =
            static_cast<short>(r * 1000 + s * 10 + c - 20);

    ffpcl(f, TDOUBLE, col_tsub, row, 1, 1, &tsub, &status);
    ffpcl(f, TDOUBLE, col_off, row, 1, 1, &offset, &status);
    ffpcl(f, TDOUBLE, col_freq, row, 1, nchan, freqs.data(), &status);
    ffpcl(f, TFLOAT, col_wts, row, 1, nchan, wtsv.data(), &status);
    ffpcl(f, TFLOAT, col_offs, row, 1, nchan, offsv.data(), &status);
    ffpcl(f, TFLOAT, col_scl, row, 1, nchan, sclv.data(), &status);
    ffpcl(f, TSHORT, col_data, row, 1, static_cast<LONGLONG>(row_data.size()),
          row_data.data(), &status);
    require_fits(status, "write row");
  }
  ffclos(f, &status);
  require_fits(status, "close");
}

void test_fits_16bit() {
  const std::string path = temp_path("roundtrip16.fits");
  const int nchan = 4, nsamp = 5, nrows = 2;
  const double tbin = 1e-4, zero_off = 1.0, scl = 0.5, offs = -2.0, wts = 1.0;
  write_psrfits_16bit(path, nchan, nsamp, nrows, tbin, zero_off, scl, offs, wts);

  auto r = vl::open_raw_data(path);
  const auto& h = r->header();
  CHECK(h.format == vl::DataFormat::Psrfits);
  CHECK(h.nchan == nchan);
  CHECK(h.npol == 1);
  CHECK(h.nbits == 16);
  CHECK_NEAR(h.tsamp, tbin, 1e-12);
  CHECK_NEAR(h.tstart_mjd, 58000.25, 1e-9);
  CHECK(h.source_name == "TESTPSR");
  CHECK(h.telescope == "FAKE");
  CHECK(h.obs_mode == "SEARCH");
  CHECK(h.has_coords);
  CHECK_NEAR(h.ra_deg, 180.0, 1e-9);
  CHECK_NEAR(h.dec_deg, -30.0, 1e-9);
  CHECK_NEAR(h.fch1, 300.5, 1e-9);
  CHECK_NEAR(h.foff, -1.0, 1e-9);
  CHECK_NEAR(h.fch_top, 300.5, 1e-9);
  CHECK_NEAR(h.fch_bottom, 297.5, 1e-9);
  CHECK(h.nsamples == static_cast<uint64_t>(nchan ? nrows * nsamp : 0));
  CHECK(h.nsubints == nrows);
  CHECK(h.spectra_per_subint == nsamp);
  CHECK_NEAR(h.time_per_subint, nsamp * tbin, 1e-12);
  CHECK_NEAR(h.zero_offset, zero_off, 1e-12);
  CHECK(h.fits_hdu_names.find("SUBINT") != std::string::npos);
  CHECK(h.fits_apply_scales && h.fits_apply_offsets && h.fits_apply_weights);
  CHECK(h.fits_data_col > 0);
  CHECK(h.pol_type == "Intensity");

  const size_t total = static_cast<size_t>(nrows * nsamp * nchan);
  std::vector<float> out(total + 8, -999.0f);
  const size_t got = r->read(out.data(), static_cast<size_t>(nrows * nsamp));
  CHECK(got == static_cast<size_t>(nrows * nsamp));
  for (int rr = 0; rr < nrows; ++rr) {
    for (int s = 0; s < nsamp; ++s) {
      for (int c = 0; c < nchan; ++c) {
        const double raw = rr * 1000 + s * 10 + c - 20;
        const double expected = ((raw + zero_off) * scl + offs) * wts;
        const size_t idx = static_cast<size_t>((rr * nsamp + s) * nchan + c);
        CHECK_NEAR(out[idx], expected, 1e-4);
      }
    }
  }
  CHECK(r->read(out.data(), 1) == 0);

  r->rewind();
  std::vector<float> chunk(static_cast<size_t>(nchan * 3));
  CHECK(r->read(chunk.data(), 3) == 3);
  CHECK_NEAR(chunk[0], ((-20.0 + zero_off) * scl + offs) * wts, 1e-4);
  std::filesystem::remove(path);
}

// PSRFITS with 2 polarizations and per-(pol,chan) scales.
void test_fits_npol2() {
  const std::string path = temp_path("npol2.fits");
  const int nchan = 2, npol = 2, nsamp = 3;
  const double tbin = 2e-4;

  fitsfile* f = nullptr;
  int status = 0;
  ffinit(&f, path.c_str(), &status);
  require_fits(status, "ffinit");
  ffcrim(f, BYTE_IMG, 0, nullptr, &status);
  require_fits(status, "primary");
  fits_wkey_str(f, "TELESCOP", "FAKE");
  fits_wkey_str(f, "TARGNAME", "POLTEST");
  fits_wkey_int(f, "OBSNCHAN", nchan);
  fits_wkey_int(f, "NPOL", npol);
  fits_wkey_int(f, "NBITS", 16);
  fits_wkey_dbl(f, "TBIN", tbin);
  fits_wkey_dbl(f, "MJD", 59000.0);
  fits_wkey_str(f, "OBS_MODE", "SEARCH");

  const int nfields = 7;
  std::string freq_f = std::to_string(nchan) + "D";
  std::string wts_f = std::to_string(nchan) + "E";
  std::string scl_f = std::to_string(npol * nchan) + "E";
  std::string data_f = std::to_string(nsamp * npol * nchan) + "I";
  char* ttype[] = {const_cast<char*>("TSUBINT"), const_cast<char*>("OFFSET"),
                   const_cast<char*>("DAT_FREQ"), const_cast<char*>("DAT_WTS"),
                   const_cast<char*>("DAT_OFFS"), const_cast<char*>("DAT_SCL"),
                   const_cast<char*>("DATA")};
  char* tform[] = {const_cast<char*>("1D"), const_cast<char*>("1D"),
                   const_cast<char*>(freq_f.c_str()), const_cast<char*>(wts_f.c_str()),
                   const_cast<char*>(scl_f.c_str()), const_cast<char*>(scl_f.c_str()),
                   const_cast<char*>(data_f.c_str())};
  ffcrtb(f, BINARY_TBL, 1, nfields, ttype, tform, nullptr, "SUBINT", &status);
  require_fits(status, "create table");

  int col_tsub = 0, col_off = 0, col_freq = 0, col_wts = 0, col_offs = 0, col_scl = 0,
      col_data = 0;
  ffgcno(f, CASESEN, const_cast<char*>("TSUBINT"), &col_tsub, &status);
  ffgcno(f, CASESEN, const_cast<char*>("OFFSET"), &col_off, &status);
  ffgcno(f, CASESEN, const_cast<char*>("DAT_FREQ"), &col_freq, &status);
  ffgcno(f, CASESEN, const_cast<char*>("DAT_WTS"), &col_wts, &status);
  ffgcno(f, CASESEN, const_cast<char*>("DAT_OFFS"), &col_offs, &status);
  ffgcno(f, CASESEN, const_cast<char*>("DAT_SCL"), &col_scl, &status);
  ffgcno(f, CASESEN, const_cast<char*>("DATA"), &col_data, &status);
  require_fits(status, "cols");

  long dims[4] = {nchan, npol, 1, nsamp};
  ffptdm(f, col_data, 4, dims, &status);
  require_fits(status, "TDIM");

  double tsub = tbin * nsamp, offset = 0.0;
  double freqs[2] = {350.5, 349.5};
  float wts[2] = {1.0f, 0.5f};
  float offs[4] = {0.0f, 0.0f, 1.0f, 1.0f};
  float scl[4] = {1.0f, 1.0f, 2.0f, 2.0f};
  // raw layout [sample][pol][chan]
  std::vector<short> data(static_cast<size_t>(nsamp * npol * nchan));
  for (int s = 0; s < nsamp; ++s)
    for (int p = 0; p < npol; ++p)
      for (int c = 0; c < nchan; ++c)
        data[static_cast<size_t>((s * npol + p) * nchan + c)] =
            static_cast<short>(s * 100 + p * 10 + c);

  ffpcl(f, TDOUBLE, col_tsub, 1, 1, 1, &tsub, &status);
  ffpcl(f, TDOUBLE, col_off, 1, 1, 1, &offset, &status);
  ffpcl(f, TDOUBLE, col_freq, 1, 1, nchan, freqs, &status);
  ffpcl(f, TFLOAT, col_wts, 1, 1, nchan, wts, &status);
  ffpcl(f, TFLOAT, col_offs, 1, 1, npol * nchan, offs, &status);
  ffpcl(f, TFLOAT, col_scl, 1, 1, npol * nchan, scl, &status);
  ffpcl(f, TSHORT, col_data, 1, 1, static_cast<LONGLONG>(data.size()), data.data(), &status);
  require_fits(status, "write row");
  ffclos(f, &status);
  require_fits(status, "close");

  auto r = vl::open_raw_data(path);
  const auto& h = r->header();
  CHECK(h.npol == 2);
  CHECK(h.nchan == nchan);
  CHECK(h.nsamples == static_cast<uint64_t>(nsamp));
  std::vector<float> out(static_cast<size_t>(nsamp * nchan), -999.0f);
  CHECK(r->read(out.data(), static_cast<size_t>(nsamp)) == static_cast<size_t>(nsamp));
  for (int s = 0; s < nsamp; ++s) {
    for (int c = 0; c < nchan; ++c) {
      double sum = 0.0;
      for (int p = 0; p < npol; ++p) {
        const double raw = s * 100 + p * 10 + c;
        const double v = (raw * scl[p * nchan + c] + offs[p * nchan + c]) * wts[c];
        sum += v;
      }
      const double expected = sum / npol;
      CHECK_NEAR(out[static_cast<size_t>(s * nchan + c)], expected, 1e-3);
    }
  }
  std::filesystem::remove(path);
}

// PSRFITS with 4-bit packed DATA bytes (column type 'B').
void test_fits_4bit_packed() {
  const std::string path = temp_path("packed4.fits");
  const int nchan = 4, nsamp = 4;
  const int bytes_per_samp = nchan * 4 / 8;  // 2
  const double tbin = 1e-4;

  fitsfile* f = nullptr;
  int status = 0;
  ffinit(&f, path.c_str(), &status);
  require_fits(status, "ffinit");
  ffcrim(f, BYTE_IMG, 0, nullptr, &status);
  require_fits(status, "primary");
  fits_wkey_str(f, "TELESCOP", "FAKE");
  fits_wkey_str(f, "TARGNAME", "PACKTEST");
  fits_wkey_int(f, "OBSNCHAN", nchan);
  fits_wkey_int(f, "NPOL", 1);
  fits_wkey_int(f, "NBITS", 4);
  fits_wkey_dbl(f, "TBIN", tbin);
  fits_wkey_dbl(f, "MJD", 59500.0);
  fits_wkey_str(f, "OBS_MODE", "SEARCH");

  std::string freq_f = std::to_string(nchan) + "D";
  std::string wts_f = std::to_string(nchan) + "E";
  std::string data_f = std::to_string(nsamp * bytes_per_samp) + "B";
  char* ttype[] = {const_cast<char*>("TSUBINT"), const_cast<char*>("OFFSET"),
                   const_cast<char*>("DAT_FREQ"), const_cast<char*>("DAT_WTS"),
                   const_cast<char*>("DAT_OFFS"), const_cast<char*>("DAT_SCL"),
                   const_cast<char*>("DATA")};
  char* tform[] = {const_cast<char*>("1D"), const_cast<char*>("1D"),
                   const_cast<char*>(freq_f.c_str()), const_cast<char*>(wts_f.c_str()),
                   const_cast<char*>(wts_f.c_str()), const_cast<char*>(wts_f.c_str()),
                   const_cast<char*>(data_f.c_str())};
  ffcrtb(f, BINARY_TBL, 1, 7, ttype, tform, nullptr, "SUBINT", &status);
  require_fits(status, "create table");

  int col_tsub = 0, col_off = 0, col_freq = 0, col_wts = 0, col_offs = 0, col_scl = 0,
      col_data = 0;
  ffgcno(f, CASESEN, const_cast<char*>("TSUBINT"), &col_tsub, &status);
  ffgcno(f, CASESEN, const_cast<char*>("OFFSET"), &col_off, &status);
  ffgcno(f, CASESEN, const_cast<char*>("DAT_FREQ"), &col_freq, &status);
  ffgcno(f, CASESEN, const_cast<char*>("DAT_WTS"), &col_wts, &status);
  ffgcno(f, CASESEN, const_cast<char*>("DAT_OFFS"), &col_offs, &status);
  ffgcno(f, CASESEN, const_cast<char*>("DAT_SCL"), &col_scl, &status);
  ffgcno(f, CASESEN, const_cast<char*>("DATA"), &col_data, &status);
  require_fits(status, "cols");

  long dims[4] = {bytes_per_samp, 1, 1, nsamp};
  ffptdm(f, col_data, 4, dims, &status);
  require_fits(status, "TDIM");

  double tsub = tbin * nsamp, offset = 0.0;
  double freqs[4] = {200.5, 199.5, 198.5, 197.5};
  float ones[4] = {1.0f, 1.0f, 1.0f, 1.0f};
  float zeros[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  std::vector<unsigned char> packed(static_cast<size_t>(nsamp * bytes_per_samp), 0);
  for (int s = 0; s < nsamp; ++s) {
    for (int c = 0; c < nchan; ++c) {
      const int v = (s + c) % 16;
      const int byte_idx = s * bytes_per_samp + c / 2;
      const int shift = (c % 2 == 0) ? 4 : 0;
      packed[static_cast<size_t>(byte_idx)] |= static_cast<unsigned char>(v << shift);
    }
  }
  ffpcl(f, TDOUBLE, col_tsub, 1, 1, 1, &tsub, &status);
  ffpcl(f, TDOUBLE, col_off, 1, 1, 1, &offset, &status);
  ffpcl(f, TDOUBLE, col_freq, 1, 1, nchan, freqs, &status);
  ffpcl(f, TFLOAT, col_wts, 1, 1, nchan, ones, &status);
  ffpcl(f, TFLOAT, col_offs, 1, 1, nchan, zeros, &status);
  ffpcl(f, TFLOAT, col_scl, 1, 1, nchan, ones, &status);
  ffpcl(f, TBYTE, col_data, 1, 1, static_cast<LONGLONG>(packed.size()), packed.data(), &status);
  require_fits(status, "write row");
  ffclos(f, &status);
  require_fits(status, "close");

  auto r = vl::open_raw_data(path);
  CHECK(r->header().nbits == 4);
  CHECK(r->header().nsamples == static_cast<uint64_t>(nsamp));
  std::vector<float> out(static_cast<size_t>(nsamp * nchan), -999.0f);
  CHECK(r->read(out.data(), static_cast<size_t>(nsamp)) == static_cast<size_t>(nsamp));
  for (int s = 0; s < nsamp; ++s)
    for (int c = 0; c < nchan; ++c) {
      const int expected = (s + c) % 16;
      CHECK_NEAR(out[static_cast<size_t>(s * nchan + c)], static_cast<float>(expected), 1e-6);
    }
  std::filesystem::remove(path);
}

// Optional fixture: peasoup's tutorial.fil (2-bit, 64 chan, P=250 ms, DM=30).
void test_tutorial_fil(const std::string& path) {
  auto r = vl::open_raw_data(path);
  const auto& h = r->header();
  CHECK(h.format == vl::DataFormat::Sigproc);
  CHECK(h.nchan == 64);
  CHECK(h.nbits == 2);
  CHECK_NEAR(h.tsamp, 0.00032, 1e-12);
  CHECK_NEAR(h.fch1, 1510.0, 1e-9);
  CHECK_NEAR(h.foff, -1.09, 1e-9);
  CHECK(h.nsamples == 187520);

  std::vector<float> buf(65536 * 64);
  uint64_t total = 0;
  float vmin = 1e30f, vmax = -1e30f;
  while (true) {
    const size_t got = r->read(buf.data(), 65536);
    if (got == 0) break;
    total += got;
    for (size_t i = 0; i < got * 64; ++i) {
      if (!std::isfinite(buf[i])) {
        CHECK(false && "non-finite value in tutorial.fil");
        break;
      }
      if (buf[i] < vmin) vmin = buf[i];
      if (buf[i] > vmax) vmax = buf[i];
    }
  }
  CHECK(total == 187520);
  CHECK(vmin >= 0.0f && vmax <= 3.0f);
}

}  // namespace

int main() {
  struct Test {
    const char* name;
    std::function<void()> fn;
  };
  const std::vector<Test> tests = {
      {"sigproc_16bit", test_sigproc_16bit},
      {"sigproc_2bit", test_sigproc_2bit},
      {"sigproc_nifs2_16bit", test_sigproc_nifs2_16bit},
      {"sigproc_nifs2_2bit", test_sigproc_nifs2_2bit},
      {"sigproc_nifs4_coherence", test_sigproc_nifs4_coherence},
      {"fits_16bit", test_fits_16bit},
      {"fits_npol2", test_fits_npol2},
      {"fits_4bit_packed", test_fits_4bit_packed},
  };

  for (const auto& t : tests) {
    const int before = g_failures;
    try {
      t.fn();
      std::cout << (g_failures == before ? "[PASS] " : "[FAIL] ") << t.name << "\n";
    } catch (const std::exception& e) {
      std::cerr << "[ERROR] " << t.name << ": " << e.what() << "\n";
      ++g_failures;
    }
  }

  if (const char* tut = std::getenv("VL_TUTORIAL_FIL")) {
    const int before = g_failures;
    try {
      test_tutorial_fil(tut);
      std::cout << (g_failures == before ? "[PASS] " : "[FAIL] ") << "tutorial_fil\n";
    } catch (const std::exception& e) {
      std::cerr << "[ERROR] tutorial_fil: " << e.what() << "\n";
      ++g_failures;
    }
  } else {
    std::cout << "[SKIP] tutorial_fil (set VL_TUTORIAL_FIL to enable)\n";
  }

  if (g_failures) {
    std::cerr << g_failures << " check(s) failed\n";
    return 1;
  }
  std::cout << "All tests passed\n";
  return 0;
}
