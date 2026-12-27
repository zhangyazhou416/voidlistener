#include "voidlistener/core/rfi_mask.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace vl {
namespace {

std::string read_file(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("RfiMask: cannot open report: " + path);
  std::ostringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

// Find the opening '[' of the array value for "key".
size_t find_array_start(const std::string& s, const std::string& key) {
  const std::string pat = "\"" + key + "\"";
  size_t pos = s.find(pat);
  if (pos == std::string::npos) {
    throw std::runtime_error("RfiMask: key not found: " + key);
  }
  pos = s.find('[', pos + pat.size());
  if (pos == std::string::npos) {
    throw std::runtime_error("RfiMask: array not found for key: " + key);
  }
  return pos;
}

void skip_ws(const std::string& s, size_t& pos) {
  while (pos < s.size() && std::isspace(static_cast<unsigned char>(s[pos]))) ++pos;
}

std::vector<double> parse_flat_numbers(const std::string& s, size_t pos) {
  std::vector<double> out;
  if (pos >= s.size() || s[pos] != '[') return out;
  ++pos;
  while (pos < s.size()) {
    skip_ws(s, pos);
    if (pos >= s.size()) break;
    if (s[pos] == ']') {
      ++pos;
      break;
    }
    if (s[pos] == ',') {
      ++pos;
      continue;
    }
    char* endp = nullptr;
    const double v = std::strtod(s.c_str() + pos, &endp);
    if (endp == s.c_str() + pos) {
      ++pos;
      continue;
    }
    out.push_back(v);
    pos = static_cast<size_t>(endp - s.c_str());
  }
  return out;
}

std::vector<int> parse_flat_ints(const std::string& s, size_t pos) {
  std::vector<int> out;
  const auto nums = parse_flat_numbers(s, pos);
  out.reserve(nums.size());
  for (double v : nums) out.push_back(static_cast<int>(std::llround(v)));
  return out;
}

std::vector<std::vector<int>> parse_matrix_ints(const std::string& s, size_t pos) {
  std::vector<std::vector<int>> rows;
  if (pos >= s.size() || s[pos] != '[') return rows;
  ++pos;
  while (pos < s.size()) {
    skip_ws(s, pos);
    if (pos >= s.size()) break;
    if (s[pos] == ']') {
      ++pos;
      break;
    }
    if (s[pos] == ',') {
      ++pos;
      continue;
    }
    if (s[pos] == '[') {
      rows.push_back(parse_flat_ints(s, pos));
      // advance pos past the row that was parsed
      pos = s.find(']', pos);
      if (pos == std::string::npos) break;
      ++pos;
      continue;
    }
    ++pos;
  }
  return rows;
}

double parse_number_key(const std::string& s, const std::string& key) {
  const std::string pat = "\"" + key + "\"";
  size_t pos = s.find(pat);
  if (pos == std::string::npos) {
    throw std::runtime_error("RfiMask: scalar key not found: " + key);
  }
  pos = s.find(':', pos + pat.size());
  if (pos == std::string::npos) {
    throw std::runtime_error("RfiMask: malformed scalar key: " + key);
  }
  ++pos;
  skip_ws(s, pos);
  char* endp = nullptr;
  const double v = std::strtod(s.c_str() + pos, &endp);
  if (endp == s.c_str() + pos) {
    throw std::runtime_error("RfiMask: invalid scalar value for: " + key);
  }
  return v;
}

}  // namespace

RfiMask RfiMask::load_json(const std::string& path) {
  const std::string s = read_file(path);
  RfiMask m;

  m.block_dur_s_ = parse_number_key(s, "block_time_s");
  if (!(m.block_dur_s_ > 0.0)) {
    throw std::runtime_error("RfiMask: invalid block_time_s");
  }
  m.ntime_ = static_cast<int>(std::llround(parse_number_key(s, "n_time_blocks")));

  const auto times = parse_flat_numbers(s, find_array_start(s, "block_times_s"));
  if (static_cast<int>(times.size()) != m.ntime_) {
    throw std::runtime_error("RfiMask: block_times_s length != n_time_blocks");
  }
  m.block_times_s_ = times;

  auto zapped = parse_flat_ints(s, find_array_start(s, "chan_zapped"));
  if (zapped.empty()) {
    // Fall back to zapped_channels list if chan_zapped is absent.
    const size_t pos = s.find("\"zapped_channels\"");
    if (pos != std::string::npos) {
      zapped = parse_flat_ints(s, s.find('[', pos));
    }
  }
  // Matrix rows give the channel count if chan_zapped is missing.
  auto rows = parse_matrix_ints(s, find_array_start(s, "mask_matrix"));
  if (!rows.empty()) {
    m.nchan_ = static_cast<int>(rows.front().size());
  } else {
    const size_t pos = s.find("\"chan_freqs\"");
    if (pos != std::string::npos) {
      m.nchan_ = static_cast<int>(parse_flat_numbers(s, s.find('[', pos)).size());
    }
  }
  if (m.nchan_ <= 0) throw std::runtime_error("RfiMask: cannot determine nchan");

  m.chan_keep_.assign(static_cast<size_t>(m.nchan_), 1);
  bool zapped_is_flags = false;
  if (static_cast<int>(zapped.size()) == m.nchan_) {
    // chan_zapped is a per-channel 0/1 flag array.
    zapped_is_flags = true;
    for (int c = 0; c < m.nchan_; ++c) {
      if (zapped[static_cast<size_t>(c)] != 0) m.chan_keep_[static_cast<size_t>(c)] = 0;
    }
  } else {
    for (int c : zapped) {
      if (c >= 0 && c < m.nchan_) m.chan_keep_[static_cast<size_t>(c)] = 0;
    }
  }
  // Prefer the explicit zapped_channels index list (rfi.zapped_channels) when present.
  {
    const size_t pos = s.find("\"zapped_channels\"");
    if (pos != std::string::npos) {
      const auto idx_list = parse_flat_ints(s, s.find('[', pos));
      if (idx_list.size() < zapped.size() || zapped_is_flags) {
        m.chan_keep_.assign(static_cast<size_t>(m.nchan_), 1);
        for (int c : idx_list) {
          if (c >= 0 && c < m.nchan_) m.chan_keep_[static_cast<size_t>(c)] = 0;
        }
      }
    }
  }
  // If no zapped info was present, derive zapped channels from mask rows.
  if (zapped.empty()) {
    for (int c = 0; c < m.nchan_; ++c) {
      bool all_masked = !rows.empty();
      for (const auto& r : rows) {
        if (c >= static_cast<int>(r.size()) || r[static_cast<size_t>(c)] != 0) {
          all_masked = false;
          break;
        }
      }
      if (all_masked) m.chan_keep_[static_cast<size_t>(c)] = 0;
    }
  }

  m.masked_channels_per_block_.resize(static_cast<size_t>(m.ntime_));
  if (!rows.empty()) {
    if (static_cast<int>(rows.size()) != m.ntime_) {
      throw std::runtime_error("RfiMask: mask_matrix rows != n_time_blocks");
    }
    for (int b = 0; b < m.ntime_; ++b) {
      const auto& r = rows[static_cast<size_t>(b)];
      for (int c = 0; c < m.nchan_; ++c) {
        const bool keep = c < static_cast<int>(r.size()) ? (r[static_cast<size_t>(c)] != 0)
                                                          : true;
        if (!keep && m.chan_keep_[static_cast<size_t>(c)]) {
          m.masked_channels_per_block_[static_cast<size_t>(b)].push_back(c);
          ++m.masked_blocks_;
        }
      }
    }
  }
  return m;
}

std::vector<unsigned char> RfiMask::time_chan_keep() const {
  std::vector<unsigned char> out(static_cast<size_t>(ntime_) * nchan_, 1);
  for (int b = 0; b < ntime_; ++b) {
    for (int c : masked_channels_per_block_[static_cast<size_t>(b)]) {
      out[static_cast<size_t>(b) * nchan_ + c] = 0;
    }
  }
  return out;
}

void RfiMask::add_zapped_channels(std::vector<int>& zap_list) const {
  for (int c = 0; c < nchan_; ++c) {
    if (!chan_keep_[static_cast<size_t>(c)]) {
      zap_list.push_back(c);
    }
  }
}

void RfiMask::apply(float* data, size_t nsamples, uint64_t global_offset, double tsamp) const {
  if (nsamples == 0 || nchan_ <= 0 || ntime_ <= 0 || masked_blocks_ == 0) return;
  const double t_first = static_cast<double>(global_offset) * tsamp;
  // Block times are block start times; each block covers [t_b, t_b + dur).
  size_t j = static_cast<size_t>(std::upper_bound(block_times_s_.begin(),
                                                  block_times_s_.end(), t_first) -
                                 block_times_s_.begin());
  if (j > 0) --j;
  for (size_t i = 0; i < nsamples; ++i) {
    const double t = static_cast<double>(global_offset + i) * tsamp;
    while (j + 1 < block_times_s_.size() && block_times_s_[j + 1] <= t) ++j;
    if (t < block_times_s_[j]) continue;
    if (t >= block_times_s_[j] + block_dur_s_ * 1.001) continue;
    const auto& chans = masked_channels_per_block_[j];
    if (chans.empty()) continue;
    float* row = data + i * static_cast<size_t>(nchan_);
    for (int c : chans) row[c] = 0.0f;
  }
}

}  // namespace vl
