#include "voidlistener/core/gpu_processor.hpp"

#include <cuda_runtime.h>
#include <cufft.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace vl {
namespace {

void check_cuda(cudaError_t err, const char* what) {
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string("CUDA error in ") + what + ": " +
                             cudaGetErrorString(err));
  }
}

template <typename T>
struct DeviceBuffer {
  T* ptr = nullptr;
  size_t cap = 0;

  DeviceBuffer() = default;
  ~DeviceBuffer() {
    if (ptr) cudaFree(ptr);
  }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  void ensure(size_t n) {
    if (n <= cap) return;
    if (ptr) {
      check_cuda(cudaFree(ptr), "cudaFree");
      ptr = nullptr;
      cap = 0;
    }
    check_cuda(cudaMalloc(reinterpret_cast<void**>(&ptr), n * sizeof(T)), "cudaMalloc");
    cap = n;
  }
  void zero(size_t n) {
    ensure(n);
    check_cuda(cudaMemset(ptr, 0, n * sizeof(T)), "cudaMemset");
  }
};

// ---------------------------------------------------------------- kernels

// Transpose sample-major [nsamp][nchan] -> channel-major [nchan][nsamp].
__global__ void transpose_kernel(const float* __restrict__ in, float* __restrict__ out,
                                 int nsamp, int nchan) {
  __shared__ float tile[32][33];
  const int bx = blockIdx.x * 32;  // channel block
  const int by = blockIdx.y * 32;  // sample block
  const int tx = threadIdx.x;
  const int ty = threadIdx.y;

  const int sample_in = by + ty;
  const int chan_in = bx + tx;
  if (sample_in < nsamp && chan_in < nchan) {
    tile[ty][tx] = in[static_cast<size_t>(sample_in) * nchan + chan_in];
  }
  __syncthreads();

  const int chan_out = bx + ty;
  const int sample_out = by + tx;
  if (chan_out < nchan && sample_out < nsamp) {
    out[static_cast<size_t>(chan_out) * nsamp + sample_out] = tile[tx][ty];
  }
}

// Per-channel, per-time-block sums for RFI statistics.
__global__ void block_stats_kernel(const float* __restrict__ ch, int nsamp, int nchan,
                                   int nblocks, int block_len, double* __restrict__ bsum,
                                   double* __restrict__ bsumsq) {
  const int c = blockIdx.y;
  const int b = blockIdx.x;
  const int start = b * block_len;
  const int end = min(nsamp, start + block_len);
  double s = 0.0, sq = 0.0;
  const float* row = ch + static_cast<size_t>(c) * nsamp;
  for (int i = start + threadIdx.x; i < end; i += blockDim.x) {
    const float v = row[i];
    s += v;
    sq += static_cast<double>(v) * v;
  }
  __shared__ double ss[256];
  __shared__ double ssq[256];
  ss[threadIdx.x] = s;
  ssq[threadIdx.x] = sq;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      ss[threadIdx.x] += ss[threadIdx.x + stride];
      ssq[threadIdx.x] += ssq[threadIdx.x + stride];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    const size_t idx = static_cast<size_t>(c) * nblocks + b;
    bsum[idx] = ss[0];
    bsumsq[idx] = ssq[0];
  }
}

// Normalize with channel + time-block RFI masks (masked samples -> 0).
__global__ void normalize_masked_kernel(float* __restrict__ ch, int nsamp, int nchan,
                                        const float* __restrict__ means,
                                        const float* __restrict__ rms,
                                        const unsigned char* __restrict__ chan_mask,
                                        const unsigned char* __restrict__ block_mask,
                                        int nblocks, int block_len, int do_normalize) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int c = blockIdx.y;
  if (i >= nsamp || c >= nchan) return;
  float* ptr = ch + static_cast<size_t>(c) * nsamp + i;
  if (!chan_mask[c] || rms[c] <= 0.0f) {
    *ptr = 0.0f;
    return;
  }
  int blk = i / block_len;
  if (blk >= nblocks) blk = nblocks - 1;
  if (!block_mask[static_cast<size_t>(c) * nblocks + blk]) {
    *ptr = 0.0f;
    return;
  }
  if (do_normalize) *ptr = (*ptr - means[c]) / rms[c];
}

// Per-channel mean and rms over a channel-major [nchan][nsamp] buffer.
__global__ void channel_stats_kernel(const float* __restrict__ ch, int nsamp,
                                     float* __restrict__ means, float* __restrict__ rms) {
  const int c = blockIdx.x;
  double sum = 0.0;
  double sumsq = 0.0;
  const float* row = ch + static_cast<size_t>(c) * nsamp;
  for (int i = threadIdx.x; i < nsamp; i += blockDim.x) {
    const float v = row[i];
    sum += v;
    sumsq += static_cast<double>(v) * v;
  }
  __shared__ double ssum[256];
  __shared__ double ssq[256];
  ssum[threadIdx.x] = sum;
  ssq[threadIdx.x] = sumsq;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) {
      ssum[threadIdx.x] += ssum[threadIdx.x + s];
      ssq[threadIdx.x] += ssq[threadIdx.x + s];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    const double m = ssum[0] / static_cast<double>(nsamp);
    double var = ssq[0] / static_cast<double>(nsamp) - m * m;
    if (!(var > 0.0)) var = 0.0;
    means[c] = static_cast<float>(m);
    rms[c] = static_cast<float>(std::sqrt(var));
  }
}

// Combine user zap mask with automatic checks (finite, non-zero rms).
__global__ void build_mask_kernel(const float* __restrict__ rms, int nchan,
                                  const unsigned char* __restrict__ user_mask,
                                  unsigned char* __restrict__ mask) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= nchan) return;
  const float r = rms[c];
  mask[c] = (user_mask[c] && isfinite(r) && r > 0.0f) ? 1 : 0;
}

// Per-channel baseline subtraction + rms normalization; masked channels -> 0.
__global__ void normalize_kernel(float* __restrict__ ch, int nsamp, int nchan,
                                 const float* __restrict__ means,
                                 const float* __restrict__ rms,
                                 const unsigned char* __restrict__ mask,
                                 int do_normalize) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int c = blockIdx.y;
  if (i >= nsamp || c >= nchan) return;
  float* ptr = ch + static_cast<size_t>(c) * nsamp + i;
  if (!mask[c] || rms[c] <= 0.0f) {
    *ptr = 0.0f;
    return;
  }
  if (do_normalize) {
    *ptr = (*ptr - means[c]) / rms[c];
  }
}

// Subtract the mean across active channels from each time sample (zero-DM).
__global__ void zero_dm_kernel(float* __restrict__ ch, int nsamp, int nchan,
                               const unsigned char* __restrict__ mask,
                               const float* __restrict__ active_count_dev) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= nsamp) return;
  float sum = 0.0f;
  for (int c = 0; c < nchan; ++c) {
    if (mask[c]) sum += ch[static_cast<size_t>(c) * nsamp + i];
  }
  const float cnt = active_count_dev[0];
  if (cnt <= 0.0f) return;
  const float mean = sum / cnt;
  for (int c = 0; c < nchan; ++c) {
    if (mask[c]) ch[static_cast<size_t>(c) * nsamp + i] -= mean;
  }
}

// Count active channels (single block, small nchan).
__global__ void count_active_kernel(const unsigned char* __restrict__ mask, int nchan,
                                    float* __restrict__ out) {
  float n = 0.0f;
  for (int c = threadIdx.x; c < nchan; c += blockDim.x) n += (mask[c] ? 1.0f : 0.0f);
  __shared__ float s[256];
  s[threadIdx.x] = n;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) s[threadIdx.x] += s[threadIdx.x + stride];
    __syncthreads();
  }
  if (threadIdx.x == 0) out[0] = s[0];
}

// Dedisperse channel-major data for ndm trials.
// shifts: [ndm][nchan] in samples (>= 0), relative to the reference frequency.
__global__ void dedisperse_kernel(const float* __restrict__ ch,
                                  const float* __restrict__ shifts,
                                  float* __restrict__ out, int nchan, int nsamp_in,
                                  int out_len, int ndm, int out_stride) {
  const int dm = blockIdx.y;
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= out_len || dm >= ndm) return;
  const float* sh = shifts + static_cast<size_t>(dm) * nchan;
  float sum = 0.0f;
  for (int c = 0; c < nchan; ++c) {
    const float s = sh[c];
    const int i = static_cast<int>(s);  // shifts >= 0
    const float f = s - static_cast<float>(i);
    const float* row = ch + static_cast<size_t>(c) * nsamp_in;
    const int p = t + i;
    if (p < nsamp_in) {
      const float v0 = row[p];
      sum += v0 * (1.0f - f);
      if (f > 0.0f && p + 1 < nsamp_in) sum += row[p + 1] * f;
    }
  }
  out[static_cast<size_t>(dm) * out_stride + t] = sum;
}

// Fold dedispersed series into nbins profiles, accumulating into global profiles.
__global__ void fold_kernel(const float* __restrict__ dedisp, int len, long long global_start,
                            double t0_mod, double tsamp, double period, int nbins,
                            float* __restrict__ profiles, int ndm) {
  extern __shared__ float sprof[];
  const int dm = blockIdx.y;
  for (int b = threadIdx.x; b < nbins; b += blockDim.x) sprof[b] = 0.0f;
  __syncthreads();
  if (dm >= ndm) return;
  const float* d = dedisp + static_cast<size_t>(dm) * len;
  const double inv_period = 1.0 / period;
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;
  for (int t = tid; t < len; t += stride) {
    double ph = (t0_mod + static_cast<double>(t) * tsamp) * inv_period;
    ph -= floor(ph);
    int bin = static_cast<int>(ph * nbins);
    if (bin < 0) bin = 0;
    if (bin >= nbins) bin = nbins - 1;
    atomicAdd(&sprof[bin], d[t]);
  }
  __syncthreads();
  float* dst = profiles + static_cast<size_t>(dm) * nbins;
  for (int b = threadIdx.x; b < nbins; b += blockDim.x) {
    const float v = sprof[b];
    if (v != 0.0f) atomicAdd(&dst[b], v);
  }
  (void)global_start;
}

// ---------------------------------------------------------------- search kernels

// |FT|^2 for batch rows of nfreq complex bins.
__global__ void power_spectrum_kernel(const cufftComplex* __restrict__ fc,
                                      float* __restrict__ power, int nfreq, int batch) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t total = static_cast<size_t>(batch) * nfreq;
  if (idx >= total) return;
  const float re = fc[idx].x;
  const float im = fc[idx].y;
  power[idx] = re * re + im * im;
}

// Mean power in each of nblocks frequency blocks, per DM row.
__global__ void block_mean_kernel(const float* __restrict__ power, int nfreq, int nblocks,
                                  int block_len, float* __restrict__ block_means) {
  const int row = blockIdx.y;
  const int blk = blockIdx.x;
  const int start = blk * block_len;
  const int end = min(nfreq, start + block_len);
  double sum = 0.0;
  const float* row_ptr = power + static_cast<size_t>(row) * nfreq;
  for (int k = start + threadIdx.x; k < end; k += blockDim.x) sum += row_ptr[k];
  __shared__ double s[256];
  s[threadIdx.x] = sum;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) s[threadIdx.x] += s[threadIdx.x + stride];
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    const int count = end - start;
    block_means[static_cast<size_t>(row) * nblocks + blk] =
        count > 0 ? static_cast<float>(s[0] / count) : 1.0f;
  }
}

// Divide the power spectrum by a linearly interpolated block-mean baseline.
__global__ void normalize_spectrum_kernel(const float* __restrict__ power,
                                          const float* __restrict__ block_means,
                                          float* __restrict__ pn, int nfreq, int nblocks,
                                          int block_len, int batch) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t total = static_cast<size_t>(batch) * nfreq;
  if (idx >= total) return;
  const int row = static_cast<int>(idx / static_cast<size_t>(nfreq));
  const int k = static_cast<int>(idx % static_cast<size_t>(nfreq));
  const float* means = block_means + static_cast<size_t>(row) * nblocks;
  const int blk = min(k / block_len, nblocks - 1);
  const float center = (static_cast<float>(blk) + 0.5f) * static_cast<float>(block_len);
  float smooth;
  if (k <= center || blk == 0) {
    if (blk == 0) {
      smooth = means[0];
    } else {
      const float cprev = (static_cast<float>(blk) - 0.5f) * static_cast<float>(block_len);
      const float t = (static_cast<float>(k) - cprev) / (center - cprev);
      smooth = means[blk - 1] * (1.0f - t) + means[blk] * t;
    }
  } else {
    if (blk == nblocks - 1) {
      smooth = means[nblocks - 1];
    } else {
      const float cnext = (static_cast<float>(blk) + 1.5f) * static_cast<float>(block_len);
      const float t = (static_cast<float>(k) - center) / (cnext - center);
      smooth = means[blk] * (1.0f - t) + means[blk + 1] * t;
    }
  }
  pn[idx] = (smooth > 0.0f) ? (power[idx] / smooth) : 0.0f;
}

// Boxcar matched filter over multiple widths (1,2,4,... <= max_width); keeps
// the maximum signal-to-noise and its width for every time sample.
__global__ void boxcar_max_kernel(const float* __restrict__ ts, int len, int nrows,
                                  float sigma, int max_width, float* __restrict__ snr_out,
                                  unsigned short* __restrict__ width_out) {
  const int row = blockIdx.y;
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= nrows || t >= len) return;
  const float* r = ts + static_cast<size_t>(row) * len;
  float best = -1e30f;
  int bestw = 1;
  const float inv_sigma = 1.0f / sigma;
  for (int w = 1; w <= max_width; w <<= 1) {
    const int half = w / 2;
    int start = t - half;
    if (start < 0) start = 0;
    int end = start + w;
    if (end > len) {
      end = len;
      start = max(0, end - w);
    }
    float sum = 0.0f;
    for (int i = start; i < end; ++i) sum += r[i];
    const int ww = end - start;
    const float snr = sum * inv_sigma / sqrtf(static_cast<float>(ww));
    if (snr > best) {
      best = snr;
      bestw = w;
    }
  }
  const size_t idx = static_cast<size_t>(row) * len + t;
  snr_out[idx] = best;
  width_out[idx] = static_cast<unsigned short>(bestw);
}

__global__ void gather_widths_kernel(const unsigned short* __restrict__ width, int len,
                                     const int* __restrict__ idx, int top_k, int batch,
                                     unsigned short* __restrict__ out) {
  const int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= batch) return;
  for (int it = 0; it < top_k; ++it) {
    const int t = idx[static_cast<size_t>(r) * top_k + it];
    if (t < 0 || t >= len) {
      out[static_cast<size_t>(r) * top_k + it] = 0;
      continue;
    }
    out[static_cast<size_t>(r) * top_k + it] = width[static_cast<size_t>(r) * len + t];
  }
}

// Zero samples according to an external channel + time-block RFI mask.
__global__ void apply_external_mask_kernel(float* __restrict__ ch, int nsamp, int nchan,
                                           long long global_offset, double tsamp,
                                           const double* __restrict__ block_times, int ntime,
                                           double t0, double dur,
                                           const unsigned char* __restrict__ chan_keep,
                                           const unsigned char* __restrict__ time_mask) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= nsamp || ntime <= 0) return;
  const double t = static_cast<double>(global_offset + i) * tsamp;
  if (t < block_times[0]) return;
  int j = static_cast<int>(floor((t - t0) / dur));
  if (j < 0) j = 0;
  if (j >= ntime) j = ntime - 1;
  while (j + 1 < ntime && block_times[j + 1] <= t) ++j;
  while (j > 0 && block_times[j] > t) --j;
  if (t >= block_times[j] + dur * 1.001) return;
  for (int c = 0; c < nchan; ++c) {
    if (!chan_keep[c] || !time_mask[static_cast<size_t>(j) * nchan + c]) {
      ch[static_cast<size_t>(c) * nsamp + i] = 0.0f;
    }
  }
}

// Suppress known birdie / RFI frequencies (Hz) in the normalized power spectra,
// setting bins within +-half_width of each listed frequency to the noise mean.
__global__ void zap_freqs_kernel(float* __restrict__ pn, int nfreq, int batch, double df,
                                 const double* __restrict__ freqs, int nfreqs,
                                 int half_width) {
  const int row = blockIdx.y;
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= batch || k >= nfreq) return;
  for (int z = 0; z < nfreqs; ++z) {
    const int k0 = static_cast<int>(llround(freqs[z] / df));
    if (abs(k - k0) <= half_width) {
      pn[static_cast<size_t>(row) * nfreq + k] = 1.0f;
      return;
    }
  }
}

// Combined fundamental + harmonic-summed S/N spectrum.
__global__ void harmonic_snr_kernel(const float* __restrict__ pn, float* __restrict__ snr,
                                    int nfreq, int batch, int harmonics, int kmin, int kmax) {
  const int row = blockIdx.y;
  const int k = kmin + blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= batch || k > kmax) return;
  const float* row_pn = pn + static_cast<size_t>(row) * nfreq;
  float sum = 0.0f;
  int count = 0;
  for (int h = 1; h <= harmonics; ++h) {
    const int kk = h * k;
    if (kk >= nfreq) break;
    sum += row_pn[kk];
    ++count;
  }
  const float snr_fund = row_pn[k] - 1.0f;
  const float snr_harm =
      count > 0 ? (sum - static_cast<float>(count)) / sqrtf(static_cast<float>(count)) : 0.0f;
  snr[static_cast<size_t>(row) * nfreq + k] = fmaxf(snr_fund, snr_harm);
}

// One block per DM row: find max value/index within [kmin, kmax].
__global__ void reduce_max_row_kernel(const float* __restrict__ snr, int nfreq, int kmin,
                                      int kmax, int slot, int top_k, float* __restrict__ out_val,
                                      int* __restrict__ out_idx) {
  const int row = blockIdx.x;
  const float* row_ptr = snr + static_cast<size_t>(row) * nfreq;
  float best = -1e30f;
  int best_k = kmin;
  for (int k = kmin + threadIdx.x; k <= kmax; k += blockDim.x) {
    const float v = row_ptr[k];
    if (v > best) {
      best = v;
      best_k = k;
    }
  }
  __shared__ float sval[256];
  __shared__ int sidx[256];
  sval[threadIdx.x] = best;
  sidx[threadIdx.x] = best_k;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      if (sval[threadIdx.x + stride] > sval[threadIdx.x]) {
        sval[threadIdx.x] = sval[threadIdx.x + stride];
        sidx[threadIdx.x] = sidx[threadIdx.x + stride];
      }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    const size_t pos = static_cast<size_t>(row) * top_k + slot;
    out_val[pos] = sval[0];
    out_idx[pos] = sidx[0];
  }
}

// Per-channel folding into phase profiles, dispersion-corrected with the
// per-channel sample shifts (raw sample t maps to dedispersed time t - shift_c).
__global__ void channel_fold_kernel(const float* __restrict__ ch, int nsamp_stride,
                                    int out_len, int nchan,
                                    const float* __restrict__ shifts,
                                    float* __restrict__ profiles, long long global_offset,
                                    double tsamp, double period, int nbins) {
  extern __shared__ float sprof[];
  const int c = blockIdx.y;
  for (int b = threadIdx.x; b < nbins; b += blockDim.x) sprof[b] = 0.0f;
  __syncthreads();
  if (c >= nchan) return;
  const float shift = shifts[c];
  const float* row = ch + static_cast<size_t>(c) * nsamp_stride;
  const double inv_period = 1.0 / period;
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;
  for (int t = tid; t < out_len; t += stride) {
    const double tau = (static_cast<double>(global_offset) + static_cast<double>(t) -
                        static_cast<double>(shift)) *
                       tsamp;
    double ph = tau * inv_period;
    ph -= floor(ph);
    int bin = static_cast<int>(ph * nbins);
    if (bin < 0) bin = 0;
    if (bin >= nbins) bin = nbins - 1;
    atomicAdd(&sprof[bin], row[t]);
  }
  __syncthreads();
  float* dst = profiles + static_cast<size_t>(c) * nbins;
  for (int b = threadIdx.x; b < nbins; b += blockDim.x) {
    const float v = sprof[b];
    if (v != 0.0f) atomicAdd(&dst[b], v);
  }
}

// Fold a dedispersed time series over a grid of (f0, fdot) trials.
__global__ void fold_grid_kernel(const float* __restrict__ ts, int n_ts, double tsamp,
                                 const double* __restrict__ f0s,
                                 const double* __restrict__ fdots, int nbins,
                                 float* __restrict__ sums) {
  extern __shared__ float sprof[];
  const int cfg = blockIdx.y;
  for (int b = threadIdx.x; b < nbins; b += blockDim.x) sprof[b] = 0.0f;
  __syncthreads();
  const double f0 = f0s[cfg];
  const double fdot = fdots[cfg];
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;
  for (int t = tid; t < n_ts; t += stride) {
    const double dt = static_cast<double>(t) * tsamp;
    double ph = f0 * dt + 0.5 * fdot * dt * dt;
    ph -= floor(ph);
    int bin = static_cast<int>(ph * nbins);
    if (bin < 0) bin = 0;
    if (bin >= nbins) bin = nbins - 1;
    atomicAdd(&sprof[bin], ts[t]);
  }
  __syncthreads();
  float* dst = sums + static_cast<size_t>(cfg) * nbins;
  for (int b = threadIdx.x; b < nbins; b += blockDim.x) {
    const float v = sprof[b];
    if (v != 0.0f) atomicAdd(&dst[b], v);
  }
}

// Time-domain acceleration resampling (Doppler correction): output sample s
// reads input at t satisfying t + 0.5*(acc/c)*t^2 = s*tsamp, with linear
// interpolation. Works on batched [batch][len] series.
__global__ void resample_accel_kernel(const float* __restrict__ in,
                                      float* __restrict__ out, int len, double tsamp,
                                      double acc_over_c, int batch) {
  const int row = blockIdx.y;
  const int s = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= batch || s >= len) return;
  const float* src = in + static_cast<size_t>(row) * len;
  float* dst = out + static_cast<size_t>(row) * len;
  if (acc_over_c == 0.0) {
    dst[s] = src[s];
    return;
  }
  const double t_s = static_cast<double>(s) * tsamp;
  const double disc = 1.0 + 2.0 * acc_over_c * t_s;
  if (disc <= 0.0) {
    dst[s] = 0.0f;
    return;
  }
  const double t = 2.0 * t_s / (1.0 + sqrt(disc));
  double idx = t / tsamp;
  if (idx < 0.0) idx = 0.0;
  if (idx > static_cast<double>(len - 1)) idx = static_cast<double>(len - 1);
  const int i0 = static_cast<int>(idx);
  const float frac = static_cast<float>(idx - i0);
  const float v0 = src[i0];
  const float v1 = (i0 + 1 < len) ? src[i0 + 1] : v0;
  dst[s] = v0 + frac * (v1 - v0);
}

// Suppress a peak neighborhood in the S/N spectrum (in place).
__global__ void mask_peaks_kernel(float* __restrict__ snr, int nfreq,
                                  const int* __restrict__ peak_idx, int slot, int top_k,
                                  int half_width, int kmin, int kmax) {
  const int row = blockIdx.x;
  const int center = peak_idx[static_cast<size_t>(row) * top_k + slot];
  const int lo = max(kmin, center - half_width);
  const int hi = min(kmax, center + half_width);
  float* row_ptr = snr + static_cast<size_t>(row) * nfreq;
  for (int k = lo + threadIdx.x; k <= hi; k += blockDim.x) row_ptr[k] = -1e30f;
}

}  // namespace

// ---------------------------------------------------------------- Impl

struct GpuProcessor::Impl {
  int nchan = 0;
  double tsamp = 0.0;
  std::vector<double> freqs;
  double fref = 0.0;

  std::vector<double> dms;
  std::vector<float> shifts_host;  // [ndm][nchan]
  size_t lookahead = 2;

  DeviceBuffer<float> d_input;     // sample-major upload buffer
  DeviceBuffer<float> d_ch;        // channel-major working buffer
  DeviceBuffer<float> d_mean;
  DeviceBuffer<float> d_rms;
  DeviceBuffer<float> d_counts;    // 1 float: active channel count
  DeviceBuffer<unsigned char> d_user_mask;
  DeviceBuffer<unsigned char> d_mask;
  DeviceBuffer<double> d_bsum;          // RFI block sums [nchan][nblocks]
  DeviceBuffer<double> d_bsumsq;        // RFI block sum-of-squares
  DeviceBuffer<unsigned char> d_block_mask;
  bool ext_mask_enabled = false;
  ExternalRfiMask ext_mask;
  DeviceBuffer<double> d_ext_times;
  DeviceBuffer<unsigned char> d_ext_chan_keep;
  DeviceBuffer<unsigned char> d_ext_time_keep;
  std::vector<unsigned char> last_block_mask_host;
  std::vector<double> last_block_rms_host;
  DeviceBuffer<float> d_shifts;    // [ndm][nchan]
  DeviceBuffer<float> d_dedisp;    // [ndm][out_len]

  bool fold_enabled = false;
  double fold_period = 0.0;
  int fold_nbins = 0;
  DeviceBuffer<float> d_profiles;  // [ndm][fold_nbins]

  bool dump_enabled = false;
  double dump_dm = 0.0;
  DeviceBuffer<float> d_dump_shifts;  // [nchan]
  DeviceBuffer<float> d_dump_out;     // [out_len]
  std::vector<float> dumped_host;

  DeviceBuffer<float> d_grid_ts;
  DeviceBuffer<double> d_grid_f0;
  DeviceBuffer<double> d_grid_fdot;
  DeviceBuffer<float> d_grid_sums;

  bool chan_fold_enabled = false;
  double chan_fold_period = 0.0;
  int chan_fold_nbins = 0;
  DeviceBuffer<float> d_chan_shifts;    // [nchan]
  DeviceBuffer<float> d_chan_profiles;  // [nchan][nbins]

  std::vector<unsigned char> last_mask_host;

  // periodic search workspace
  DeviceBuffer<float> d_sp_snr;           // single-pulse boxcar S/N [batch][len]
  DeviceBuffer<unsigned short> d_sp_width; // boxcar width at each sample
  DeviceBuffer<unsigned short> d_peak_width; // width at peak slots [batch][top_k]
  DeviceBuffer<float> d_sdedisp;     // [batch][fft_size]
  DeviceBuffer<float> d_resampled;   // [batch][fft_size] (acceleration search)
  DeviceBuffer<cufftComplex> d_fc;   // [batch][nfreq]
  DeviceBuffer<float> d_power;       // [batch][nfreq]
  DeviceBuffer<float> d_pn;          // [batch][nfreq]
  DeviceBuffer<float> d_snr;         // [batch][nfreq]
  DeviceBuffer<float> d_blkmeans;    // [batch][nblocks]
  DeviceBuffer<float> d_shifts_pad;  // [padded_ndm][nchan]
  DeviceBuffer<double> d_zap_freqs;  // [n_zap_freqs]
  DeviceBuffer<float> d_peak_val;    // [batch][top_k]
  DeviceBuffer<int> d_peak_idx;      // [batch][top_k]
  cufftHandle fft_plan = 0;
  int fft_plan_len = 0;
  int fft_plan_batch = 0;

  Impl(int nch, const std::vector<double>& chan_freqs, double ts)
      : nchan(nch), tsamp(ts) {
    if (nchan <= 0) throw std::runtime_error("GpuProcessor: nchan must be > 0");
    if (static_cast<int>(chan_freqs.size()) != nchan) {
      throw std::runtime_error("GpuProcessor: chan_freqs size != nchan");
    }
    if (!(tsamp > 0.0)) throw std::runtime_error("GpuProcessor: tsamp must be > 0");
    freqs = chan_freqs;
    fref = *std::max_element(freqs.begin(), freqs.end());
    if (!(fref > 0.0)) throw std::runtime_error("GpuProcessor: invalid channel frequencies");

    d_mean.ensure(static_cast<size_t>(nchan));
    d_rms.ensure(static_cast<size_t>(nchan));
    d_counts.ensure(1);
    d_user_mask.ensure(static_cast<size_t>(nchan));
    d_mask.ensure(static_cast<size_t>(nchan));
    last_mask_host.assign(static_cast<size_t>(nchan), 1);
  }

  ~Impl() {
    if (fft_plan) cufftDestroy(fft_plan);
  }

  void compute_shifts(double dm, std::vector<float>& out) const {
    out.resize(static_cast<size_t>(nchan));
    for (int c = 0; c < nchan; ++c) {
      double shift = dispersion_delay_seconds(dm, freqs[c], fref) / tsamp;
      if (shift < 0.0) shift = 0.0;
      out[c] = static_cast<float>(shift);
    }
  }

  // Upload + transpose + per-channel normalization + channel mask + optional
  // zero-DM. Returns valid sample count (nsamples - lookahead) and leaves
  // channel-major preprocessed data in d_ch.
  size_t preprocess_segment(const float* host_input, size_t nsamples, uint64_t global_offset,
                            const PreprocessOptions& opts) {
    if (!host_input) throw std::runtime_error("GpuProcessor: null input");
    if (nsamples <= lookahead) return 0;
    const int nsamp_in = static_cast<int>(nsamples);
    const int nchan = this->nchan;

    // 1) upload sample-major input and transpose to channel-major
    d_input.ensure(nsamples * static_cast<size_t>(nchan));
    check_cuda(cudaMemcpy(d_input.ptr, host_input,
                          nsamples * static_cast<size_t>(nchan) * sizeof(float),
                          cudaMemcpyHostToDevice),
               "upload segment");
    d_ch.ensure(nsamples * static_cast<size_t>(nchan));
    {
      dim3 block(32, 32);
      dim3 grid((nchan + 31) / 32, (nsamp_in + 31) / 32);
      transpose_kernel<<<grid, block>>>(d_input.ptr, d_ch.ptr, nsamp_in, nchan);
      check_cuda(cudaGetLastError(), "transpose_kernel");
    }

    // 2-4) channel statistics / masks / normalization
    if (opts.rfi_clean) {
      last_block_mask_host.clear();
      last_block_rms_host.clear();
      // ~0.5 s time blocks, between 4 and 128 blocks per segment.
      const double seg_dur = static_cast<double>(nsamp_in) * tsamp;
      int nblocks = static_cast<int>(std::llround(seg_dur / 0.5));
      nblocks = std::min(128, std::max(4, nblocks));
      if (nblocks > nsamp_in) nblocks = nsamp_in;
      const int block_len = (nsamp_in + nblocks - 1) / nblocks;
      d_bsum.ensure(static_cast<size_t>(nchan) * nblocks);
      d_bsumsq.ensure(static_cast<size_t>(nchan) * nblocks);
      {
        dim3 grid(static_cast<unsigned>(nblocks), static_cast<unsigned>(nchan));
        block_stats_kernel<<<grid, 256>>>(d_ch.ptr, nsamp_in, nchan, nblocks, block_len,
                                          d_bsum.ptr, d_bsumsq.ptr);
        check_cuda(cudaGetLastError(), "block_stats_kernel");
      }
      std::vector<double> bsum(static_cast<size_t>(nchan) * nblocks);
      std::vector<double> bsumsq(static_cast<size_t>(nchan) * nblocks);
      check_cuda(cudaMemcpy(bsum.data(), d_bsum.ptr, bsum.size() * sizeof(double),
                            cudaMemcpyDeviceToHost),
                 "download RFI block sums");
      check_cuda(cudaMemcpy(bsumsq.data(), d_bsumsq.ptr, bsumsq.size() * sizeof(double),
                            cudaMemcpyDeviceToHost),
                 "download RFI block sumsq");

      auto block_count = [&](int b) {
        const int bstart = b * block_len;
        const int bend = std::min(nsamp_in, bstart + block_len);
        return std::max(0, bend - bstart);
      };
      auto median = [](std::vector<double> v) -> double {
        if (v.empty()) return 0.0;
        const size_t n = v.size();
        std::nth_element(v.begin(), v.begin() + static_cast<long>(n / 2), v.end());
        double m = v[n / 2];
        if (n % 2 == 0) {
          std::nth_element(v.begin(), v.begin() + static_cast<long>(n / 2 - 1), v.end());
          m = 0.5 * (m + v[n / 2 - 1]);
        }
        return m;
      };
      auto block_rms = [&](int c, int b, bool& ok) -> double {
        const int cnt = block_count(b);
        if (cnt <= 0) {
          ok = true;
          return 0.0;
        }
        const size_t idx = static_cast<size_t>(c) * nblocks + b;
        const double mean = bsum[idx] / cnt;
        double var = bsumsq[idx] / cnt - mean * mean;
        ok = std::isfinite(var) && std::isfinite(mean);
        if (var < 0.0) var = 0.0;
        return std::sqrt(var);
      };

      std::vector<double> med_r(static_cast<size_t>(nchan), 0.0);
      std::vector<double> mad_r(static_cast<size_t>(nchan), 0.0);
      last_block_rms_host.assign(static_cast<size_t>(nchan) * nblocks, 0.0);
      for (int c = 0; c < nchan; ++c) {
        std::vector<double> rbs(static_cast<size_t>(nblocks));
        for (int b = 0; b < nblocks; ++b) {
          bool ok = true;
          rbs[static_cast<size_t>(b)] = block_rms(c, b, ok);
          last_block_rms_host[static_cast<size_t>(c) * nblocks + b] =
              rbs[static_cast<size_t>(b)];
        }
        med_r[static_cast<size_t>(c)] = median(rbs);
        std::vector<double> dev(static_cast<size_t>(nblocks));
        for (int b = 0; b < nblocks; ++b) {
          dev[static_cast<size_t>(b)] = std::fabs(rbs[static_cast<size_t>(b)] - med_r[static_cast<size_t>(c)]);
        }
        mad_r[static_cast<size_t>(c)] = 1.4826 * median(dev);
      }
      const double med_ch = median(med_r);
      std::vector<double> ch_dev(static_cast<size_t>(nchan));
      for (int c = 0; c < nchan; ++c) ch_dev[static_cast<size_t>(c)] = std::fabs(med_r[static_cast<size_t>(c)] - med_ch);
      const double mad_ch = 1.4826 * median(ch_dev);
      const double floor_ch = std::max(mad_ch, 0.05 * std::max(med_ch, 1e-12));
      const double thresh = opts.rfi_sigma;

      std::vector<unsigned char> user_mask(static_cast<size_t>(nchan), 1);
      for (int c : opts.zap_channels) {
        if (c >= 0 && c < nchan) user_mask[static_cast<size_t>(c)] = 0;
      }
      std::vector<unsigned char> chan_mask(static_cast<size_t>(nchan), 1);
      std::vector<unsigned char> block_mask(static_cast<size_t>(nchan) * nblocks, 1);
      for (int c = 0; c < nchan; ++c) {
        const double r = med_r[static_cast<size_t>(c)];
        bool ok = user_mask[static_cast<size_t>(c)] && std::isfinite(r) && r > 0.0;
        if (ok && med_ch > 0.0) {
          if (r > med_ch + thresh * floor_ch) ok = false;  // excessive variance
          if (r < 0.05 * med_ch) ok = false;               // dead / flat channel
        }
        chan_mask[static_cast<size_t>(c)] = ok ? 1 : 0;
      }
      for (int c = 0; c < nchan; ++c) {
        const double rmed = med_r[static_cast<size_t>(c)];
        const double floor_b = std::max(mad_r[static_cast<size_t>(c)], 0.1 * std::max(rmed, 1e-12));
        for (int b = 0; b < nblocks; ++b) {
          bool okv = true;
          const double r = block_rms(c, b, okv);
          const bool ok = okv && !(r > rmed + thresh * floor_b);
          block_mask[static_cast<size_t>(c) * nblocks + b] = ok ? 1 : 0;
        }
      }
      // Robust channel mean and rms from unmasked time blocks.
      std::vector<float> means(static_cast<size_t>(nchan), 0.0f);
      std::vector<float> rms(static_cast<size_t>(nchan), 0.0f);
      for (int c = 0; c < nchan; ++c) {
        if (!chan_mask[static_cast<size_t>(c)]) continue;
        double s = 0.0, sq = 0.0;
        long cnt_total = 0;
        for (int b = 0; b < nblocks; ++b) {
          if (!block_mask[static_cast<size_t>(c) * nblocks + b]) continue;
          const int cnt = block_count(b);
          const size_t idx = static_cast<size_t>(c) * nblocks + b;
          s += bsum[idx];
          sq += bsumsq[idx];
          cnt_total += cnt;
        }
        if (cnt_total > 0) {
          const double mean = s / cnt_total;
          double var = cnt_total > 1 ? sq / cnt_total - mean * mean : 0.0;
          if (var < 0.0) var = 0.0;
          means[static_cast<size_t>(c)] = static_cast<float>(mean);
          rms[static_cast<size_t>(c)] = static_cast<float>(std::sqrt(var));
        }
      }

      last_block_mask_host = block_mask;
      last_mask_host = chan_mask;
      check_cuda(cudaMemcpy(d_mean.ptr, means.data(), static_cast<size_t>(nchan) * sizeof(float),
                            cudaMemcpyHostToDevice),
                 "upload RFI means");
      check_cuda(cudaMemcpy(d_rms.ptr, rms.data(), static_cast<size_t>(nchan) * sizeof(float),
                            cudaMemcpyHostToDevice),
                 "upload RFI rms");
      check_cuda(cudaMemcpy(d_mask.ptr, chan_mask.data(),
                            static_cast<size_t>(nchan) * sizeof(unsigned char),
                            cudaMemcpyHostToDevice),
                 "upload RFI channel mask");
      d_block_mask.ensure(block_mask.size());
      check_cuda(cudaMemcpy(d_block_mask.ptr, block_mask.data(),
                            block_mask.size() * sizeof(unsigned char), cudaMemcpyHostToDevice),
                 "upload RFI block mask");
      {
        dim3 block(256);
        dim3 grid(static_cast<unsigned>((nsamp_in + 255) / 256), static_cast<unsigned>(nchan));
        normalize_masked_kernel<<<grid, block>>>(d_ch.ptr, nsamp_in, nchan, d_mean.ptr,
                                                 d_rms.ptr, d_mask.ptr, d_block_mask.ptr,
                                                 nblocks, block_len,
                                                 opts.normalize ? 1 : 0);
        check_cuda(cudaGetLastError(), "normalize_masked_kernel");
      }
    } else {
      last_block_mask_host.clear();
      last_block_rms_host.clear();
      // 2) channel statistics
      channel_stats_kernel<<<nchan, 256>>>(d_ch.ptr, nsamp_in, d_mean.ptr, d_rms.ptr);
      check_cuda(cudaGetLastError(), "channel_stats_kernel");

      // 3) build channel mask: user zap list + finite/non-zero rms
      std::vector<unsigned char> user_mask(static_cast<size_t>(nchan), 1);
      for (int c : opts.zap_channels) {
        if (c >= 0 && c < nchan) user_mask[static_cast<size_t>(c)] = 0;
      }
      check_cuda(cudaMemcpy(d_user_mask.ptr, user_mask.data(),
                            static_cast<size_t>(nchan) * sizeof(unsigned char),
                            cudaMemcpyHostToDevice),
                 "upload user mask");
      const int threads = 128;
      build_mask_kernel<<<(nchan + threads - 1) / threads, threads>>>(
          d_rms.ptr, nchan, d_user_mask.ptr, d_mask.ptr);
      check_cuda(cudaGetLastError(), "build_mask_kernel");
      check_cuda(cudaMemcpy(last_mask_host.data(), d_mask.ptr,
                            static_cast<size_t>(nchan) * sizeof(unsigned char),
                            cudaMemcpyDeviceToHost),
                 "download mask");

      // 4) per-channel baseline subtraction / rms normalization (masked -> 0)
      dim3 block(256);
      dim3 grid(static_cast<unsigned>((nsamp_in + 255) / 256), static_cast<unsigned>(nchan));
      normalize_kernel<<<grid, block>>>(d_ch.ptr, nsamp_in, nchan, d_mean.ptr, d_rms.ptr,
                                        d_mask.ptr, opts.normalize ? 1 : 0);
      check_cuda(cudaGetLastError(), "normalize_kernel");
    }

    // 5) zero-DM subtraction over active channels
    if (opts.zero_dm) {
      count_active_kernel<<<1, 256>>>(d_mask.ptr, nchan, d_counts.ptr);
      check_cuda(cudaGetLastError(), "count_active_kernel");
      const int threads = 256;
      const int blocks = (nsamp_in + threads - 1) / threads;
      zero_dm_kernel<<<blocks, threads>>>(d_ch.ptr, nsamp_in, nchan, d_mask.ptr, d_counts.ptr);
      check_cuda(cudaGetLastError(), "zero_dm_kernel");
    }

    // 6) apply external RFI mask (channel + time-block) after normalization
    if (ext_mask_enabled && ext_mask.ntime > 0) {
      dim3 block(256);
      dim3 grid(static_cast<unsigned>((nsamp_in + 255) / 256));
      apply_external_mask_kernel<<<grid, block>>>(
          d_ch.ptr, nsamp_in, nchan, static_cast<long long>(global_offset), tsamp,
          d_ext_times.ptr, ext_mask.ntime, ext_mask.t0_s, ext_mask.block_dur_s,
          d_ext_chan_keep.ptr, d_ext_time_keep.ptr);
      check_cuda(cudaGetLastError(), "apply_external_mask_kernel");
    }
    return nsamples - lookahead;
  }
};

GpuProcessor::GpuProcessor(int nchan, const std::vector<double>& chan_freqs_mhz,
                           double tsamp_seconds)
    : impl_(std::make_unique<Impl>(nchan, chan_freqs_mhz, tsamp_seconds)) {}

GpuProcessor::~GpuProcessor() = default;

std::vector<SinglePulseEvent> GpuProcessor::single_pulse_segment(
    const float* host_input, size_t nsamples, uint64_t global_offset,
    const PreprocessOptions& opts, const SinglePulseOptions& sp, int segment_index) {
  Impl& im = *impl_;
  std::vector<SinglePulseEvent> out;
  if (!host_input || nsamples <= im.lookahead || im.dms.empty()) return out;
  if (sp.top_events < 1) throw std::runtime_error("single_pulse_segment: top_events < 1");
  const int max_width = std::max(1, sp.max_width);
  const size_t produced = im.preprocess_segment(host_input, nsamples, global_offset, opts);
  if (produced == 0) return out;
  const size_t ndm = im.dms.size();
  const int nchan = im.nchan;

  float sigma = 1.0f;
  {
    std::vector<float> rms(static_cast<size_t>(nchan));
    check_cuda(cudaMemcpy(rms.data(), im.d_rms.ptr, static_cast<size_t>(nchan) * sizeof(float),
                          cudaMemcpyDeviceToHost),
               "download rms for single-pulse sigma");
    double var = 0.0;
    for (int c = 0; c < nchan; ++c) {
      const bool active = c < static_cast<int>(im.last_mask_host.size()) &&
                          im.last_mask_host[static_cast<size_t>(c)] != 0;
      if (!active) continue;
      const double r = opts.normalize ? 1.0 : static_cast<double>(rms[static_cast<size_t>(c)]);
      var += r * r;
    }
    sigma = static_cast<float>(std::sqrt(std::max(var, 1e-12)));
  }

  const size_t per_dm = produced * (sizeof(float) + sizeof(float) + sizeof(unsigned short));
  const size_t budget = 1ULL << 30;
  int batch = static_cast<int>(std::max<size_t>(1, budget / std::max<size_t>(per_dm, 1)));
  batch = std::min<int>(batch, static_cast<int>(ndm));
  batch = std::min<int>(batch, 64);
  if (batch < 1) batch = 1;
  const int len = static_cast<int>(produced);
  int half_mask = static_cast<int>(std::llround(0.5 * sp.time_tol_s / im.tsamp));
  half_mask = std::max(half_mask, max_width);
  half_mask = std::min(half_mask, len - 1);

  for (size_t start = 0; start < ndm; start += static_cast<size_t>(batch)) {
    const int real = static_cast<int>(std::min<size_t>(static_cast<size_t>(batch), ndm - start));
    im.d_dedisp.ensure(static_cast<size_t>(real) * produced);
    {
      dim3 block(256);
      dim3 grid(static_cast<unsigned>((produced + 255) / 256), static_cast<unsigned>(real));
      dedisperse_kernel<<<grid, block>>>(
          im.d_ch.ptr, im.d_shifts.ptr + start * static_cast<size_t>(nchan), im.d_dedisp.ptr,
          nchan, static_cast<int>(nsamples), len, real, len);
      check_cuda(cudaGetLastError(), "dedisperse_kernel(single pulse)");
    }
    im.d_sp_snr.ensure(static_cast<size_t>(real) * produced);
    im.d_sp_width.ensure(static_cast<size_t>(real) * produced);
    {
      dim3 block(256);
      dim3 grid(static_cast<unsigned>((produced + 255) / 256), static_cast<unsigned>(real));
      boxcar_max_kernel<<<grid, block>>>(im.d_dedisp.ptr, len, real, sigma, max_width,
                                         im.d_sp_snr.ptr, im.d_sp_width.ptr);
      check_cuda(cudaGetLastError(), "boxcar_max_kernel");
    }
    im.d_peak_val.ensure(static_cast<size_t>(real) * sp.top_events);
    im.d_peak_idx.ensure(static_cast<size_t>(real) * sp.top_events);
    im.d_peak_width.ensure(static_cast<size_t>(real) * sp.top_events);
    for (int it = 0; it < sp.top_events; ++it) {
      reduce_max_row_kernel<<<real, 256>>>(im.d_sp_snr.ptr, len, 0, len - 1, it,
                                           sp.top_events, im.d_peak_val.ptr,
                                           im.d_peak_idx.ptr);
      check_cuda(cudaGetLastError(), "reduce_max_row_kernel(single pulse)");
      mask_peaks_kernel<<<real, 256>>>(im.d_sp_snr.ptr, len, im.d_peak_idx.ptr, it,
                                       sp.top_events, half_mask, 0, len - 1);
      check_cuda(cudaGetLastError(), "mask_peaks_kernel(single pulse)");
    }
    gather_widths_kernel<<<(real + 255) / 256, 256>>>(
        im.d_sp_width.ptr, len, im.d_peak_idx.ptr, sp.top_events, real, im.d_peak_width.ptr);
    check_cuda(cudaGetLastError(), "gather_widths_kernel");

    std::vector<float> host_val(static_cast<size_t>(real) * sp.top_events);
    std::vector<int> host_idx(static_cast<size_t>(real) * sp.top_events);
    std::vector<unsigned short> host_w(static_cast<size_t>(real) * sp.top_events);
    check_cuda(cudaMemcpy(host_val.data(), im.d_peak_val.ptr,
                          host_val.size() * sizeof(float), cudaMemcpyDeviceToHost),
               "download single-pulse values");
    check_cuda(cudaMemcpy(host_idx.data(), im.d_peak_idx.ptr,
                          host_idx.size() * sizeof(int), cudaMemcpyDeviceToHost),
               "download single-pulse indices");
    check_cuda(cudaMemcpy(host_w.data(), im.d_peak_width.ptr,
                          host_w.size() * sizeof(unsigned short), cudaMemcpyDeviceToHost),
               "download single-pulse widths");
    for (int r = 0; r < real; ++r) {
      const double dm = im.dms[start + static_cast<size_t>(r)];
      for (int it = 0; it < sp.top_events; ++it) {
        const size_t pos = static_cast<size_t>(r) * sp.top_events + it;
        if (host_val[pos] >= sp.min_snr && host_idx[pos] >= 0) {
          SinglePulseEvent e;
          e.dm = dm;
          e.time_s =
              static_cast<double>(global_offset + static_cast<uint64_t>(host_idx[pos])) * im.tsamp;
          e.snr = host_val[pos];
          e.width = static_cast<int>(host_w[pos]);
          e.segment = segment_index;
          out.push_back(e);
        }
      }
    }
  }
  check_cuda(cudaDeviceSynchronize(), "single_pulse_segment sync");
  return out;
}

void GpuProcessor::set_dm_trials(const std::vector<double>& dms) {
  Impl& im = *impl_;
  im.dms = dms;
  const size_t ndm = dms.size();
  im.shifts_host.resize(ndm * static_cast<size_t>(im.nchan));
  double max_shift = 0.0;
  std::vector<float> one;
  for (size_t d = 0; d < ndm; ++d) {
    im.compute_shifts(dms[d], one);
    for (int c = 0; c < im.nchan; ++c) {
      const float s = one[static_cast<size_t>(c)];
      im.shifts_host[d * static_cast<size_t>(im.nchan) + static_cast<size_t>(c)] = s;
      if (s > max_shift) max_shift = s;
    }
  }
  im.lookahead = static_cast<size_t>(std::ceil(max_shift)) + 2;
  if (ndm > 0) {
    im.d_shifts.ensure(im.shifts_host.size());
    check_cuda(cudaMemcpy(im.d_shifts.ptr, im.shifts_host.data(),
                          im.shifts_host.size() * sizeof(float), cudaMemcpyHostToDevice),
               "upload shifts");
  }
  // Fold accumulators depend on the number of DM trials.
  if (im.fold_enabled) {
    im.d_profiles.zero(ndm * static_cast<size_t>(im.fold_nbins));
  }
}

void GpuProcessor::set_fold(double period_seconds, int nbins) {
  Impl& im = *impl_;
  if (!(period_seconds > 0.0)) throw std::runtime_error("GpuProcessor: fold period must be > 0");
  if (nbins <= 0) throw std::runtime_error("GpuProcessor: nbins must be > 0");
  im.fold_enabled = true;
  im.fold_period = period_seconds;
  im.fold_nbins = nbins;
  if (!im.dms.empty()) {
    im.d_profiles.zero(im.dms.size() * static_cast<size_t>(nbins));
  }
}

void GpuProcessor::set_dump_dm(double dm) {
  Impl& im = *impl_;
  im.dump_enabled = true;
  im.dump_dm = dm;
  std::vector<float> shifts;
  im.compute_shifts(dm, shifts);
  im.d_dump_shifts.ensure(shifts.size());
  check_cuda(cudaMemcpy(im.d_dump_shifts.ptr, shifts.data(), shifts.size() * sizeof(float),
                        cudaMemcpyHostToDevice),
             "upload dump shifts");
  im.dumped_host.clear();
}

void GpuProcessor::set_external_mask(const ExternalRfiMask& mask) {
  Impl& im = *impl_;
  if (mask.nchan != im.nchan) {
    throw std::runtime_error("GpuProcessor: external mask nchan mismatch");
  }
  im.ext_mask = mask;
  im.ext_mask_enabled = (mask.ntime > 0 && !mask.block_times_s.empty());
  if (!im.ext_mask_enabled) return;
  im.ext_mask.t0_s = mask.block_times_s.front();
  im.d_ext_times.ensure(mask.block_times_s.size());
  check_cuda(cudaMemcpy(im.d_ext_times.ptr, mask.block_times_s.data(),
                        mask.block_times_s.size() * sizeof(double), cudaMemcpyHostToDevice),
             "upload external mask block times");
  im.d_ext_chan_keep.ensure(mask.chan_keep.size());
  check_cuda(cudaMemcpy(im.d_ext_chan_keep.ptr, mask.chan_keep.data(),
                        mask.chan_keep.size() * sizeof(unsigned char),
                        cudaMemcpyHostToDevice),
             "upload external mask chan_keep");
  im.d_ext_time_keep.ensure(mask.time_chan_keep.size());
  check_cuda(cudaMemcpy(im.d_ext_time_keep.ptr, mask.time_chan_keep.data(),
                        mask.time_chan_keep.size() * sizeof(unsigned char),
                        cudaMemcpyHostToDevice),
             "upload external mask time_chan_keep");
}

void GpuProcessor::set_channel_fold(double dm, double period_seconds, int nbins) {
  Impl& im = *impl_;
  if (!(period_seconds > 0.0)) {
    throw std::runtime_error("GpuProcessor: channel fold period must be > 0");
  }
  if (nbins <= 0) throw std::runtime_error("GpuProcessor: nbins must be > 0");
  im.chan_fold_enabled = true;
  im.chan_fold_period = period_seconds;
  im.chan_fold_nbins = nbins;
  std::vector<float> shifts;
  im.compute_shifts(dm, shifts);
  im.d_chan_shifts.ensure(shifts.size());
  check_cuda(cudaMemcpy(im.d_chan_shifts.ptr, shifts.data(), shifts.size() * sizeof(float),
                        cudaMemcpyHostToDevice),
             "upload channel fold shifts");
  im.d_chan_profiles.zero(static_cast<size_t>(im.nchan) * nbins);
}

size_t GpuProcessor::lookahead_samples() const { return impl_->lookahead; }

size_t GpuProcessor::process_segment(const float* host_input, size_t nsamples,
                                     uint64_t global_offset, const PreprocessOptions& opts) {
  Impl& im = *impl_;
  if (!host_input) throw std::runtime_error("GpuProcessor: null input");
  if (nsamples <= im.lookahead) return 0;
  const int nsamp_in = static_cast<int>(nsamples);
  const size_t ndm = im.dms.size();
  const int nchan = im.nchan;

  const size_t out_len = im.preprocess_segment(host_input, nsamples, global_offset, opts);
  if (out_len == 0) return 0;

  // 6) dedispersion for all DM trials
  if (ndm > 0) {
    im.d_dedisp.ensure(ndm * out_len);
    dim3 block(256);
    dim3 grid(static_cast<unsigned>((out_len + 255) / 256), static_cast<unsigned>(ndm));
    dedisperse_kernel<<<grid, block>>>(im.d_ch.ptr, im.d_shifts.ptr, im.d_dedisp.ptr, nchan,
                                       nsamp_in, static_cast<int>(out_len),
                                       static_cast<int>(ndm), static_cast<int>(out_len));
    check_cuda(cudaGetLastError(), "dedisperse_kernel");
  }

  // 7) fold dedispersed series into profiles
  if (im.fold_enabled && ndm > 0) {
    const double t0_mod = std::fmod(static_cast<double>(global_offset) * im.tsamp,
                                    im.fold_period);
    const int threads = 256;
    int blocks = static_cast<int>((out_len + threads - 1) / threads);
    blocks = std::min(blocks, 64);
    if (blocks < 1) blocks = 1;
    dim3 grid(static_cast<unsigned>(blocks), static_cast<unsigned>(ndm));
    const size_t shmem = static_cast<size_t>(im.fold_nbins) * sizeof(float);
    fold_kernel<<<grid, threads, shmem>>>(im.d_dedisp.ptr, static_cast<int>(out_len),
                                          static_cast<long long>(global_offset), t0_mod,
                                          im.tsamp, im.fold_period, im.fold_nbins,
                                          im.d_profiles.ptr, static_cast<int>(ndm));
    check_cuda(cudaGetLastError(), "fold_kernel");
  }

  // 8) optional per-channel folding (frequency vs phase diagnostics)
  if (im.chan_fold_enabled) {
    const int threads = 256;
    int blocks = static_cast<int>((out_len + threads - 1) / threads);
    blocks = std::min(blocks, 64);
    if (blocks < 1) blocks = 1;
    dim3 grid(static_cast<unsigned>(blocks), static_cast<unsigned>(nchan));
    const size_t shmem = static_cast<size_t>(im.chan_fold_nbins) * sizeof(float);
    channel_fold_kernel<<<grid, threads, shmem>>>(
        im.d_ch.ptr, nsamp_in, static_cast<int>(out_len), nchan, im.d_chan_shifts.ptr,
        im.d_chan_profiles.ptr, static_cast<long long>(global_offset), im.tsamp,
        im.chan_fold_period, im.chan_fold_nbins);
    check_cuda(cudaGetLastError(), "channel_fold_kernel");
  }

  // 9) optional dump of dedispersed time series for one DM
  if (im.dump_enabled) {
    im.d_dump_out.ensure(out_len);
    dim3 block(256);
    dim3 grid(static_cast<unsigned>((out_len + 255) / 256), 1);
    dedisperse_kernel<<<grid, block>>>(im.d_ch.ptr, im.d_dump_shifts.ptr, im.d_dump_out.ptr,
                                       nchan, nsamp_in, static_cast<int>(out_len), 1,
                                       static_cast<int>(out_len));
    check_cuda(cudaGetLastError(), "dedisperse_kernel(dump)");
    const size_t old = im.dumped_host.size();
    im.dumped_host.resize(old + out_len);
    check_cuda(cudaMemcpy(im.dumped_host.data() + old, im.d_dump_out.ptr,
                          out_len * sizeof(float), cudaMemcpyDeviceToHost),
               "download dump");
  }

  check_cuda(cudaDeviceSynchronize(), "process_segment sync");
  return out_len;
}

std::vector<PeriodicCandidate> GpuProcessor::search_segment(
    const float* host_input, size_t nsamples, uint64_t global_offset,
    const PreprocessOptions& opts, const PeriodicSearchOptions& sopts, int segment_index) {
  Impl& im = *impl_;
  std::vector<PeriodicCandidate> out;
  if (!host_input) throw std::runtime_error("GpuProcessor: null input");
  if (nsamples <= im.lookahead || im.dms.empty()) return out;
  const int fft_size = sopts.fft_size;
  if (fft_size <= 0 || (fft_size & (fft_size - 1)) != 0) {
    throw std::runtime_error("search_segment: fft_size must be a positive power of two");
  }
  if (sopts.harmonics < 1) throw std::runtime_error("search_segment: harmonics must be >= 1");
  if (sopts.top_k < 1) throw std::runtime_error("search_segment: top_k must be >= 1");
  const size_t out_len = nsamples - im.lookahead;
  if (out_len > static_cast<size_t>(fft_size)) {
    throw std::runtime_error("search_segment: segment valid samples exceed fft_size");
  }
  const int nfreq = fft_size / 2 + 1;
  const double df = 1.0 / (static_cast<double>(fft_size) * im.tsamp);
  const double fmax_hz = sopts.fmax_hz > 0.0 ? sopts.fmax_hz : 0.5 / im.tsamp;
  int kmin = static_cast<int>(std::ceil(sopts.fmin_hz / df));
  int kmax = static_cast<int>(std::floor(fmax_hz / df));
  kmin = std::max(1, kmin);
  kmax = std::min(nfreq - 1, kmax);
  if (kmax < kmin) return out;

  // Acceleration trial grid: Doppler resampling marks t -> t + 0.5*(a/c)*t^2.
  // Trial spacing keeps the phase drift at fmax below ~1/4 turn over the FFT.
  std::vector<double> acc_trials;
  if (sopts.acc_max_mps2 > 0.0) {
    const double T = static_cast<double>(fft_size) * im.tsamp;
    double step = sopts.acc_step_mps2;
    if (!(step > 0.0)) step = 299792458.0 / (fmax_hz * T * T);
    const int n = static_cast<int>(std::floor(sopts.acc_max_mps2 / step + 1e-12));
    for (int i = -n; i <= n; ++i) acc_trials.push_back(static_cast<double>(i) * step);
  } else {
    acc_trials.push_back(0.0);
  }

  const size_t ndm = im.dms.size();
  const size_t per_dm = static_cast<size_t>(fft_size) * sizeof(float) +
                        static_cast<size_t>(nfreq) * sizeof(cufftComplex) +
                        3 * static_cast<size_t>(nfreq) * sizeof(float);
  const size_t budget = 1ULL << 30;  // 1 GiB for search workspace
  int batch = static_cast<int>(std::max<size_t>(1, budget / per_dm));
  batch = std::min<int>(batch, static_cast<int>(ndm));
  batch = std::min<int>(batch, 256);
  if (batch < 1) batch = 1;
  const size_t padded_ndm = ((ndm + static_cast<size_t>(batch) - 1) /
                             static_cast<size_t>(batch)) *
                            static_cast<size_t>(batch);

  // Preprocess once for this segment.
  const size_t produced = im.preprocess_segment(host_input, nsamples, global_offset, opts);
  if (produced == 0) return out;

  // Upload padded shifts (extra rows are zero-padded dummy DM trials).
  std::vector<float> shifts_pad(padded_ndm * static_cast<size_t>(im.nchan), 0.0f);
  std::memcpy(shifts_pad.data(), im.shifts_host.data(),
              im.shifts_host.size() * sizeof(float));
  im.d_shifts_pad.ensure(shifts_pad.size());
  check_cuda(cudaMemcpy(im.d_shifts_pad.ptr, shifts_pad.data(),
                        shifts_pad.size() * sizeof(float), cudaMemcpyHostToDevice),
             "upload padded shifts");

  if (!sopts.zap_freqs_hz.empty()) {
    im.d_zap_freqs.ensure(sopts.zap_freqs_hz.size());
    check_cuda(cudaMemcpy(im.d_zap_freqs.ptr, sopts.zap_freqs_hz.data(),
                          sopts.zap_freqs_hz.size() * sizeof(double),
                          cudaMemcpyHostToDevice),
               "upload zap frequencies");
  }

  // Create cuFFT plan for the fixed batch size.
  if (im.fft_plan == 0 || im.fft_plan_len != fft_size || im.fft_plan_batch != batch) {
    if (im.fft_plan) cufftDestroy(im.fft_plan);
    const cufftResult st = cufftPlan1d(&im.fft_plan, fft_size, CUFFT_R2C, batch);
    if (st != CUFFT_SUCCESS) {
      throw std::runtime_error("cufftPlan1d failed with code " + std::to_string(st));
    }
    im.fft_plan_len = fft_size;
    im.fft_plan_batch = batch;
  }

  im.d_sdedisp.ensure(static_cast<size_t>(batch) * fft_size);
  im.d_resampled.ensure(static_cast<size_t>(batch) * fft_size);
  im.d_fc.ensure(static_cast<size_t>(batch) * nfreq);
  im.d_power.ensure(static_cast<size_t>(batch) * nfreq);
  im.d_pn.ensure(static_cast<size_t>(batch) * nfreq);
  im.d_snr.ensure(static_cast<size_t>(batch) * nfreq);
  const int nblocks = std::min(64, std::max(1, nfreq / 16));
  const int block_len = (nfreq + nblocks - 1) / nblocks;
  im.d_blkmeans.ensure(static_cast<size_t>(batch) * nblocks);
  im.d_peak_val.ensure(static_cast<size_t>(batch) * sopts.top_k);
  im.d_peak_idx.ensure(static_cast<size_t>(batch) * sopts.top_k);
  const int half_width = 8;

  for (size_t start = 0; start < ndm; start += batch) {
    const int real = static_cast<int>(std::min<size_t>(static_cast<size_t>(batch), ndm - start));
    check_cuda(cudaMemset(im.d_sdedisp.ptr, 0,
                          static_cast<size_t>(batch) * fft_size * sizeof(float)),
               "memset search dedisp");

    {
      dim3 block(256);
      dim3 grid(static_cast<unsigned>((produced + 255) / 256), static_cast<unsigned>(batch));
      dedisperse_kernel<<<grid, block>>>(
          im.d_ch.ptr, im.d_shifts_pad.ptr + start * static_cast<size_t>(im.nchan),
          im.d_sdedisp.ptr, im.nchan, static_cast<int>(nsamples), static_cast<int>(produced),
          batch, fft_size);
      check_cuda(cudaGetLastError(), "dedisperse_kernel(search)");
    }

    const size_t total_bins = static_cast<size_t>(batch) * nfreq;
    const unsigned bin_blocks = static_cast<unsigned>((total_bins + 255) / 256);
    std::vector<float> host_val(static_cast<size_t>(batch) * sopts.top_k);
    std::vector<int> host_idx(static_cast<size_t>(batch) * sopts.top_k);

    for (double acc : acc_trials) {
      const float* fft_in = im.d_sdedisp.ptr;
      if (acc != 0.0) {
        const double k = acc / 299792458.0;
        dim3 block(256);
        dim3 grid(static_cast<unsigned>((fft_size + 255) / 256),
                  static_cast<unsigned>(batch));
        resample_accel_kernel<<<grid, block>>>(im.d_sdedisp.ptr, im.d_resampled.ptr, fft_size,
                                               im.tsamp, k, batch);
        check_cuda(cudaGetLastError(), "resample_accel_kernel");
        fft_in = im.d_resampled.ptr;
      }

      {
        const cufftResult st = cufftExecR2C(im.fft_plan, reinterpret_cast<cufftReal*>(
                                                             const_cast<float*>(fft_in)),
                                           im.d_fc.ptr);
        if (st != CUFFT_SUCCESS) {
          throw std::runtime_error("cufftExecR2C failed with code " + std::to_string(st));
        }
      }

      power_spectrum_kernel<<<bin_blocks, 256>>>(im.d_fc.ptr, im.d_power.ptr, nfreq, batch);
      {
        dim3 grid(static_cast<unsigned>(nblocks), static_cast<unsigned>(batch));
        block_mean_kernel<<<grid, 256>>>(im.d_power.ptr, nfreq, nblocks, block_len,
                                         im.d_blkmeans.ptr);
      }
      normalize_spectrum_kernel<<<bin_blocks, 256>>>(im.d_power.ptr, im.d_blkmeans.ptr,
                                                     im.d_pn.ptr, nfreq, nblocks, block_len,
                                                     batch);
      if (!sopts.zap_freqs_hz.empty()) {
        dim3 zgrid(static_cast<unsigned>((nfreq + 255) / 256), static_cast<unsigned>(batch));
        zap_freqs_kernel<<<zgrid, 256>>>(im.d_pn.ptr, nfreq, batch, df,
                                         im.d_zap_freqs.ptr,
                                         static_cast<int>(sopts.zap_freqs_hz.size()), 2);
        check_cuda(cudaGetLastError(), "zap_freqs_kernel");
      }
      {
        const int nk = kmax - kmin + 1;
        dim3 grid(static_cast<unsigned>((nk + 255) / 256), static_cast<unsigned>(batch));
        harmonic_snr_kernel<<<grid, 256>>>(im.d_pn.ptr, im.d_snr.ptr, nfreq, batch,
                                           sopts.harmonics, kmin, kmax);
      }
      check_cuda(cudaGetLastError(), "search spectrum kernels");

      for (int it = 0; it < sopts.top_k; ++it) {
        reduce_max_row_kernel<<<batch, 256>>>(im.d_snr.ptr, nfreq, kmin, kmax, it,
                                              sopts.top_k, im.d_peak_val.ptr,
                                              im.d_peak_idx.ptr);
        check_cuda(cudaGetLastError(), "reduce_max_row_kernel");
        mask_peaks_kernel<<<batch, 256>>>(im.d_snr.ptr, nfreq, im.d_peak_idx.ptr, it,
                                          sopts.top_k, half_width, kmin, kmax);
        check_cuda(cudaGetLastError(), "mask_peaks_kernel");
      }

      check_cuda(cudaMemcpy(host_val.data(), im.d_peak_val.ptr,
                            host_val.size() * sizeof(float), cudaMemcpyDeviceToHost),
                 "download peak values");
      check_cuda(cudaMemcpy(host_idx.data(), im.d_peak_idx.ptr,
                            host_idx.size() * sizeof(int), cudaMemcpyDeviceToHost),
                 "download peak indices");

      for (int r = 0; r < real; ++r) {
        const double dm = im.dms[start + static_cast<size_t>(r)];
        for (int it = 0; it < sopts.top_k; ++it) {
          const size_t pos = static_cast<size_t>(r) * sopts.top_k + it;
          if (host_val[pos] >= sopts.min_snr) {
            PeriodicCandidate c;
            c.dm = dm;
            c.freq_hz = static_cast<double>(host_idx[pos]) * df;
            c.period_s = c.freq_hz > 0.0 ? 1.0 / c.freq_hz : 0.0;
            c.acc_mps2 = acc;
            c.snr = host_val[pos];
            c.segment = segment_index;
            out.push_back(c);
          }
        }
      }
    }
  }

  check_cuda(cudaDeviceSynchronize(), "search_segment sync");
  return out;
}

std::vector<float> GpuProcessor::profiles() const {
  const Impl& im = *impl_;
  if (!im.fold_enabled || im.dms.empty()) return {};
  const size_t total = im.dms.size() * static_cast<size_t>(im.fold_nbins);
  std::vector<float> out(total, 0.0f);
  check_cuda(cudaMemcpy(out.data(), im.d_profiles.ptr, total * sizeof(float),
                        cudaMemcpyDeviceToHost),
             "download profiles");
  return out;
}

std::vector<float> GpuProcessor::channel_profiles() const {
  const Impl& im = *impl_;
  if (!im.chan_fold_enabled) return {};
  const size_t total = static_cast<size_t>(im.nchan) * static_cast<size_t>(im.chan_fold_nbins);
  std::vector<float> out(total, 0.0f);
  check_cuda(cudaMemcpy(out.data(), im.d_chan_profiles.ptr, total * sizeof(float),
                        cudaMemcpyDeviceToHost),
             "download channel profiles");
  return out;
}

std::vector<double> GpuProcessor::fold_grid_redchi(const std::vector<double>& periods_s,
                                                   const std::vector<double>& pdots,
                                                   int nbins, double data_var) {
  Impl& im = *impl_;
  const size_t np = periods_s.size();
  const size_t npd = pdots.size();
  std::vector<double> out(npd * np, 0.0);
  if (np == 0 || npd == 0 || im.dumped_host.empty() || nbins <= 1) return out;
  const size_t ncfg = np * npd;
  const size_t n_ts = im.dumped_host.size();
  std::vector<double> f0s(ncfg), fdots(ncfg);
  for (size_t j = 0; j < npd; ++j) {
    for (size_t i = 0; i < np; ++i) {
      const size_t c = j * np + i;
      const double P = periods_s[i];
      const double Pdot = pdots[j];
      f0s[c] = 1.0 / P;
      fdots[c] = -Pdot / (P * P);
    }
  }
  im.d_grid_ts.ensure(n_ts);
  check_cuda(cudaMemcpy(im.d_grid_ts.ptr, im.dumped_host.data(), n_ts * sizeof(float),
                        cudaMemcpyHostToDevice),
             "upload dumped ts for grid fold");
  im.d_grid_f0.ensure(ncfg);
  im.d_grid_fdot.ensure(ncfg);
  check_cuda(cudaMemcpy(im.d_grid_f0.ptr, f0s.data(), ncfg * sizeof(double),
                        cudaMemcpyHostToDevice),
             "upload grid f0");
  check_cuda(cudaMemcpy(im.d_grid_fdot.ptr, fdots.data(), ncfg * sizeof(double),
                        cudaMemcpyHostToDevice),
             "upload grid fdot");
  im.d_grid_sums.zero(ncfg * static_cast<size_t>(nbins));
  {
    const int threads = 256;
    int blocks = static_cast<int>((n_ts + threads - 1) / threads);
    blocks = std::min(std::max(blocks, 1), 32);
    dim3 grid(static_cast<unsigned>(blocks), static_cast<unsigned>(ncfg));
    const size_t shmem = static_cast<size_t>(nbins) * sizeof(float);
    fold_grid_kernel<<<grid, threads, shmem>>>(im.d_grid_ts.ptr, static_cast<int>(n_ts),
                                              im.tsamp, im.d_grid_f0.ptr, im.d_grid_fdot.ptr,
                                              nbins, im.d_grid_sums.ptr);
    check_cuda(cudaGetLastError(), "fold_grid_kernel");
  }
  std::vector<float> sums(ncfg * static_cast<size_t>(nbins));
  check_cuda(cudaMemcpy(sums.data(), im.d_grid_sums.ptr, sums.size() * sizeof(float),
                        cudaMemcpyDeviceToHost),
             "download grid sums");
  const double nsamp_d = static_cast<double>(n_ts);
  const double prof_var = data_var * nsamp_d / static_cast<double>(nbins);
  for (size_t c = 0; c < ncfg; ++c) {
    const float* p = sums.data() + c * static_cast<size_t>(nbins);
    double avg = 0.0;
    for (int b = 0; b < nbins; ++b) avg += p[b];
    avg /= nbins;
    double chi = 0.0;
    for (int b = 0; b < nbins; ++b) {
      const double d = p[b] - avg;
      chi += d * d;
    }
    out[c] = (prof_var > 0.0) ? chi / (prof_var * static_cast<double>(nbins - 1)) : 0.0;
  }
  check_cuda(cudaDeviceSynchronize(), "fold_grid_redchi sync");
  return out;
}

std::vector<unsigned char> GpuProcessor::last_channel_mask() const {
  return impl_->last_mask_host;
}

std::vector<unsigned char> GpuProcessor::last_block_mask() const {
  return impl_->last_block_mask_host;
}

std::vector<double> GpuProcessor::last_block_rms() const {
  return impl_->last_block_rms_host;
}

const std::vector<float>& GpuProcessor::dumped_timeseries() const {
  return impl_->dumped_host;
}

}  // namespace vl
