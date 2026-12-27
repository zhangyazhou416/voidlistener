#include "voidlistener/core/gpu_processor.hpp"

#include <cuda_runtime.h>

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
                                  int out_len, int ndm) {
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
  out[static_cast<size_t>(dm) * out_len + t] = sum;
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

  std::vector<unsigned char> last_mask_host;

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

  void compute_shifts(double dm, std::vector<float>& out) const {
    out.resize(static_cast<size_t>(nchan));
    for (int c = 0; c < nchan; ++c) {
      double shift = dispersion_delay_seconds(dm, freqs[c], fref) / tsamp;
      if (shift < 0.0) shift = 0.0;
      out[c] = static_cast<float>(shift);
    }
  }
};

GpuProcessor::GpuProcessor(int nchan, const std::vector<double>& chan_freqs_mhz,
                           double tsamp_seconds)
    : impl_(std::make_unique<Impl>(nchan, chan_freqs_mhz, tsamp_seconds)) {}

GpuProcessor::~GpuProcessor() = default;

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

size_t GpuProcessor::lookahead_samples() const { return impl_->lookahead; }

size_t GpuProcessor::process_segment(const float* host_input, size_t nsamples,
                                     uint64_t global_offset, const PreprocessOptions& opts) {
  Impl& im = *impl_;
  if (!host_input) throw std::runtime_error("GpuProcessor: null input");
  if (nsamples <= im.lookahead) return 0;
  const int nsamp_in = static_cast<int>(nsamples);
  const size_t out_len = nsamples - im.lookahead;
  const size_t ndm = im.dms.size();
  const int nchan = im.nchan;

  // 1) upload sample-major input and transpose to channel-major
  im.d_input.ensure(nsamples * static_cast<size_t>(nchan));
  check_cuda(cudaMemcpy(im.d_input.ptr, host_input,
                        nsamples * static_cast<size_t>(nchan) * sizeof(float),
                        cudaMemcpyHostToDevice),
             "upload segment");
  im.d_ch.ensure(nsamples * static_cast<size_t>(nchan));
  {
    dim3 block(32, 32);
    dim3 grid((nchan + 31) / 32, (nsamp_in + 31) / 32);
    transpose_kernel<<<grid, block>>>(im.d_input.ptr, im.d_ch.ptr, nsamp_in, nchan);
    check_cuda(cudaGetLastError(), "transpose_kernel");
  }

  // 2) channel statistics
  channel_stats_kernel<<<nchan, 256>>>(im.d_ch.ptr, nsamp_in, im.d_mean.ptr, im.d_rms.ptr);
  check_cuda(cudaGetLastError(), "channel_stats_kernel");

  // 3) build channel mask: user zap list + finite/non-zero rms
  {
    std::vector<unsigned char> user_mask(static_cast<size_t>(nchan), 1);
    for (int c : opts.zap_channels) {
      if (c >= 0 && c < nchan) user_mask[static_cast<size_t>(c)] = 0;
    }
    check_cuda(cudaMemcpy(im.d_user_mask.ptr, user_mask.data(),
                          static_cast<size_t>(nchan) * sizeof(unsigned char),
                          cudaMemcpyHostToDevice),
               "upload user mask");
    const int threads = 128;
    build_mask_kernel<<<(nchan + threads - 1) / threads, threads>>>(
        im.d_rms.ptr, nchan, im.d_user_mask.ptr, im.d_mask.ptr);
    check_cuda(cudaGetLastError(), "build_mask_kernel");
    check_cuda(cudaMemcpy(im.last_mask_host.data(), im.d_mask.ptr,
                          static_cast<size_t>(nchan) * sizeof(unsigned char),
                          cudaMemcpyDeviceToHost),
               "download mask");
  }

  // 4) per-channel baseline subtraction / rms normalization (masked -> 0)
  {
    dim3 block(256);
    dim3 grid(static_cast<unsigned>((nsamp_in + 255) / 256), static_cast<unsigned>(nchan));
    normalize_kernel<<<grid, block>>>(im.d_ch.ptr, nsamp_in, nchan, im.d_mean.ptr,
                                      im.d_rms.ptr, im.d_mask.ptr, opts.normalize ? 1 : 0);
    check_cuda(cudaGetLastError(), "normalize_kernel");
  }

  // 5) zero-DM subtraction over active channels
  if (opts.zero_dm) {
    count_active_kernel<<<1, 256>>>(im.d_mask.ptr, nchan, im.d_counts.ptr);
    check_cuda(cudaGetLastError(), "count_active_kernel");
    const int threads = 256;
    const int blocks = (nsamp_in + threads - 1) / threads;
    zero_dm_kernel<<<blocks, threads>>>(im.d_ch.ptr, nsamp_in, nchan, im.d_mask.ptr,
                                        im.d_counts.ptr);
    check_cuda(cudaGetLastError(), "zero_dm_kernel");
  }

  // 6) dedispersion for all DM trials
  if (ndm > 0) {
    im.d_dedisp.ensure(ndm * out_len);
    dim3 block(256);
    dim3 grid(static_cast<unsigned>((out_len + 255) / 256), static_cast<unsigned>(ndm));
    dedisperse_kernel<<<grid, block>>>(im.d_ch.ptr, im.d_shifts.ptr, im.d_dedisp.ptr, nchan,
                                       nsamp_in, static_cast<int>(out_len),
                                       static_cast<int>(ndm));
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

  // 8) optional dump of dedispersed time series for one DM
  if (im.dump_enabled) {
    im.d_dump_out.ensure(out_len);
    dim3 block(256);
    dim3 grid(static_cast<unsigned>((out_len + 255) / 256), 1);
    dedisperse_kernel<<<grid, block>>>(im.d_ch.ptr, im.d_dump_shifts.ptr, im.d_dump_out.ptr,
                                       nchan, nsamp_in, static_cast<int>(out_len), 1);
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

std::vector<unsigned char> GpuProcessor::last_channel_mask() const {
  return impl_->last_mask_host;
}

const std::vector<float>& GpuProcessor::dumped_timeseries() const {
  return impl_->dumped_host;
}

}  // namespace vl
