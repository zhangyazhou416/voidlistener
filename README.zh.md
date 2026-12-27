<div align="center">

# 🔭 voidlistener

**C++ / CUDA 脉冲星搜索软件**

读取 SIGPROC filterbank 与 PSRFITS 搜索模式数据 → GPU 预处理 / RFI 清理 /
去色散 → 周期、加速度与单脉冲搜索 → 候选体分析与仿 PRESTO `prepfold` 候选图

[![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus&logoColor=white)](https://isocpp.org/)
[![CUDA](https://img.shields.io/badge/CUDA-12%20%2F%2013-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![CMake](https://img.shields.io/badge/CMake-%E2%89%A53.20-064F8C?logo=cmake&logoColor=white)](https://cmake.org/)
[![cfitsio](https://img.shields.io/badge/cfitsio-PSRFITS-orange)](https://heasarc.gsfc.nasa.gov/fitsio/)
[![tests](https://img.shields.io/badge/ctest-3%20%2F%203%20passed-brightgreen)](#tests)

[English](README.md) · **中文**

</div>

---

<p align="center">
  <img src="docs/pipeline_zh.png" alt="处理流程" width="92%">
</p>
<p align="center"><i>处理流程总览：数据读取 → GPU 预处理 → 周期 / 单脉冲两条搜索分支 → 候选分析与绘图</i></p>

## 目录

- [✨ 功能特性](#features)
- [📦 支持的数据格式](#formats)
- [🚀 快速开始](#quickstart)
- [🛠 工具一览](#tools)
  - [voidheader](#voidheader) · [voidprep](#voidprep) · [voidsearch](#voidsearch)
  - [voidcand](#voidcand) · [voidsp](#voidsp) · [voidrfi](#voidrfi)
  - [绘图脚本](#plotting)
- [🖼 示例图](#examples)
- [📁 目录结构](#layout)
- [🧪 测试](#tests)
- [🗺 路线图与限制](#roadmap)

---

<a id="features"></a>
## ✨ 功能特性

| | 特性 |
|---|---|
| 📡 | **双格式读取**：SIGPROC `.fil`（多极化 `nifs` / 子字节打包）与 PSRFITS 搜索模式（SUBINT、缩放/权重/偏移） |
| ⚡ | **GPU 流式处理**：分段流式 + lookahead 重叠，逐通道归一化、通道掩码、zero-DM、线性插值去色散 |
| 🧹 | **RFI 清理**：自动通道 + ~0.5 s 时间块 MAD 掩码（`--rfi-clean`），birdie 频率表（`--zap-freq` / `--zaplist`） |
| 🔍 | **周期搜索**：cuFFT + 红噪声扣除 + 谐波求和 + top-k 峰值，跨段/跨 DM 聚类、谐波去重、psrcat 比对 |
| 🌀 | **加速度搜索**：时间域多普勒重采样，自动 trial 间距 `c/(fmax·T²)`（`--acc-max`） |
| 💥 | **单脉冲搜索**：多宽度 boxcar 匹配滤波 + DM/时间聚类 |
| 🎯 | **候选体分析**：profile / 子积分 / 频率-相位折叠、DM 曲线、Period/Pdot χ² 网格拟合、近似重心折叠 |
| 🖥 | **PRESTO 兼容输出**：二进制 `.cand`（`fourierprops`）、`.bestprof`、仿 `prepfold` 彩色分区候选图 |
| 📈 | **诊断图**：RFI 掩码图、单脉冲诊断图（SPD）、处理流程图生成脚本 |

---

<a id="formats"></a>
## 📦 支持的数据格式

| 格式 | 支持内容 |
|---|---|
| **SIGPROC filterbank** `.fil` | nbits 1/2/4/8/16/32（32=float32）；按 dspsr 约定处理 `nifs` 多极化（`1`=Intensity、`2`=PPQQ、`4`=Coherence，布局 `[pol][chan]`，子字节 LSB-first，总强度 = pol0 + pol1，与 psrchive `Integration::pscrunch` 一致）；表驱动头部解析；头部字节序探测 |
| **PSRFITS 搜索模式** `.fits` / `.sf` | 主 HDU + `SUBINT` 二进制表；nbits 1/2/4/8/16/32/64；应用 `DAT_SCL` / `DAT_OFFS` / `DAT_WTS` / `ZERO_OFF`；多极化平均为总强度；读取 HDU 列表、子积分元数据 |

两种格式通过统一流式接口 `vl::RawDataSource` 输出行主序 `float32` 总强度样本
`(nsamples × nchan)`，格式由文件内容自动嗅探。

---

<a id="quickstart"></a>
## 🚀 快速开始

**依赖**：CMake ≥ 3.20、C++17 编译器、CUDA Toolkit（含 cuFFT）、cfitsio
（通过 `CFITSIO_DIR` 或默认路径查找，如 `~/Pulsar/cfitsio`）。

```bash
# 构建 + 测试
cmake -S . -B build
cmake --build build -j
ctest --test-dir build --output-on-failure

# 典型流程：查看头部 → FFT 周期搜索 → 候选体分析 + 画图
./build/voidheader  obs.fil
./build/voidsearch  obs.fil --dm-range 0:200:0.5 --fmax 2000 --out cands.csv
./build/voidcand    obs.fil --dm 26 --period 0.7145197 --out candidate
python3 scripts/plot_candidate.py candidate.json candidate.png
```

> CUDA 架构默认 `-DVL_CUDA_ARCH=native`；可指定如 `-DVL_CUDA_ARCH=89`。
> `-DVL_ENABLE_CUDA=OFF` 可只构建 CPU 读取器。

---

<a id="tools"></a>
## 🛠 工具一览

| 工具 | 用途 | 主要输出 |
|---|---|---|
| `voidheader` | 文件头部信息（仿 PRESTO `readfile`） | 终端信息 / 可选带通统计 |
| `voidprep` | 预处理 + 去色散诊断 | 各 DM 折叠 S/N、去色散时间序列 |
| `voidsearch` | GPU FFT 周期 / 加速度搜索 | 表格、CSV、PRESTO `.cand` |
| `voidsp` | GPU 多宽度单脉冲搜索 | 表格、事件 CSV |
| `voidcand` | 候选体分析与参数拟合 | JSON、`.bestprof` |
| `voidrfi` | RFI 统计与掩码导出 | RFI JSON |
| `scripts/plot_candidate.py` | 候选体图（仿 `prepfold`） | PNG |
| `scripts/plot_spd.py` | 单脉冲诊断图（SPD） | PNG |
| `scripts/plot_rfi.py` | RFI 诊断图 | PNG |

---

<a id="voidheader"></a>
### 📋 voidheader — 查看文件信息（仿 PRESTO `readfile`）

```bash
./build/voidheader <file.fil | file.fits> [--stats] [--max-samples N]
```

输出 Telescope / Observer / Source / Backend / 观测日期 / MJD / RA-Dec（时分秒）/
极化类型与数目 / 采样时间 / 中心频率 / 通道范围与带宽 / Beam / 子积分与文件时长 /
bits / bytes & samples per spectrum / zero offset / 文件头字节数 / PSRFITS 专属信息
（HDUs、FITS typecode、DATA column、缩放标志）。`--stats` 额外计算带通统计。

<a id="voidprep"></a>
### 🧪 voidprep — GPU 预处理 + 去色散诊断

按段流式处理：逐通道 RMS 归一化、通道掩码（`--zap` + 零方差自动 zap）、可选 zero-DM、
自动 RFI 掩码、DM trial 生成、线性插值非相干去色散、折叠累计。

```bash
./build/voidprep <file> --dm-range 0:60:1 --fold-period 0.25 --bins 512 --top 10
./build/voidprep <file> --dm 30 --dump-dm 30 --dump-tim out.tim
```

<details>
<summary>选项</summary>

`--zap 0,5,10:20`　`--mask rfi_report.json`　`--no-normalize`　`--zero-dm`　`--rfi-clean`　`--rfi-sigma S`　`--segment N`　`--profile-out p.csv`

</details>

<a id="voidsearch"></a>
### 🔍 voidsearch — GPU FFT 周期搜索

分段流式：每个 DM trial 去色散（零填充至 `--fft-size`）→ cuFFT R2C → 功率谱 →
分块均值红噪声基线扣除 → 可选 birdie 频率 zap → 谐波求和 → 每 DM 每段 top-K 峰值 →
跨段合并 → 跨 DM 聚类 → 谐波去重 → 可选 psrcat 已知脉冲星比对。

```bash
# 周期搜索
./build/voidsearch <file> --dm-range 0:200:0.5 --fmin 0.05 --fmax 2000 \
    --harmonics 4 --min-snr 6 --top-k 3 --out cands.csv --top 20

# 双星多普勒加速度搜索
./build/voidsearch <file> --dm-range 0:200:0.5 --fmax 2000 --acc-max 100

# 输出 PRESTO 二进制 .cand（fourierprops 数组，88 字节/条）
./build/voidsearch <file> --dm-range 0:200:0.5 --cand-out cands.cand

# 已知脉冲星比对
./build/voidsearch <file> ... --psrcat $HOME/Pulsar/psrcat/psrcat.db [--remove-known]
```

- **CSV 列**：`dm, dm_err, dm_min, dm_max, acc_mps2, period_s, freq_hz, snr_max, snr_sum, segments, ndm, known`
- **DM 估计**：`dm` 为跨 DM trial 的 S/N 加权平均，`dm_err` 为加权标准差（DM 曲线平缓时较大），`dm_min`–`dm_max` 为探测到的 DM 范围
- **跨 DM 聚类**：同频率（±2 df）且加速度一致 → 合并，`ndm` 为命中 DM 数（`--min-dms` 过滤）
- **谐波去重**：`f = h·f_lo`（h=2..8、DM 范围邻近、S/N ≥ 25% 基频）自动移除（`--keep-harmonics` 保留）
- **加速度搜索**：`t + ½(a/c)t²` 重采样后 FFT；trial 间距 `c/(fmax·T²)`，trial 数受 `--acc-max` 限制
- **自动 RFI 清理**：`--rfi-clean` 按 ~0.5 s 时间块统计，MAD 检测异常通道/时间段；`--zap-freq` / `--zaplist` 抑制 birdie 谱线

<details>
<summary>选项</summary>

`--fft-size N`（2 的幂）　`--zap`　`--mask rfi_report.json`　`--no-normalize`　`--zero-dm`　`--rfi-clean`　`--rfi-sigma S`
`--zap-freq f1,f2`　`--zaplist file`　`--min-segments`　`--min-dms`　`--keep-harmonics`
`--acc-max <m/s²>`　`--acc-step <m/s²>`　`--psr-period-tol <frac>`　`--out csv`　`--cand-out file`　`--top K`

</details>

<a id="voidcand"></a>
### 🎯 voidcand — 候选体分析（JSON + `.bestprof` + 候选图）

一次 GPU 扫描完成：逐通道折叠（频率-相位）、候选 DM 去色散时间序列导出、多 DM 折叠
S/N 与 reduced-χ² 曲线、局部 Period/Pdot 折叠网格。

```bash
./build/voidcand <file> --dm 26 --period 0.7145197 --bins 64 --subints 16 \
    --out candidate
python3 scripts/plot_candidate.py candidate.json candidate.png

# 重心折叠（近似 Roemer 延迟）
./build/voidcand <file> --dm 26 --period 0.7145197 --bary \
    --ra 53.24754 --dec 54.57870 --out candidate
```

- **折叠统计（PRESTO 公式）**：`data_avg/std`、`profile_avg/std`、`redchi`、`subint_redchi`、每 DM `redchi`；`Prob(Noise)` 与等效高斯 σ
- **P / Pdot 拟合**：由 reduced-χ² 峰值抛物线拟合最佳 `P_topo`、`P'_topo` 及 1σ 误差（Δχ²=1）；用拟合参数重新折叠，若稳健折叠 S/N 比输入周期下降 >2% 则回退输入周期
- **重心折叠** `--bary`：低精度 Roemer 延迟（椭圆地球轨道 + 天文台周日项；内置 Parkes/Arecibo/GBT/Effelsberg/MeerKAT/FAST/VLA/Jodrell/LOFAR/GMRT 站址），输出 `Epoch_bary`、`P_bary`；不替代 TEMPO2 定时（无 Einstein/Shapiro 延迟、无 JPL 历表）
- **PRESTO 兼容 `.bestprof`**：字段与 `prepfold` `write_bestprof` 一致
- JSON 中额外包含扫描网格、折叠统计与子积分数据供绘图

<details>
<summary>候选图布局（仿 PRESTO <code>prepfold</code>）</summary>

- **左上** `2 Pulses of Best Profile`：2 周期折叠曲线、平均虚线、±1σ 误差棒、底部总时间分辨率误差条
- **中上** Candidate / Folding 信息：源名、望远镜、Epoch_topo/Epoch_bary、T_sample、Data/Profile 统计
- **右上** `Search Information`：RA/DEC、DOF_eff、χ²_red、P(Noise)、DM、P_topo/P'_topo ± 误差、重心参数、轨道占位
- **左中** `Profiles vs Time`（时间-相位水瀑）
- **窄列** `Reduced χ² vs Time`（右轴 Fraction of Observation）
- **右中** `Sub-bands`（频率-相位，左子带编号轴 + 右 MHz 轴）
- **中下** `DM vs Reduced χ²`
- **右侧** `P-dot vs χ²`、`Period vs χ²`、`Period-Pdot` χ² 图（Anti-Rainbow 色表、拟合点误差十字、Freq/F-dot 次坐标）
- 颜色分区：蓝（profile/候选信息）、绿（搜索信息/子带）、紫（时间水瀑）、橙（χ²-时间）、青（DM 曲线）、红（右侧诊断）

</details>

<details>
<summary>选项</summary>

`--dm-range a:b:s`　`--no-pd-search`　`--rfi-clean`　`--rfi-sigma S`　`--mask rfi_report.json`　`--zap`　`--no-normalize`
`--zero-dm`　`--segment N`　`--bary`　`--ra/--dec`　`--site-lat/--site-lon/--site-height`

</details>

<a id="voidsp"></a>
### 💥 voidsp — GPU 单脉冲搜索

逐段、逐 DM 去色散后做多宽度 boxcar 匹配滤波（宽度 1,2,4,… ≤ `--max-width`），提取
阈值以上强事件，并在 DM/时间平面聚类。

```bash
./build/voidsp <file> --dm-range 0:200:0.5 --min-snr 6 --max-width 32 \
    --top-events 5 --time-tol 0.02 --out events.csv --top 20
```

- **CSV 列**：`time_s, dm, snr, width_samples, ndm`

<details>
<summary>选项</summary>

`--min-dms`　`--rfi-clean`　`--rfi-sigma`　`--mask rfi_report.json`　`--zap`　`--no-normalize`　`--zero-dm`　`--segment`

</details>

<a id="voidrfi"></a>
### 🧹 voidrfi — RFI 诊断数据导出

使用与 `--rfi-clean` 相同的通道 + 时间块统计，导出每通道、每时间块 RMS 矩阵与掩码矩阵
（JSON）供绘图。

```bash
./build/voidrfi <file> --out rfi_report [--rfi-sigma 5] [--zap 0,5] \
    [--segment N] [--max-blocks 1500]
python3 scripts/plot_rfi.py rfi_report.json rfi_report.png
```

生成的 `rfi_report.json` 可直接用于所有处理工具的 `--mask` 选项（先按报告的坏通道
与通道-时间块掩码将输入样本置零，再做后续处理；可与 `--rfi-clean` 叠加使用）：

```bash
./build/voidsearch <file> ... --mask rfi_report.json
./build/voidprep   <file> ... --mask rfi_report.json
./build/voidcand   <file> ... --mask rfi_report.json
./build/voidsp     <file> ... --mask rfi_report.json
```

<a id="plotting"></a>
### 📊 绘图脚本

| 脚本 | 输入 | 输出与内容 |
|---|---|---|
| `scripts/plot_candidate.py` | `voidcand` JSON | 仿 PRESTO `prepfold` 候选图（颜色分区、参数对齐、科学计数法） |
| `scripts/plot_spd.py events.csv` | `voidsp` CSV | 单脉冲诊断图：S/N-时间、DM-时间、S/N-DM、参数框、DM 分布 |
| `scripts/plot_rfi.py rfi_report.json` | `voidrfi` JSON | RFI 图：通道 RMS、时间-频率掩码图（红色叠加）、掩码比例曲线 |
| `scripts/make_pipeline_diagram.py` | — | 重新生成 `docs/pipeline_zh.png` / `docs/pipeline_en.png` |

---

<a id="examples"></a>
## 🖼 示例图

### 候选体图

`voidcand` + `scripts/plot_candidate.py`（subband3.fil，J0332+5434，DM=26，
P=714.5197 ms，开启 `--bary` 重心折叠）

<img src="docs/example_candidate.png" alt="候选体图示例" width="900">

### RFI 诊断图

`voidrfi` + `scripts/plot_rfi.py`（subband3.fil；红色为被自动掩码的
通道-时间块）

<img src="docs/example_rfi.png" alt="RFI 诊断图示例" width="900">

### 单脉冲诊断图

`voidsp` + `scripts/plot_spd.py`（tutorial.fil）

<img src="docs/example_spd.png" alt="单脉冲诊断图示例" width="900">

---

<a id="layout"></a>
## 📁 目录结构

```text
include/voidlistener/
  io/        raw_header.hpp  data_source.hpp  sigproc_reader.hpp  fits_reader.hpp
  core/      gpu_processor.hpp  barycentric.hpp
src/io/      SIGPROC / PSRFITS 读取器实现、格式嗅探工厂
src/core/    gpu_processor.cu（CUDA 预处理/去色散/FFT/折叠/单脉冲 kernels）
             barycentric.cpp（低精度 Roemer 重心延迟模型）
apps/        voidheader  voidprep  voidsearch  voidcand  voidsp  voidrfi
scripts/     plot_candidate.py  plot_spd.py  plot_rfi.py  make_pipeline_diagram.py
tests/       test_io.cpp  test_gpu.cpp  test_barycentric.cpp
docs/        pipeline_zh.png  pipeline_en.png
             example_candidate.png  example_rfi.png  example_spd.png
```

---

<a id="tests"></a>
## 🧪 测试

| 测试 | 覆盖内容 |
|---|---|
| `test_io` | SIGPROC/PSRFITS 合成往返（多极化、子字节打包）+ peasoup `tutorial.fil` 实测 |
| `test_gpu` | 合成色散脉冲折叠、去色散时间序列导出、逐通道折叠相位对齐、RFI 掩码、周期/加速度（8000 m/s²）/单脉冲搜索 |
| `test_barycentric` | Roemer 延迟年振幅、周日项、周期因子一致性 |

```bash
ctest --test-dir build --output-on-failure
```

---

<a id="roadmap"></a>
## 🗺 路线图与已知限制

- ✅ 格式读取（`.fil`、PSRFITS 搜索模式、仿 PRESTO 头部输出）
- ✅ GPU 预处理 / 去色散、自动 RFI 掩码 + zaplist、RFI 诊断图
- ✅ FFT 周期搜索、多普勒加速度搜索、跨段/跨 DM 聚类、谐波去重、psrcat 比对
- ✅ PRESTO `.cand` / `.bestprof` 输出、候选体分析与仿 PRESTO 候选图
- ✅ 单脉冲搜索与 SPD 图、近似重心折叠、P/Pdot 拟合与误差
- 🚧 待实现：jerk（二阶导数）搜索、TEMPO2 级别重心定时、PSRFITS 折叠模式读取、
  多文件拼接与中断续跑、更精细的 RFI 统计可视化
