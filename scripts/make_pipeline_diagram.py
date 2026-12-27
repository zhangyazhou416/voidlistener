#!/usr/bin/env python3
"""Generate processing-pipeline flowcharts (Chinese and English) in docs/."""

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

C_BLUE = "#1f4e79"
C_GREEN = "#15803d"
C_ORANGE = "#c2410c"
C_PURPLE = "#5b21b6"
C_TEAL = "#0f766e"
BG_BLUE = "#eef4fb"
BG_GREEN = "#eef8f1"
BG_ORANGE = "#fdf2e8"
BG_PURPLE = "#f3eefb"
BG_TEAL = "#e9f6f4"
BG_GRAY = "#f4f5f7"
EDGE_GRAY = "#98a2b3"

TXT = {
    "en": {
        "files": "Input files\nSIGPROC .fil  /  PSRFITS .sf, .fits",
        "raw": "RawDataSource\ncontent-based format sniffing\nstreaming float32 total intensity",
        "header": "voidheader\nPRESTO readfile-style\nheader / metadata / stats",
        "prep_title": "GpuProcessor::preprocess_segment   (streaming segments with lookahead overlap)",
        "p1": "Transpose\nsample-major → channel-major",
        "p2": "Block statistics\nRFI mask (MAD)\n--rfi-clean",
        "p3": "Normalize (mean/RMS)\nchannel zap / zero-DM",
        "p4": "Dedispersion kernels\nDM trials + linear interp\n(shared by both branches)",
        "search_title": "voidsearch — GPU FFT periodic search",
        "s1": "DM trials\n+ Doppler accel.\nresampling (--acc-max)",
        "s2": "cuFFT R2C\n→ power spectrum",
        "s3": "Red-noise\nblock baseline\n+ zaplist",
        "s4": "Harmonic sum\n+ top-k peaks",
        "s5": "Cross-seg merge\ncross-DM cluster\nharmonic dedup\npsrcat match",
        "search_out": "Outputs: table / CSV  •  PRESTO binary .cand",
        "sp_title": "voidsp — GPU single-pulse search",
        "sp1": "Dedispersion\nper DM trial",
        "sp2": "Boxcar matched\nfilter widths 1,2,4..W",
        "sp3": "Top events +\nDM/time clustering",
        "sp_out": "Outputs: table / CSV",
        "cand_title": "voidcand — candidate analysis",
        "cand_lines": (
            "• Fold dedispersed series: profile, sub-intervals, per-channel phase profiles\n"
            "• DM–S/N and reduced-χ² curves\n"
            "• Local Period / P-dot χ² grid → best-fit P, Pdot ± errors\n"
            "• Barycentric Roemer folding (--bary)\n"
            "• Export JSON + PRESTO-compatible .bestprof"
        ),
        "plot_cand": "scripts/plot_candidate.py\nPRESTO prepfold-style\ncandidate figure (PNG)",
        "plot_spd": "scripts/plot_spd.py\nsingle-pulse diagnostic\nfigure (PNG)",
        "support": "Utilities:  voidprep (dedispersion + folding diagnostics)   •   ctest: test_io, test_gpu, test_barycentric",
    },
    "zh": {
        "files": "输入文件\nSIGPROC .fil  /  PSRFITS .sf, .fits",
        "raw": "RawDataSource\n按内容嗅探格式\n流式输出 float32 总强度",
        "header": "voidheader\n仿 PRESTO readfile\n头部 / 元数据 / 统计",
        "prep_title": "GpuProcessor::preprocess_segment   （分段落流式处理，带 lookahead 重叠）",
        "p1": "转置\nsample-major → channel-major",
        "p2": "时间块统计\nRFI 掩码（MAD）\n--rfi-clean",
        "p3": "逐通道归一化\nzap / zero-DM",
        "p4": "去色散 kernel\nDM trial + 线性插值\n（两条搜索分支共用）",
        "search_title": "voidsearch — GPU FFT 周期搜索",
        "s1": "DM trial\n+ 多普勒加速度\n重采样 (--acc-max)",
        "s2": "cuFFT R2C\n→ 功率谱",
        "s3": "红噪声扣除\n分块基线\n+ zaplist",
        "s4": "谐波求和\n+ top-k 峰值",
        "s5": "跨段合并\n跨 DM 聚类\n谐波去重\npsrcat 比对",
        "search_out": "输出：表格 / CSV  •  PRESTO 二进制 .cand",
        "sp_title": "voidsp — GPU 单脉冲搜索",
        "sp1": "逐 DM 去色散",
        "sp2": "多宽度 boxcar\n匹配滤波 1,2,4..W",
        "sp3": "top 事件提取 +\nDM/时间聚类",
        "sp_out": "输出：表格 / CSV",
        "cand_title": "voidcand — 候选体分析",
        "cand_lines": (
            "• 折叠去色散序列：profile、子积分、逐通道相位谱\n"
            "• DM–S/N 与 reduced-χ² 曲线\n"
            "• 局部 Period / P-dot χ² 网格 → 最佳拟合 P、Pdot ± 误差\n"
            "• 重心 Roemer 折叠 (--bary)\n"
            "• 导出 JSON + PRESTO 兼容 .bestprof"
        ),
        "plot_cand": "scripts/plot_candidate.py\n仿 PRESTO prepfold\n候选体图（PNG）",
        "plot_spd": "scripts/plot_spd.py\n单脉冲诊断图（PNG）",
        "support": "辅助工具：  voidprep（去色散 + 折叠诊断）   •   ctest：test_io, test_gpu, test_barycentric",
    },
}


def box(ax, x, y, w, h, text, edge, bg, fontsize=10, weight="normal", rounding=1.5):
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h,
            boxstyle=f"round,pad=0,rounding_size={rounding}",
            facecolor=bg, edgecolor=edge, linewidth=1.3, zorder=1,
        )
    )
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fontsize, color="#1a1a1a", zorder=2, linespacing=1.35,
            weight=weight)


def arrow(ax, x1, y1, x2, y2):
    ax.add_patch(
        FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=16,
                        linewidth=1.5, color="#556070", zorder=3,
                        shrinkA=1, shrinkB=1)
    )


def make(lang, out_path):
    T = TXT[lang]
    font_family = "Noto Sans CJK SC" if lang == "zh" else "DejaVu Sans"
    plt.rcParams["font.family"] = font_family
    fig = plt.figure(figsize=(16, 10.2))
    ax = fig.add_axes([0.01, 0.01, 0.98, 0.95])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    # ---- row A: input / readers ----
    box(ax, 2, 86, 21, 10, T["files"], C_TEAL, BG_TEAL, 10.5)
    box(ax, 28, 86, 29, 10, T["raw"], C_BLUE, BG_BLUE, 10.5)
    box(ax, 62, 86, 26, 10, T["header"], C_BLUE, BG_BLUE, 10.5)
    arrow(ax, 23, 91, 28, 91)
    arrow(ax, 57, 91, 62, 91)

    # ---- row B: preprocessing ----
    ax.add_patch(FancyBboxPatch((1.5, 61), 97, 20,
                                boxstyle="round,pad=0,rounding_size=1.8",
                                facecolor=BG_GRAY, edgecolor="#667085",
                                linewidth=1.3, zorder=1))
    ax.text(50, 78.7, T["prep_title"], ha="center", va="center", fontsize=11,
            weight="bold", color="#344054", zorder=2)
    box(ax, 4, 64, 21.5, 12, T["p1"], C_BLUE, "white", 10)
    box(ax, 27.5, 64, 21.5, 12, T["p2"], C_BLUE, "white", 10)
    box(ax, 51, 64, 21.5, 12, T["p3"], C_BLUE, "white", 10)
    box(ax, 74.5, 64, 22, 12, T["p4"], C_PURPLE, "white", 10)
    arrow(ax, 25.5, 70, 27.5, 70)
    arrow(ax, 49, 70, 51, 70)
    arrow(ax, 72.5, 70, 74.5, 70)
    arrow(ax, 42, 86, 42, 81)

    # ---- row C: two search branches ----
    # periodic branch
    ax.add_patch(FancyBboxPatch((1.5, 36), 59, 21,
                                boxstyle="round,pad=0,rounding_size=1.8",
                                facecolor=BG_GREEN, edgecolor=C_GREEN,
                                linewidth=1.4, zorder=1))
    ax.text(31, 54.8, T["search_title"], ha="center", va="center", fontsize=11,
            weight="bold", color=C_GREEN, zorder=2)
    box(ax, 3.5, 43.2, 10.6, 9, T["s1"], C_GREEN, "white", 8.2)
    box(ax, 15.2, 43.2, 9.4, 9, T["s2"], C_GREEN, "white", 8.2)
    box(ax, 25.7, 43.2, 9.4, 9, T["s3"], C_GREEN, "white", 8.2)
    box(ax, 36.2, 43.2, 9.4, 9, T["s4"], C_GREEN, "white", 8.2)
    box(ax, 46.7, 43.2, 12.3, 9, T["s5"], C_GREEN, "white", 8.0)
    for x1, x2 in ((14.1, 15.2), (24.6, 25.7), (35.1, 36.2), (45.6, 46.7)):
        arrow(ax, x1, 47.7, x2, 47.7)
    box(ax, 3.5, 38.0, 55.5, 3.6, T["search_out"], C_GREEN, "white", 8.8)

    # single-pulse branch
    ax.add_patch(FancyBboxPatch((64, 36), 34.5, 21,
                                boxstyle="round,pad=0,rounding_size=1.8",
                                facecolor=BG_ORANGE, edgecolor=C_ORANGE,
                                linewidth=1.4, zorder=1))
    ax.text(81.25, 54.8, T["sp_title"], ha="center", va="center", fontsize=11,
            weight="bold", color=C_ORANGE, zorder=2)
    box(ax, 66, 43.2, 9.4, 9, T["sp1"], C_ORANGE, "white", 8.4)
    box(ax, 77.0, 43.2, 10.5, 9, T["sp2"], C_ORANGE, "white", 8.4)
    box(ax, 89.0, 43.2, 8.8, 9, T["sp3"], C_ORANGE, "white", 8.4)
    arrow(ax, 75.4, 47.7, 77.0, 47.7)
    arrow(ax, 87.5, 47.7, 89.0, 47.7)
    box(ax, 66, 38.0, 31.8, 3.6, T["sp_out"], C_ORANGE, "white", 8.8)

    arrow(ax, 25, 61, 25, 57)
    arrow(ax, 80, 61, 80, 57)

    # ---- row D: candidate analysis + plotting ----
    box(ax, 1.5, 12.5, 50, 19.5, "", C_PURPLE, BG_PURPLE)
    ax.text(4.0, 29.2, T["cand_title"], ha="left", va="center", fontsize=11,
            weight="bold", color=C_PURPLE, zorder=2)
    ax.text(4.0, 20.4, T["cand_lines"], ha="left", va="center", fontsize=9.3,
            color="#1a1a1a", zorder=2, linespacing=1.55)
    arrow(ax, 25, 36, 25, 32)

    box(ax, 55, 16.0, 19, 14, T["plot_cand"], C_PURPLE, BG_PURPLE, 9.5)
    arrow(ax, 51.5, 23, 55, 23)

    box(ax, 78, 16.0, 21, 14, T["plot_spd"], C_ORANGE, BG_ORANGE, 9.5)
    arrow(ax, 81.25, 36, 88.5, 30)

    box(ax, 1.5, 3.0, 97.5, 5.5, T["support"], "#667085", BG_GRAY, 9.3)

    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("Wrote", out_path)


if __name__ == "__main__":
    os.makedirs("docs", exist_ok=True)
    make("en", "docs/pipeline_en.png")
    make("zh", "docs/pipeline_zh.png")
