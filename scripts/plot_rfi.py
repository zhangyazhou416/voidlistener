#!/usr/bin/env python3
"""Plot RFI diagnostics from `voidrfi` JSON output.

Panels:
  - channel median block RMS vs frequency (zapped channels marked)
  - RFI summary box
  - time-frequency map of log2(block RMS / channel median) with masked
    channel-time blocks overlaid in red
  - fraction of channels masked vs time

Usage:
  python3 scripts/plot_rfi.py rfi_report.json [rfi_report.png] [--dpi 120]
"""

import argparse
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyBboxPatch

C_LINE = "#1f4e79"
C_GREEN = "#15803d"
C_BAD = "#c0392b"
BG_INFO = "#eef8f1"


def load_report(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def plot_info(ax, d):
    ax.axis("off")
    hdr = d["header"]
    rfi = d["rfi"]
    ax.set_title("RFI summary", fontsize=10.5, color=C_GREEN, pad=6)
    ax.add_patch(
        FancyBboxPatch(
            (0.0, 0.0), 1.0, 1.0,
            boxstyle="round,pad=0.0,rounding_size=0.04",
            transform=ax.transAxes, facecolor=BG_INFO, edgecolor=C_GREEN,
            linewidth=1.1, zorder=0, clip_on=False,
        )
    )
    name = os.path.basename(hdr.get("filename", ""))
    rows = [
        ("File", name),
        ("Source", hdr.get("source_name") or "-"),
        ("Telescope", hdr.get("telescope") or "-"),
        ("Channels", f"{hdr.get('nchan', 0)}"),
        ("Duration", f"{hdr.get('duration_s', 0.0):.1f} s"),
        ("Time blocks", f"{rfi.get('n_time_blocks', 0)} x {rfi.get('block_time_s', 0.0):.2f} s"),
        ("Threshold", f"{rfi.get('sigma', 0.0):.1f} sigma (MAD)"),
        ("Zapped chan.", f"{rfi.get('n_zapped_channels', 0)}"),
        ("Masked blocks", f"{100.0 * rfi.get('masked_fraction', 0.0):.2f} %"),
    ]
    top, bottom = 0.90, 0.08
    n = len(rows)
    dy = (top - bottom) / (n - 1)
    for i, (k, v) in enumerate(rows):
        y = top - i * dy
        ax.text(0.06, y, k, fontsize=8.6, family="monospace", color="#50565e",
                transform=ax.transAxes, va="center")
        ax.text(0.50, y, v, fontsize=8.8, family="monospace", color="#1a1a1a",
                transform=ax.transAxes, va="center")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("json_file")
    parser.add_argument("out_png", nargs="?", default=None)
    parser.add_argument("--dpi", type=int, default=120)
    args = parser.parse_args(argv)

    d = load_report(args.json_file)
    out_png = args.out_png or (os.path.splitext(args.json_file)[0] + ".png")

    hdr = d["header"]
    rfi = d["rfi"]
    freqs = np.asarray(d["chan_freqs"], dtype=float)
    rms_med = np.asarray(d["chan_rms_median"], dtype=float)
    zapped = np.asarray(d["chan_zapped"], dtype=int)
    times = np.asarray(d["block_times_s"], dtype=float)
    tfrac = np.asarray(d["time_masked_fraction"], dtype=float)
    rms = np.asarray(d["rms_matrix"], dtype=float)  # [tblock][nchan]
    mask = np.asarray(d["mask_matrix"], dtype=int)  # [tblock][nchan]
    if rms.ndim != 2 or rms.shape[1] != freqs.size:
        print("Malformed rms_matrix in " + args.json_file, file=sys.stderr)
        return 1
    order = np.argsort(freqs)
    freqs_s = freqs[order]
    rms_s = rms[:, order]
    mask_s = mask[:, order]
    rms_med_s = rms_med[order]
    zapped_s = zapped[order]

    med_safe = np.where(rms_med_s > 0, rms_med_s, 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = rms_s / med_safe[None, :]
        log2r = np.where(ratio > 0, np.log2(ratio), np.nan)
    log2r = np.clip(log2r, -1.5, 1.5)
    log2r_masked = np.where(mask_s > 0, log2r, np.nan)
    bad_only = np.where(mask_s == 0, 1.0, np.nan)

    fig = plt.figure(figsize=(14.5, 9.2))
    gs = GridSpec(
        2, 2, figure=fig,
        height_ratios=[1.05, 2.7], width_ratios=[2.3, 1.15],
        hspace=0.30, wspace=0.22, left=0.07, right=0.97, top=0.92, bottom=0.07,
    )

    # ---- channel statistics ----
    ax_rms = fig.add_subplot(gs[0, 0])
    good = zapped_s == 0
    ax_rms.plot(freqs_s, rms_med_s, color=C_LINE, linewidth=1.2, marker="o",
                markersize=3, label="channel median block RMS")
    if np.any(~good):
        ax_rms.scatter(freqs_s[~good], rms_med_s[~good], marker="x", s=46,
                       color=C_BAD, linewidths=1.4, zorder=4,
                       label=f"zapped ({int(np.sum(~good))})")
    ax_rms.set_xlabel("Frequency (MHz)")
    ax_rms.set_ylabel("Median block RMS")
    ax_rms.set_title("Channel statistics", color=C_LINE, fontsize=11)
    ax_rms.grid(True, alpha=0.22, linewidth=0.6)
    ax_rms.legend(fontsize=8, frameon=False, loc="best")
    for spine in ax_rms.spines.values():
        spine.set_color(C_LINE)
        spine.set_linewidth(1.0)

    # ---- info ----
    ax_info = fig.add_subplot(gs[0, 1])
    plot_info(ax_info, d)

    # ---- time-frequency RFI map ----
    ax_map = fig.add_subplot(gs[1, 0])
    t_edge = np.concatenate([[times[0] - 0.5 * rfi.get("block_time_s", 1.0)],
                             times + 0.5 * rfi.get("block_time_s", 1.0)]) if times.size else [0, 1]
    f_edges = np.concatenate([[freqs_s[0] - 0.5 * abs(hdr.get("foff", 1.0))],
                              freqs_s + 0.5 * abs(hdr.get("foff", 1.0))]) if freqs_s.size else [0, 1]
    im = ax_map.imshow(
        log2r_masked,
        aspect="auto", interpolation="nearest", cmap="RdBu_r",
        vmin=-1.5, vmax=1.5, origin="upper",
        extent=[f_edges[0], f_edges[-1], t_edge[-1], t_edge[0]],
    )
    ax_map.imshow(
        bad_only,
        aspect="auto", interpolation="nearest",
        cmap=ListedColormap([C_BAD]), alpha=0.55, origin="upper",
        extent=[f_edges[0], f_edges[-1], t_edge[-1], t_edge[0]],
    )
    ax_map.set_xlabel("Frequency (MHz)")
    ax_map.set_ylabel("Time (s)")
    ax_map.set_title("RFI time-frequency map  (red = masked channel-time blocks)",
                     color=C_LINE, fontsize=11)
    cbar = fig.colorbar(im, ax=ax_map, pad=0.015)
    cbar.set_label(r"$\log_2$(block RMS / channel median)", fontsize=9)
    cbar.ax.tick_params(labelsize=8)
    for spine in ax_map.spines.values():
        spine.set_color(C_LINE)
        spine.set_linewidth(1.0)

    # ---- masked fraction vs time ----
    ax_tf = fig.add_subplot(gs[1, 1])
    if times.size:
        ax_tf.step(times, 100.0 * tfrac, where="mid", color=C_BAD, linewidth=1.3)
        ax_tf.fill_between(times, 0.0, 100.0 * tfrac, step="mid", color=C_BAD, alpha=0.15)
    ax_tf.set_xlabel("Time (s)")
    ax_tf.set_ylabel("Masked channels (%)")
    ax_tf.set_title("Masked fraction vs time", color=C_LINE, fontsize=11)
    ax_tf.grid(True, alpha=0.22, linewidth=0.6)
    ymax = max(1.0, 1.15 * float(np.max(100.0 * tfrac)) if tfrac.size else 1.0)
    ax_tf.set_ylim(0, ymax)
    for spine in ax_tf.spines.values():
        spine.set_color(C_LINE)
        spine.set_linewidth(1.0)

    fig.suptitle(f"voidlistener RFI diagnostics — {os.path.basename(hdr.get('filename', ''))}",
                 fontsize=13, y=0.975)
    fig.savefig(out_png, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_png}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
