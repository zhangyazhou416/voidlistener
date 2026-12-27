#!/usr/bin/env python3
"""Plot a single-pulse diagnostic (SPD-style) figure from `voidsp` CSV output.

Panels:
  - S/N vs Time for all clustered single-pulse events
  - DM vs Time scatter (marker size and colour scale with S/N), top events
    numbered and the selected event highlighted
  - S/N vs DM scatter
  - selected-event parameter box

Usage:
  python3 scripts/plot_spd.py events.csv [events.png] [--select 1] [--dpi 120]
"""

import argparse
import csv
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyBboxPatch

C_LINE = "#1f4e79"
C_ACCENT = "#b91c1c"
C_BAND = "#166534"
BG_INFO = "#f1f6fb"
TEXT_DARK = "#1a1a1a"


def load_events(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            try:
                rows.append(
                    {
                        "time_s": float(r["time_s"]),
                        "dm": float(r["dm"]),
                        "snr": float(r["snr"]),
                        "width": int(float(r.get("width_samples", 1))),
                        "ndm": int(float(r.get("ndm", 1))),
                    }
                )
            except (KeyError, ValueError):
                continue
    return rows


def plot_info_panel(ax, sel, n_events, tmin, tmax, dmin, dmax):
    ax.axis("off")
    ax.set_title("Selected single pulse", fontsize=10.5, color=C_LINE, pad=6)
    ax.add_patch(
        FancyBboxPatch(
            (0.0, 0.0),
            1.0,
            1.0,
            boxstyle="round,pad=0.0,rounding_size=0.04",
            transform=ax.transAxes,
            facecolor=BG_INFO,
            edgecolor=C_LINE,
            linewidth=1.1,
            zorder=0,
            clip_on=False,
        )
    )
    rows = [
        ("Time (s)", f"{sel['time_s']:.6f}"),
        ("DM", f"{sel['dm']:.4f}"),
        ("S/N", f"{sel['snr']:.2f}"),
        ("Width", f"{sel['width']} samp"),
        ("DM trials", f"{sel['ndm']}"),
        ("Events", f"{n_events}"),
        ("Time span", f"{tmax - tmin:.3f} s"),
        ("DM span", f"{dmin:.2f} - {dmax:.2f}"),
    ]
    top, bottom = 0.88, 0.12
    n = max(1, len(rows))
    dy = (top - bottom) / (n - 1) if n > 1 else 0.0
    for i, (label, value) in enumerate(rows):
        y = top - i * dy
        ax.text(0.07, y, label, fontsize=9.0, family="monospace", color="#50565e",
                transform=ax.transAxes, va="center")
        ax.text(0.52, y, value, fontsize=9.5, family="monospace", color=TEXT_DARK,
                transform=ax.transAxes, va="center")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_file")
    parser.add_argument("out_png", nargs="?", default=None)
    parser.add_argument("--select", type=int, default=1,
                        help="1-based rank (by S/N) of the event to highlight")
    parser.add_argument("--dpi", type=int, default=120)
    args = parser.parse_args(argv)

    events = load_events(args.csv_file)
    if not events:
        print("No events found in " + args.csv_file, file=sys.stderr)
        return 1

    out_png = args.out_png
    if out_png is None:
        out_png = os.path.splitext(args.csv_file)[0] + ".png"

    events.sort(key=lambda e: e["snr"], reverse=True)
    sel_idx = min(max(args.select - 1, 0), len(events) - 1)
    sel = events[sel_idx]

    t = np.array([e["time_s"] for e in events])
    dm = np.array([e["dm"] for e in events])
    snr = np.array([e["snr"] for e in events])
    smax = float(snr.max()) if snr.size else 1.0
    sizes = 30.0 + 220.0 * (snr / max(smax, 1e-6))

    fig = plt.figure(figsize=(13.5, 9.0))
    gs = GridSpec(
        2, 3, figure=fig,
        height_ratios=[1.05, 1.9], width_ratios=[1.55, 1.15, 0.85],
        hspace=0.35, wspace=0.32, left=0.07, right=0.97, top=0.92, bottom=0.08,
    )

    # ---- top: S/N vs Time ----
    ax_ts = fig.add_subplot(gs[0, 0:2])
    for e in events:
        ax_ts.plot([e["time_s"], e["time_s"]], [0.0, e["snr"]], color="#9fb6cc", linewidth=0.8)
    ax_ts.scatter(t, snr, s=sizes * 0.75, c=snr, cmap="Blues", vmin=float(snr.min()),
                  vmax=smax, edgecolors="#08306b", linewidth=0.6, zorder=3)
    ax_ts.axvline(sel["time_s"], color=C_ACCENT, linestyle="--", linewidth=1.1,
                  label=f"Selected: {sel['time_s']:.3f} s, S/N {sel['snr']:.1f}")
    ax_ts.scatter([sel["time_s"]], [sel["snr"]], s=110, facecolors="none",
                  edgecolors=C_ACCENT, linewidth=1.4, zorder=4)
    ax_ts.set_xlabel("Time (s)")
    ax_ts.set_ylabel("S/N")
    ax_ts.set_title("Single-pulse S/N vs Time", color=C_LINE, fontsize=11)
    ax_ts.grid(True, alpha=0.22, linewidth=0.6)
    ax_ts.legend(fontsize=9, frameon=False, loc="upper right")
    for spine in ax_ts.spines.values():
        spine.set_color(C_LINE)
        spine.set_linewidth(1.0)

    # ---- main: DM vs Time scatter ----
    ax_dt = fig.add_subplot(gs[1, 0])
    sc = ax_dt.scatter(t, dm, s=sizes, c=snr, cmap="Blues", vmin=float(snr.min()),
                       vmax=smax, edgecolors="#08306b", linewidth=0.8, zorder=3)
    ax_dt.scatter([sel["time_s"]], [sel["dm"]], s=240, facecolors="none",
                  edgecolors=C_ACCENT, linewidth=1.6, zorder=5)
    for i, e in enumerate(events[: min(8, len(events))]):
        ax_dt.annotate(str(i + 1), (e["time_s"], e["dm"]), xytext=(4, 3),
                       textcoords="offset points", fontsize=8, color="#08306b")
    ax_dt.set_xlabel("Time (s)")
    ax_dt.set_ylabel(r"DM (pc cm$^{-3}$)")
    ax_dt.set_title("Single-pulse events: DM vs Time", color=C_LINE, fontsize=11)
    ax_dt.grid(True, alpha=0.22, linewidth=0.6)
    cbar = fig.colorbar(sc, ax=ax_dt, pad=0.02)
    cbar.set_label("S/N", fontsize=9)
    cbar.ax.tick_params(labelsize=8)
    for spine in ax_dt.spines.values():
        spine.set_color(C_LINE)
        spine.set_linewidth(1.0)

    # ---- right-main: S/N vs DM ----
    ax_sd = fig.add_subplot(gs[1, 1])
    ax_sd.scatter(dm, snr, s=42, color=C_LINE, edgecolors="#08306b", linewidth=0.6,
                  alpha=0.9)
    ax_sd.scatter([sel["dm"]], [sel["snr"]], s=120, facecolors="none",
                  edgecolors=C_ACCENT, linewidth=1.5, zorder=4)
    ax_sd.set_xlabel(r"DM (pc cm$^{-3}$)")
    ax_sd.set_ylabel("S/N")
    ax_sd.set_title("S/N vs DM", color=C_LINE, fontsize=11)
    ax_sd.grid(True, alpha=0.22, linewidth=0.6)
    for spine in ax_sd.spines.values():
        spine.set_color(C_LINE)
        spine.set_linewidth(1.0)

    # ---- info panel (right, top) ----
    ax_info = fig.add_subplot(gs[0, 2])
    plot_info_panel(ax_info, sel, len(events), float(t.min()), float(t.max()),
                    float(dm.min()), float(dm.max()))

    # ---- DM histogram of events (right, bottom) ----
    ax_hist = fig.add_subplot(gs[1, 2])
    uniq = np.unique(dm)
    if uniq.size <= 30:
        bins = np.concatenate([uniq - 0.5 * (uniq[1] - uniq[0] if uniq.size > 1 else 1.0),
                               [uniq[-1] + 0.5 * (uniq[1] - uniq[0] if uniq.size > 1 else 1.0)]])
    else:
        bins = 20
    counts, edges = np.histogram(dm, bins=bins)
    centers = 0.5 * (edges[:-1] + edges[1:])
    bars = ax_hist.bar(centers, counts, width=(edges[1] - edges[0]) * 0.8,
                       color="#9fb6cc", edgecolor="#08306b", linewidth=0.6)
    for b, c in zip(bars, centers):
        if abs(c - sel["dm"]) <= (edges[1] - edges[0]) * 0.5:
            b.set_edgecolor(C_ACCENT)
            b.set_linewidth(1.6)
    ax_hist.set_xlabel(r"DM (pc cm$^{-3}$)")
    ax_hist.set_ylabel("Events")
    ax_hist.set_title("Events per DM trial", color=C_LINE, fontsize=10.5)
    ax_hist.grid(True, alpha=0.22, linewidth=0.6)
    for spine in ax_hist.spines.values():
        spine.set_color(C_LINE)
        spine.set_linewidth(1.0)

    fig.suptitle(f"voidlistener single-pulse diagnostic — {os.path.basename(args.csv_file)}",
                 fontsize=13, y=0.975)
    fig.savefig(out_png, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_png}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
