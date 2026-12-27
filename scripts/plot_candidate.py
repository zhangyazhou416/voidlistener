#!/usr/bin/env python3
"""Plot a candidate diagnostic figure in the classic PRESTO prepfold layout.

Layout (mirrors PRESTO's prepfold_plot.c page):
  - top-left:     "2 Pulses of Best Profile" (folded profile, 2 periods,
                  with dashed average line and 1-sigma error bar)
  - top-middle:   Candidate / Telescope / Epoch / T_sample / Data & Profile stats
  - top-right:    "Search Information": RA/DEC, DOF_eff, reduced chi2,
                  P(Noise), DM, P_topo / P_bary, binary parameters
  - middle-left:  "Profiles vs Time" (time vs phase waterfall)
  - narrow column:"Reduced chi2 vs Time" (right axis: Fraction of Observation)
  - middle-right: "Sub-bands" (frequency vs phase)
  - bottom-middle:"DM vs Reduced chi2"

Usage:
  python3 scripts/plot_candidate.py candidate.json [candidate.png] [--dpi 120]
"""

import argparse
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

# Section colours (used for borders, titles, lines and heatmap hues)
C_PROFILE = "#1f4e79"   # blue   – profile
C_INFO = "#1f4e79"      # blue   – candidate/folding info panel
BG_INFO = "#f1f6fb"
C_SEARCH = "#15803d"    # green  – search information panel
BG_SEARCH = "#f0f9f3"
C_TIME = "#5b21b6"      # purple – profiles vs time
C_TCHI = "#c2410c"      # orange – reduced chi2 vs time
C_BAND = "#166534"      # green  – sub-bands
C_DM = "#0f766e"        # teal   – DM curve
C_PD = "#b91c1c"        # red    – period/pdot diagnostics

LINE_COLOR = C_PROFILE
TEXT_DARK = "#1a1a1a"


def style_panel(ax, color, title=None, title_size=9.5, title_pad=4):
    for sp in ax.spines.values():
        sp.set_color(color)
        sp.set_linewidth(1.1)
    ax.tick_params(axis="both", colors="#333333")
    ax.xaxis.label.set_color("#333333")
    ax.yaxis.label.set_color("#333333")
    if title:
        ax.set_title(title, color=color, fontsize=title_size, pad=title_pad)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.linewidth": 0.9,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.size": 4,
    "ytick.major.size": 4,
})


def _presto_antiraimbow():
    """PRESTO prepfold 'Anti-Rainbow' colour table (white background)."""
    from matplotlib.colors import LinearSegmentedColormap
    l = [0.0, 0.035, 0.045, 0.225, 0.4, 0.41, 0.6, 0.775, 0.985, 1.0]
    r = [1.0, 1.0, 0.947, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0]
    g = [1.0, 0.844, 0.8, 0.0, 0.946, 1.0, 1.0, 1.0, 0.0, 0.0]
    b = [1.0, 1.0, 1.0, 1.0, 1.0, 0.95, 0.0, 0.0, 0.0, 0.0]
    stops = list(zip(l, zip(r, g, b)))
    return LinearSegmentedColormap.from_list("presto_anti", stops, N=256)


def load_candidate(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def extend_two_periods(arr, axis):
    """Repeat one full period to show 2 pulses."""
    if axis == 0:
        return np.concatenate([arr, arr], axis=0)
    return np.concatenate([arr, arr], axis=1)


def ra_hms(ra_deg):
    h = (ra_deg % 360.0) / 15.0
    hh = int(h)
    mm = int((h - hh) * 60.0)
    ss = (h - hh - mm / 60.0) * 3600.0
    return f"{hh:02d}:{mm:02d}:{ss:07.4f}"


def dec_dms(dec_deg):
    sign = "-" if dec_deg < 0 else "+"
    a = abs(dec_deg)
    dd = int(a)
    mm = int((a - dd) * 60.0)
    ss = (a - dd - mm / 60.0) * 3600.0
    return f"{sign}{dd:02d}:{mm:02d}:{ss:07.4f}"


def _log_chi2_sf(chi, dof):
    """log P(chi2_dof > chi), robust for very large chi."""
    import math
    try:
        from scipy.stats import chi2 as chi2_dist
        logp = float(chi2_dist.logsf(chi, dof))
        if np.isfinite(logp):
            return logp
    except Exception:
        pass
    a = 0.5 * dof
    x = 0.5 * chi
    if x <= 0:
        return 0.0
    logx = math.log(x)
    term = 1.0
    series = 1.0
    for k in range(1, 40):
        term *= (a - k) / x
        series += term
        if abs(term) < 1e-13 * abs(series):
            break
    if series <= 0:
        series = 1.0 + (a - 1.0) / x
    if series <= 0:
        series = 1.0
    return (a - 1.0) * logx - x - math.lgamma(a) + math.log(series)


def _sigma_from_logp(logp):
    """Equivalent two-sided Gaussian sigma from log(tail probability)."""
    import math
    sigma = math.sqrt(max(0.0, -2.0 * logp))
    for _ in range(8):
        denom = logp + math.log(max(sigma, 1e-12)) + 0.5 * math.log(math.pi / 2.0)
        if denom >= 0:
            break
        new_sigma = math.sqrt(-2.0 * denom)
        if abs(new_sigma - sigma) < 1e-6 * max(1.0, sigma):
            sigma = new_sigma
            break
        sigma = new_sigma
    return sigma


def chi2_noise_stats(redchi, dof):
    """Equivalent P(Noise) and Gaussian sigma for a reduced chi-square."""
    if not (dof > 0) or not np.isfinite(redchi):
        return "N/A", None
    chi = redchi * dof
    logp = _log_chi2_sf(chi, dof)
    if not np.isfinite(logp):
        return "P(Noise) ~ 0", None
    if logp < np.log(1e-300):
        p_label = "P(Noise) ~ 0"
    else:
        p = float(np.exp(logp))
        p_label = f"P(Noise) < {p:.3g}"
    return p_label, float(_sigma_from_logp(logp))


def fmt_val(v, sig=4):
    """Compact number formatting: scientific notation for very large/small values."""
    try:
        x = float(v)
    except Exception:
        return str(v)
    if x == 0.0:
        return "0"
    a = abs(x)
    if a >= 1e4 or a < 1e-2:
        return f"{x:.{sig - 1}e}"
    return f"{x:.{sig}g}"


def plot_info_panel(ax, hdr, cand, stats, nsamp, bary=None):
    ax.axis("off")
    source = hdr.get("source_name") or os.path.basename(hdr.get("filename", "candidate"))
    tel = hdr.get("telescope") or "N/A"
    mjd = hdr.get("mjd", 0.0)
    tsamp = hdr.get("tsamp", 0.0)
    fs = 8.7
    x_left = 0.055
    x_val = 0.475  # value column aligned for all rows
    ax.add_patch(FancyBboxPatch(
        (0.0, 0.0), 1.0, 1.0,
        boxstyle="round,pad=0.0,rounding_size=0.025",
        transform=ax.transAxes, facecolor=BG_INFO, edgecolor=C_INFO,
        linewidth=1.1, zorder=0, clip_on=False))

    import textwrap
    src_lines = textwrap.wrap(source, width=23) or ["-"]
    items = [(f"Candidate:  {src_lines[0]}", None)]
    for extra in src_lines[1:]:
        items.append((f"{' ' * 12}{extra}", None))
    bary = bary or {}
    if bary.get("enabled"):
        epoch_bary_str = f"Epoch_bary = {float(bary.get('epoch_bary_mjd', 0.0)):.11f}"
    else:
        epoch_bary_str = "Epoch_bary = N/A"
    items += [
        (f"Telescope:  {tel}", None),
        (f"Epoch_topo = {mjd:.11f}", None),
        (epoch_bary_str, None),
        ("T_sample", f"=  {fmt_val(tsamp, 5)}"),
        ("Data Folded", f"=  {fmt_val(nsamp, 4)}"),
        ("Data Avg", f"=  {fmt_val(stats.get('data_avg', 0.0))}"),
        ("Data StdDev", f"=  {fmt_val(stats.get('data_std', 0.0))}"),
        ("Profile Bins", f"=  {cand.get('nbins', 0)}"),
        ("Profile Avg", f"=  {fmt_val(stats.get('profile_avg', 0.0))}"),
        ("Profile StdDev", f"=  {fmt_val(stats.get('profile_std', 0.0))}"),
    ]
    n = len(items)
    top, bottom = 0.925, 0.075
    dy = (top - bottom) / max(1, n - 1) if n > 1 else 0.0
    for i, (left, right) in enumerate(items):
        y = top - i * dy
        ax.text(x_left, y, left, fontsize=fs, family="monospace", color=TEXT_DARK,
                transform=ax.transAxes, va="center", ha="left", zorder=2)
        if right is not None:
            ax.text(x_val, y, right, fontsize=fs, family="monospace", color=TEXT_DARK,
                    transform=ax.transAxes, va="center", ha="left", zorder=2)


def plot_search_panel(ax, hdr, cand, stats, bary=None):
    ax.axis("off")
    ax.set_title("Search Information", fontsize=9.5, pad=6, color=C_SEARCH)
    ax.add_patch(FancyBboxPatch(
        (0.0, 0.0), 1.0, 1.0,
        boxstyle="round,pad=0.0,rounding_size=0.02",
        transform=ax.transAxes, facecolor=BG_SEARCH, edgecolor=C_SEARCH,
        linewidth=1.1, zorder=0, clip_on=False))
    fs = 8.4
    x_left = 0.05
    x_right = 0.58  # right-hand column aligned for all two-column rows

    ra = float(hdr.get("ra_deg", 0.0))
    dec = float(hdr.get("dec_deg", 0.0))
    dof = stats.get("dof", int(cand.get("nbins", 1)) - 1)
    redchi = stats.get("redchi", 0.0)
    p_label, sigma = chi2_noise_stats(redchi, dof)
    sig_str = f"({sigma:.1f}σ)" if isinstance(sigma, (int, float)) else ""
    chi_line = f"DOF_eff = {float(dof):.2f}  χ²_red = {redchi:.3f}  {p_label}  {sig_str}"

    dm = float(cand.get("dm", 0.0))
    p_fit = float(cand.get("period_fit_s", cand.get("period_s", 0.0)))
    p_err = float(cand.get("period_fit_err_s", 0.0))
    pdot_fit = float(cand.get("pdot_fit", 0.0))
    pdot_err = float(cand.get("pdot_fit_err", 0.0))
    period_ms = p_fit * 1000.0
    bary = bary or {}

    def pm_line(val, err, fmt):
        return f"{val:{fmt}} +/- {err:.2g}" if err > 0 else f"{val:{fmt}}"

    if bary.get("enabled"):
        p_bary_str = "P_bary (ms) = " + pm_line(
            float(bary.get("p_bary_s", p_fit)) * 1000.0, p_err * 1000.0, ".6f")
        pp_bary_str = "P'_bary (s/s) = " + pm_line(pdot_fit, pdot_err, ".3e")
    else:
        p_bary_str = "P_bary (ms) = N/A"
        pp_bary_str = "P'_bary (s/s) = N/A"

    ys = [0.90 - 0.08 * i for i in range(11)]
    rows = [
        (ys[0], f"RA_J2000 = {ra_hms(ra)}", f"DEC_J2000 = {dec_dms(dec)}"),
        (ys[1], "        Best Fit Parameters", None),
        (ys[2], chi_line, None),
        (ys[3], f"Dispersion Measure (DM; pc/cm³) = {dm:.3f}", None),
        (ys[4], "P_topo (ms) = " + pm_line(period_ms, p_err * 1000.0, ".6f"), p_bary_str),
        (ys[5], "P'_topo (s/s) = " + pm_line(pdot_fit, pdot_err, ".3e"), pp_bary_str),
        (ys[6], "P''_topo (s/s²) = N/A", "P''_bary (s/s²) = N/A"),
        (ys[7], "        Binary Parameters", None),
        (ys[8], "P_orb (s) = N/A", "e = N/A"),
        (ys[9], "a1 sin(i)/c (s) = N/A", "ω (deg) = N/A"),
        (ys[10], "T_peri = N/A", None),
    ]
    for y, left, right in rows:
        ax.text(x_left, y, left, fontsize=fs, family="monospace", color=TEXT_DARK,
                transform=ax.transAxes, va="top", ha="left", zorder=2)
        if right is not None:
            ax.text(x_right, y, right, fontsize=fs, family="monospace", color=TEXT_DARK,
                    transform=ax.transAxes, va="top", ha="left", zorder=2)


def aggregate_subbands(freqprof, chan_freqs, nbands=16):
    """Collapse per-channel profiles into frequency-sorted sub-bands."""
    if freqprof.ndim != 2 or freqprof.size == 0:
        return None, None, None
    nchan, bins = freqprof.shape
    if chan_freqs.size != nchan:
        chan_freqs = np.arange(nchan, dtype=float)
    order = np.argsort(chan_freqs)  # ascending frequency
    nbands = int(min(nbands, nchan))
    edges = np.linspace(0, nchan, nbands + 1).astype(int)
    bands = np.zeros((nbands, bins), dtype=float)
    band_f = np.zeros(nbands, dtype=float)
    for k in range(nbands):
        idx = order[edges[k]:max(edges[k] + 1, edges[k + 1])]
        bands[k] = freqprof[idx].mean(axis=0)
        band_f[k] = chan_freqs[idx].mean()
    return bands, band_f, edges


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("json_file")
    parser.add_argument("out_png", nargs="?", default=None)
    parser.add_argument("--dpi", type=int, default=120)
    args = parser.parse_args(argv)

    data = load_candidate(args.json_file)
    hdr = data["header"]
    cand = data["candidate"]
    stats = data.get("stats", {})
    bary = data.get("barycentric", {})

    out_png = args.out_png
    if out_png is None:
        out_png = os.path.splitext(args.json_file)[0] + ".png"

    bins = int(cand["nbins"])
    nsub = int(cand["nsub"])
    p_fit = float(cand.get("period_fit_s", cand.get("period_s", 0.0)))
    p_err = float(cand.get("period_fit_err_s", 0.0))
    pdot_fit = float(cand.get("pdot_fit", 0.0))
    pdot_err = float(cand.get("pdot_fit_err", 0.0))
    profile = np.asarray(data["profile"], dtype=float)
    subints = np.asarray(data["subints"], dtype=float)
    freqprof = np.asarray(data["freq_profile"], dtype=float)
    chan_freqs = np.asarray(data["chan_freqs"], dtype=float)
    dm = np.asarray(data["dm_curve"]["dm"], dtype=float)
    dm_snr = np.asarray(data["dm_curve"]["snr"], dtype=float)
    dm_redchi = np.asarray(data["dm_curve"].get("redchi", dm_snr), dtype=float)
    subint_redchi = np.asarray(data.get("subint_redchi", np.ones(nsub)), dtype=float)

    if subints.ndim != 2 or subints.shape[1] != bins:
        subints = subints.reshape(nsub, bins)
    if not stats:
        stats = {
            "data_avg": 0.0,
            "data_std": 0.0,
            "profile_avg": float(np.mean(profile)),
            "profile_std": float(np.std(profile)),
            "redchi": 0.0,
            "dof": bins - 1,
        }

    duration = float(hdr.get("duration_s", 0.0)) or nsub * float(cand.get("subint_time_s", 1.0))
    nsamp = duration / float(hdr.get("tsamp", 1.0)) if hdr.get("tsamp", 0.0) else 0.0

    fig = plt.figure(figsize=(12.5, 10.0))

    # ------------------------------------------------------------ top-left profile
    ax_prof = fig.add_axes([0.065, 0.70, 0.195, 0.235])
    prof2 = extend_two_periods(profile, 0)
    phase = np.arange(prof2.size) / float(bins)
    ax_prof.plot(phase, prof2, color=LINE_COLOR, linewidth=1.1)
    prof_avg = float(stats.get("profile_avg", np.mean(profile)))
    prof_std = float(stats.get("profile_std", np.std(profile)))
    pmin, pmax = float(np.min(prof2)), float(np.max(prof2))
    over = 0.1 * (pmax - pmin) if pmax > pmin else 1.0
    ax_prof.set_ylim(pmin - 2.0 * over, pmax + over)
    ax_prof.axhline(prof_avg, color="black", linestyle=(0, (5, 4)), linewidth=0.8)
    ax_prof.errorbar([-0.12], [prof_avg], yerr=[prof_std], fmt="o", markersize=3.2,
                     color="black", capsize=2.2, linewidth=0.9, clip_on=False)
    # Total time resolution (channel dispersion smearing + tsamp + 1/BW), like PRESTO.
    tsamp_v = float(hdr.get("tsamp", 0.0))
    chan_wid = abs(float(hdr.get("foff", 0.0)))
    fmid = 0.5 * (float(hdr.get("fch_top", 0.0)) + float(hdr.get("fch_bottom", 0.0)))
    if tsamp_v > 0 and chan_wid > 0 and fmid > 0 and float(cand.get("period_s", 0.0)) > 0:
        tdms = float(cand.get("dm", 0.0)) * chan_wid / (0.0001205 * fmid ** 3)
        tdt = tsamp_v
        tcbw = 1.0 / (chan_wid * 1e6)
        ttot = float(np.sqrt(tdms ** 2 + tdt ** 2 + tcbw ** 2) / cand["period_s"])
        ax_prof.errorbar([1.0], [pmin - over], xerr=[0.5 * ttot], fmt="none",
                         ecolor="black", capsize=2.0, elinewidth=0.9, clip_on=False)
    ax_prof.set_xlim(-0.2, 2.0)
    ax_prof.set_xticks([0.0, 0.5, 1.0, 1.5, 2.0])
    ax_prof.tick_params(labelsize=8.5)
    style_panel(ax_prof, C_PROFILE, title="2 Pulses of Best Profile", title_size=9.5, title_pad=5)
    ax_prof.ticklabel_format(axis="y", style="sci", scilimits=(0, 3), useMathText=True)

    # ------------------------------------------------------------ top-middle info
    ax_info = fig.add_axes([0.295, 0.70, 0.225, 0.225])
    plot_info_panel(ax_info, hdr, cand, stats, nsamp, bary)

    # ------------------------------------------------------------ top-right search info
    ax_search = fig.add_axes([0.55, 0.675, 0.39, 0.265])
    plot_search_panel(ax_search, hdr, cand, stats, bary)

    # ------------------------------------------------------------ middle-left: Profiles vs Time
    ax_time = fig.add_axes([0.065, 0.09, 0.195, 0.56])
    sub2 = extend_two_periods(subints, 1)
    vmin = float(np.min(sub2))
    vmax = float(np.max(sub2))
    ax_time.imshow(sub2, aspect="auto", interpolation="nearest", cmap="Purples",
                   extent=[0.0, 2.0, duration, 0.0], vmin=vmin, vmax=vmax)
    ax_time.set_xlim(0.0, 2.0)
    ax_time.set_xticks([0.0, 0.5, 1.0, 1.5, 2.0])
    ax_time.set_xlabel("Phase", fontsize=8.5, labelpad=1)
    ax_time.set_ylabel("Time (s)", fontsize=9)
    ax_time.tick_params(labelsize=8.5, right=True)
    style_panel(ax_time, C_TIME)

    # ------------------------------------------------------------ narrow: Reduced chi2 vs Time
    ax_tchi = fig.add_axes([0.29, 0.09, 0.08, 0.56])
    frac = (np.arange(nsub) + 0.5) / float(nsub)
    tchi = np.asarray(subint_redchi, dtype=float)
    if tchi.size == nsub and nsub > 0:
        t_line = np.concatenate([[0.0], frac])
        c_line = np.concatenate([[tchi[0]], tchi])
        ax_tchi.plot(c_line, t_line, color=C_TCHI, linewidth=1.0)
    xmax = float(np.max(tchi)) if tchi.size else 1.0
    ax_tchi.set_xlim(1.1 * xmax, 0.0)  # 0 on the right, like PRESTO
    ax_tchi.set_ylim(1.0, 0.0)         # fraction of observation 0 top -> 1 bottom
    ax_tchi.set_xticks([0.0, xmax])
    ax_tchi.set_xticklabels(["0.0", f"{xmax:.4g}"], fontsize=7)
    ax_tchi.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax_tchi.set_yticklabels(["0.0", "0.25", "0.5", "0.75", "1.0"], fontsize=7)
    ax_tchi.yaxis.tick_right()
    ax_tchi.yaxis.set_label_position("right")
    ax_tchi.set_xlabel("Reduced χ²", fontsize=8.0, labelpad=1)
    ax_tchi.set_ylabel("Fraction of Observation", fontsize=7.5, labelpad=2)
    style_panel(ax_tchi, C_TCHI)

    # ------------------------------------------------------------ middle-right: Sub-bands
    ax_band = fig.add_axes([0.44, 0.30, 0.22, 0.35])
    bands, band_f, _ = aggregate_subbands(freqprof, chan_freqs, nbands=16)
    if bands is not None:
        b2 = extend_two_periods(bands, 1)
        # z-score each sub-band over phase for contrast, then map to [0, 1]
        b_mean = b2.mean(axis=1, keepdims=True)
        b_std = b2.std(axis=1, keepdims=True)
        b_std = np.where(b_std > 0, b_std, 1.0)
        b_z = (b2 - b_mean) / b_std
        lo = float(np.percentile(b_z, 2.0))
        hi = float(np.percentile(b_z, 99.0))
        if not (hi > lo):
            hi = lo + 1.0
        f_lo = float(band_f[0])
        f_hi = float(band_f[-1])
        if f_hi <= f_lo:
            f_hi = f_lo + 1.0
        nbands_used = b_z.shape[0]
        ax_band.imshow(b_z, aspect="auto", interpolation="nearest", cmap="Greens",
                       extent=[0.0, 2.0, 0.0, float(nbands_used)],
                       vmin=lo, vmax=hi, origin="lower")
        ax_band.set_ylim(0.0, float(nbands_used))
        ax_band.set_yticks([0, nbands_used])
        ax_band.set_yticklabels(["0", str(nbands_used)], fontsize=8)
        ax_band_f = ax_band.twinx()
        ax_band_f.set_ylim(f_lo, f_hi)
        ax_band_f.set_ylabel("Frequency (MHz)", fontsize=9)
        ax_band_f.tick_params(labelsize=8.5)
        ax_band_f.spines["right"].set_color(C_BAND)
        ax_band_f.spines["right"].set_linewidth(1.1)
        ax_band_f.spines["top"].set_visible(False)
        ax_band_f.spines["left"].set_visible(False)
        ax_band_f.spines["bottom"].set_visible(False)
    ax_band.set_xlim(0.0, 2.0)
    ax_band.set_xticks([0.0, 0.5, 1.0, 1.5, 2.0])
    ax_band.set_xlabel("Phase", fontsize=8.5, labelpad=1)
    ax_band.set_ylabel("Sub-band", fontsize=9)
    ax_band.tick_params(labelsize=8.5)
    style_panel(ax_band, C_BAND)

    # ------------------------------------------------------------ bottom-middle: DM vs Reduced chi2
    ax_dm = fig.add_axes([0.44, 0.09, 0.22, 0.125])
    ax_dm.plot(dm, dm_redchi, color=C_DM, linewidth=1.2)
    ax_dm.set_xlim(float(dm[0]), float(dm[-1]))
    ax_dm.set_ylim(0.0, 1.1 * float(np.max(dm_redchi)) if dm_redchi.size else 1.0)
    ax_dm.set_xlabel("DM (pc/cm³)", fontsize=8.5, labelpad=1)
    ax_dm.set_ylabel("Reduced χ²", fontsize=8.5, labelpad=1)
    ax_dm.tick_params(labelsize=7.5)
    style_panel(ax_dm, C_DM)

    # ------------------------------------------------------------ right-side PRESTO panels
    period_scan = data.get("period_scan")
    pdot_scan = data.get("pdot_scan")
    ppdot_scan = data.get("ppdot_scan")
    if period_scan and pdot_scan:
        per_off = np.asarray(period_scan["period_offset_ms"], dtype=float)
        per_chi = np.asarray(period_scan["redchi"], dtype=float)
        ax_p = fig.add_axes([0.74, 0.395, 0.20, 0.10])
        ax_p.plot(per_off, per_chi, color=C_PD, linewidth=1.0)
        fit_off_ms = (p_fit - float(cand.get("period_s", p_fit))) * 1000.0
        ax_p.axvline(fit_off_ms, color="black", linestyle="--", linewidth=0.7)
        ax_p.set_xlim(per_off[0], per_off[-1])
        ax_p.set_ylim(0.0, 1.1 * float(np.max(per_chi)) if per_chi.size else 1.0)
        ax_p.set_xlabel("Period - P (ms)", fontsize=7.5, labelpad=1)
        ax_p.set_ylabel("Reduced χ²", fontsize=7.5, labelpad=1)
        ax_p.yaxis.tick_right()
        ax_p.yaxis.set_label_position("right")
        ax_p.tick_params(labelsize=6.5)
        ax_p.xaxis.set_major_locator(plt.MaxNLocator(3))
        style_panel(ax_p, C_PD)

        pdot_val = np.asarray(pdot_scan["pdot"], dtype=float)
        pdot_chi = np.asarray(pdot_scan["redchi"], dtype=float)
        ax_pd = fig.add_axes([0.74, 0.56, 0.20, 0.10])
        ax_pd.plot(pdot_val, pdot_chi, color=C_PD, linewidth=1.0)
        ax_pd.axvline(pdot_fit, color="black", linestyle="--", linewidth=0.7)
        ax_pd.set_xlim(pdot_val[0], pdot_val[-1])
        ax_pd.set_ylim(0.0, 1.1 * float(np.max(pdot_chi)) if pdot_chi.size else 1.0)
        ax_pd.set_xlabel("P-dot (s/s)", fontsize=7.5, labelpad=1)
        ax_pd.set_ylabel("Reduced χ²", fontsize=7.5, labelpad=1)
        ax_pd.yaxis.tick_right()
        ax_pd.yaxis.set_label_position("right")
        ax_pd.tick_params(labelsize=6.5)
        ax_pd.xaxis.set_major_locator(plt.MaxNLocator(3))
        style_panel(ax_pd, C_PD)

    if ppdot_scan:
        pp = np.asarray(ppdot_scan["redchi"], dtype=float)
        per_off = np.asarray(ppdot_scan["period_offset_ms"], dtype=float)
        pdot_val = np.asarray(ppdot_scan["pdot"], dtype=float)
        ax_pp = fig.add_axes([0.74, 0.09, 0.20, 0.20])
        vmin, vmax = float(pp.min()), float(pp.max())
        if vmax <= vmin:
            vmax = vmin + 1.0
        ax_pp.imshow(pp, aspect="auto", interpolation="nearest",
                     cmap=_presto_antiraimbow(), origin="lower",
                     extent=[per_off[0], per_off[-1], pdot_val[0], pdot_val[-1]],
                     vmin=vmin, vmax=vmax)
        fit_off_ms = (p_fit - float(cand.get("period_s", p_fit))) * 1000.0
        xerr = p_err * 1000.0
        yerr = pdot_err
        ax_pp.errorbar([fit_off_ms], [pdot_fit],
                       xerr=[xerr] if xerr > 0 else None,
                       yerr=[yerr] if yerr > 0 else None,
                       fmt="+", color="black", markersize=7, mew=1.2, capsize=2,
                       elinewidth=0.9)
        ax_pp.set_xlabel("Period - P (ms)", fontsize=7.0, labelpad=1)
        ax_pp.set_ylabel("P-dot (s/s)", fontsize=7.0, labelpad=1)
        ax_pp.tick_params(labelsize=6.0)
        ax_pp.xaxis.set_major_locator(plt.MaxNLocator(3))
        ax_pp.yaxis.set_major_locator(plt.MaxNLocator(3))
        style_panel(ax_pp, C_PD)
        P0 = float(cand["period_s"])

        def p_to_dfreq(dp_ms):
            arr = np.asarray(dp_ms, dtype=float)
            return 1.0 / (P0 + arr / 1000.0) - 1.0 / P0

        def dfreq_to_p(df):
            arr = np.asarray(df, dtype=float)
            return (1.0 / (arr + 1.0 / P0) - P0) * 1000.0

        ax_pp_top = ax_pp.secondary_xaxis("top", functions=(p_to_dfreq, dfreq_to_p))
        ax_pp_top.set_xlabel("Freq - f (Hz)", fontsize=6.5, labelpad=1)
        ax_pp_top.spines["top"].set_color(C_PD)
        ax_pp_top.tick_params(labelsize=5.8)
        ax_pp_top.xaxis.set_major_locator(plt.MaxNLocator(3))
        ax_pp_top.ticklabel_format(axis="x", style="sci", scilimits=(-2, 3))

        def pdot_to_fdot(pd):
            return -np.asarray(pd, dtype=float) / (P0 * P0)

        def fdot_to_pdot(fd):
            return -np.asarray(fd, dtype=float) * (P0 * P0)

        ax_pp_right = ax_pp.secondary_yaxis("right", functions=(pdot_to_fdot, fdot_to_pdot))
        ax_pp_right.set_ylabel("F-dot (Hz/s)", fontsize=6.5, labelpad=1)
        ax_pp_right.spines["right"].set_color(C_PD)
        ax_pp_right.tick_params(labelsize=5.8)
        ax_pp_right.yaxis.set_major_locator(plt.MaxNLocator(3))
        ax_pp_right.ticklabel_format(axis="y", style="sci", scilimits=(-2, 3))

    # ------------------------------------------------------------ bottom filename
    fname = hdr.get("filename", os.path.basename(args.json_file))
    fig.text(0.065, 0.02, fname, fontsize=8, family="monospace")

    fig.savefig(out_png, dpi=args.dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out_png}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
