"""
Fig. 2: acquisition of the idle point and scaling with N_gates and kappa, one column wide (8.5 cm).
Plots measured FPGA data only; it runs no simulation.

    python fig2_scaling.py              # run inside data/scaling

(a) The board acquiring the idle point (n = 11, Table 1 noise): its path in the virtual-gate plane over
    the cost landscape of Eq. 2, from the start (square) to the target (star) and inside the 134 uV
    tolerance (circle). Data: the first 12,000 iterations of the board drift log, before the drift starts.
    The pink points are kept in memory of a friend who helped see this paper through.
(b) Iterations to converge on the FPGA versus N_gates and kappa (heatmap). Dashed lines mark the cuts.
(c) Horizontal cuts: iterations versus N_gates at four values of kappa.
(d) Vertical cuts: iterations versus kappa at four values of N_gates.

Data: board_scaling_eps500uV_n11_snr16.7.npz (FPGA sweep) and the n = 11 drift log in data/drift.
"""
import glob
import math
import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import matplotlib.patheffects as pe

HALO = [pe.Stroke(linewidth=2.2, foreground="white"), pe.Normal()]

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paper_style import apply_style, COLUMN_WIDTH, panel_label, save

DATA_FILE = "fig2_scaling_data.npz"
PINK = (245 / 255, 218 / 255, 223 / 255)           # commemorative pink, panel (a)
PINK_EDGE = (0.62, 0.42, 0.47)                       # darker pink outline (no black hairlines: PDF viewers thicken them)


def solid(color, strength):
    """`color` mixed with white, as an opaque colour (no transparency, so every PDF viewer shows it the same)."""
    from matplotlib.colors import to_rgb
    r = np.array(to_rgb(color))
    return tuple(strength * r + (1 - strength) * np.ones(3))


def even_points(path, spacing):
    """Points along the path at least `spacing` (mV) apart, so markers don't pile up near the target."""
    keep, last = [0], path[0]
    for k in range(1, len(path)):
        if np.hypot(*(path[k] - last)) >= spacing:
            keep.append(k)
            last = path[k]
    return path[keep]

TOL_MV = 0.134                                       # tolerance circle in (a), mV
POLY = (0.000363166, 0.00290454, 0.0038685, 0.0020542)   # cost polynomial of Eq. 2 (landscape in (a))

# cuts drawn in (c) and (d)
CUT_KAPPAS = [3, 10, 20, 50]
CUT_NS = [4, 10, 50, 100]
CUT_COLORS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7"]
CUT_STYLES = ["-", (0, (4, 1.5)), "-.", (0, (1, 1))]


def board_scaling():
    """FPGA scaling sweep (hil/mgd_scaling_sweep.py), if it has been run: N <= 10 on the board."""
    files = sorted(glob.glob("board_scaling_*_n11_*.npz"))
    if not files:
        return None
    d = np.load(files[0])
    it = np.where(d["done"], d["iters"], np.nan)
    return dict(N=d["N"], kappa=d["kappa"], iters=it, done=d["done"], file=files[0])


def board_acquisition():
    """Board trajectory while acquiring the idle point: first part of an n = 11 drift log."""
    files = []
    for folder in (".", os.path.join("..", "drift")):       # this folder, or data/drift next to data/scaling
        files = (sorted(glob.glob(os.path.join(folder, "drift_log_*_n11_*rate0.03_trial1.npz")))
                 or sorted(glob.glob(os.path.join(folder, "drift_log_*_n11_*.npz"))))
        if files:
            break
    if not files:
        return None
    d = np.load(files[0])
    k0 = int(d["drift_start"])
    return d["base_virtual"][:k0], d["opt_virtual"][0]


def landscape(ax, center, extent):
    x = np.linspace(extent[0], extent[1], 300)
    y = np.linspace(extent[2], extent[3], 300)
    X, Y = np.meshgrid(x, y)
    r2 = (X - center[0]) ** 2 + (Y - center[1]) ** 2
    Z = np.minimum(POLY[0] + POLY[1] * r2 + POLY[2] * r2 ** 2 + POLY[3] * r2 ** 3, 1.0)
    Zs = np.sqrt(np.minimum(Z, 0.12))                 # square-root scale so the bowl around the target shows
    cf = ax.contourf(X, Y, Zs, levels=np.linspace(0, np.sqrt(0.12), 25), cmap="viridis", zorder=0)
    cf.set_edgecolor("face")
    cf.set_rasterized(True)                            # drawn as an image: no seams between the contour bands
    return cf


def plot():
    brd = board_scaling()
    if brd is None:
        sys.exit("No FPGA scaling data (board_scaling_*_n11_*.npz) in this folder.")
    Ns, kappas, it = brd["N"], brd["kappa"], brd["iters"]
    max_iters = int(np.load(brd["file"])["max_iters"])
    print(f"  Fig. 2 (b)-(d): FPGA data from {brd['file']}")
    n_fail = np.isnan(it).sum(axis=2)                 # trials that never reached the tolerance
    all_fail = n_fail == it.shape[2]
    with np.errstate(all="ignore"), __import__("warnings").catch_warnings():
        __import__("warnings").simplefilter("ignore", RuntimeWarning)
        mean = np.nanmean(it, axis=2)                 # mean over the trials that converged
        sd = np.nanstd(it, axis=2)                    # shading in (c), (d): mean +/- 1 standard deviation
        lo_t, hi_t = mean - sd, mean + sd
    apply_style()
    H = 4.87                                           # figure height (in); width is the 8.5 cm column
    fig = plt.figure(figsize=(COLUMN_WIDTH, H))
    W = COLUMN_WIDTH

    def box(left, bottom, width, height):              # axes position from inches
        return [left / W, bottom / H, width / W, height / H]

    # rows from the bottom: (d), (c), then (a) | (b)
    ax_d = fig.add_axes(box(0.45, 0.30, 2.82, 1.17))
    ax_c = fig.add_axes(box(0.45, 1.80, 2.82, 1.17))
    ax_a = fig.add_axes(box(0.40, 3.30, 1.55, 1.45))
    ax_b = fig.add_axes(box(2.28, 3.30, 0.62, 1.45))
    cax = fig.add_axes(box(2.94, 3.30, 0.07, 1.45))

    # (a) board acquisition over the cost landscape
    acq = board_acquisition()
    if acq is not None:
        path, target = acq
        pad = 0.22
        ext = (min(path[:, 0].min(), target[0]) - pad, max(path[:, 0].max(), target[0]) + pad,
               min(path[:, 1].min(), target[1]) - pad, max(path[:, 1].max(), target[1]) + pad)
        landscape(ax_a, target, ext)
        ax_a.plot(path[:, 0], path[:, 1], color=solid("white", 1.0), lw=0.4, zorder=2)
        sub = even_points(path, 0.035)
        ax_a.scatter(sub[:, 0], sub[:, 1], color=PINK, s=13, edgecolor=PINK_EDGE, linewidth=0.35, zorder=3)
        ax_a.scatter(*path[0], color="black", marker="s", s=24, edgecolor="white", linewidth=0.5, zorder=5, label="start")
        ax_a.scatter(*target, color="#D55E00", marker="*", s=80, edgecolor="white", linewidth=0.5, zorder=5, label="target")
        ax_a.add_patch(plt.Circle(target, TOL_MV, color="white", fill=False, lw=1.0, zorder=4))
        ax_a.set_xlim(ext[0], ext[1])
        ax_a.set_ylim(ext[2], ext[3])
        ax_a.set_aspect("equal", adjustable="box")
        ax_a.xaxis.set_major_locator(plt.MultipleLocator(0.5))
        ax_a.yaxis.set_major_locator(plt.MultipleLocator(0.5))
        ax_a.legend(loc="lower left", fontsize=6.5, handletextpad=0.2, borderaxespad=0.3, frameon=True,
                    framealpha=1.0, edgecolor="none", borderpad=0.3)
    ax_a.set_xlabel(r"$\tilde V_1$ (mV)", labelpad=1)
    ax_a.set_ylabel(r"$\tilde V_2$ (mV)", labelpad=1)
    ax_a.text(-0.24, 1.0, "(a)", transform=ax_a.transAxes, ha="left", va="bottom", fontsize=8, fontweight="bold")

    # (b) heatmap; grey crossed cells = no trial converged within the iteration limit
    shown = np.where(all_fail, np.nan, mean)
    norm = LogNorm(vmin=np.nanmin(shown), vmax=min(np.nanmax(shown), 2.5e4))
    ax_b.set_facecolor("0.85")
    im = ax_b.pcolormesh(np.arange(len(Ns) + 1), np.arange(len(kappas) + 1), shown.T, cmap="plasma",
                         norm=norm, shading="flat", rasterized=True)
    for i, j in zip(*np.nonzero(all_fail)):
        ax_b.plot(i + 0.5, j + 0.5, marker="x", color="0.25", ms=3, mew=0.7)
    ax_b.set_xticks(np.arange(len(Ns)) + 0.5)
    ax_b.set_xticklabels([str(n) if n in CUT_NS else "" for n in Ns], rotation=90, fontsize=6.5)
    ax_b.set_yticks(np.arange(len(kappas)) + 0.5)
    ax_b.set_yticklabels([f"{k:g}" if k in (2, 5) or k in CUT_KAPPAS else "" for k in kappas])
    # the cut values are labelled in the colour of their curve in (c) and (d)
    for lab, n in zip(ax_b.get_xticklabels(), Ns):
        if n in CUT_NS:
            lab.set_color(CUT_COLORS[CUT_NS.index(n)]); lab.set_fontweight("bold")
    for lab, k in zip(ax_b.get_yticklabels(), kappas):
        if k in CUT_KAPPAS:
            lab.set_color(CUT_COLORS[CUT_KAPPAS.index(k)]); lab.set_fontweight("bold")
    ax_b.tick_params(length=0, pad=1.5)
    for kc, col in zip(CUT_KAPPAS, CUT_COLORS):
        ax_b.axhline(list(kappas).index(kc) + 0.5, color="white", lw=0.8, ls="--")
    for nc, col in zip(CUT_NS, CUT_COLORS):
        ax_b.axvline(list(Ns).index(nc) + 0.5, color="white", lw=0.9, ls=":")
    ax_b.set_xlabel(r"$N_{\mathrm{gates}}$", labelpad=1)
    ax_b.set_ylabel(r"$\kappa$", labelpad=0)
    cb = fig.colorbar(im, cax=cax, extend="max" if np.nanmax(shown) > norm.vmax else "neither")
    ticks = [t for t in (5e3, 7e3, 1e4, 1.5e4, 2e4) if norm.vmin <= t <= norm.vmax]
    cb.set_ticks(ticks)
    cb.set_ticklabels([f"{t / 1e3:g}k" for t in ticks])
    cb.ax.minorticks_off()
    cb.ax.tick_params(labelsize=6.5, length=2, pad=1)
    cb.set_label("Iterations", labelpad=1)
    ax_b.text(-0.55, 1.0, "(b)", transform=ax_b.transAxes, ha="left", va="bottom", fontsize=8, fontweight="bold")

    # (c), (d) cuts: filled = all trials converged, open = some trials hit the limit,
    # triangle on the dotted limit line = no trial converged
    def cut(ax, x, j_or_i, axis, col, ls, label):
        m = mean[:, j_or_i] if axis == "N" else mean[j_or_i]
        lo = lo_t[:, j_or_i] if axis == "N" else lo_t[j_or_i]
        hi = hi_t[:, j_or_i] if axis == "N" else hi_t[j_or_i]
        nf = n_fail[:, j_or_i] if axis == "N" else n_fail[j_or_i]
        af = all_fail[:, j_or_i] if axis == "N" else all_fail[j_or_i]
        ok = ~af
        ax.fill_between(x[ok], lo[ok], hi[ok], color=solid(col, 0.25), lw=0, zorder=0.5)
        ax.plot(x[ok], m[ok], color=col, ls=ls, lw=1.4, label=label)
        full = ok & (nf == 0)
        part = ok & (nf > 0)
        ax.plot(x[full], m[full], ls="none", marker="o", ms=3.0, color=col, mec="white", mew=0.3)
        ax.plot(x[part], m[part], ls="none", marker="o", ms=3.0, mfc="white", mec=col, mew=0.8)
        ax.plot(x[af], np.full(af.sum(), max_iters), ls="none", marker="^", ms=3.2, color=col)

    for kc, col, ls in zip(CUT_KAPPAS, CUT_COLORS, CUT_STYLES):
        cut(ax_c, Ns.astype(float), list(kappas).index(kc), "N", col, ls, rf"$\kappa = {kc:g}$")
    ax_c.set_xlabel(r"$N_{\mathrm{gates}}$", labelpad=1)
    ax_c.set_xlim(0, 102)

    for nc, col, ls in zip(CUT_NS, CUT_COLORS, CUT_STYLES):
        cut(ax_d, kappas, list(Ns).index(nc), "kappa", col, ls, rf"$N_{{\mathrm{{gates}}}} = {nc}$")
    ax_d.set_xscale("log")
    ax_d.set_xticks([2, 3, 5, 10, 20, 30, 50])
    ax_d.set_xticklabels(["2", "3", "5", "10", "20", "30", "50"])
    ax_d.xaxis.set_minor_formatter(plt.NullFormatter())
    ax_d.set_xlim(1.85, 54)
    ax_d.set_xlabel(r"$\kappa$", labelpad=1)

    for ax, letter, ncol in ((ax_c, "c", 4), (ax_d, "d", 4)):
        ax.set_yscale("log")
        ax.set_ylim(3.5e3, 7.0e4)
        ax.yaxis.set_minor_formatter(plt.NullFormatter())
        ax.axhline(max_iters, color="0.5", lw=0.6, ls=":", zorder=0)
        ax.text(0.995, max_iters / 1.06, "iteration limit", transform=ax.get_yaxis_transform(),
                ha="right", va="top", fontsize=6, color="0.4")
        ax.set_ylabel("Iterations", labelpad=1)
        ax.legend(loc="upper left", ncol=ncol, fontsize=6.3, columnspacing=0.7, handlelength=1.8,
                  handletextpad=0.4, borderaxespad=0.15, bbox_to_anchor=(0.055, 1.02), frameon=False)
        ax.text(0.012, 0.96, f"({letter})", transform=ax.transAxes, ha="left", va="top", fontsize=8, fontweight="bold")

    save(fig, "fig2_scaling")

    # numbers for the text (comment C11), from the data shown in (b)-(d)
    print("\n  mean iterations at N = 10:  " + ", ".join(f"kappa {k:g}: {mean[list(Ns).index(10), j]:.0f}"
                                                     for j, k in enumerate(kappas)))
    i10 = list(Ns).index(10)
    for a, b in ((5, 20), (20, 50)):
        ra = mean[i10, list(kappas).index(b)] / mean[i10, list(kappas).index(a)]
        print(f"  kappa {a} -> {b}: x{ra:.2f} (kappa^1/2 predicts x{math.sqrt(b / a):.2f})")
    spread = [np.nanmax(mean[:, j]) / np.nanmin(mean[:, j]) for j in range(len(kappas))]
    print(f"  largest change across N_gates at fixed kappa: x{max(spread):.2f}")


if __name__ == "__main__":
    from paper_style import use_data
    use_data("scaling")
    plot()
