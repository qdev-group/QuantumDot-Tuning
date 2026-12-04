"""
Fig. 3: noise sweep on the board, drawn at one-column width (8.5 cm).

    python fig3_noise_sweep.py                    # every hil_sweep_*_2s_*.npz in this folder
    python fig3_noise_sweep.py a.npz b.npz        # only these files

(a) convergence iterations against amplitude SNR, one line per n (mean of the trials), with the
    individual trials as small points and the range of the trials shaded. A trial counts as converged when it is acquired and then
    held in tolerance for at least 90 % of the scored time; otherwise it is plotted at the timeout.
(b) percent of time in tolerance after settling.
The vertical line marks the Table I noise level (SNR 16.7).
"""
import glob
import os
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator, FuncFormatter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paper_style import apply_style, COLUMN_WIDTH, N_COLORS, GREY, panel_label, save

HOLD_MIN = 90.0
SNR_TABLE_I = 16.7
SNR_TICKS = [200, 100, 50, 20, 10, 5, 2, 1]


def load(paths):
    runs = {}
    for p in paths:
        d = np.load(p)
        n = int(d["n"])
        ok = d["status"] == "ok"
        timeout = int(d["iters"])
        acq, pct = d["acquired_iter"].astype(float), d["pct_in_tol"].astype(float)
        conv = np.where(~np.isnan(acq) & (pct >= HOLD_MIN), acq, timeout)
        conv[~ok] = np.nan
        pct[~ok] = np.nan
        snr = d["snr"].astype(float)
        runs[n] = dict(snr=snr, conv=conv, pct=pct, timeout=timeout)
    return dict(sorted(runs.items()))


def main(paths):
    runs = load(paths)
    apply_style()
    fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(COLUMN_WIDTH, 2.9), sharex=True,
                                     gridspec_kw=dict(height_ratios=[1.35, 1], hspace=0.08))
    fig.subplots_adjust(left=0.16, right=0.97, top=0.98, bottom=0.14)
    timeout = max(r["timeout"] for r in runs.values())
    noiseless_x = 400                       # where the noise-free point is drawn on the SNR axis

    for n, r in runs.items():
        x = np.where(np.isinf(r["snr"]), noiseless_x, r["snr"])
        col = N_COLORS.get(n, "k")
        trials = r["conv"].shape[1]
        jitter = np.exp(np.linspace(-0.04, 0.04, trials))
        for t in range(trials):
            ax_a.plot(x * jitter[t], r["conv"][:, t], ".", color=col, ms=1.6, alpha=0.45, mew=0)
            ax_b.plot(x * jitter[t], r["pct"][:, t], ".", color=col, ms=1.6, alpha=0.45, mew=0)
        for ax, v in ((ax_a, r["conv"]), (ax_b, r["pct"])):   # shading: range of the trials
            ax.fill_between(x, np.nanmin(v, axis=1), np.nanmax(v, axis=1), color=col, alpha=0.18, lw=0)
        ax_a.plot(x, np.nanmean(r["conv"], axis=1), "-o", color=col, ms=2.2, lw=1.0, label=f"$n = {n}$")
        ax_b.plot(x, np.nanmean(r["pct"], axis=1), "-o", color=col, ms=2.2, lw=1.0)

    for ax in (ax_a, ax_b):
        ax.set_xscale("log")
        ax.set_xlim(noiseless_x * 1.25, 0.85)          # clean signal on the left, noisy on the right
        ax.axvline(SNR_TABLE_I, color=GREY, lw=0.7, ls=":", zorder=0)
        ax.xaxis.set_major_locator(FixedLocator([noiseless_x] + SNR_TICKS))
        ax.xaxis.set_minor_locator(NullLocator())
    ax_b.xaxis.set_major_formatter(FuncFormatter(lambda v, _: "none" if v == noiseless_x else f"{v:g}"))

    ax_a.axhline(timeout, color="k", lw=0.7, ls="--", zorder=0)
    ax_a.text(0.95, timeout * 0.86, "timeout", ha="right", va="top", fontsize=6.5)
    ax_a.text(SNR_TABLE_I * 0.94, 1300, "Table I", rotation=90, ha="left", va="bottom", fontsize=6.5, color="0.35")
    ax_a.set_yscale("log")
    ax_a.set_ylim(1200, timeout * 2.3)
    ax_a.yaxis.set_major_locator(FixedLocator([2000, 5000, 10000, 20000, 40000]))
    ax_a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:g}k"))
    ax_a.yaxis.set_minor_locator(NullLocator())
    ax_a.set_ylabel("Iterations to converge")
    panel_label(ax_a, "a")

    ax_b.set_ylim(-6, 122)
    ax_b.set_yticks([0, 50, 100])
    ax_b.set_ylabel("Time in tolerance (%)")
    ax_b.set_xlabel("Amplitude SNR")
    panel_label(ax_b, "b")
    ax_b.legend(*ax_a.get_legend_handles_labels(), loc="lower left", ncol=1)

    fig.align_ylabels([ax_a, ax_b])
    save(fig, "fig3_noise_sweep")


if __name__ == "__main__":
    from paper_style import use_data
    use_data("noise")
    files = sys.argv[1:] or sorted(glob.glob("hil_sweep_*_2s_*.npz"))
    if not files:
        sys.exit("No hil_sweep_*_2s_*.npz files found.")
    main(files)
