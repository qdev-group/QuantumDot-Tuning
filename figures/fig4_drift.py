"""
Fig. 4 (drift): tracking a drifting idle point, one column wide (8.5 cm).

    python fig4_drift.py                  # uses drift_log_*rate0.1_trial1.npz and drift_sweep_*.npz here
    python fig4_drift.py --rate 0.03

(a-c) virtual gate 1 against time for n = 11, 10, 9 at one drift rate: the board (colored)
      acquires the idle point from 1.6 mV away, then follows the target (grey dashed) once it
      starts to drift (dotted line). Each row gives the time within 134 uV and the mean lag.
      Time = iteration x 2 measurements x dt (1 ms per measurement), as on the board.
"""
import glob
import os
import sys

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paper_style import apply_style, COLUMN_WIDTH, N_COLORS, GREY, ACCENT, panel_label, save

TOL_UV = 134.0
# Which effect limits each learning rate at 0.1 mV/s (comment S22): n = 11 lags the drift,
# n = 9 is limited by its own jitter from measurement noise, n = 10 balances the two.
REGIME = {0.1: {11: "drift dominates", 10: "balanced: best for this drift", 9: "measurement noise dominates"}}


def main(rate):
    logs = {}
    for p in glob.glob(f"drift_log_*_rate{rate:g}_trial1.npz"):
        d = np.load(p)
        logs[int(d["n"])] = d
    sweeps = {int(np.load(p)["n"]): np.load(p) for p in glob.glob("drift_sweep_*.npz")}
    ns = sorted(logs, reverse=True)
    if not ns:
        sys.exit(f"No drift_log_*_rate{rate:g}_trial1.npz files found.")

    apply_style()
    fig = plt.figure(figsize=(COLUMN_WIDTH, 3.1))
    gs = fig.add_gridspec(len(ns), 1, hspace=0.12)
    fig.subplots_adjust(left=0.15, right=0.97, top=0.985, bottom=0.115)
    axes = [fig.add_subplot(gs[i]) for i in range(len(ns))]
    for ax in axes[1:]:
        ax.sharex(axes[0])
        ax.sharey(axes[0])
    letters = "abcdefg"
    for i, (ax, n) in enumerate(zip(axes, ns)):
        d = logs[n]
        base, opt = d["base_virtual"], d["opt_virtual"]
        t_iter = 2 * float(d["dt"])                      # seconds per iteration (two measurements)
        k = np.arange(len(base)) * t_iter
        k0 = int(d["drift_start"]) * t_iter
        ax.plot(k, opt[:, 0], color=GREY, ls="--", lw=1.0, zorder=3)
        ax.plot(k, base[:, 0], color=N_COLORS.get(n, "k"), lw=0.7, zorder=2)
        ax.axvline(k0, color=ACCENT, ls=":", lw=0.8, zorder=0)
        # n inside the panel; the time within tolerance and the lag are given in the caption
        ax.text(0.98, 0.93, f"$n = {n}$", transform=ax.transAxes, ha="right", va="top", fontsize=7)
        if n in sweeps:                                  # printed for writing the caption
            s = sweeps[n]
            r = list(np.round(s["rates_mv_per_s"], 6)).index(round(rate, 6))
            j = list(s["thresholds_uv"]).index(TOL_UV)
            print(f"  n = {n}: {np.nanmean(s['eff'][r, :, j]):.0f}% within {TOL_UV:g} uV, "
                  f"lag {abs(np.nanmean(s['lag_uv'][r])):.0f} uV")
        # (No panel titles: the regime of each n is explained in the caption, see REGIME above.)
        panel_label(ax, letters[i], x=0.012, y=0.33)
        ax.set_ylabel(r"$\tilde V_1$ (mV)")
        if i < len(ns) - 1:
            plt.setp(ax.get_xticklabels(), visible=False)
    axes[-1].set_xlabel("Time (s)", labelpad=1)
    axes[-1].set_xlim(0, k[-1])
    axes[0].plot([], [], color=GREY, ls="--", lw=1.0, label="target")
    axes[0].plot([], [], color=ACCENT, ls=":", lw=0.8, label="drift starts")
    axes[0].legend(loc="lower left", ncol=2, fontsize=6.5, bbox_to_anchor=(0.04, -0.02))

    fig.align_ylabels(axes)
    save(fig, f"fig4_drift")


if __name__ == "__main__":
    from paper_style import use_data
    use_data("drift")
    rate = 0.1
    if "--rate" in sys.argv:
        rate = float(sys.argv[sys.argv.index("--rate") + 1])
    main(rate)
