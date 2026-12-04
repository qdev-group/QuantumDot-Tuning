"""
Fig. 5 (charge jumps): recovery from charge jumps, one column wide (8.5 cm).

    python fig5_jumps.py                            # every jump log here (wedge runs excluded)
    python fig5_jumps.py "pulse_log_jumps_abs_*.npz"

(a) virtual gate 1 against time (iteration x 2 measurements x dt, 1 ms per measurement): the target (grey dashed) jumps by 0.1, 0.5 and 1 mV and
    returns; each run follows it (one color and line style per run, colorblind-safe).
(b) error from the target along virtual gate 1, in uV: driven back to zero after every jump.
    The shaded band is the 134 uV tolerance.
"""
import os
import sys

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paper_style import apply_style, COLUMN_WIDTH, GREY, ACCENT, panel_label, save

# Okabe-Ito colors and distinct line styles, assigned run by run
RUN_COLORS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00", "#56B4E9"]
RUN_STYLES = ["-", (0, (4, 1.5)), (0, (1, 1)), "-.", (0, (6, 2, 1, 2)), (0, (2, 2))]
COST_NAMES = {"abs": r"$|x|$ cost", "poly": "polynomial cost", "wedge": "wedge cost"}


def cost_of(d):
    if "cost" in d.files:
        return str(d["cost"])
    return "wedge" if "sensors" in d.files else "abs"


def run_label(d, multiple_costs):
    n = int(d["n"])
    return f"$n = {n}$, {COST_NAMES.get(cost_of(d), cost_of(d))}" if multiple_costs else f"$n = {n}$"


def main(paths):
    logs = [np.load(p) for p in paths]
    logs.sort(key=lambda d: (cost_of(d), int(d["n"])))
    costs = {cost_of(d) for d in logs}
    apply_style()
    fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(COLUMN_WIDTH, 3.1), sharex=True,
                                     gridspec_kw=dict(height_ratios=[1.15, 1], hspace=0.08))
    fig.subplots_adjust(left=0.15, right=0.975, top=0.985, bottom=0.125)
    d0 = logs[0]
    t_iter = 2 * float(d0["dt"])                          # seconds per iteration (two measurements)
    k = np.arange(len(d0["base_virtual"])) * t_iter
    tol = float(d0["tolerance_uv"])
    jumps = d0["jumps_mv"]

    ax_b.axhspan(-tol, tol, color="0.9", lw=0, zorder=0)
    ax_b.text(k[-1] * 0.012, -tol * 1.1, f"$\\pm${tol:g} $\\mu$V", ha="left", va="top", fontsize=6.5, color="0.4")
    for s, e, _ in jumps:
        for edge in (s * t_iter, e * t_iter):
            for ax in (ax_a, ax_b):
                ax.axvline(edge, color=ACCENT, lw=0.5, ls=":", alpha=0.7, zorder=0)
    ax_a.plot(k, d0["target_virtual"][:, 0], color=GREY, ls="--", lw=1.2, label="target", zorder=1)

    for i, d in enumerate(logs):
        col, ls = RUN_COLORS[i % len(RUN_COLORS)], RUN_STYLES[i % len(RUN_STYLES)]
        v = d["base_virtual"][:, 0]
        err = (d["base_virtual"][:, 0] - d["target_virtual"][:, 0]) * 1e3
        ax_a.plot(k, v, color=col, ls=ls, lw=1.0, label=run_label(d, len(costs) > 1), zorder=2 + i)
        ax_b.plot(k, err, color=col, ls=ls, lw=0.9, zorder=2 + i)
    ax_b.axhline(0, color="k", lw=0.4, zorder=1)

    for s, e, size in jumps:                      # jump sizes written above each step
        ax_a.text((s + e) / 2 * t_iter, size + 0.04, f"{size:g} mV", ha="center", va="bottom", fontsize=6.5, color="0.35")
    ax_a.set_ylim(-0.08, float(jumps[:, 2].max()) * 1.22)
    ax_a.set_ylabel(r"$\tilde V_1$ (mV)")
    ax_a.legend(loc="upper left", bbox_to_anchor=(0.06, 1.0), ncol=1)
    big = float(jumps[:, 2].max()) * 1e3
    ax_b.set_ylim(-1.12 * big, 1.12 * big)
    ax_b.set_ylabel(r"Error ($\mu$V)")
    ax_b.set_xlabel("Time (s)")
    ax_b.set_xlim(0, k[-1])
    panel_label(ax_a, "a")
    panel_label(ax_b, "b")
    fig.align_ylabels([ax_a, ax_b])
    save(fig, "fig5_jumps")


def default_files():
    import glob
    files = glob.glob("pulse_log_jumps_abs_*_trial1.npz") + glob.glob("pulse_log_jumps_poly_*_trial1.npz")
    return sorted(files)


if __name__ == "__main__":
    from paper_style import use_data
    use_data("jumps")
    import glob
    # Windows PowerShell does not expand *, so patterns are expanded here.
    # Without arguments: every |x| and polynomial jump log here (wedge runs are left out for now).
    files = sorted({f for pat in sys.argv[1:] for f in glob.glob(pat)}) if sys.argv[1:] else default_files()
    if not files:
        sys.exit("No pulse_log_jumps_abs_* or pulse_log_jumps_poly_* files found in this folder.")
    print("  using: " + ", ".join(files))
    main(files)
