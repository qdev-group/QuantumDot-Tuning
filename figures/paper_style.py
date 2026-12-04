r"""
Shared figure style for the paper. Every figure script imports this, so all figures have the
same fonts, sizes, colors and line widths, and are drawn at their final printed size.

    from paper_style import apply_style, COLUMN_WIDTH, N_COLORS, save
    apply_style()
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH, 2.4))
    ...
    save(fig, "fig3_noise_sweep")       # writes .pdf (vector, for LaTeX) and .png (600 dpi)

Figures are made at 8.5 cm wide (one REVTeX column), so in LaTeX use
    \includegraphics[width=\columnwidth]{fig3_noise_sweep.pdf}
and the text prints at the sizes set here (8 pt labels, 7 pt ticks and legends) with no scaling.
"""
import os
import matplotlib as mpl

CM = 1 / 2.54
COLUMN_WIDTH = 8.5 * CM          # inches; one column
DOUBLE_WIDTH = 17.2 * CM         # inches; full page width (figure*), if ever needed

# Colorblind-safe colors (Okabe-Ito palette), one per learning rate, used in every figure
N_COLORS = {9: "#009E73", 10: "#E69F00", 11: "#0072B2", 12: "#D55E00", 13: "#CC79A7", 14: "#56B4E9", 15: "#000000"}
N_STYLES = {9: "-", 10: "--", 11: "-", 12: "-.", 13: "-", 14: "--", 15: ":"}
ACCENT = "#D55E00"               # drift start, events (vermillion)
GREY = "0.55"                    # targets, references


def apply_style():
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "legend.frameon": False,
        "legend.handlelength": 1.6,
        "legend.borderaxespad": 0.3,
        "axes.linewidth": 0.6,
        "lines.linewidth": 1.1,
        "lines.markersize": 3,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.minor.width": 0.4,
        "ytick.minor.width": 0.4,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.minor.size": 1.5,
        "ytick.minor.size": 1.5,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "axes.grid": False,
        "savefig.dpi": 600,
        "savefig.bbox": "standard",           # keep the exact figure size (no tight cropping)
        "pdf.fonttype": 42,
    })


def panel_label(ax, letter, x=0.015, y=0.97):
    """(a), (b), ... in the top-left corner of a panel."""
    ax.text(x, y, f"({letter})", transform=ax.transAxes, ha="left", va="top", fontsize=8, fontweight="bold")


# Figures are written to paper_figures/ at the top of the repository, wherever a script is run from.
OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "paper_figures")
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def use_data(folder):
    """Moves into data/<folder>, where each figure script finds its files."""
    os.chdir(os.path.join(DATA_DIR, folder))


def save(fig, name):
    """Saves at the exact figure size, so a COLUMN_WIDTH figure is exactly 8.5 cm wide."""
    os.makedirs(OUT_DIR, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT_DIR, f"{name}.{ext}"))
    print(f"  saved {os.path.join('paper_figures', name)}.pdf and .png")
