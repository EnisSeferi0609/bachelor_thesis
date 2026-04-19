"""
Matplotlib style configuration for thesis figures.

"""

import matplotlib.pyplot as plt

# Color palette

COLORS = {
    "primary":      "#2c5f8a",  # main lines, bars
    "positive":     "#2c5f8a",  # positive-sign bars
    "negative":     "#b84444",  # negative-sign bars (muted red)
    "downturn":     "#b84444",  # downturn shading / histogram downturn group
    "neutral":      "#5a5a5a",  # subtle elements (dark gray)
    "panel_a":      "#aaaaaa",  # coefficient plots: Panel A benchmark bars (neutral gray)
    "no_downturn":  "#2c5f8a",  # histogram: no-downturn group (= primary)
    "downturn_hist":"#b84444",  # histogram: downturn group (= downturn)
}


# Style application

def apply_style() -> None:
    """Apply professional style to all matplotlib figures."""
    plt.rcParams.update({
        # Font
        "font.family": "serif",
        "font.size": 10,
        "axes.titlesize": 10,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "legend.title_fontsize": 9,

        # Text / element colors
        "text.color": "#1a1a1a",
        "axes.labelcolor": "#1a1a1a",
        "xtick.color": "#1a1a1a",
        "ytick.color": "#1a1a1a",
        "axes.edgecolor": "#444444",

        # Axes
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "axes.axisbelow": True,
        "axes.facecolor": "white",

        # Grid
        "grid.color": "#cccccc",
        "grid.linewidth": 0.4,
        "grid.alpha": 0.8,
        "grid.linestyle": "--",

        # Ticks
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.minor.visible": False,
        "ytick.minor.visible": False,

        # Lines
        "lines.linewidth": 1.2,
        "lines.solid_capstyle": "round",

        # Patches (bars, fills) — no default edge colour
        "patch.edgecolor": "none",
        "patch.linewidth": 0.0,

        # Figure
        "figure.dpi": 150,
        "figure.facecolor": "white",
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.facecolor": "white",
        "figure.constrained_layout.use": True,

        # Legend
        "legend.frameon": False,
        "legend.borderpad": 0.3,
        "legend.labelspacing": 0.3,
        "legend.loc": "best",
    })
