"""Figure style and saving (PROJECT_SPEC.md, section 8)."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.figure import Figure

from src import config

POS_COLOR = "#C0392B"  # positive class (MI history)
NEG_COLOR = "#7F8C8D"  # negative class
FIGSIZE = (6.3, 3.9)  # inches; fits A4 text width


def set_style() -> None:
    """Apply the thesis style: whitegrid, serif font, base size 11, 110 dpi on screen."""
    sns.set_theme(style="whitegrid", palette="colorblind")
    plt.rcParams.update(
        {
            "font.family": "serif",
            # Matplotlib uses the first installed family of this list.
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 11,
            "axes.titlesize": 11,
            "axes.labelsize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
            "figure.figsize": FIGSIZE,
            "figure.dpi": 110,
            "savefig.dpi": 300,
        }
    )


def savefig(fig: Figure, name: str) -> Path:
    """Save ``fig`` as PNG (300 dpi) and SVG in ``reports/figures``; return the PNG path."""
    if not name or Path(name).name != name or Path(name).suffix:
        raise ValueError(f"`name` must be a bare file stem such as 'p1_fig01_target', got {name!r}")
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    png = config.FIG_DIR / f"{name}.png"
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(config.FIG_DIR / f"{name}.svg", bbox_inches="tight")
    return png
