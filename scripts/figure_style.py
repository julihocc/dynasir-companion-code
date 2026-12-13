"""Shared print style for the manuscript figures (#14, reviewer comment R2.6).

Reviewer 2 found Figures 2 and 4 hard to read. The cause was size, not
content: the figures were drawn 14 to 24 inches wide with 9 to 13 point text
and then scaled down to the text width, so the printed text was 3 to 5 points.
The figures that use this module (Figures 1 to 4 and 6) are now drawn at the
width they are printed at (``TEXT_WIDTH_IN``, the text width of the
manuscript's elsarticle layout), so the point sizes below are the printed
sizes. Figure 5 (``panel_benchmark.py``) does not use it yet and is still
scaled down to the text width.

Colours come from the Okabe-Ito palette, which stays distinguishable under the
common forms of colour-vision deficiency; lines that must be told apart also
differ in style or width.

``save_figure`` writes a vector PDF (embedded TrueType fonts, used by the
manuscript) and a 600 DPI PNG with fixed metadata, so reruns on the same
platform give byte-identical files.
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# fontTools reports every font subset at INFO level when a PDF is written.
logging.getLogger("fontTools").setLevel(logging.WARNING)

# Text width of the manuscript: elsarticle's preprint layout at 12pt
# (paper/article.tex) sets \textwidth to 390 TeX points, 72.27 to the inch,
# about 5.40 in. Until the move to elsarticle the width was 6.27 in (A4 minus
# two 1-inch margins).
TEXT_WIDTH_IN = 390 / 72.27
PNG_DPI = 600

# Okabe-Ito palette.
OI = {
    "black": "#000000",
    "orange": "#E69F00",
    "skyblue": "#56B4E9",
    "green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
    "grey": "#7F7F7F",
}

# One colour per entity, used by every figure that shows countries.
ENTITY_COLORS = {
    "BRA": OI["green"],
    "GBR": OI["blue"],
    "IND": OI["orange"],
    "JPN": OI["vermillion"],
    "MEX": OI["purple"],
    "USA": OI["skyblue"],
    "ROW": "#BBBBBB",
    "OWID_WRL": OI["black"],
}

RC_PARAMS = {
    # DejaVu Sans ships with matplotlib, so the figures look the same on every
    # machine whatever its system matplotlibrc prefers, and it embeds as TrueType.
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "font.size": 8,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "legend.frameon": False,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "lines.linewidth": 1.0,
    "grid.linewidth": 0.4,
    "grid.alpha": 0.35,
    "axes.grid": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlelocation": "left",
    "axes.titleweight": "bold",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
}


def apply_style() -> None:
    """Set the shared rcParams (call before creating a figure)."""
    plt.rcParams.update(RC_PARAMS)


def save_figure(fig: plt.Figure, png_path: Path) -> tuple[Path, Path]:
    """Write ``png_path`` (600 DPI) and the vector PDF next to it; close the figure."""
    png_path = Path(png_path)
    pdf_path = png_path.with_suffix(".pdf")
    fig.savefig(png_path, dpi=PNG_DPI, metadata={"Software": None})
    fig.savefig(pdf_path, metadata={"Creator": None, "Producer": None, "CreationDate": None})
    plt.close(fig)
    return png_path, pdf_path
