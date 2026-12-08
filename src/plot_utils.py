"""Utilitários padronizados de visualização científica em escala de cinza (impressão P&B, 300 DPI)."""

from __future__ import annotations

import pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# [IA] Google Gemini (Carbon) – 2026-11-18 – Configuração gráfica acadêmica em escala de cinza (300 DPI)
def setup_bw_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif", "Georgia"],
            "mathtext.fontset": "stix",
            "font.size": 10,
            "axes.titlesize": 10.5,
            "axes.labelsize": 10,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.5,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "axes.edgecolor": "#1a1a1a",
            "axes.linewidth": 0.8,
            "grid.color": "#bdbdbd",
            "grid.linestyle": ":",
            "grid.linewidth": 0.5,
        }
    )


def save_figure(fig: plt.Figure, fig_dir: pathlib.Path, stem: str) -> tuple[str, str]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    png_path = fig_dir / f"{stem}.png"
    pdf_path = fig_dir / f"{stem}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return str(png_path), str(pdf_path)
# [/IA]
