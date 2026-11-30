"""Figures for the Kaggle solution writeup (docs/kaggle-writeup.md).

Reads ``docs/figures/gains_vs_v1.csv`` (site and camera gains over v1 with 95% site-bootstrap intervals, copied from
``python -m soilgsd compare runs/blend.json runs/<run>.json``) and writes:

- ``docs/figures/gains_vs_v1.png``: interval plot of every tried idea against v1, and ``gains_vs_v1_wide.png``,
  the same at 16:9 (1600 x 900) for the media gallery;
- ``docs/figures/writeup_card.png``: the 560 x 280 card image, and ``writeup_card_wide.png``, the same at
  16:9 (1600 x 900) for the media gallery; no competition data in either.

Matplotlib is not a project dependency; run with::

    uv run --no-project --with matplotlib python scripts/writeup/make_figures.py
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIGURES = Path(__file__).resolve().parents[2] / "docs" / "figures"
INK = "#1f2933"
MUTED = "#7b8794"
SITE = "#2f6f9f"
CAMERA = "#c46a2b"


def load_gains(path: Path) -> dict[str, dict[str, tuple[float, float, float]]]:
    """Map label -> scheme -> (gain, ci_low, ci_high), in file order."""
    rows: dict[str, dict[str, tuple[float, float, float]]] = {}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            scheme = rows.setdefault(row["label"], {})
            scheme[row["scheme"]] = (float(row["gain"]), float(row["ci_low"]), float(row["ci_high"]))
    return rows


def gains_figure(
    rows: dict[str, dict[str, tuple[float, float, float]]],
    out: Path,
    size: tuple[float, float] | None = None,
) -> None:
    """Horizontal interval plot of site and camera gains over v1."""
    labels = list(rows)
    fig, ax = plt.subplots(figsize=size or (8, 0.42 * len(labels) + 1.2), dpi=150)
    for i, label in enumerate(labels):
        y = len(labels) - 1 - i
        for scheme, colour, dy in (("site", SITE, 0.13), ("camera", CAMERA, -0.13)):
            gain, low, high = rows[label][scheme]
            ax.plot([low, high], [y + dy, y + dy], color=colour, lw=2, solid_capstyle="round")
            ax.plot(gain, y + dy, "o", color=colour, ms=5)
    ax.axvline(0, color=INK, lw=1)
    ax.set_yticks(range(len(labels)), labels[::-1], color=INK)
    ax.set_xlabel("EMD gain over v1 (positive is better), 95% interval over sites", color=INK)
    ax.plot([], [], "o-", color=SITE, label="site CV")
    ax.plot([], [], "o-", color=CAMERA, label="camera CV")
    ax.legend(loc="lower left", frameon=False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def card_figure(out: Path, size: tuple[float, float] = (5.6, 2.8), dpi: float = 100) -> None:
    """5.6 x 2.8 inch card (560 x 280 px at dpi 100): a schematic grading curve and the headline numbers."""
    fig = plt.figure(figsize=size, dpi=dpi)
    fig.patch.set_facecolor("#f5f1e8")
    ax = fig.add_axes((0.1, 0.16, 0.39, 0.72))
    x = [0.002, 0.0063, 0.02, 0.063, 0.2, 0.63, 2, 6.3, 20, 63, 200]
    v1 = [6, 12, 22, 38, 60, 80, 93, 98, 100, 100, 100]
    v2 = [1, 2, 3, 5, 30, 70, 90, 97, 100, 100, 100]
    ax.step(x, v1, where="post", color=MUTED, lw=2, label="v1")
    ax.step(x, v2, where="post", color=SITE, lw=2.5, label="v2")
    ax.set_xscale("log")
    ax.set_ylim(0, 105)
    ax.set_xlabel("grain size, mm", fontsize=8, color=INK)
    ax.set_ylabel("% finer", fontsize=8, color=INK)
    ax.tick_params(labelsize=7, colors=INK)
    ax.set_facecolor("#f5f1e8")
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    ax.set_title("schematic, not a real soil", fontsize=7, color=MUTED)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.text(0.55, 0.74, "Soil grain size\nfrom photos", fontsize=17, color=INK, weight="bold", va="center")
    fig.text(0.55, 0.47, "Private LB 28.95", fontsize=13, color=SITE, weight="bold")
    fig.text(0.55, 0.36, "texture in millimetres", fontsize=10, color=INK)
    fig.text(0.55, 0.27, "+ two fixed physical rules", fontsize=10, color=INK)
    fig.savefig(out, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    """Write both figures."""
    gains = load_gains(FIGURES / "gains_vs_v1.csv")
    gains_figure(gains, FIGURES / "gains_vs_v1.png")
    gains_figure(gains, FIGURES / "gains_vs_v1_wide.png", size=(32 / 3, 6))  # 1600 x 900, 16:9 gallery
    card_figure(FIGURES / "writeup_card.png")
    card_figure(FIGURES / "writeup_card_wide.png", size=(6.4, 3.6), dpi=250)


if __name__ == "__main__":
    main()
