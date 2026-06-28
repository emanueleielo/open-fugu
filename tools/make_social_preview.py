"""Generate the GitHub social-preview banner (1280x640) -> assets/social-preview.png.

A clean, dependency-light banner: a vector pufferfish (no emoji-font dependency) +
the project name, one-liner, and stack pills, on the LangChain dark-teal brand.
Reproducible: `python tools/make_social_preview.py`.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Polygon

BG = "#12302A"        # dark teal (LangChain-adjacent)
INK = "#F5F7F4"       # near-white text
GOLD = "#F4B43E"      # pufferfish body
GOLD_D = "#D8973C"    # spikes / shading
CORAL = "#FF6F61"     # LangGraph accent
TEAL = "#2DD4BF"      # accent
PILL_BG = "#1C463C"

OUT = Path(__file__).resolve().parents[1] / "assets" / "social-preview.png"


def _pufferfish(ax, cx: float, cy: float, r: float) -> None:
    """Draw a stylized pufferfish centered at (cx, cy) with body radius r."""
    # radiating spikes
    for ang in np.linspace(0, 2 * np.pi, 22, endpoint=False):
        bx, by = cx + r * np.cos(ang), cy + r * np.sin(ang)
        tx, ty = cx + (r * 1.42) * np.cos(ang), cy + (r * 1.42) * np.sin(ang)
        perp = ang + np.pi / 2
        w = r * 0.11
        p1 = (bx + w * np.cos(perp), by + w * np.sin(perp))
        p2 = (bx - w * np.cos(perp), by - w * np.sin(perp))
        ax.add_patch(Polygon([p1, (tx, ty), p2], closed=True, color=GOLD_D, zorder=2))
    # body
    ax.add_patch(Circle((cx, cy), r, color=GOLD, zorder=3))
    # cheek shading
    ax.add_patch(Circle((cx - r * 0.05, cy - r * 0.08), r * 0.92, color="none",
                        ec=GOLD_D, lw=2.0, alpha=0.5, zorder=4))
    # eye
    ax.add_patch(Circle((cx + r * 0.34, cy + r * 0.22), r * 0.20, color="white", zorder=5))
    ax.add_patch(Circle((cx + r * 0.40, cy + r * 0.22), r * 0.095, color="#1A1A1A", zorder=6))
    # mouth
    ax.add_patch(Polygon([(cx + r * 0.5, cy - r * 0.28), (cx + r * 0.86, cy - r * 0.12),
                          (cx + r * 0.86, cy - r * 0.44)], closed=True, color=CORAL, zorder=5))


def _pill(ax, x: float, y: float, label: str, fg: str) -> float:
    """Draw a rounded pill at (x, y); return the x just past it."""
    w = 0.0135 * len(label) + 0.028
    ax.add_patch(FancyBboxPatch((x, y - 0.032), w, 0.064, boxstyle="round,pad=0.01,rounding_size=0.035",
                                fc=PILL_BG, ec=fg, lw=1.5, zorder=4))
    ax.text(x + w / 2, y, label, color=fg, fontsize=13, ha="center", va="center",
            fontweight="bold", zorder=5)
    return x + w + 0.016


def _max_right(fig, artists) -> float:
    """Rightmost edge of the given artists, in figure-fraction [0,1] (overflow check)."""
    r = fig.canvas.get_renderer()
    w = fig.get_size_inches()[0] * fig.dpi
    return max(a.get_window_extent(renderer=r).x1 for a in artists) / w


def main() -> None:
    fig = plt.figure(figsize=(12.8, 6.4), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.add_patch(plt.Rectangle((0, 0), 1, 1, color=BG, zorder=0))
    # thin accent rule near the bottom
    ax.add_patch(plt.Rectangle((0, 0.06), 1, 0.006, color=TEAL, zorder=1, alpha=0.8))

    _pufferfish(ax, cx=0.155, cy=0.57, r=0.125)

    tx = 0.34
    texts = [
        ax.text(tx, 0.71, "open-fugu", color=INK, fontsize=56, fontweight="bold",
                ha="left", va="center"),
        ax.text(tx, 0.555, "A LangGraph-native open reimplementation of Sakana Fugu",
                color=INK, fontsize=17, ha="left", va="center"),
        ax.text(tx, 0.485, "learned LLM orchestration  ·  TRINITY + Conductor",
                color=TEAL, fontsize=17, ha="left", va="center", fontweight="bold"),
    ]

    x = tx
    for label, fg in [("LangChain", INK), ("LangGraph", CORAL), ("Apache-2.0", INK),
                      ("Python", INK)]:
        x = _pill(ax, x, 0.33, label, fg)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()  # realize text extents before measuring
    right = max(_max_right(fig, texts), x)
    if right > 0.98:
        raise SystemExit(f"layout overflow: content reaches {right:.3f} of width (>0.98) — shrink fonts")
    fig.savefig(OUT, facecolor=BG)
    plt.close(fig)
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes) | rightmost content at {right:.3f} of width")


if __name__ == "__main__":
    main()
