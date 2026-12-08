"""
Generates a 300-DPI IEEE-style block diagram for Fig. 4 (architecture)
so it embeds crisply in Microsoft Word (.docx) without SVG compatibility issues.
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT_DIR = Path(__file__).resolve().parent / "assets"
OUT_DIR.mkdir(parents=True, exist_ok=True)

NAVY = "#0f2942"
SLATE = "#334155"


def draw_box(ax, x, y, w, h, title, sub="", fc="#ffffff", ec=NAVY, lw=1.2, ls="-", title_size=8.6, sub_size=7.0):
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.0,rounding_size=0.0",
                         facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls)
    ax.add_patch(box)
    if sub:
        ax.text(x + w / 2, y + h * 0.63, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color=NAVY)
        ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center",
                fontsize=sub_size, color=SLATE)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color=NAVY)


def arrow(ax, x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=1.1, mutation_scale=10))


def main():
    fig, ax = plt.subplots(figsize=(8.2, 2.55))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    # Row 1: Sensing Frontend (y=77..96)
    draw_box(ax, 1.5, 77, 30, 19, "12S Cell Voltage Dividers", "330 kΩ / 10 kΩ (34×) + 100 nF RC Filter")
    draw_box(ax, 35.0, 77, 30, 19, "Distributed NTC Thermal Array", "10 kΩ 1% NTC (B=3950) + TL431 2.495 V Ref")
    draw_box(ax, 68.5, 77, 30, 19, "Pack Current Sensing", "Bench ACS712 / Product INA228 Low-Side Shunt")

    arrow(ax, 16.5, 77, 16.5, 68.5)
    arrow(ax, 50.0, 77, 50.0, 68.5)
    arrow(ax, 83.5, 77, 83.5, 68.5)

    # Row 2: 16-bit I2C Acquisition Matrix (y=52..68)
    draw_box(ax, 1.5, 52, 97, 16,
             "16-Bit I²C Acquisition Matrix — 3× ADS1115 (0x48, 0x49, 0x4A) @ ±2.048 V PGA, 64 SPS",
             "Automated Per-Channel Gain & Zero-Offset Calibration Stored in Non-Volatile ESP32 Flash (NVS)",
             fc="#f8fafc", title_size=8.8, sub_size=7.2)

    arrow(ax, 50.0, 52, 50.0, 44.5)

    # Row 3: Edge MCU Processing Pipeline (y=21..44)
    outer = FancyBboxPatch((1.5, 21), 97, 23, boxstyle="round,pad=0.0,rounding_size=0.0",
                           facecolor="#ffffff", edgecolor=NAVY, linewidth=1.0, linestyle="--")
    ax.add_patch(outer)
    ax.text(3.0, 40.5, "EDGE MCU PROCESSING PIPELINE (ESP32 / STM32G4 TARGET — DETERMINISTIC < 50 ms CYCLE)",
            ha="left", va="center", fontsize=6.9, fontweight="bold", color=SLATE)

    draw_box(ax, 3.0, 23.5, 21.5, 13.5, "1. Plausibility Layer", "Open/Short/Floating Filter", fc="#f8fafc", lw=1.0, title_size=8.0, sub_size=6.6)
    arrow(ax, 24.5, 30.2, 27.2, 30.2)

    draw_box(ax, 27.5, 23.5, 21.5, 13.5, "2. Feature Extraction", "V, T, ΔV, ΔT, dV/dt, dT/dt", fc="#f8fafc", lw=1.0, title_size=8.0, sub_size=6.6)
    arrow(ax, 49.0, 30.2, 51.7, 30.2)

    draw_box(ax, 52.0, 23.5, 21.5, 13.5, "3. DTW + ML Classifier", "Trajectory Align + RF Model", fc="#f8fafc", lw=1.0, title_size=8.0, sub_size=6.6)
    arrow(ax, 73.5, 30.2, 76.2, 30.2)

    draw_box(ax, 76.5, 23.5, 20.5, 13.5, "4. Risk & Rule Fusion", "Debounced States + Est. TTR", fc="#f8fafc", lw=1.0, title_size=8.0, sub_size=6.6)

    # Row 4: Outputs (y=3..13)
    for cx in [13.5, 37.8, 62.2, 86.5]:
        arrow(ax, cx, 21, cx, 13.5)

    draw_box(ax, 3.0,  3, 21.0, 10, "Live Monitoring Dashboard", "", lw=1.0, title_size=7.6)
    draw_box(ax, 27.3, 3, 21.0, 10, "Audio / Visual Local Alarm", "", lw=1.0, title_size=7.6)
    draw_box(ax, 51.7, 3, 21.0, 10, "Listen-Only CAN / Relay", "", lw=1.0, title_size=7.6)
    draw_box(ax, 76.0, 3, 21.0, 10, "Black-Box Flash (BPAN)", "", lw=1.0, title_size=7.6)

    fig.savefig(OUT_DIR / "fig4_architecture.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Generated fig4_architecture.png")


if __name__ == "__main__":
    main()
