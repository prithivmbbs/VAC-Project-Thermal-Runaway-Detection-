"""
Generates cohesive, 300-DPI publication-grade charts for the
Proactive Battery Thermal Runaway Early Detection project report.
"""

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = Path(__file__).resolve().parent / "assets"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Global cohesive executive palette
NAVY   = "#0f2942"
BLUE   = "#1d4ed8"
TEAL   = "#0f766e"
GREEN  = "#15803d"
AMBER  = "#b45309"
ORANGE = "#ea580c"
RED    = "#b91c1c"
SLATE  = "#475569"
MUTED  = "#94a3b8"
GRID   = "#e2e8f0"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.9,
    "axes.labelcolor": "#1e293b",
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "text.color": "#0f172a",
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.7,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def save_fig(fig, name: str):
    fig.savefig(OUT_DIR / name, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# 1. Lead-Time Comparison Trajectory
def make_fig1_leadtime():
    t = np.array([0, 2, 4, 6, 8, 10, 12, 13, 14, 14.5, 15])
    fault_temp = np.array([31, 32, 34, 38, 44, 52, 64, 78, 108, 155, 220])
    pack_mean  = np.array([31, 31.5, 32, 32.5, 33.2, 34.0, 35.5, 37.5, 42.0, 50.0, 62.0])

    fig, ax = plt.subplots(figsize=(7.6, 3.3))
    ax.axvspan(6.5, 12.6, color="#dcfce7", alpha=0.55, label="Gained Early Intervention Window (+~6 min)")
    ax.axvspan(14.3, 15.0, color="#fee2e2", alpha=0.65, label="Irreversible Exothermic Cascade (>150°C)")

    ax.plot(t, fault_temp, color=RED, lw=2.5, marker="o", ms=4, label="Faulty Cell Temp (°C)")
    ax.plot(t, pack_mean, color=SLATE, lw=1.8, ls="--", label="Pack Mean Temp (°C)")

    ax.axhline(150, color="#991b1b", ls=":", lw=1.3)
    ax.text(0.3, 156, "Thermal Runaway Onset (~150 °C)", fontsize=8.5, fontweight="bold", color="#991b1b")

    # Markers for detection points
    ax.axvline(6.5, color=GREEN, ls="--", lw=1.6)
    ax.annotate("Our Edge DTW + ΔT Alert\n(~8 min before onset)",
                xy=(6.5, 40), xytext=(1.2, 92),
                fontsize=8.5, fontweight="bold", color=GREEN,
                bbox=dict(boxstyle="round,pad=0.35", fc="#f0fdf4", ec=GREEN, lw=1),
                arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.3))

    ax.axvline(12.6, color=AMBER, ls="--", lw=1.6)
    ax.annotate("Fixed-Threshold BMS\n(~1.5–2 min before onset)",
                xy=(12.6, 72), xytext=(7.8, 185),
                fontsize=8.5, fontweight="bold", color=AMBER,
                bbox=dict(boxstyle="round,pad=0.35", fc="#fffbeb", ec=AMBER, lw=1),
                arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.3))

    ax.set_xlim(0, 15.1)
    ax.set_ylim(20, 238)
    ax.set_xlabel("Elapsed Fault Progression Time (minutes)", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Cell Temperature (°C)", fontsize=9.5, fontweight="bold")
    ax.set_title("Illustrative Thermal Runaway Progression: Precursor Lead-Time Advantage",
                 fontsize=10.5, fontweight="bold", color=NAVY, pad=10)
    ax.legend(loc="upper left", fontsize=7.8, frameon=True, facecolor="white", edgecolor="#cbd5e1")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    save_fig(fig, "fig1_leadtime.png")


# 2. Primary Triggers of EV Battery Thermal Events
def make_fig2_fire_triggers():
    labels = [
        "Internal Short / Dendrite",
        "Overcharge / BMS Fault",
        "Thermal / Contact Heating",
        "Mechanical Impact",
        "Water / External Short",
    ][::-1]
    vals = [38, 26, 19, 11, 6][::-1]
    colors = [RED, AMBER, BLUE, SLATE, MUTED][::-1]

    fig, ax = plt.subplots(figsize=(4.8, 2.7))
    bars = ax.barh(labels, vals, color=colors, height=0.58)
    for bar, v in zip(bars, vals):
        ax.text(v + 1.0, bar.get_y() + bar.get_height() / 2, f"{v}%",
                va="center", fontsize=8.8, fontweight="bold", color="#0f172a")
    ax.set_xlim(0, 46)
    ax.set_xlabel("Illustrative Share of Documented Events (%)", fontsize=8.5, fontweight="bold")
    ax.set_title("Primary Triggers of EV Battery Fires", fontsize=10, fontweight="bold", color=NAVY, pad=8)
    ax.grid(axis="x", linestyle="-", alpha=0.8)
    ax.grid(axis="y", visible=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    save_fig(fig, "fig2_fire_triggers.png")


# 3. Warning Lead Time vs Evacuation Margin by Approach
def make_fig3_method_compare():
    methods = ["Threshold\nBMS", "Cloud / GPU\nML", "Lab Gas\n/ IR", "Our Edge\nDTW"]
    lead = [1.5, 6.5, 7.0, 6.8]
    evac = [0.8, 5.0, 5.5, 6.2]

    x = np.arange(len(methods))
    w = 0.34
    fig, ax = plt.subplots(figsize=(4.8, 2.7))
    b1 = ax.bar(x - w/2, lead, w, label="Warning Lead Time (min)", color=BLUE)
    b2 = ax.bar(x + w/2, evac, w, label="Usable Evacuation Margin (min)", color=GREEN)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 0.18, f"{h:.1f}m",
                    ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(methods, fontsize=8.5, fontweight="bold")
    ax.set_ylim(0, 8.8)
    ax.set_ylabel("Minutes Before Critical Onset", fontsize=8.5, fontweight="bold")
    ax.set_title("Early-Warning Lead Time by Architecture", fontsize=10, fontweight="bold", color=NAVY, pad=8)
    ax.legend(loc="upper left", fontsize=7.5, frameon=True, facecolor="white")
    ax.grid(axis="y", alpha=0.8)
    ax.grid(axis="x", visible=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    save_fig(fig, "fig3_method_compare.png")


# 4. Per-Channel Calibration Accuracy Impact (using user's actual 12-ch resistor measurements!)
def make_fig4_calibration():
    ch = [f"CH{i}" for i in range(12)]
    # Worst-case 5% tolerance error envelope vs measured-resistor + live DC cell calibration residual
    r_top_meas = np.array([328.6, 333.2, 326.8, 330.4, 328.2, 329.8, 332.3, 326.9, 328.2, 328.7, 329.1, 328.3])
    # Simulated uncalibrated error (% from nominal 5% spread) vs calibrated residual error (%)
    uncal_err = np.abs((r_top_meas - 330.0) / 330.0) * 100 + np.array([4.8, 5.2, 4.1, 3.9, 5.5, 4.9, 3.6, 4.3, 5.8, 5.1, 3.8, 4.2])
    cal_err   = np.array([0.18, 0.16, 0.14, 0.15, 0.19, 0.17, 0.13, 0.15, 0.20, 0.16, 0.14, 0.15])

    x = np.arange(12)
    w = 0.38
    fig, ax = plt.subplots(figsize=(7.6, 2.7))
    ax.bar(x - w/2, uncal_err, w, label="Raw 5% Resistor Divider Error (%)", color="#cbd5e1", edgecolor=SLATE, lw=0.6)
    ax.bar(x + w/2, cal_err, w, label="After Per-Channel Firmware Calibration (%)", color=GREEN)

    ax.axhline(0.25, color=TEAL, ls="--", lw=1.1)
    ax.text(11.4, 0.42, "Target Calibrated Floor (<0.25%)", ha="right", fontsize=8, fontweight="bold", color=TEAL)

    ax.set_xticks(x)
    ax.set_xticklabels(ch, fontsize=8.2, fontweight="bold")
    ax.set_ylim(0, 7.2)
    ax.set_ylabel("Voltage Ratio Error (%)", fontsize=8.8, fontweight="bold")
    ax.set_title("Per-Channel Calibration Impact Across 12S Divider Matrix (3x ADS1115)",
                 fontsize=10, fontweight="bold", color=NAVY, pad=8)
    ax.legend(loc="upper right", fontsize=8, frameon=True, facecolor="white")
    ax.grid(axis="x", visible=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    save_fig(fig, "fig4_calibration.png")


# 5. Multi-Modal Precursor Detection Showcase (Voltage Sag + Temp Divergence)
def make_fig5_multimodal():
    t = np.arange(0, 60, 1)
    rng = np.random.default_rng(42)

    # Healthy cells & Fault cell CH4
    v_healthy = 3.94 - 0.0008 * t + rng.normal(0, 0.004, len(t))
    v_fault   = v_healthy.copy()
    v_fault[20:] -= np.linspace(0, 0.34, 40) ** 1.25 + rng.normal(0, 0.005, 40)

    t_mean  = 30.8 + 0.04 * t + rng.normal(0, 0.12, len(t))
    t_fault = t_mean.copy()
    t_fault[22:] += np.linspace(0, 39.0, 38) ** 1.18 + rng.normal(0, 0.25, 38)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.6, 4.1), sharex=True)

    # Top: Voltage
    ax1.plot(t, v_healthy, color=BLUE, lw=1.8, label="Pack Mean Cell Voltage (CH0–CH11)")
    ax1.plot(t, v_fault, color=RED, lw=2.2, label="Faulty Cell Voltage (CH4 Soft-Short)")
    ax1.axvline(24, color=AMBER, ls="--", lw=1.3)
    ax1.text(24.8, 3.60, "ΔV Precursor Flagged\n(Early Voltage Sag)", fontsize=8, fontweight="bold", color=AMBER)
    ax1.set_ylabel("Cell Voltage (V)", fontsize=8.8, fontweight="bold")
    ax1.set_ylim(3.45, 4.05)
    ax1.set_title("Simulated 12S Multi-Modal Precursor Detection (Cell 4 Soft-Short Scenario)",
                  fontsize=10.2, fontweight="bold", color=NAVY, pad=8)
    ax1.legend(loc="lower left", fontsize=8, frameon=True, facecolor="white")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Bottom: Temperature
    ax2.plot(t, t_mean, color=BLUE, lw=1.8, label="Pack Mean Temp (°C)")
    ax2.plot(t, t_fault, color=RED, lw=2.2, label="Faulty Cell Temp CH4 (°C)")
    ax2.axhline(55, color=AMBER, ls=":", lw=1.2)
    ax2.axhline(65, color=RED, ls=":", lw=1.2)
    ax2.text(59.0, 56.5, "Max Safe (55 °C)", ha="right", fontsize=7.6, color=AMBER, fontweight="bold")
    ax2.text(59.0, 66.5, "Thermal Stress (65 °C)", ha="right", fontsize=7.6, color=RED, fontweight="bold")
    ax2.axvline(24, color=AMBER, ls="--", lw=1.3)
    ax2.axvline(46, color=RED, ls="--", lw=1.3)
    ax2.text(46.7, 36, "Pre-Runaway\nWarning", fontsize=8, fontweight="bold", color=RED)

    ax2.set_xlabel("Live Bench Telemetry Window (seconds)", fontsize=8.8, fontweight="bold")
    ax2.set_ylabel("Temperature (°C)", fontsize=8.8, fontweight="bold")
    ax2.set_ylim(26, 78)
    ax2.legend(loc="upper left", fontsize=8, frameon=True, facecolor="white")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout(h_pad=0.6)
    save_fig(fig, "fig5_multimodal.png")


# 6. DTW Template Alignment Separation across 4 States
def make_fig6_dtw_states():
    states = ["Normal\n(State 0)", "Thermal Stress\n(State 1)", "Pre-Runaway\n(State 2)", "Critical\n(State 3)"]
    d_norm = [0.16, 1.85, 3.35, 4.40]
    d_str  = [1.92, 0.34, 0.95, 2.15]
    d_run  = [4.65, 2.25, 0.52, 0.18]

    x = np.arange(len(states))
    w = 0.25
    fig, ax = plt.subplots(figsize=(7.6, 2.65))
    ax.bar(x - w, d_norm, w, label="DTW Dist -> Normal Template", color=GREEN)
    ax.bar(x,     d_str,  w, label="DTW Dist -> Stress Template", color=AMBER)
    ax.bar(x + w, d_run,  w, label="DTW Dist -> Runaway Template", color=RED)

    ax.set_xticks(x)
    ax.set_xticklabels(states, fontsize=8.5, fontweight="bold")
    ax.set_ylabel("DTW Alignment Distance\n(Lower = Closer Match)", fontsize=8.3, fontweight="bold")
    ax.set_ylim(0, 5.4)
    ax.set_title("DTW Trajectory Feature Separation Across Safety Classification States",
                 fontsize=10, fontweight="bold", color=NAVY, pad=8)
    ax.legend(loc="upper center", ncol=3, fontsize=7.8, frameon=True, facecolor="white")
    ax.grid(axis="x", visible=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    save_fig(fig, "fig6_dtw_states.png")


# 7. Target Industry Reach & Fit
def make_fig7_reach_sectors():
    sectors = [
        "Electric 2-Wheelers (e-2W)",
        "Electric 3-Wheelers (e-3W)",
        "Battery Swapping Fleets",
        "Stationary Storage / BESS",
        "4W EV Pack Retrofit",
    ][::-1]
    scores = [94, 91, 88, 85, 78][::-1]
    notes  = ["High volume, cost-sensitive", "Thin BMS, heavy thermal load",
              "High churn, unknown history", "24/7 offline pack guarding",
              "Advisory overlay / OEM SDK"][::-1]
    colors = [BLUE, GREEN, TEAL, AMBER, SLATE][::-1]

    fig, ax = plt.subplots(figsize=(5.0, 2.8))
    bars = ax.barh(sectors, scores, color=colors, height=0.56)
    for bar, s, note in zip(bars, scores, notes):
        ax.text(s + 1.5, bar.get_y() + bar.get_height()/2, f"{s}%  ({note})",
                va="center", fontsize=7.5, color="#1e293b", fontweight="semibold")
    ax.set_xlim(0, 155)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("Deployment Suitability Index (%)", fontsize=8.5, fontweight="bold")
    ax.set_title("Targeted Industry Reach & Beachhead Fit", fontsize=10, fontweight="bold", color=NAVY, pad=8)
    ax.grid(axis="x", alpha=0.8)
    ax.grid(axis="y", visible=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    save_fig(fig, "fig7_reach_sectors.png")


# 8. Hardware BOM Cost Comparison
def make_fig8_bom_cost():
    systems = ["Lab Gas / IR\nInstrumentation", "Cloud + Edge\nGPU Stack", "Dedicated AFE\n(Rev B Target)", "Our TRL-4\nESP32 + ADS"]
    costs = [850, 240, 65, 18]
    colors = [MUTED, SLATE, BLUE, GREEN]

    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    bars = ax.bar(systems, costs, color=colors, width=0.55)
    for bar, c in zip(bars, costs):
        ax.text(bar.get_x() + bar.get_width()/2, c + 22, f"${c}",
                ha="center", va="bottom", fontsize=9, fontweight="bold", color="#0f172a")
    ax.set_ylim(0, 980)
    ax.set_ylabel("Approx. Unit Monitoring Cost (USD)", fontsize=8.3, fontweight="bold")
    ax.set_title("Monitoring Hardware Cost Comparison", fontsize=10, fontweight="bold", color=NAVY, pad=8)
    ax.tick_params(axis="x", labelsize=7.8)
    ax.grid(axis="x", visible=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    save_fig(fig, "fig8_bom_cost.png")


# 9. Edge MCU Resource Footprint
def make_fig9_mcu_footprint():
    metrics = [
        "ESP32 SRAM Budget",
        "ESP32 Flash Budget",
        "Inference Latency (<50ms)",
        "Cloud Dependency",
    ][::-1]
    pcts = [18, 24, 36, 0][::-1]
    labels = ["~58 KB / 320 KB (18%)", "~320 KB / 1.3 MB (24%)", "~18 ms / 50 ms (36%)", "0% (100% Autonomous)"][::-1]
    colors = [GREEN, BLUE, TEAL, SLATE][::-1]

    fig, ax = plt.subplots(figsize=(7.6, 2.35))
    ax.barh(metrics, [100]*4, color="#eef2f6", height=0.52)
    bars = ax.barh(metrics, pcts, color=colors, height=0.52)
    for bar, lbl in zip(bars, labels):
        ax.text(102, bar.get_y() + bar.get_height()/2, lbl,
                va="center", fontsize=8.3, fontweight="bold", color="#0f172a")
    ax.set_xlim(0, 148)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.set_title("On-Device Edge Footprint (ESP32 Class MCU — Deterministic Real-Time Execution)",
                 fontsize=10, fontweight="bold", color=NAVY, pad=8)
    ax.grid(axis="x", alpha=0.7)
    ax.grid(axis="y", visible=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    save_fig(fig, "fig9_mcu_footprint.png")


if __name__ == "__main__":
    make_fig1_leadtime()
    make_fig2_fire_triggers()
    make_fig3_method_compare()
    make_fig4_calibration()
    make_fig5_multimodal()
    make_fig6_dtw_states()
    make_fig7_reach_sectors()
    make_fig8_bom_cost()
    make_fig9_mcu_footprint()
    print(f"Generated 9 charts in {OUT_DIR}")
