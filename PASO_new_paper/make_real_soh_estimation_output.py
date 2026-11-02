"""Render a two-panel SOH output figure from archived PASO test predictions."""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PREDICTION_PATH = (
    ROOT
    / "result_paso_new"
    / "result_paso_new_mit"
    / "full"
    / "paired_predictions.csv"
)
OUTPUT_DIR = ROOT / "PASO_new_paper" / "figs"
BATTERY_ID = "2017-05-12_battery-20"


mpl.rcParams.update(
    {
        "font.family": "DejaVu Serif",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.85,
        "axes.grid": False,
    }
)


def main() -> None:
    table = pd.read_csv(PREDICTION_PATH)
    cell = (
        table.loc[
            (table["battery_id"] == BATTERY_ID)
            & (table["position"] == "current")
        ]
        .drop_duplicates(subset=["cycle"])
        .sort_values("cycle")
        .copy()
    )
    if cell.empty:
        raise RuntimeError(f"No current-cycle result is available for {BATTERY_ID}.")

    cycle = cell["cycle"].to_numpy(dtype=float)
    reference = cell["true_soh"].to_numpy(dtype=float)
    mean = cell["pred_soh"].to_numpy(dtype=float)
    std = cell["pred_std_calibrated"].to_numpy(dtype=float)
    gain = cell["quality_gain"].to_numpy(dtype=float)

    fig, (ax_soh, ax_gain) = plt.subplots(
        2,
        1,
        figsize=(4.35, 5.45),
        sharex=True,
        gridspec_kw={"height_ratios": [2.0, 1.0], "hspace": 0.44},
    )
    color_ref = "#27313A"
    color_paso = "#1878BC"
    color_band = "#BDE1F6"

    # Top: current-cycle PASO estimate and validation-calibrated one-sigma band.
    band = ax_soh.fill_between(
        cycle,
        mean - std,
        mean + std,
        color=color_band,
        alpha=0.72,
        linewidth=0,
        label=r"Uncertainty ($\pm1\sigma$)",
        zorder=1,
    )
    paso_line, = ax_soh.plot(cycle, mean, color=color_paso, lw=1.45, label="PASO (mean)", zorder=2)
    reference_line, = ax_soh.plot(cycle, reference, color=color_ref, lw=1.05, label="Reference", zorder=3)

    ax_soh.set_title("SOH estimation output", fontsize=12.5, fontweight="bold", pad=8)
    ax_soh.set_ylabel("SOH")
    ax_soh.set_xlim(float(cycle.min()), float(cycle.max()))
    lower = min(float(np.min(mean - std)), float(np.min(reference))) - 0.025
    ax_soh.set_ylim(max(0.0, lower), 1.035)
    ax_soh.legend(
        [reference_line, paso_line, band],
        ["Reference", "PASO (mean)", r"Uncertainty ($\pm1\sigma$)"],
        loc="upper right",
        frameon=False,
        fontsize=8.7,
        handlelength=2.4,
    )
    ax_soh.tick_params(labelbottom=True)
    ax_soh.set_xlabel("Cycle number")

    # Bottom: the exact learned fusion gain archived for the same predictions.
    ax_gain.plot(cycle, gain, color=color_paso, lw=0.72)
    ax_gain.set_ylabel(r"Gain $K_t$")
    ax_gain.set_xlabel("Cycle number")
    ax_gain.set_ylim(-0.03, 1.03)
    ax_gain.set_yticks([0.0, 0.5, 1.0])

    fig.text(
        0.5,
        0.012,
        "MIT test cell 2017-05-12_battery-20 · archived current-cycle predictions · calibrated uncertainty",
        ha="center",
        fontsize=7.4,
        color="#5B6470",
    )
    fig.subplots_adjust(left=0.17, right=0.97, top=0.93, bottom=0.11)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_png = OUTPUT_DIR / "fig_real_soh_estimation_output_mit.png"
    output_pdf = OUTPUT_DIR / "fig_real_soh_estimation_output_mit.pdf"
    fig.savefig(output_png, dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(output_pdf, bbox_inches="tight", facecolor="white")
    print(f"Saved: {output_png}")
    print(f"Saved: {output_pdf}")
    print(f"Cell: {BATTERY_ID}; cycles: {len(cell)}; cycle range: {int(cycle.min())}-{int(cycle.max())}")


if __name__ == "__main__":
    main()
