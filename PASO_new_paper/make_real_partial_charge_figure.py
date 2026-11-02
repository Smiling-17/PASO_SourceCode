"""Render an empirical partial-charge figure matched to a PASO result.

The left panel uses the raw TJU charging trace.  The highlighted segment and
the resampling rule exactly follow PASO_no_spline/utils/tju_curve_extraction.py.
The right panel uses the matching test-cell records from result_paso_new.
"""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "Dataset" / "TJU" / "Dataset_3_NCM_NCA_battery" / "CY25-05_2-2.csv"
PREDICTION_PATH = (
    ROOT
    / "result_paso_new"
    / "result_paso_new_tju"
    / "TJU_batch2"
    / "full"
    / "paired_predictions.csv"
)
OUTPUT_DIR = ROOT / "PASO_new_paper" / "figs"

BATTERY_ID = "Dataset_3_NCM_NCA_battery__CY25-05_2-2"
CYCLE = 484
VOLTAGE_LOW = 3.4
VOLTAGE_HIGH = 3.6
CURVE_LENGTH = 100


mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.85,
        "axes.grid": True,
        "grid.alpha": 0.22,
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
    }
)


def resample_like_paso(values: np.ndarray, length: int = CURVE_LENGTH) -> np.ndarray:
    """Match the extractor's index-space linear interpolation exactly."""
    values = np.asarray(values, dtype=float)
    finite = np.isfinite(values)
    values = values[finite]
    source = np.linspace(0.0, 1.0, len(values))
    target = np.linspace(0.0, 1.0, length)
    return np.interp(target, source, values)


def main() -> None:
    raw = pd.read_csv(RAW_PATH)
    predictions = pd.read_csv(PREDICTION_PATH)

    # The extractor sorts within cycle and accepts charging observations above
    # 10 mA before applying the 3.4--3.6 V partial-charge window.
    trace = raw.loc[
        (raw["cycle number"] == CYCLE) & (raw["<I>/mA"] > 10.0),
        ["time/s", "Ecell/V", "Q charge/mA.h"],
    ].sort_values("time/s")
    trace_q = trace["Q charge/mA.h"].to_numpy(dtype=float) / 1000.0
    trace_v = trace["Ecell/V"].to_numpy(dtype=float)
    in_window = (trace_v >= VOLTAGE_LOW) & (trace_v <= VOLTAGE_HIGH)
    window_q = trace_q[in_window]
    window_v = trace_v[in_window]
    if len(window_v) < 5:
        raise RuntimeError("The selected raw cycle does not contain the PASO voltage window.")

    # This is the exact two-channel raw curve that is stored before the later
    # normalization / delta-channel construction.
    q_resampled = resample_like_paso(window_q)
    v_resampled = resample_like_paso(window_v)

    cell = predictions.loc[
        (predictions["battery_id"] == BATTERY_ID)
        & (predictions["position"] == "current")
    ].drop_duplicates(subset=["cycle"]).sort_values("cycle")
    selected = cell.loc[cell["cycle"] == CYCLE]
    if selected.empty:
        raise RuntimeError("The selected cycle has no matched PASO prediction.")
    selected = selected.iloc[0]

    cycles = cell["cycle"].to_numpy(dtype=int)
    true_soh = cell["true_soh"].to_numpy(dtype=float) * 100.0
    pred_soh = cell["pred_soh"].to_numpy(dtype=float) * 100.0
    prior_soh = cell["prior_soh"].to_numpy(dtype=float) * 100.0
    pred_std = cell["pred_std_calibrated"].to_numpy(dtype=float) * 100.0

    fig, (ax_curve, ax_soh) = plt.subplots(
        1,
        2,
        figsize=(12.2, 4.7),
        gridspec_kw={"width_ratios": [1.12, 1.0], "wspace": 0.30},
    )

    color_trace = "#7E8792"
    color_segment = "#1677B8"
    color_window = "#BFE5F8"
    color_pred = "#1479B8"
    color_prior = "#EF8B2C"
    color_true = "#1F2933"

    # (a) Raw charging trace and the exact PASO input segment.
    q_left, q_right = float(np.min(window_q)), float(np.max(window_q))
    ax_curve.fill_betweenx(
        [VOLTAGE_LOW, VOLTAGE_HIGH],
        q_left,
        q_right,
        color=color_window,
        alpha=0.72,
        linewidth=0,
        zorder=0,
        label="PASO partial-charge window",
    )
    ax_curve.plot(trace_q, trace_v, color=color_trace, lw=1.45, label="Measured charging trace", zorder=1)
    ax_curve.plot(window_q, window_v, color=color_segment, lw=2.8, label="Observed partial-charge segment", zorder=3)

    marker_indices = np.linspace(0, CURVE_LENGTH - 1, 10, dtype=int)
    ax_curve.scatter(
        q_resampled[marker_indices],
        v_resampled[marker_indices],
        s=34,
        facecolor="white",
        edgecolor=color_segment,
        linewidth=1.45,
        zorder=4,
        label="Displayed resampled points",
    )

    ax_curve.annotate(
        "PASO input\n3.4–3.6 V",
        xy=(q_right, 3.56),
        xytext=(q_right + 0.18, 3.72),
        color=color_segment,
        fontsize=10,
        ha="left",
        va="center",
        arrowprops={"arrowstyle": "->", "color": color_segment, "lw": 1.0},
    )
    ax_curve.text(
        0.02,
        0.98,
        "(a) Measured charge trace",
        transform=ax_curve.transAxes,
        ha="left",
        va="top",
        fontsize=11,
        fontweight="bold",
    )
    ax_curve.text(
        0.02,
        0.86,
        f"TJU-3 · CY25-05_2-2 · cycle {CYCLE}\n"
        f"54 raw samples → {CURVE_LENGTH} PASO samples",
        transform=ax_curve.transAxes,
        ha="left",
        va="top",
        fontsize=9,
        color="#4B5563",
    )
    ax_curve.set_xlabel("Charge capacity, $Q_{charge}$ (Ah)")
    ax_curve.set_ylabel("Voltage (V)")
    ax_curve.set_xlim(float(np.min(trace_q)) - 0.03, float(np.max(trace_q)) + 0.18)
    ax_curve.set_ylim(float(np.min(trace_v)) - 0.04, float(np.max(trace_v)) + 0.05)
    ax_curve.legend(loc="lower right", frameon=False, fontsize=8.2, handlelength=2.4)

    # (b) Matched PASO test output for the same cell over its observed life.
    ax_soh.fill_between(
        cycles,
        pred_soh - 1.96 * pred_std,
        pred_soh + 1.96 * pred_std,
        color=color_pred,
        alpha=0.16,
        linewidth=0,
        label="95% predictive interval",
    )
    ax_soh.plot(cycles, true_soh, color=color_true, lw=1.75, label="True SOH")
    ax_soh.plot(cycles, pred_soh, color=color_pred, lw=1.35, label="PASO estimate")
    ax_soh.plot(cycles, prior_soh, color=color_prior, lw=1.05, ls="--", label="Causal prior")
    ax_soh.axvline(CYCLE, color="#5B6470", lw=0.9, ls=":", zorder=0)
    ax_soh.scatter(
        [CYCLE],
        [float(selected["pred_soh"]) * 100.0],
        s=46,
        facecolor="white",
        edgecolor=color_pred,
        linewidth=1.6,
        zorder=5,
    )

    ax_soh.annotate(
        f"cycle {CYCLE}\ntrue: {float(selected['true_soh']) * 100.0:.2f}%\n"
        f"PASO: {float(selected['pred_soh']) * 100.0:.2f}%",
        xy=(CYCLE, float(selected["pred_soh"]) * 100.0),
        xytext=(CYCLE + 68, float(selected["pred_soh"]) * 100.0 + 4.0),
        fontsize=9,
        color="#374151",
        arrowprops={"arrowstyle": "->", "color": "#5B6470", "lw": 0.8},
    )
    ax_soh.text(
        0.02,
        0.98,
        "(b) Matched PASO test result",
        transform=ax_soh.transAxes,
        ha="left",
        va="top",
        fontsize=11,
        fontweight="bold",
    )
    ax_soh.set_xlabel("Cycle")
    ax_soh.set_ylabel("SOH (%)")
    ax_soh.set_ylim(min(np.min(true_soh), np.min(pred_soh - 1.96 * pred_std)) - 1.5, 102.0)
    ax_soh.legend(loc="lower left", frameon=False, fontsize=8.2, ncol=2)

    fig.suptitle(
        "Empirical partial-charge input and its matched PASO estimate",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )
    fig.text(
        0.5,
        -0.02,
        "Panel (a) uses the raw TJU charging trace; panel (b) uses the archived full-PASO prediction for the same cell.",
        ha="center",
        fontsize=8.7,
        color="#4B5563",
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    png_path = OUTPUT_DIR / "fig_real_partial_charge_pipeline.png"
    pdf_path = OUTPUT_DIR / "fig_real_partial_charge_pipeline.pdf"
    fig.savefig(png_path, dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    print(f"Saved: {png_path}")
    print(f"Saved: {pdf_path}")


if __name__ == "__main__":
    main()
