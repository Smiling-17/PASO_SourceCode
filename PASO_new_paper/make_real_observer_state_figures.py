"""Render empirical PASO irreversible-baseline and recovery-state figures."""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PREDICTION_PATH = (
    ROOT
    / "result_paso_new"
    / "result_paso_new_tju"
    / "TJU_batch2"
    / "full"
    / "paired_predictions.csv"
)
OUTPUT_DIR = ROOT / "PASO_new_paper" / "figs"
BATTERY_ID = "Dataset_3_NCM_NCA_battery__CY25-05_4-3"
RECOVERY_BOUND = 0.03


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


def paired_states() -> pd.DataFrame:
    rows = pd.read_csv(PREDICTION_PATH)
    rows = rows.loc[rows["battery_id"] == BATTERY_ID].copy()
    current = rows.loc[rows["position"] == "current"].set_index("pair_id")
    next_state = rows.loc[rows["position"] == "next"].set_index("pair_id")
    paired = current.join(next_state, lsuffix="_current", rsuffix="_next", how="inner")
    paired = paired.sort_values("cycle_current").copy()
    paired["baseline_delta"] = (
        paired["irreversible_baseline_next"] - paired["irreversible_baseline_current"]
    )
    if (paired["baseline_delta"] > 1e-7).any():
        raise RuntimeError("The selected archived result violates the pairwise baseline constraint.")
    return paired


def save_baseline(paired: pd.DataFrame) -> None:
    cycle = paired["cycle_current"].to_numpy(dtype=float)
    next_cycle = paired["cycle_next"].to_numpy(dtype=float)
    baseline = paired["irreversible_baseline_current"].to_numpy(dtype=float)
    baseline_next = paired["irreversible_baseline_next"].to_numpy(dtype=float)
    delta = paired["baseline_delta"].to_numpy(dtype=float)

    fig, (ax_state, ax_delta) = plt.subplots(
        2,
        1,
        figsize=(5.2, 5.2),
        sharex=True,
        gridspec_kw={"height_ratios": [2.0, 0.92], "hspace": 0.15},
    )
    color_current = "#1678B8"
    color_next = "#DC8A2D"

    ax_state.fill_between(
        cycle,
        baseline_next,
        baseline,
        color="#C8E7F7",
        alpha=0.78,
        linewidth=0,
        label=r"pairwise decrease $b_t-b_{t+1}$",
    )
    current_line, = ax_state.plot(cycle, baseline, color=color_current, lw=1.55, label=r"current baseline $b_t$")
    next_line, = ax_state.plot(next_cycle, baseline_next, color=color_next, lw=1.05, label=r"transition baseline $b_{t+1}$")
    ax_state.set_title("Learned irreversible baseline", fontsize=12.5, fontweight="bold", pad=8)
    ax_state.set_ylabel(r"Baseline $b$")
    ax_state.legend(loc="upper right", frameon=False, fontsize=8.3, handlelength=2.2)
    ax_state.text(
        0.02,
        0.06,
        f"{len(paired):,} real transitions\n"
        f"pair violations: {int((delta > 0).sum())}",
        transform=ax_state.transAxes,
        fontsize=8.5,
        color="#4B5563",
        va="bottom",
    )

    ax_delta.plot(cycle, delta, color="#5B6470", lw=0.85)
    ax_delta.axhline(0.0, color="#1F2933", lw=0.85)
    ax_delta.fill_between(cycle, delta, 0.0, color="#DCEEF9", alpha=0.78, linewidth=0)
    ax_delta.set_ylabel(r"$b_{t+1}-b_t$")
    ax_delta.set_xlabel("Cycle number")
    ax_delta.text(
        0.98,
        0.08,
        f"max $\Delta b$ = {np.max(delta):.5f} $\leq$ 0",
        transform=ax_delta.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.5,
        color="#4B5563",
    )

    fig.text(
        0.5,
        0.012,
        "TJU-3 test cell CY25-05_4-3 · archived PASO-M/full observer states",
        ha="center",
        fontsize=7.4,
        color="#5B6470",
    )
    fig.subplots_adjust(left=0.17, right=0.97, top=0.92, bottom=0.11)
    fig.savefig(OUTPUT_DIR / "fig_real_irreversible_baseline.png", dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(OUTPUT_DIR / "fig_real_irreversible_baseline.pdf", bbox_inches="tight", facecolor="white")


def save_recovery(paired: pd.DataFrame) -> None:
    cycle = paired["cycle_current"].to_numpy(dtype=float)
    recovery = paired["recovery_state_current"].to_numpy(dtype=float)

    fig, axis = plt.subplots(figsize=(5.2, 3.45))
    axis.axhspan(-RECOVERY_BOUND, RECOVERY_BOUND, color="#DCEEF9", alpha=0.82, label=r"allowed interval $[-0.03, 0.03]$")
    axis.axhline(0.0, color="#1F2933", lw=0.9)
    axis.axhline(RECOVERY_BOUND, color="#8AAFC4", lw=0.85, ls="--")
    axis.axhline(-RECOVERY_BOUND, color="#8AAFC4", lw=0.85, ls="--")
    axis.plot(cycle, recovery, color="#1678B8", lw=1.15, label=r"learned recovery $r_t$")
    axis.set_title("Learned bounded recovery state", fontsize=12.5, fontweight="bold", pad=8)
    axis.set_xlabel("Cycle number")
    axis.set_ylabel(r"Recovery $r_t$")
    axis.set_ylim(-0.035, 0.035)
    axis.set_yticks([-0.03, 0.0, 0.03])
    axis.legend(loc="upper right", frameon=False, fontsize=8.4, handlelength=2.2)
    axis.text(
        0.02,
        0.08,
        f"observed range: [{np.min(recovery):.5f}, {np.max(recovery):.5f}]",
        transform=axis.transAxes,
        fontsize=8.3,
        color="#4B5563",
        va="bottom",
    )
    fig.text(
        0.5,
        0.012,
        "TJU-3 test cell CY25-05_4-3 · archived PASO-M/full observer states",
        ha="center",
        fontsize=7.4,
        color="#5B6470",
    )
    fig.subplots_adjust(left=0.17, right=0.97, top=0.89, bottom=0.17)
    fig.savefig(OUTPUT_DIR / "fig_real_bounded_recovery.png", dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(OUTPUT_DIR / "fig_real_bounded_recovery.pdf", bbox_inches="tight", facecolor="white")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    paired = paired_states()
    save_baseline(paired)
    save_recovery(paired)
    delta = paired["baseline_delta"].to_numpy(dtype=float)
    recovery = paired["recovery_state_current"].to_numpy(dtype=float)
    print(f"Saved observer-state figures to: {OUTPUT_DIR}")
    print(f"Pairs: {len(paired)}; max baseline delta: {np.max(delta):.8f}; positive violations: {int((delta > 0).sum())}")
    print(f"Recovery range: [{np.min(recovery):.8f}, {np.max(recovery):.8f}]")


if __name__ == "__main__":
    main()
