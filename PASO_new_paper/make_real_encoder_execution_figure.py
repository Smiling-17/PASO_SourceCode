"""Render the PASO encoder as an execution trace from one real test sample.

Every plotted quantity comes from the TJU raw trace, the archived source-train
normalizer, and the matching PASO-M/full checkpoint.  The panel is deliberately
an empirical companion to the architecture diagram, not a replacement for the
architecture itself.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[1]
PASO_ROOT = ROOT / "PASO_no_spline"
sys.path.insert(0, str(PASO_ROOT))

from Model.ProtocolAdaptiveObserver import build_paso  # noqa: E402
from dataloader.paso_dataloader import (  # noqa: E402
    RobustNormalizer,
    harmonize_context,
    harmonize_curve,
)
from utils.tju_curve_extraction import process_tju_file  # noqa: E402


RAW_PATH = ROOT / "Dataset" / "TJU" / "Dataset_3_NCM_NCA_battery" / "CY25-05_2-2.csv"
RUN_DIR = ROOT / "result_paso_new" / "result_paso_new_tju" / "TJU_batch2" / "full"
OUTPUT_DIR = ROOT / "PASO_new_paper" / "figs"
BATTERY_ID = "Dataset_3_NCM_NCA_battery__CY25-05_2-2"
CYCLE = 484
SEQ_LEN = 10
SEQ_STRIDE = 3
VOLTAGE_WINDOW = (3.4, 3.6)
NOMINAL_CAPACITY_AH = 2.5


mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "grid.alpha": 0.18,
        "grid.linewidth": 0.55,
        "axes.axisbelow": True,
    }
)


def load_normalizer(path: Path) -> RobustNormalizer:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return RobustNormalizer(
        curve_median=torch.tensor(payload["curve_median"], dtype=torch.float32),
        curve_scale=torch.tensor(payload["curve_scale"], dtype=torch.float32),
        context_median=torch.tensor(payload["context_median"], dtype=torch.float32),
        context_scale=torch.tensor(payload["context_scale"], dtype=torch.float32),
        source_manifest=payload.get("source_manifest", []),
    )


def build_exact_sample(battery: dict, normalizer: RobustNormalizer):
    cycles = battery["cycles"].numpy().astype(int)
    matches = np.flatnonzero(cycles == CYCLE)
    if len(matches) != 1:
        raise RuntimeError(f"Cycle {CYCLE} was not found exactly once in the extracted battery.")
    pos1 = int(matches[0])
    if pos1 + 1 >= len(cycles):
        raise RuntimeError("The selected cycle has no next-cycle counterpart.")
    pos2 = pos1 + 1

    def curve_at(position: int):
        raw = harmonize_curve(
            battery["curves"][position],
            NOMINAL_CAPACITY_AH,
            VOLTAGE_WINDOW,
            cycle=int(battery["cycles"][position].item()),
        )
        return raw, normalizer.curve(raw)

    def context_at(position: int, previous_position: int | None):
        cycle = int(battery["cycles"][position].item())
        gap = 0 if previous_position is None or position == previous_position else max(
            0, cycle - int(battery["cycles"][previous_position].item())
        )
        raw = harmonize_context(
            battery["stats"][position],
            cycle,
            gap,
            NOMINAL_CAPACITY_AH,
            VOLTAGE_WINDOW,
            current_unit="ma",
        )
        return raw, normalizer.context(raw)

    positions = []
    mask = []
    for step in range(SEQ_LEN - 1, -1, -1):
        raw_position = pos1 - step * SEQ_STRIDE
        positions.append(max(0, raw_position))
        mask.append(raw_position >= 0)

    history_curves = []
    history_context = []
    history_cycles = []
    previous_position = None
    for position in positions:
        _, model_curve = curve_at(position)
        _, model_context = context_at(position, previous_position)
        history_curves.append(model_curve)
        history_context.append(model_context)
        history_cycles.append(int(battery["cycles"][position].item()))
        previous_position = position

    raw_current_curve, model_current_curve = curve_at(pos1)
    raw_current_context, model_current_context = context_at(pos1, positions[-2])
    _, model_next_curve = curve_at(pos2)
    _, model_next_context = context_at(pos2, pos1)
    cycle_gap = max(1, int(battery["cycles"][pos2].item()) - int(battery["cycles"][pos1].item()))

    batch = {
        "history_curves": torch.stack(history_curves).unsqueeze(0),
        "history_context": torch.stack(history_context).unsqueeze(0),
        "history_cycles": torch.tensor(history_cycles, dtype=torch.long).unsqueeze(0),
        "history_mask": torch.tensor(mask, dtype=torch.bool).unsqueeze(0),
        "next_curve": model_next_curve.unsqueeze(0),
        "next_context": model_next_context.unsqueeze(0),
        "cycle_gap": torch.tensor([[float(cycle_gap)]], dtype=torch.float32),
    }
    return batch, raw_current_curve, raw_current_context, model_current_curve, model_current_context


def main() -> None:
    torch.set_grad_enabled(False)
    normalizer = load_normalizer(RUN_DIR / "normalizers.json")
    battery = process_tju_file(RAW_PATH, curve_len=100)
    if battery is None or battery["battery_id"] != BATTERY_ID:
        raise RuntimeError("Unable to reproduce the requested TJU battery from raw data.")

    batch, raw_curve, raw_context, model_curve, model_context = build_exact_sample(battery, normalizer)
    checkpoint = torch.load(RUN_DIR / "model_best.pth", map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    model = build_paso(
        size=config["size"],
        variant=config["variant"],
        context_dim=config["context_dim"],
        dropout=config["dropout"],
        max_damage_rate=config["max_damage_rate"],
        max_recovery=config["max_recovery"],
    ).eval()
    model.load_state_dict(checkpoint["model_state_dict"])

    context_embedding = model._context(model_context.unsqueeze(0))
    warped_curve, coordinates, displacement = model.curve_encoder.warper(
        model_curve.unsqueeze(0), context_embedding
    )
    feature_map = model.curve_encoder.local_block(warped_curve)
    outputs = model(**batch)["current"]

    archive = pd.read_csv(RUN_DIR / "paired_predictions.csv")
    archive_row = archive.loc[
        (archive["battery_id"] == BATTERY_ID)
        & (archive["cycle"] == CYCLE)
        & (archive["position"] == "current")
    ]
    if archive_row.empty:
        raise RuntimeError("No matching archived prediction row was found.")
    archive_row = archive_row.iloc[0]
    reproduced = float(outputs["mean"].item())
    archived = float(archive_row["pred_soh"])
    difference = abs(reproduced - archived)
    if difference > 1e-5:
        raise RuntimeError(
            f"Checkpoint reconstruction does not match archived prediction: {reproduced} vs {archived}."
        )

    # Convert tensors to plotting arrays only after the equality check above.
    raw_curve = raw_curve.numpy()
    raw_context = raw_context.numpy()
    model_context = model_context.numpy()
    coordinates = coordinates.squeeze(0).numpy()
    feature_map = feature_map.squeeze(0).numpy()
    displacement = float(displacement.item())

    colors = ["#1F77B4", "#E58B2A", "#35A660", "#8D5CC7", "#D64E4E"]
    labels = [
        r"$V_n$",
        r"$Q/Q_{\mathrm{nom}}$",
        r"$\Delta V$",
        r"$\Delta Q/Q_{\mathrm{nom}}$",
        r"$dQ/dV$",
    ]
    feature_labels = [
        r"$\bar V$", r"$\sigma_V$", r"$\kappa_V$", r"$\gamma_V$", r"$\Delta Q_V$", r"$\log(1+t_V)$", r"$m_V$", r"$H_V$",
        r"$\bar I$", r"$\sigma_I$", r"$\kappa_I$", r"$\gamma_I$", r"$\Delta Q_I$", r"$\log(1+t_I)$", r"$m_I$", r"$H_I$",
        r"$\log(1+c)$", r"$\log(1+g)$", r"$\log Q_{nom}$", r"$v_c$", r"$v_w$",
    ]
    curve_coordinate = np.linspace(0.0, 1.0, raw_curve.shape[-1])

    fig = plt.figure(figsize=(13.6, 8.0))
    grid = fig.add_gridspec(
        5,
        4,
        width_ratios=[1.28, 0.08, 1.02, 1.34],
        height_ratios=[1, 1, 1, 1, 1],
        wspace=0.33,
        hspace=0.16,
    )
    curve_axes = [fig.add_subplot(grid[i, 0]) for i in range(5)]
    context_axis = fig.add_subplot(grid[0:2, 2])
    warp_axis = fig.add_subplot(grid[2:5, 2])
    activation_axis = fig.add_subplot(grid[:, 3])

    # (a) Five channels produced from the actual raw trace, before robust scaling.
    for idx, axis in enumerate(curve_axes):
        axis.plot(curve_coordinate, raw_curve[idx], color=colors[idx], lw=2.0)
        axis.fill_between(curve_coordinate, raw_curve[idx], color=colors[idx], alpha=0.10)
        axis.set_ylabel(labels[idx], rotation=0, ha="right", va="center", labelpad=14, fontsize=11)
        axis.tick_params(axis="y", labelsize=7)
        axis.set_xlim(0.0, 1.0)
        if idx < 4:
            axis.tick_params(axis="x", labelbottom=False)
        else:
            axis.set_xlabel("Resampled curve coordinate (100 points)")
    curve_axes[0].set_title("(a) Empirical 5-channel curve tensor $C_t$", loc="left", fontsize=11, fontweight="bold", pad=10)

    # (b) Actual robust-normalized context which feeds ContextConditioner.
    context_image = context_axis.imshow(
        model_context[np.newaxis, :],
        aspect="auto",
        cmap="coolwarm",
        norm=mpl.colors.TwoSlopeNorm(vmin=-3.0, vcenter=0.0, vmax=3.0),
    )
    context_axis.set_title("(b) Actual context $x_t$", loc="left", fontsize=11, fontweight="bold", pad=10)
    context_axis.set_yticks([])
    context_axis.set_xticks([])
    for boundary in [7.5, 15.5]:
        context_axis.axvline(boundary, color="white", lw=1.2)
    context_axis.set_xlabel("21 source-train normalized context features", fontsize=7.4, labelpad=3)
    colorbar_context = fig.colorbar(context_image, ax=context_axis, shrink=0.48, pad=0.025)
    colorbar_context.set_label("normalized value", fontsize=7.5)
    colorbar_context.ax.tick_params(labelsize=7)

    # (c) The monotone coordinate map learned by the archived checkpoint.
    identity = np.linspace(0.0, 1.0, len(coordinates))
    warp_axis.plot(identity, identity, color="#98A1AA", ls="--", lw=1.1, label="identity")
    warp_axis.plot(identity, coordinates, color="#157CB8", lw=2.2, label="learned $\psi_t$")
    knots = np.rint(np.linspace(0, len(coordinates) - 1, 9)).astype(int)
    warp_axis.scatter(identity[knots], coordinates[knots], s=23, color="#157CB8", zorder=3)
    warp_axis.set_title("(c) Context-conditioned monotone warp", loc="left", fontsize=11, fontweight="bold", pad=10)
    warp_axis.set_xlabel("Uniform coordinate $u$")
    warp_axis.set_ylabel("Warped coordinate $\psi_t(u)$")
    warp_axis.set_xlim(0.0, 1.0)
    warp_axis.set_ylim(0.0, 1.0)
    warp_axis.set_aspect("equal", adjustable="box")
    warp_axis.legend(frameon=False, fontsize=8, loc="upper left")
    warp_axis.text(
        0.98,
        0.06,
        f"8 learned bins\nmean displacement = {displacement:.3f}",
        transform=warp_axis.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.2,
        color="#4B5563",
    )

    # (d) Local morphology map from the trained depthwise-separable Conv1D.
    activation = activation_axis.imshow(
        feature_map,
        aspect="auto",
        interpolation="nearest",
        cmap="viridis",
    )
    activation_axis.set_title("(d) Actual local Conv1D feature map", loc="left", fontsize=11, fontweight="bold", pad=10)
    activation_axis.set_xlabel("Warped curve coordinate (100 points)")
    activation_axis.set_ylabel("Local feature channel")
    activation_axis.set_yticks(np.arange(feature_map.shape[0]))
    activation_axis.set_yticklabels([str(i + 1) for i in range(feature_map.shape[0])], fontsize=7.5)
    activation_axis.grid(False)
    colorbar_activation = fig.colorbar(activation, ax=activation_axis, shrink=0.80, pad=0.025)
    colorbar_activation.set_label("activation", fontsize=8)
    colorbar_activation.ax.tick_params(labelsize=7)

    fig.suptitle("Protocol-adaptive curve encoder: an empirical PASO execution trace", fontsize=15, fontweight="bold", y=0.978)
    fig.text(
        0.50,
        0.915,
        "TJU-3 · CY25-05_2-2 · cycle 484    |    $C_t$ + $x_t$  →  Context conditioner  →  Monotone warp  →  Depthwise-separable Conv1D",
        ha="center",
        fontsize=8.9,
        color="#4B5563",
    )
    fig.subplots_adjust(top=0.80, bottom=0.10, left=0.07, right=0.97)
    fig.text(
        0.5,
        0.012,
        f"Matched archived output — true SOH: {float(archive_row['true_soh']) * 100.0:.2f}% · "
        f"PASO: {reproduced * 100.0:.2f}% · prior: {float(outputs['prior_mean'].item()) * 100.0:.2f}% · "
        f"gain $K_t$: {float(outputs['gain'].item()):.3f} · checkpoint agreement: {difference:.1e}",
        ha="center",
        fontsize=8.4,
        color="#374151",
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_png = OUTPUT_DIR / "fig_real_encoder_execution_trace.png"
    output_pdf = OUTPUT_DIR / "fig_real_encoder_execution_trace.pdf"
    fig.savefig(output_png, dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(output_pdf, bbox_inches="tight", facecolor="white")
    print(f"Saved: {output_png}")
    print(f"Saved: {output_pdf}")
    print(f"Checkpoint agreement: {difference:.8g}")


if __name__ == "__main__":
    main()
