"""
Reproduce the SOH estimate + uncertainty figure from real PASO results.

Targets the cycle window [290, 570] of the TJU-3 cell that the paper references:
  Dataset_3_NCM_NCA_battery__CY25-05_4-3

This battery shows the periodic full-capacity test spikes where K reaches ~0.89,
matching Fig. S1 in the paper.
"""
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np

# ---- Style -------------------------------------------------------------
mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "-",
    "axes.titleweight": "bold",
})

# ---- Load & slice ------------------------------------------------------
src = "result_paso_new/result_paso_new_tju/TJU_batch2/full/paired_predictions.csv"
df = pd.read_csv(src)

battery = "Dataset_3_NCM_NCA_battery__CY25-05_4-3"
cell = df[df["battery_id"] == battery].copy().sort_values("cycle")

# Window the same way as the paper figure
CYCLE_LO, CYCLE_HI = 290, 570
cell = cell[(cell["cycle"] >= CYCLE_LO) & (cell["cycle"] <= CYCLE_HI)].copy()

# Drop exact duplicates on (cycle, position) – one row per (cycle, position).
cell = cell.drop_duplicates(subset=["cycle", "position"])

# ---- Figure ------------------------------------------------------------
fig, (ax_top, ax_bot) = plt.subplots(
    2, 1,
    figsize=(11, 7),
    sharex=True,
    gridspec_kw={"height_ratios": [3, 1.4], "hspace": 0.08},
)

cmap = plt.get_cmap("tab10")
COL_TRUE     = "black"
COL_PRED     = cmap(0)  # blue
COL_PRIOR    = cmap(2)  # green
COL_OBS      = "red"
COL_GAIN     = "red"
COL_REF      = "#888888"

# --- Top panel: SOH with uncertainty band --------------------------------
cycles = cell["cycle"].to_numpy()

# Pick one prediction per cycle (current-cycle estimate) for the bands
pred_mean = cell["pred_soh"].to_numpy() * 100   # -> percent
pred_std  = cell["pred_std_calibrated"].to_numpy() * 100 if "pred_std_calibrated" in cell else cell["pred_std"].to_numpy() * 100
true_soh  = cell["true_soh"].to_numpy() * 100
prior_soh = cell["prior_soh"].to_numpy() * 100
obs_soh   = cell["obs_soh"].to_numpy() * 100

# Sort by cycle for plotting order
order = np.argsort(cycles)
cycles   = cycles[order]
pred_mean = pred_mean[order]
pred_std  = pred_std[order]
true_soh  = true_soh[order]
prior_soh = prior_soh[order]
obs_soh   = obs_soh[order]

ax_top.fill_between(
    cycles, pred_mean - 1.96 * pred_std, pred_mean + 1.96 * pred_std,
    color=COL_PRED, alpha=0.18, linewidth=0,
    label=r"95% predictive interval",
)
ax_top.plot(cycles, true_soh,  color=COL_TRUE, lw=2.0, label=r"true SOH $y_t$")
ax_top.plot(cycles, pred_mean, color=COL_PRED, lw=1.4, label=r"filtered $\hat y_t$")
ax_top.plot(cycles, prior_soh, color=COL_PRIOR, lw=1.2, ls="--", label=r"prior $\mu^-_t$")
ax_top.scatter(
    cycles, obs_soh, color=COL_OBS, marker="o", s=14, facecolor="none",
    edgecolor=COL_OBS, lw=0.8, label=r"observation $y_{\mathrm{obs},t}$",
    zorder=3,
)

# Annotate the spike near cycle 450
peak_idx = np.argmax(obs_soh[(cycles >= 440) & (cycles <= 460)] if ((cycles >= 440) & (cycles <= 460)).any() else obs_soh)
peak_cycle = int(cycles[peak_idx])
peak_obs   = float(obs_soh[peak_idx])
peak_gain  = float(cell.loc[cell["cycle"] == peak_cycle, "quality_gain"].mean())
ax_top.annotate(
    f"$K_t = {peak_gain:.2f}$\ncycle {peak_cycle}",
    xy=(peak_cycle, peak_obs),
    xytext=(peak_cycle + 5, peak_obs + 8),
    fontsize=11, color=COL_PRED,
    arrowprops=dict(arrowstyle="->", color=COL_PRED, lw=0.8),
)

# Annotation: innovation y_obs - mu^-
mid_cycle = int(cycles[len(cycles)//2])
mid_idx = np.argmin(np.abs(cycles - mid_cycle))
mid_obs = float(obs_soh[mid_idx])
mid_prior = float(prior_soh[mid_idx])
ax_top.annotate(
    "", xy=(mid_cycle + 6, mid_obs), xytext=(mid_cycle + 6, mid_prior),
    arrowprops=dict(arrowstyle="<->", color=COL_REF, lw=0.8),
)
ax_top.text(
    mid_cycle + 8, (mid_obs + mid_prior) / 2, r"$y_{\mathrm{obs},t} - \mu^-_t$",
    fontsize=10, color=COL_REF, style="italic", va="center",
)

# Right-side label for gain validity
ax_top.text(
    0.99, 0.97, "gain curve shifts toward observation",
    transform=ax_top.transAxes, fontsize=10, ha="right", va="top",
    color=COL_REF, style="italic",
)

ax_top.set_ylabel("SOH (%)")
ax_top.set_xlim(CYCLE_LO, CYCLE_HI)
ax_top.legend(loc="lower left", fontsize=9, frameon=False, ncol=2)

# --- Bottom panel: gain K_t ---------------------------------------------
gain = cell["quality_gain"].to_numpy()[order]
ax_bot.plot(cycles, gain, color=COL_GAIN, lw=1.4, label=r"learned gain $K_t$")
ax_bot.axhline(0.5, color=COL_REF, ls="--", lw=0.9, label=r"$K = 0.5$: equal weight")

gain_min = float(np.nanmin(gain))
gain_max = float(np.nanmax(gain))
ax_bot.text(
    CYCLE_HI - 5, gain_max - 0.02,
    f"$K$: {gain_min:.2f} – {gain_max:.2f}",
    color=COL_GAIN, fontsize=11, ha="right", va="top",
)
ax_bot.set_ylim(0.45, 1.00)
ax_bot.set_xlabel("Cycle")
ax_bot.set_ylabel(r"Assimilation gain $K_t$")
ax_bot.legend(loc="lower left", fontsize=9, frameon=False)

# Suptitle: the title the paper used for the supplementary observer figure
fig.suptitle(
    "SOH estimate + uncertainty",
    fontsize=18, fontweight="bold", y=0.995,
)

plt.subplots_adjust(top=0.93, bottom=0.10, left=0.09, right=0.97)
out = "PASO_new_paper/figs/fig_observer_assimilation_real.png"
plt.savefig(out, dpi=170, bbox_inches="tight")
print(f"Saved: {out}")
