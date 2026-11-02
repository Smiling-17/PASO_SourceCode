# PASO No Spline

This directory is a standalone, paper-oriented implementation of PASO with the
global fixed B-spline path **physically removed**. It was copied from `PASO/`;
the source directory was not moved or modified. The primary model is the fixed
medium configuration (`M`) with the four-component `PASO-4` objective.

## Frozen Primary Model

The primary command-line setting is:

```text
--size M --variant full
```

Its audited footprint is:

| Quantity | Value |
|---|---:|
| Trainable parameters | 8,118 |
| Frozen parameters | 0 |
| Registered buffer values | 0 |
| Fixed spline coefficients | 0 |
| FP32 parameter storage | 31.71 KiB |

The old `PASO --variant no_spline` experiment zeroed the spline descriptor at
runtime but retained the full 9,338-parameter graph. This implementation is
different: it deletes the spline basis, spline projection, and the redundant
spline/local fusion half. Old checkpoints are therefore incompatible and old
`no_spline` runs must not be reported as 8,118-parameter results.

## Architecture

The model consumes a recent sequence of five-channel partial-charge curves and
a 21-dimensional protocol/statistical context. Its trainable path is:

1. A context-conditioned monotone voltage-coordinate warp aligns partial-charge
   morphology without using `domain_id`.
2. A two-layer depthwise-separable Conv1D block extracts local morphology. Mean,
   maximum, attention, and attention-position summaries retain intensity and
   location information.
3. FiLM conditions the local curve representation on protocol context.
4. Three analytical exponential states and one micro residual state summarize
   short-, medium-, and long-timescale history while respecting irregular cycle
   gaps and the history mask.
5. A two-state observer combines a structurally non-increasing degradation
   baseline with bounded reversible recovery.
6. A sample-specific quality gain assimilates the curve observation with the
   history-only one-step dynamics prior and propagates uncertainty.

PASO is a physics-structured analytical-neural observer. It is not an
electrochemical PDE solver, a conventional PINN, or an exact Kalman filter.

## Data Contract

Each paired sample contains:

```text
history_curves:  [B, T, 5, L]
history_context: [B, T, 21]
history_cycles:  [B, T]
history_mask:    [B, T]
next_curve:      [B, 5, L]
next_context:    [B, 21]
cycle_gap:       [B, 1]
y1, y2:          [B, 1]
```

Curve channels are `[V, Q/Qnom, DeltaV, DeltaQ/Qnom, dQ/dV]`. Context contains
16 harmonized statistical indicators plus transformed cycle index, cycle gap,
nominal capacity, voltage-window center, and voltage-window width. Robust
normalization is fitted only on training batteries. `domain_id` is retained as
metadata for sampling and reporting, never supplied to the model.

## Four-Component Objective

Plain PASO uses exactly four components:

```text
L = L_estimation
  + 0.25 L_observation
  + 0.50 L_dynamics
  + lambda_gate(epoch) L_gate

lambda_gate(epoch) = 0.05 * min(1, epoch / 10)
```

- `L_estimation`: current and next-assimilation Smooth-L1 error of filtered SOH.
- `L_observation`: beta-Gaussian NLL for both curve-observation endpoints.
- `L_dynamics`: beta-Gaussian NLL for the genuine next-cycle prior only.
- `L_gate`: detached soft-oracle supervision for the sample-specific gain.

The default beta-NLL coefficient is `0.5`. Continuous-density NLL may be
negative; validation checkpoint selection uses RMSE, not training-loss sign.
There is no distillation, PDE residual, ranking term, recovery-magnitude term,
or duplicate filtered-output likelihood in this package.

## Ablations

The recommended component ablations are:

| Variant | Controlled change | Interpretation |
|---|---|---|
| `no_warp` | Uses identity voltage coordinates | Contribution of protocol-adaptive alignment |
| `no_local` | Zeros the learned local curve feature | Contribution of the local morphology path; parameter graph is held constant |
| `fixed_gain` | Sets the gain to 0.5 and disables gate loss | Contribution of sample-specific assimilation |
| `no_recovery` | Fixes recovery to zero | Contribution of reversible state modeling |

Additional diagnostics are `observation_only`, `dynamics_only`, `no_context`,
and `no_gate_supervision`. There is deliberately no `no_spline` variant because
the primary architecture has no spline branch to ablate.

## Example

```bash
python PASO_no_spline/main_PASO.py \
  --experiment single \
  --dataset HUST \
  --hust_root Dataset/HUST \
  --hust_format pkl \
  --size M \
  --variant full \
  --split_mode battery \
  --split_seed 42 \
  --seed 42 \
  --epochs 200 \
  --batch_size 256 \
  --cache_dir PASO_no_spline/cache \
  --output_dir PASO_no_spline/results
```

Run the invariant suite before an experiment:

```bash
python PASO_no_spline/tests/run_tests.py
```

Every completed run records its exact source fingerprint, architecture flag,
objective schema, split audit, normalizers, predictions, uncertainty
calibration, runtime, memory, complexity, and eligibility status.

## Publication Warning

If the no-spline architecture was promoted after inspecting test-set ablation
results, those existing test results are exploratory model-selection evidence,
not an unbiased confirmatory evaluation. Freeze this implementation and all
hyperparameters before rerunning it on an untouched confirmatory split or
dataset. See `SCIENTIFIC_INTEGRITY.md` for the required reporting boundary.
