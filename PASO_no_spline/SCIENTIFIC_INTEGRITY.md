# PASO No-Spline Scientific Integrity Record

This file defines what results from this package may support in a public paper.
It is an evaluation contract, not a performance claim.

## Frozen Claim Boundary

- Primary architecture: `size=M`, `variant=full`.
- Trainable parameter count: 8,118.
- Spline branch: physically absent.
- Objective: `PASO-4`, exactly four components.
- Primary task: current-cycle SOH estimation after observing data through the
  current cycle.
- Secondary tasks: next-cycle assimilation after observing its curve and
  one-step prior prediction before observing that curve. Their metrics remain
  separate and are never pooled into one RMSE.

## Selection-Bias Boundary

The no-spline design was motivated by prior ablation evidence. If test-set
metrics were inspected before selecting this architecture, those same metrics
cannot serve as an unbiased confirmation of the selected model. They may be
reported only as exploratory evidence with explicit disclosure. A primary
confirmatory claim requires the following sequence:

1. freeze this source fingerprint, architecture, objective, preprocessing,
   split rule, and hyperparameters;
2. register the analysis and aggregation rule before viewing confirmatory test
   labels or metrics;
3. evaluate on untouched confirmatory batteries or an external dataset, or use
   nested battery-level model selection with a genuinely held-out outer test;
4. report all attempted domains, seeds, and failures.

Calling the new full model `no_spline` would blur this distinction. In this
package `full` is the branch-free primary architecture, while `no_spline` is
intentionally rejected as a variant.

## Implemented Safeguards

| Risk | Control | Evidence |
|---|---|---|
| Spline branch only hidden, not removed | No spline module, parameter, or buffer; machine-readable architecture manifest | `test_spline_branch_is_physically_absent` |
| Capacity selected after test inspection | One supported size (`M`) and frozen 8,118-parameter budget | `test_primary_model_is_only_paso_m_and_has_frozen_budget` |
| Mixed current and next-cycle metrics | Position-aware task identities and separate prediction artifacts | Evaluation schema and task-specific CSV/NPY files |
| Battery or endpoint leakage | Battery-disjoint phases plus endpoint/history overlap audits that fail closed | `test_battery_disjoint_split_audit_rejects_endpoint_leakage` |
| Test-informed normalization | Robust normalizers fitted only on source training batteries | `normalizers.json`, `split.json` |
| Future curve entering the forecast prior | One-step transition computed before `next_curve` encoding can affect it | `test_one_step_prior_cannot_use_next_curve` |
| Padding affects temporal state | Masked positions cannot update any analytical or residual state | `test_masked_left_padding_cannot_affect_prediction` |
| Future reference leakage in early deltas | Reference-cycle deltas are zero before cycle 10 | `test_pre_reference_deltas_are_zeroed_to_prevent_future_leakage` |
| Domain label shortcut | `domain_id` used only for sampling/reporting, not model input | `test_domain_identity_is_not_a_model_input` |
| Cache reused for another raw source | Root, source manifest, extractor version, parameters, and hash mode are bound to cache identity | `test_cache_provenance_rejects_wrong_root` |
| Ambiguous objective | Exact four-component decomposition and versioned weights | `test_four_loss_objective_has_exact_decomposition` |
| Invalid physical claims | Baseline monotonicity, recovery bounds, variance positivity, and gain bounds tested structurally | `test_structural_observer_invariants` |
| Silent split changes across seeds | Split seed and optimization seed are independent and both enter run identity | `test_split_seed_and_training_seed_both_affect_run_identity` |

## Scientific Interpretation of Ablations

The canonical ablations alter one conceptual mechanism while retaining the
same data, split, objective schedule, and optimization protocol:

- `no_warp`: identity coordinate map;
- `no_local`: local learned descriptor set to zero while keeping the parameter
  graph fixed, isolating the information path rather than parameter count;
- `fixed_gain`: constant `K=0.5`, with gate supervision disabled;
- `no_recovery`: reversible state fixed to zero.

Because the primary model already lacks a spline branch, a `no_spline`
comparison inside this package would be tautological and is forbidden. Model
size comparisons must report both trainable and fixed coefficients; this model
has no fixed coefficient bank.

## Eligibility Rules

A run is eligible for a primary claim only if all conditions hold:

1. train, validation, and test batteries are disjoint;
2. supervised endpoints and input-history identities are disjoint;
3. normalization uses only training batteries;
4. no test-rule fallback was used;
5. `quick_debug` is disabled;
6. run status is complete and source/config/split hashes are archived;
7. architecture and objective match the frozen manifest;
8. the test set was not used to choose this architecture or its settings.

Paper-comparison eligibility additionally requires a certified mapping to the
reference test batteries. Comparable membership does not make hardware,
preprocessing, validation, or repeated-seed protocols identical; such
cross-study comparisons must be described as indicative rather than controlled.

## Required Reporting

- Report pooled, macro-domain, and macro-battery metrics separately.
- Report at least five optimization seeds with a fixed split seed whenever
  computationally feasible; use battery-cluster bootstrap intervals.
- Publish every domain result, not only favorable domains.
- Archive `config.json`, `split.json`, `normalizers.json`, `model_best.pth`,
  task-specific prediction files, `metrics.json`, `model_complexity.json`,
  runtime/memory artifacts, and `run_status.json`.
- State explicitly that PASO is a physics-structured observer, not a PDE solver,
  conventional PINN, or exact Kalman filter.
- Do not reuse exploratory no-spline test results as confirmatory evidence.

Passing the software checks establishes internal consistency of the recorded
experiment. It does not guarantee statistical power, calibration,
generalization, causal interpretation, or superiority over another method.
