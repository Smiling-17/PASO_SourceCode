import math
from collections import defaultdict
from statistics import NormalDist

import numpy as np


NORMAL = NormalDist()
PRIMARY_TASK = "current_estimation"
TASK_SPECS = {
    "current_estimation": {
        "position": "current",
        "prediction_key": "pred_soh",
        "std_key": "pred_std",
        "definition": "SOH estimation after observing the current cycle history.",
    },
    "next_assimilation": {
        "position": "next",
        "prediction_key": "pred_soh",
        "std_key": "pred_std",
        "definition": "SOH estimation after assimilating the next cycle curve.",
    },
    "one_step_prior": {
        "position": "next",
        "prediction_key": "prior_soh",
        "std_key": "prior_std",
        "definition": "One-step forecast before the next cycle curve is observed.",
    },
}


def _identity(row, include_position=True):
    key = (
        str(row["dataset"]),
        str(row["domain"]),
        str(row["battery_id"]),
        int(row["cycle"]),
    )
    return key + ((str(row.get("position", "")),) if include_position else ())


def _assert_duplicate_consistency(existing, candidate, key):
    fields = ("true_soh", "pred_soh", "pred_std", "irreversible_baseline")
    conflicts = {}
    for field in fields:
        if field not in existing or field not in candidate:
            continue
        left = float(existing[field])
        right = float(candidate[field])
        if not np.isclose(left, right, rtol=1e-6, atol=1e-8, equal_nan=True):
            conflicts[field] = [left, right]
    if conflicts:
        raise ValueError(
            "Conflicting duplicate prediction identity {}: {}".format(key, conflicts)
        )


def deduplicate_prediction_rows(rows, task=None):
    """Deduplicate deterministically without ever merging current and next tasks."""

    if task is not None:
        return prediction_rows_for_task(rows, task=task)
    by_key = {}
    for source in rows:
        row = dict(source)
        key = _identity(row, include_position=True)
        if key in by_key:
            _assert_duplicate_consistency(by_key[key], row, key)
        else:
            by_key[key] = row
    return [by_key[key] for key in sorted(by_key)]


def prediction_rows_for_task(rows, task=PRIMARY_TASK):
    if task not in TASK_SPECS:
        raise ValueError("Unsupported evaluation task: {}".format(task))
    spec = TASK_SPECS[task]
    by_key = {}
    for source in rows:
        if str(source.get("position")) != spec["position"]:
            continue
        row = dict(source)
        row["pred_soh"] = float(source[spec["prediction_key"]])
        row["pred_std"] = float(source[spec["std_key"]])
        row["evaluation_task"] = task
        row["prediction_source"] = spec["prediction_key"]
        key = _identity(row, include_position=False)
        if key in by_key:
            _assert_duplicate_consistency(by_key[key], row, key)
        else:
            by_key[key] = row
    return [by_key[key] for key in sorted(by_key)]


def fit_variance_scale(rows, minimum=0.1, maximum=10.0, task=PRIMARY_TASK):
    unique = prediction_rows_for_task(rows, task=task)
    if not unique:
        return 1.0
    errors = np.asarray([r["pred_soh"] - r["true_soh"] for r in unique], dtype=np.float64)
    std = np.asarray([max(float(r["pred_std"]), 1e-6) for r in unique], dtype=np.float64)
    scale = math.sqrt(float(np.mean((errors / std) ** 2)))
    if not np.isfinite(scale):
        return 1.0
    return float(np.clip(scale, minimum, maximum))


def fit_variance_scales(rows, minimum=0.1, maximum=10.0):
    return {
        task: fit_variance_scale(rows, minimum=minimum, maximum=maximum, task=task)
        for task in TASK_SPECS
    }


def _normal_crps(errors, std):
    z = errors / std
    phi = np.exp(-0.5 * z ** 2) / math.sqrt(2.0 * math.pi)
    erf = np.vectorize(math.erf)(z / math.sqrt(2.0))
    cdf = 0.5 * (1.0 + erf)
    return std * (z * (2.0 * cdf - 1.0) + 2.0 * phi - 1.0 / math.sqrt(math.pi))


def _life_rmse(rows):
    by_battery = defaultdict(list)
    for row in rows:
        by_battery[(row["domain"], row["battery_id"])].append(row)
    squared_errors = [[], [], []]
    for items in by_battery.values():
        items = sorted(items, key=lambda item: int(item["cycle"]))
        for stage, chunk in enumerate(np.array_split(np.arange(len(items)), 3)):
            for index in chunk:
                item = items[int(index)]
                squared_errors[stage].append(
                    (float(item["pred_soh"]) - float(item["true_soh"])) ** 2
                )
    return [
        float(math.sqrt(np.mean(values))) if values else float("nan")
        for values in squared_errors
    ]


def _pair_transition_audit(rows):
    pair_states = defaultdict(dict)
    for row in rows:
        pair_id = row.get("pair_id")
        position = row.get("position")
        if pair_id is not None and position in ("current", "next"):
            pair_states[str(pair_id)][str(position)] = float(row["irreversible_baseline"])
    violations = 0
    transitions = 0
    for states in pair_states.values():
        if "current" in states and "next" in states:
            violations += int(states["next"] > states["current"] + 1e-8)
            transitions += 1
    return violations, transitions


def _group_rmse(rows, key_function):
    groups = defaultdict(list)
    for row in rows:
        groups[key_function(row)].append(row)
    values = {}
    for key, items in groups.items():
        true = np.asarray([item["true_soh"] for item in items], dtype=np.float64)
        pred = np.asarray([item["pred_soh"] for item in items], dtype=np.float64)
        values[str(key)] = float(np.sqrt(np.mean((pred - true) ** 2)))
    return values


def _empty_metrics(task):
    return {
        "task": task,
        "task_definition": TASK_SPECS[task]["definition"],
        "count": 0,
        "MAE": float("nan"),
        "MAPE": float("nan"),
        "MSE": float("nan"),
        "RMSE": float("nan"),
    }


def compute_prediction_metrics(rows, variance_scale=1.0, task=PRIMARY_TASK):
    unique = prediction_rows_for_task(rows, task=task)
    if not unique:
        return _empty_metrics(task)

    true = np.asarray([r["true_soh"] for r in unique], dtype=np.float64)
    pred = np.asarray([r["pred_soh"] for r in unique], dtype=np.float64)
    observation = np.asarray([r["obs_soh"] for r in unique], dtype=np.float64)
    prior = np.asarray([r["prior_soh"] for r in unique], dtype=np.float64)
    gain = np.asarray([r["quality_gain"] for r in unique], dtype=np.float64)
    std = np.asarray(
        [max(float(r["pred_std"]) * float(variance_scale), 1e-6) for r in unique],
        dtype=np.float64,
    )
    error = pred - true
    abs_error = np.abs(error)
    mse = float(np.mean(error ** 2))
    early, middle, late = _life_rmse(unique)

    gaussian_nll = 0.5 * np.log(2.0 * math.pi * std ** 2) + 0.5 * (error / std) ** 2
    crps = _normal_crps(error, std)
    coverage = {}
    interval_width = {}
    calibration_errors = []
    for level in (0.50, 0.80, 0.90, 0.95):
        z_value = NORMAL.inv_cdf(0.5 + level / 2.0)
        observed = float(np.mean(np.abs(error) <= z_value * std))
        key = str(int(level * 100))
        coverage[key] = observed
        interval_width[key] = float(np.mean(2.0 * z_value * std))
        calibration_errors.append(abs(observed - level))

    battery_rmse = _group_rmse(unique, lambda row: (row["domain"], row["battery_id"]))
    domain_rmse = _group_rmse(unique, lambda row: row["domain"])
    dataset_rmse = _group_rmse(unique, lambda row: row["dataset"])
    baseline_violations = 0
    baseline_transitions = 0
    by_battery = defaultdict(list)
    for row in unique:
        by_battery[(row["domain"], row["battery_id"])].append(row)
    for items in by_battery.values():
        baseline = np.asarray(
            [item["irreversible_baseline"] for item in sorted(items, key=lambda x: int(x["cycle"]))],
            dtype=np.float64,
        )
        if len(baseline) > 1:
            baseline_violations += int(np.sum(np.diff(baseline) > 1e-8))
            baseline_transitions += len(baseline) - 1
    pair_violations, pair_transitions = _pair_transition_audit(rows)

    worst_key = max(battery_rmse, key=battery_rmse.get) if battery_rmse else None
    observation_better = np.abs(observation - true) < np.abs(prior - true)
    gain_prefers_observation = gain >= 0.5
    trajectory_rate = float(baseline_violations / max(1, baseline_transitions))
    return {
        "task": task,
        "task_definition": TASK_SPECS[task]["definition"],
        "count": int(len(unique)),
        "dataset_count": int(len(dataset_rmse)),
        "domain_count": int(len(domain_rmse)),
        "battery_count": int(len(battery_rmse)),
        "MAE": float(np.mean(abs_error)),
        "MAPE": float(np.mean(abs_error / np.clip(np.abs(true), 1e-8, None))),
        "MSE": mse,
        "RMSE": float(math.sqrt(mse)),
        "pooled_cycle_RMSE": float(math.sqrt(mse)),
        "macro_dataset_RMSE": float(np.mean(list(dataset_rmse.values()))),
        "macro_domain_RMSE": float(np.mean(list(domain_rmse.values()))),
        "macro_battery_RMSE": float(np.mean(list(battery_rmse.values()))),
        "observation_RMSE": float(np.sqrt(np.mean((observation - true) ** 2))),
        "dynamics_prior_RMSE": float(np.sqrt(np.mean((prior - true) ** 2))),
        "quality_gain_mean": float(np.mean(gain)),
        "quality_gate_oracle_decision_accuracy": float(
            np.mean(observation_better == gain_prefers_observation)
        ),
        "observation_oracle_preference_rate": float(np.mean(observation_better)),
        "mean_absolute_recovery_state": float(
            np.mean(np.abs([r["recovery_state"] for r in unique]))
        ),
        "mean_warp_displacement": float(np.mean([r["warp_displacement"] for r in unique])),
        "early_RMSE": early,
        "middle_RMSE": middle,
        "late_RMSE": late,
        "worst_cell": worst_key,
        "worst_cell_RMSE": float(battery_rmse[worst_key]) if worst_key else float("nan"),
        "irreversible_monotonic_violation_rate": trajectory_rate,
        "irreversible_trajectory_violation_rate": trajectory_rate,
        "irreversible_trajectory_transition_count": int(baseline_transitions),
        "structural_pair_transition_violation_rate": float(
            pair_violations / max(1, pair_transitions)
        ),
        "structural_pair_transition_count": int(pair_transitions),
        "Gaussian_NLL": float(np.mean(gaussian_nll)),
        "Gaussian_CRPS": float(np.mean(crps)),
        "variance_scale": float(variance_scale),
        "coverage": coverage,
        "mean_prediction_interval_width": interval_width,
        "regression_calibration_error": float(np.mean(calibration_errors)),
    }


def compute_task_metrics(rows, variance_scales=None):
    scales = variance_scales or {}
    return {
        task: compute_prediction_metrics(
            rows, variance_scale=float(scales.get(task, 1.0)), task=task
        )
        for task in TASK_SPECS
    }


def metrics_by_domain(rows, variance_scale=1.0, task=PRIMARY_TASK):
    groups = defaultdict(list)
    for row in rows:
        groups[str(row["domain"])].append(row)
    return {
        domain: compute_prediction_metrics(items, variance_scale=variance_scale, task=task)
        for domain, items in sorted(groups.items())
    }


def bootstrap_by_battery(
    rows,
    resamples=1000,
    seed=42,
    confidence=0.95,
    task=PRIMARY_TASK,
):
    """Cluster bootstrap with batteries as units and both pooled and macro estimands."""

    unique = prediction_rows_for_task(rows, task=task)
    groups = defaultdict(list)
    for row in unique:
        groups[(str(row["domain"]), str(row["battery_id"]))].append(row)
    battery_keys = sorted(groups)
    if not battery_keys or int(resamples) <= 0:
        return {"task": task, "resamples": 0, "battery_count": len(battery_keys), "metrics": {}}
    rng = np.random.default_rng(int(seed))
    metric_names = ("MAE", "MAPE", "MSE", "RMSE", "macro_battery_RMSE", "macro_domain_RMSE")
    draws = {name: [] for name in metric_names}
    for _ in range(int(resamples)):
        selected = rng.integers(0, len(battery_keys), size=len(battery_keys))
        sampled_groups = [groups[battery_keys[int(index)]] for index in selected]
        sampled_rows = [row for group in sampled_groups for row in group]
        true = np.asarray([item["true_soh"] for item in sampled_rows], dtype=np.float64)
        pred = np.asarray([item["pred_soh"] for item in sampled_rows], dtype=np.float64)
        error = pred - true
        mse = float(np.mean(error ** 2))
        draws["MAE"].append(float(np.mean(np.abs(error))))
        draws["MAPE"].append(float(np.mean(np.abs(error) / np.clip(np.abs(true), 1e-8, None))))
        draws["MSE"].append(mse)
        draws["RMSE"].append(float(math.sqrt(mse)))
        per_battery = []
        per_domain = defaultdict(list)
        for key_index, group in zip(selected, sampled_groups):
            group_error = np.asarray(
                [item["pred_soh"] - item["true_soh"] for item in group], dtype=np.float64
            )
            value = float(np.sqrt(np.mean(group_error ** 2)))
            per_battery.append(value)
            per_domain[battery_keys[int(key_index)][0]].extend(group)
        draws["macro_battery_RMSE"].append(float(np.mean(per_battery)))
        domain_values = []
        for domain_rows in per_domain.values():
            domain_error = np.asarray(
                [item["pred_soh"] - item["true_soh"] for item in domain_rows], dtype=np.float64
            )
            domain_values.append(float(np.sqrt(np.mean(domain_error ** 2))))
        draws["macro_domain_RMSE"].append(float(np.mean(domain_values)))

    alpha = 0.5 * (1.0 - float(confidence))
    intervals = {}
    for name, values in draws.items():
        array = np.asarray(values, dtype=np.float64)
        intervals[name] = {
            "bootstrap_mean": float(array.mean()),
            "lower": float(np.quantile(array, alpha)),
            "upper": float(np.quantile(array, 1.0 - alpha)),
        }
    return {
        "method": "nonparametric cluster bootstrap by battery",
        "task": task,
        "seed": int(seed),
        "resamples": int(resamples),
        "confidence": float(confidence),
        "battery_count": int(len(battery_keys)),
        "metrics": intervals,
    }


def bootstrap_by_domain(
    rows,
    resamples=1000,
    seed=42,
    confidence=0.95,
    task=PRIMARY_TASK,
):
    groups = defaultdict(list)
    for row in rows:
        groups[str(row["domain"])].append(row)
    return {
        domain: bootstrap_by_battery(
            items,
            resamples=resamples,
            seed=int(seed) + 1009 * offset,
            confidence=confidence,
            task=task,
        )
        for offset, (domain, items) in enumerate(sorted(groups.items()))
    }
