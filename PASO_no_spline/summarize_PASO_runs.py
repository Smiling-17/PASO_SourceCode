import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


METRICS = (
    "MAE",
    "MAPE",
    "MSE",
    "RMSE",
    "macro_dataset_RMSE",
    "macro_domain_RMSE",
    "macro_battery_RMSE",
    "worst_cell_RMSE",
    "Gaussian_NLL",
    "Gaussian_CRPS",
)
MIN_INTEGRITY_SCHEMA_VERSION = 2
MIN_EVALUATION_SCHEMA_VERSION = 2
MIN_OBJECTIVE_SCHEMA_VERSION = 1


def parse_args():
    parser = argparse.ArgumentParser("Aggregate PASO experiments across random seeds")
    parser.add_argument("--results_root", default="PASO_no_spline/results")
    parser.add_argument("--output_dir", default=None)
    parser.add_argument(
        "--include_ineligible",
        action="store_true",
        help="Include debug, leaking, fallback, or unverified-KD runs in exploratory summaries.",
    )
    return parser.parse_args()


def safe_number(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if np.isfinite(value) else None


def load_runs(root, include_ineligible=False):
    runs = []
    for metrics_path in sorted(Path(root).rglob("metrics.json")):
        config_path = metrics_path.with_name("config.json")
        status_path = metrics_path.with_name("run_status.json")
        if not config_path.exists() or not status_path.exists():
            continue
        status = json.loads(status_path.read_text(encoding="utf-8"))
        if status.get("status") != "complete":
            continue
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        config = json.loads(config_path.read_text(encoding="utf-8"))
        objective = config.get("objective", {})
        if (
            int(config.get("integrity_schema_version", 0)) < MIN_INTEGRITY_SCHEMA_VERSION
            or int(metrics.get("evaluation_schema_version", 0)) < MIN_EVALUATION_SCHEMA_VERSION
            or int(objective.get("schema_version", 0)) < MIN_OBJECTIVE_SCHEMA_VERSION
        ):
            continue
        if not include_ineligible and not config.get("primary_claim_eligible", False):
            continue
        test = metrics.get("test", {})
        row = {
            "experiment": config.get("experiment"),
            "dataset": config.get("dataset"),
            "batch": config.get("batch"),
            "holdout_dataset": config.get("holdout_dataset"),
            "split_mode": config.get("split_mode"),
            "split_seed": config.get("split_seed"),
            "size": config.get("size"),
            "variant": config.get("variant"),
            "context_dim": config.get("context_dim"),
            "objective_name": objective.get("name"),
            "objective_schema_version": objective.get("schema_version"),
            "seed": config.get("seed"),
            "run_signature": config.get("run_signature"),
            "integrity_schema_version": config.get("integrity_schema_version"),
            "evaluation_schema_version": metrics.get("evaluation_schema_version"),
            "primary_task": metrics.get("primary_task"),
            "primary_claim_eligible": config.get("primary_claim_eligible"),
            "paper_comparison_eligible": config.get("paper_comparison_eligible"),
            "parameter_count": metrics.get("parameter_count"),
            "run_dir": str(metrics_path.parent),
        }
        for name in METRICS:
            row[name] = safe_number(test.get(name))
        runs.append(row)
    return runs


def aggregate(runs):
    groups = defaultdict(list)
    key_names = (
        "experiment",
        "dataset",
        "batch",
        "holdout_dataset",
        "split_mode",
        "split_seed",
        "size",
        "variant",
        "context_dim",
        "objective_name",
        "objective_schema_version",
    )
    for run in runs:
        groups[tuple(run.get(name) for name in key_names)].append(run)
    rows = []
    for key, items in sorted(groups.items(), key=lambda item: str(item[0])):
        row = dict(zip(key_names, key))
        row["seed_count"] = len(items)
        row["seeds"] = ",".join(str(item["seed"]) for item in sorted(items, key=lambda value: value["seed"]))
        row["parameter_count"] = items[0].get("parameter_count")
        for name in METRICS:
            values = np.asarray(
                [item[name] for item in items if item.get(name) is not None], dtype=np.float64
            )
            row["{}_mean".format(name)] = float(values.mean()) if len(values) else None
            row["{}_std".format(name)] = float(values.std(ddof=1)) if len(values) > 1 else 0.0 if len(values) else None
            row["{}_min".format(name)] = float(values.min()) if len(values) else None
            row["{}_max".format(name)] = float(values.max()) if len(values) else None
        rows.append(row)
    return rows


def write_csv(rows, path):
    if not rows:
        return
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()
    output = Path(args.output_dir) if args.output_dir else Path(args.results_root) / "summary"
    output.mkdir(parents=True, exist_ok=True)
    output_files = (
        output / "all_runs.csv",
        output / "seed_aggregated_metrics.csv",
        output / "seed_aggregated_metrics.json",
    )
    for path in output_files:
        if path.exists():
            path.unlink()
    runs = load_runs(args.results_root, include_ineligible=args.include_ineligible)
    summary = aggregate(runs)
    write_csv(runs, output / "all_runs.csv")
    write_csv(summary, output / "seed_aggregated_metrics.csv")
    (output / "seed_aggregated_metrics.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print("Aggregated {} runs into {} experiment groups.".format(len(runs), len(summary)))


if __name__ == "__main__":
    main()
