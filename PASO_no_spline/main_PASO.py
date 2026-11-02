import argparse
import csv
import hashlib
import json
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent
ACTIVE_RUN_DIR = None
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Model.ProtocolAdaptiveObserver import (  # noqa: E402
    PASO_SIZES,
    PASO_VARIANTS,
    build_paso,
    count_trainable_parameters,
    model_storage_report,
)
from dataloader.paso_dataloader import (  # noqa: E402
    DATASET_NAMES,
    EVALUATION_SCHEMA_VERSION,
    INTEGRITY_SCHEMA_VERSION,
    create_paso_loaders,
    save_paso_data_artifacts,
)
from utils.paso_metrics import (  # noqa: E402
    PRIMARY_TASK,
    TASK_SPECS,
    bootstrap_by_battery,
    bootstrap_by_domain,
    compute_task_metrics,
    compute_prediction_metrics,
    deduplicate_prediction_rows,
    fit_variance_scales,
    metrics_by_domain,
    prediction_rows_for_task,
)
from utils.paso_objectives import (  # noqa: E402
    CORE_OBJECTIVE_COMPONENTS,
    OBJECTIVE_NAME,
    OBJECTIVE_SCHEMA_VERSION,
    active_core_components,
    compute_paso_loss,
)
from utils.runtime_monitoring import (  # noqa: E402
    build_runtime_report,
    comparative_summary,
    hardware_snapshot,
    inference_runtime,
    memory_snapshot,
    reset_peak_memory_stats,
    save_runtime_artifacts,
    timer_elapsed,
    timer_start,
)


def parse_args():
    parser = argparse.ArgumentParser(
        "PASO-SOH: Protocol-Adaptive State Observer research pipeline"
    )
    parser.add_argument("--experiment", choices=["single", "joint", "lodo"], default="single")
    parser.add_argument("--dataset", choices=list(DATASET_NAMES), default="HUST")
    parser.add_argument("--batch", type=int, default=0)
    parser.add_argument("--holdout_dataset", choices=list(DATASET_NAMES), default=None)
    parser.add_argument("--size", type=str.upper, choices=list(PASO_SIZES), default="M")
    parser.add_argument("--variant", choices=list(PASO_VARIANTS), default="full")
    parser.add_argument("--hust_root", type=str, default="Dataset/HUST")
    parser.add_argument("--mit_root", type=str, default="Dataset/MIT")
    parser.add_argument("--tju_root", type=str, default="Dataset/TJU")
    parser.add_argument("--xjtu_root", type=str, default="Dataset/XJTU")
    parser.add_argument("--hust_format", choices=["pkl", "csv"], default="csv")
    parser.add_argument("--xjtu_format", choices=["mat", "raw_csv_full"], default="raw_csv_full")
    parser.add_argument("--split_mode", choices=["paper", "battery"], default="battery")
    parser.add_argument("--split_seed", type=int, default=42)
    parser.add_argument(
        "--paper_split_manifest",
        type=str,
        default=None,
        help="Optional JSON mapping domain names to externally certified paper test battery IDs.",
    )
    parser.add_argument("--cache_dir", type=str, default="PASO_no_spline/cache")
    parser.add_argument("--output_dir", type=str, default="PASO_no_spline/results")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--seq_len", type=int, default=10)
    parser.add_argument("--seq_stride", type=int, default=3)
    parser.add_argument("--curve_len", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--early_stop", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--dropout", type=float, default=0.08)
    parser.add_argument("--max_damage_rate", type=float, default=0.01)
    parser.add_argument("--max_recovery", type=float, default=0.03)
    parser.add_argument("--lambda_observation", type=float, default=0.25)
    parser.add_argument(
        "--lambda_dynamics",
        "--lambda_prior",
        dest="lambda_dynamics",
        type=float,
        default=0.50,
        help="Weight of the one-step dynamics beta-NLL; --lambda_prior is a legacy alias.",
    )
    parser.add_argument("--lambda_gate", type=float, default=0.05)
    parser.add_argument(
        "--beta_nll",
        type=float,
        default=0.5,
        help="Detached variance exponent for observation/dynamics beta-NLL in [0,1].",
    )
    parser.add_argument("--gate_temperature", type=float, default=0.01)
    parser.add_argument(
        "--gate_warmup_epochs",
        type=int,
        default=10,
        help="Linearly ramp the gate-loss weight to lambda_gate over this many epochs.",
    )
    parser.add_argument("--soh_bin_width", type=float, default=0.02)
    parser.add_argument("--cpu_benchmark_warmup", type=int, default=20)
    parser.add_argument("--cpu_benchmark_iterations", type=int, default=100)
    parser.add_argument("--bootstrap_samples", type=int, default=1000)
    parser.add_argument("--rebuild_cache", action="store_true")
    parser.add_argument("--cache_hash_mode", choices=["metadata", "sha256"], default="metadata")
    parser.add_argument(
        "--selection_metric",
        choices=["auto", "RMSE", "macro_domain_RMSE", "macro_battery_RMSE"],
        default="auto",
    )
    parser.add_argument("--overwrite_run", action="store_true")
    parser.add_argument("--no_balanced_sampling", action="store_true")
    parser.add_argument("--quick_debug", action="store_true")
    parser.add_argument("--no_amp", action="store_true")
    parser.add_argument("--single_gpu", action="store_true")
    parser.add_argument("--non_deterministic", action="store_true")
    return parser.parse_args()


def seed_everything(seed, deterministic=True):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = not bool(deterministic)
    torch.backends.cudnn.deterministic = bool(deterministic)


def run_signature(args):
    excluded = {"output_dir", "cache_dir", "overwrite_run"}
    payload = {key: value for key, value in vars(args).items() if key not in excluded}
    payload["source_sha256"] = source_fingerprint()["digest"]
    payload["integrity_schema_version"] = INTEGRITY_SCHEMA_VERSION
    payload["evaluation_schema_version"] = EVALUATION_SCHEMA_VERSION
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


def run_directory(args):
    root = Path(args.output_dir)
    method = args.variant
    size_name = "PASO-{}".format(args.size)
    if args.experiment == "single":
        domain = args.dataset if args.dataset in ("HUST", "MIT") else "{}_batch{}".format(args.dataset, args.batch)
        prefix = root / "single" / domain / size_name / method
    elif args.experiment == "joint":
        prefix = root / "joint" / size_name / method
    elif args.experiment == "lodo":
        prefix = root / "lodo" / "holdout_{}".format(args.holdout_dataset) / size_name / method
    return (
        prefix
        / "split_{}_{}".format(args.split_mode, args.split_seed)
        / "train_seed_{}".format(args.seed)
        / "run_{}".format(run_signature(args))
    )


def prepare_run_directory(args):
    global ACTIVE_RUN_DIR
    root = Path(args.output_dir).expanduser().resolve()
    path = run_directory(args).expanduser().resolve()
    if root != path and root not in path.parents:
        raise ValueError("Run directory escaped output root: {}".format(path))
    if path.exists():
        if not args.overwrite_run:
            raise FileExistsError(
                "Run directory already exists: {}. Use --overwrite_run only for an intentional rerun."
                .format(path)
            )
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=False)
    ACTIVE_RUN_DIR = path
    return path


def log_message(message, path):
    print(message, flush=True)
    with Path(path).open("a", encoding="utf-8") as stream:
        stream.write(str(message) + "\n")


def source_fingerprint():
    paths = list(ROOT.rglob("*.py"))
    paths.extend(ROOT.rglob("*.md"))
    for name in ("requirements.txt", "ARCHITECTURE_MANIFEST.json"):
        path = ROOT / name
        if path.exists():
            paths.append(path)
    if (ROOT / "requirements.txt").exists():
        paths.append(ROOT / "requirements.txt")
    relative_paths = sorted(
        path.relative_to(ROOT).as_posix()
        for path in paths
        if "__pycache__" not in path.parts
    )
    digest = hashlib.sha256()
    for relative_path in relative_paths:
        path = ROOT / relative_path
        digest.update(relative_path.encode("utf-8"))
        digest.update(path.read_bytes())
    return {"algorithm": "sha256", "digest": digest.hexdigest(), "files": list(relative_paths)}


def unwrap_model(model):
    return model.module if isinstance(model, nn.DataParallel) else model


TENSOR_KEYS = (
    "history_curves",
    "history_context",
    "history_cycles",
    "history_mask",
    "next_curve",
    "next_context",
    "cycle_gap",
    "y1",
    "y2",
    "domain_id",
)


def batch_to_device(raw_batch, device):
    return {
        key: raw_batch[key].to(device, non_blocking=True)
        for key in TENSOR_KEYS
    }


def model_forward(model, batch):
    return model(
        batch["history_curves"],
        batch["history_context"],
        batch["history_cycles"],
        batch["history_mask"],
        batch["next_curve"],
        batch["next_context"],
        batch["cycle_gap"],
    )


def _meta_value(meta, key, index):
    value = meta[key]
    if torch.is_tensor(value):
        return value[index].item()
    return value[index]


class LossMeter:
    def __init__(self):
        self.sums = {}
        self.count = 0

    def update(self, values, count):
        self.count += int(count)
        for key, value in values.items():
            self.sums[key] = self.sums.get(key, 0.0) + float(value.item()) * int(count)

    def averages(self):
        return {key: value / max(1, self.count) for key, value in self.sums.items()}


def autocast_context(device, enabled):
    return torch.autocast(device_type=device.type, dtype=torch.float16, enabled=enabled)


def make_grad_scaler(enabled):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except TypeError:  # pragma: no cover - older torch
        return torch.cuda.amp.GradScaler(enabled=enabled)


def train_one_epoch(args, model, loader, optimizer, scaler, device, amp_enabled, epoch):
    model.train()
    meter = LossMeter()
    for raw_batch in loader:
        batch = batch_to_device(raw_batch, device)
        optimizer.zero_grad(set_to_none=True)
        with autocast_context(device, amp_enabled):
            outputs = model_forward(model, batch)
            loss, components = compute_paso_loss(args, outputs, batch, epoch=epoch)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite PASO loss encountered.")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(optimizer)
        scaler.update()
        meter.update(components, len(batch["y1"]))
    return meter.averages()


def _output_rows(raw_batch, outputs):
    rows = []
    meta = raw_batch["meta"]
    for index in range(len(raw_batch["y1"])):
        for position, output, target_key, cycle_key, capacity_key in (
            ("current", outputs["current"], "y1", "cycle1", "capacity1"),
            ("next", outputs["next"], "y2", "cycle2", "capacity2"),
        ):
            true_soh = float(raw_batch[target_key][index].item())
            pred_soh = float(output["mean"][index].item())
            nominal = float(_meta_value(meta, "nominal_capacity_ah", index))
            quality = output["quality"][index].reshape(-1)
            rows.append(
                {
                    "dataset": str(_meta_value(meta, "dataset", index)),
                    "domain": str(_meta_value(meta, "domain", index)),
                    "battery_id": str(_meta_value(meta, "battery_id", index)),
                    "cycle": int(_meta_value(meta, cycle_key, index)),
                    "position": position,
                    "pair_id": "{}::{}::{}::{}".format(
                        str(_meta_value(meta, "domain", index)),
                        str(_meta_value(meta, "battery_id", index)),
                        int(_meta_value(meta, "cycle1", index)),
                        int(_meta_value(meta, "cycle2", index)),
                    ),
                    "true_soh": true_soh,
                    "pred_soh": pred_soh,
                    "pred_std": float(output["std"][index].item()),
                    "obs_soh": float(output["obs_mean"][index].item()),
                    "obs_std": float(output["obs_std"][index].item()),
                    "prior_soh": float(output["prior_mean"][index].item()),
                    "prior_std": float(output["prior_std"][index].item()),
                    "quality_gain": float(output["gain"][index].item()),
                    "irreversible_baseline": float(output["baseline"][index].item()),
                    "recovery_state": float(output["recovery"][index].item()),
                    "damage_increment": float(output["damage"][index].item()),
                    "warp_displacement": float(output["warp_displacement"][index].item()),
                    "warp_min_increment": float(output["warp_min_increment"][index].item()),
                    "quality_dqdv_roughness": float(quality[0].item()),
                    "quality_dqdv_energy": float(quality[1].item()),
                    "quality_q_span": float(quality[2].item()),
                    "quality_delta_q_span": float(quality[3].item()),
                    "quality_voltage_span": float(quality[4].item()),
                    "true_capacity_Ah": float(_meta_value(meta, capacity_key, index)),
                    "pred_capacity_Ah": pred_soh * nominal,
                    "nominal_capacity_Ah": nominal,
                }
            )
    return rows


def evaluate(model, loader, device, amp_enabled):
    model.eval()
    rows = []
    with torch.no_grad():
        for raw_batch in loader:
            batch = batch_to_device(raw_batch, device)
            with autocast_context(device, amp_enabled):
                outputs = model_forward(model, batch)
            cpu_outputs = {
                phase: {key: value.detach().float().cpu() for key, value in values.items()}
                for phase, values in outputs.items()
            }
            rows.extend(_output_rows(raw_batch, cpu_outputs))
    return compute_prediction_metrics(rows, task=PRIMARY_TASK), rows


def _write_prediction_csv(rows, path, variance_scales):
    if not rows:
        return
    fieldnames = sorted(set().union(*(row.keys() for row in rows)))
    for name in ("pred_std_calibrated", "prior_std_calibrated"):
        if name not in fieldnames:
            fieldnames.append(name)
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            output = dict(row)
            task = output.get("evaluation_task")
            if task is None:
                task = "current_estimation" if output.get("position") == "current" else "next_assimilation"
            output["pred_std_calibrated"] = float(
                output["pred_std"] * variance_scales.get(task, 1.0)
            )
            output["prior_std_calibrated"] = float(
                output["prior_std"] * variance_scales.get("one_step_prior", 1.0)
            )
            writer.writerow(output)


def save_prediction_artifacts(rows, run_dir, variance_scales):
    run_dir = Path(run_dir)
    paired = deduplicate_prediction_rows(rows)
    _write_prediction_csv(paired, run_dir / "paired_predictions.csv", variance_scales)
    task_rows = {}
    for task in TASK_SPECS:
        selected = prediction_rows_for_task(rows, task=task)
        task_rows[task] = selected
        np.save(
            run_dir / "pred_{}.npy".format(task),
            np.asarray([row["pred_soh"] for row in selected], dtype=np.float32),
        )
        np.save(
            run_dir / "true_{}.npy".format(task),
            np.asarray([row["true_soh"] for row in selected], dtype=np.float32),
        )
        _write_prediction_csv(
            selected,
            run_dir / "predictions_{}.csv".format(task),
            variance_scales,
        )

    primary = task_rows[PRIMARY_TASK]
    np.save(run_dir / "pred_label.npy", np.asarray([r["pred_soh"] for r in primary], dtype=np.float32))
    np.save(run_dir / "true_label.npy", np.asarray([r["true_soh"] for r in primary], dtype=np.float32))
    _write_prediction_csv(primary, run_dir / "per_cycle_predictions.csv", variance_scales)


def selection_metric_name(args):
    if args.selection_metric != "auto":
        return args.selection_metric
    return "macro_domain_RMSE" if args.experiment in ("joint", "lodo") else "RMSE"


def save_history_csv(history, path):
    rows = []
    for item in history:
        row = {
            "epoch": item["epoch"],
            "train_epoch_time_sec": item["train_epoch_time_sec"],
            "valid_inference_time_sec": item["valid_inference_time_sec"],
            "lr": item["lr"],
        }
        row.update({"train_{}".format(k): v for k, v in item["train"].items()})
        row.update({"valid_{}".format(k): v for k, v in item["valid"].items() if np.isscalar(v)})
        rows.append(row)
    if not rows:
        return
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _slice_batch_one(raw_batch):
    return {key: raw_batch[key][:1].cpu() for key in TENSOR_KEYS}


def count_module_macs(model, sample):
    total = {"macs": 0}
    handles = []

    def linear_hook(module, inputs, output):
        vectors = int(inputs[0].numel() // max(1, inputs[0].shape[-1]))
        total["macs"] += vectors * module.in_features * module.out_features

    def conv_hook(module, inputs, output):
        output_elements = int(output.numel())
        kernel_work = module.kernel_size[0] * (module.in_channels // module.groups)
        total["macs"] += output_elements * kernel_work

    for module in model.modules():
        if isinstance(module, nn.Linear):
            handles.append(module.register_forward_hook(linear_hook))
        elif isinstance(module, nn.Conv1d):
            handles.append(module.register_forward_hook(conv_hook))
    model.eval()
    with torch.no_grad():
        model_forward(model, sample)
    for handle in handles:
        handle.remove()
    steps = int(sample["history_curves"].shape[1]) + 1
    channels = int(sample["history_curves"].shape[2])
    length = int(sample["history_curves"].shape[3])
    interpolation_macs = steps * channels * length * 3
    custom_estimate = int(interpolation_macs)
    return {
        "module_counted_macs_lower_bound": int(total["macs"]),
        "custom_monotone_warp_macs_estimate": custom_estimate,
        "combined_macs_estimate": int(total["macs"] + custom_estimate),
        "profile_batch_size": 1,
        "profile_history_length": steps - 1,
        "note": "Search/sort indexing and elementwise temporal operations are not fully represented; report as an estimate, not profiler ground truth.",
    }


def benchmark_cpu_batch_one(model, sample, warmup=20, iterations=100):
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        model.eval()
        with torch.no_grad():
            for _ in range(max(1, int(warmup))):
                model_forward(model, sample)
            durations = []
            for _ in range(max(1, int(iterations))):
                start = time.perf_counter()
                model_forward(model, sample)
                durations.append((time.perf_counter() - start) * 1000.0)
    finally:
        torch.set_num_threads(previous_threads)
    values = np.asarray(durations, dtype=np.float64)
    return {
        "device": "CPU",
        "batch_size": 1,
        "torch_threads": 1,
        "warmup_iterations": int(warmup),
        "measurement_iterations": int(iterations),
        "latency_mean_ms": float(values.mean()),
        "latency_median_ms": float(np.median(values)),
        "latency_p95_ms": float(np.quantile(values, 0.95)),
    }


def build_complexity_report(args, trained_state, raw_sample):
    cpu_model = build_paso(
        size=args.size,
        variant=args.variant,
        curve_length=args.curve_len,
        dropout=args.dropout,
        max_damage_rate=args.max_damage_rate,
        max_recovery=args.max_recovery,
    ).cpu()
    cpu_model.load_state_dict(trained_state)
    sample = _slice_batch_one(raw_sample)
    report = model_storage_report(cpu_model)
    report.update(count_module_macs(cpu_model, sample))
    report["cpu_batch1_latency"] = benchmark_cpu_batch_one(
        cpu_model,
        sample,
        warmup=args.cpu_benchmark_warmup,
        iterations=args.cpu_benchmark_iterations,
    )
    report["architecture_size"] = args.size
    report["variant"] = args.variant
    return report


def main():
    args = parse_args()
    if args.dataset == "TJU" and not 0 <= args.batch <= 2:
        raise ValueError("TJU batch must be in [0,2].")
    if args.dataset == "XJTU" and not 0 <= args.batch <= 5:
        raise ValueError("XJTU batch must be in [0,5].")
    if args.experiment == "lodo" and args.holdout_dataset is None:
        raise ValueError("LODO requires --holdout_dataset.")
    if not 0.0 <= args.beta_nll <= 1.0:
        raise ValueError("--beta_nll must be in [0,1].")
    if args.gate_warmup_epochs < 0:
        raise ValueError("--gate_warmup_epochs must be non-negative.")
    objective_weights = {
        "lambda_observation": args.lambda_observation,
        "lambda_dynamics": args.lambda_dynamics,
        "lambda_gate": args.lambda_gate,
    }
    if any(value < 0.0 for value in objective_weights.values()):
        raise ValueError("PASO objective weights must be non-negative: {}".format(objective_weights))
    if args.quick_debug:
        args.epochs = min(args.epochs, 2)
        args.batch_size = min(args.batch_size, 32)
        args.cpu_benchmark_warmup = min(args.cpu_benchmark_warmup, 2)
        args.cpu_benchmark_iterations = min(args.cpu_benchmark_iterations, 5)
        args.bootstrap_samples = min(args.bootstrap_samples, 100)

    seed_everything(args.seed, deterministic=not args.non_deterministic)
    run_dir = prepare_run_directory(args)
    log_path = run_dir / "train_log.txt"
    (run_dir / "run_status.json").write_text(
        json.dumps(
            {
                "status": "running",
                "integrity_schema_version": INTEGRITY_SCHEMA_VERSION,
                "evaluation_schema_version": EVALUATION_SCHEMA_VERSION,
                "objective_name": OBJECTIVE_NAME,
                "objective_schema_version": OBJECTIVE_SCHEMA_VERSION,
                "run_signature": run_signature(args),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_count = torch.cuda.device_count() if device.type == "cuda" else 0
    use_multi_gpu = device.type == "cuda" and gpu_count > 1 and not args.single_gpu
    amp_enabled = device.type == "cuda" and not args.no_amp
    hardware = hardware_snapshot()
    log_message(
        "Device: {} | GPUs: {} | DataParallel: {} | AMP: {}".format(
            device, gpu_count, use_multi_gpu, amp_enabled
        ),
        log_path,
    )

    roots = {
        "HUST": args.hust_root,
        "MIT": args.mit_root,
        "TJU": args.tju_root,
        "XJTU": args.xjtu_root,
    }
    data_start = timer_start()
    loaders, datasets, _, normalizer, manifest = create_paso_loaders(
        roots=roots,
        cache_dir=args.cache_dir,
        experiment=args.experiment,
        dataset=args.dataset,
        batch=args.batch,
        holdout_dataset=args.holdout_dataset,
        curve_len=args.curve_len,
        seq_len=args.seq_len,
        seq_stride=args.seq_stride,
        batch_size=args.batch_size,
        split_mode=args.split_mode,
        split_seed=args.split_seed,
        training_seed=args.seed,
        quick_debug=args.quick_debug,
        rebuild_cache=args.rebuild_cache,
        num_workers=args.num_workers,
        hust_format=args.hust_format,
        xjtu_format=args.xjtu_format,
        balanced_sampling=not args.no_balanced_sampling,
        soh_bin_width=args.soh_bin_width,
        cache_hash_mode=args.cache_hash_mode,
        paper_split_manifest=args.paper_split_manifest,
    )
    data_preparation_time_sec = timer_elapsed(data_start)
    save_paso_data_artifacts(run_dir, normalizer, manifest)
    base_model = build_paso(
        size=args.size,
        variant=args.variant,
        curve_length=args.curve_len,
        dropout=args.dropout,
        max_damage_rate=args.max_damage_rate,
        max_recovery=args.max_recovery,
        context_dim=int(manifest.get("context_dim", 21)),
    ).to(device)
    parameter_count = count_trainable_parameters(base_model)
    if parameter_count >= 20000:
        raise ValueError("PASO parameter budget violated: {} >= 20,000".format(parameter_count))
    config = vars(args).copy()
    config.update(
        {
            "run_dir": str(run_dir),
            "run_signature": run_signature(args),
            "integrity_schema_version": INTEGRITY_SCHEMA_VERSION,
            "evaluation_schema_version": EVALUATION_SCHEMA_VERSION,
            "device": str(device),
            "gpu_count": int(gpu_count),
            "multi_gpu_enabled": bool(use_multi_gpu),
            "amp_enabled": bool(amp_enabled),
            "parameter_count": int(parameter_count),
            "hardware": hardware,
            "dataset_sizes": {phase: len(ds) for phase, ds in datasets.items()},
            "context_dim": int(manifest.get("context_dim", 21)),
            "effective_split_mode": manifest["split_mode"],
            "domain_id_used_as_model_input": False,
            "spline_branch_physically_present": False,
            "source_fingerprint": source_fingerprint(),
            "selection_metric": selection_metric_name(args),
            "objective": {
                "name": OBJECTIVE_NAME,
                "schema_version": OBJECTIVE_SCHEMA_VERSION,
                "core_component_count": len(CORE_OBJECTIVE_COMPONENTS),
                "core_components": list(CORE_OBJECTIVE_COMPONENTS),
                "active_component_count": len(active_core_components(args.variant)),
                "active_components": list(active_core_components(args.variant)),
                "maximum_weights": {
                    "estimation": 1.0,
                    "observation": float(args.lambda_observation),
                    "dynamics": float(args.lambda_dynamics),
                    "gate": float(args.lambda_gate),
                },
                "observation_and_dynamics_likelihood": "beta_gaussian_nll",
                "beta_nll": float(args.beta_nll),
                "gate_warmup_epochs": int(args.gate_warmup_epochs),
                "optional_extension": None,
            },
            "primary_claim_eligible": bool(manifest.get("primary_claim_eligible", False)),
            "primary_claim_ineligibility_reasons": list(
                manifest.get("primary_claim_ineligibility_reasons", [])
            ),
            "paper_comparison_eligible": bool(
                manifest.get("paper_comparison_eligible", False)
            ),
            "paper_comparison_scope": manifest.get("paper_comparison_scope", ""),
            "paper_comparison_ineligibility_reasons": list(
                manifest.get("paper_comparison_ineligibility_reasons", [])
            ),
        }
    )
    (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    log_message("Samples: {} | trainable parameters: {}".format(config["dataset_sizes"], parameter_count), log_path)
    log_message(
        "Objective: {} v{} | core components: {} | beta-NLL: {:.3f} | gate warmup: {} epochs".format(
            OBJECTIVE_NAME,
            OBJECTIVE_SCHEMA_VERSION,
            ", ".join(CORE_OBJECTIVE_COMPONENTS),
            args.beta_nll,
            args.gate_warmup_epochs,
        ),
        log_path,
    )

    model = nn.DataParallel(base_model) if use_multi_gpu else base_model
    optimizer = torch.optim.AdamW(
        base_model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, args.epochs), eta_min=args.lr * 0.1
    )
    scaler = make_grad_scaler(amp_enabled)
    history = []
    best_rmse = float("inf")
    best_epoch = 0
    stale = 0
    memory_usage = {
        "hardware": hardware,
        "after_model_setup": memory_snapshot("after_model_setup"),
    }

    reset_peak_memory_stats()
    training_start = timer_start()
    for epoch in range(1, args.epochs + 1):
        epoch_start = timer_start()
        losses = train_one_epoch(
            args,
            model,
            loaders["train"],
            optimizer,
            scaler,
            device,
            amp_enabled,
            epoch,
        )
        train_epoch_time = timer_elapsed(epoch_start)
        scheduler.step()
        valid_start = timer_start()
        valid_metrics, _ = evaluate(model, loaders["valid"], device, amp_enabled)
        valid_time = timer_elapsed(valid_start)
        selected_metric = selection_metric_name(args)
        selection = valid_metrics.get(selected_metric, float("nan"))
        if not np.isfinite(selection):
            raise FloatingPointError(
                "Validation selection metric {} is non-finite; refusing to select a "
                "checkpoint from the scheduled training objective.".format(selected_metric)
            )
        history.append(
            {
                "epoch": epoch,
                "train": losses,
                "valid": valid_metrics,
                "train_epoch_time_sec": train_epoch_time,
                "valid_inference_time_sec": valid_time,
                "lr": float(optimizer.param_groups[0]["lr"]),
            }
        )
        log_message(
            (
                "Epoch {}/{} | total {:.6f} estimate {:.6f} obs-beta-nll {:.6f} "
                "dyn-beta-nll {:.6f} gate {:.6f} gate-weight {:.5f} | valid {} {:.6f}"
            ).format(
                epoch,
                args.epochs,
                losses["total"],
                losses["estimation"],
                losses["observation"],
                losses["dynamics"],
                losses["gate"],
                losses["effective_lambda_gate"],
                selected_metric,
                valid_metrics.get(selected_metric, float("nan")),
            ),
            log_path,
        )
        if selection < best_rmse:
            best_rmse = float(selection)
            best_epoch = epoch
            stale = 0
            torch.save(
                {
                    "epoch": epoch,
                    "size": args.size,
                    "variant": args.variant,
                    "objective_name": OBJECTIVE_NAME,
                    "objective_schema_version": OBJECTIVE_SCHEMA_VERSION,
                    "model_state_dict": unwrap_model(model).state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "valid_metrics": valid_metrics,
                    "config": config,
                },
                run_dir / "model_best.pth",
            )
        else:
            stale += 1
        if stale >= args.early_stop:
            log_message("Early stopping at epoch {}".format(epoch), log_path)
            break

    training_time_sec = timer_elapsed(training_start)
    memory_usage["training"] = memory_snapshot("training")
    try:
        checkpoint = torch.load(run_dir / "model_best.pth", map_location=device, weights_only=False)
    except TypeError:  # pragma: no cover - older torch
        checkpoint = torch.load(run_dir / "model_best.pth", map_location=device)
    unwrap_model(model).load_state_dict(checkpoint["model_state_dict"])

    reset_peak_memory_stats()
    valid_start = timer_start()
    valid_raw_metrics, valid_rows = evaluate(model, loaders["valid"], device, amp_enabled)
    valid_time = timer_elapsed(valid_start)
    memory_usage["final_valid_inference"] = memory_snapshot("final_valid_inference")
    variance_scales = fit_variance_scales(valid_rows)
    valid_task_metrics = compute_task_metrics(valid_rows, variance_scales=variance_scales)
    valid_metrics = valid_task_metrics[PRIMARY_TASK]

    reset_peak_memory_stats()
    test_start = timer_start()
    _, test_rows = evaluate(model, loaders["test"], device, amp_enabled)
    test_time = timer_elapsed(test_start)
    memory_usage["test_inference"] = memory_snapshot("test_inference")
    test_task_metrics = compute_task_metrics(test_rows, variance_scales=variance_scales)
    test_metrics = test_task_metrics[PRIMARY_TASK]
    per_domain_metrics = {
        task: metrics_by_domain(
            test_rows,
            variance_scale=variance_scales[task],
            task=task,
        )
        for task in TASK_SPECS
    }
    bootstrap = {
        "by_task": {
            task: {
                "overall": bootstrap_by_battery(
                    test_rows,
                    resamples=args.bootstrap_samples,
                    seed=args.seed,
                    task=task,
                ),
                "by_domain": bootstrap_by_domain(
                    test_rows,
                    resamples=args.bootstrap_samples,
                    seed=args.seed,
                    task=task,
                ),
            }
            for task in TASK_SPECS
        }
    }
    bootstrap["overall"] = bootstrap["by_task"][PRIMARY_TASK]["overall"]
    bootstrap["by_domain"] = bootstrap["by_task"][PRIMARY_TASK]["by_domain"]
    (run_dir / "bootstrap_confidence_intervals.json").write_text(
        json.dumps(bootstrap, indent=2), encoding="utf-8"
    )

    calibration = {
        "method": "validation maximum-likelihood scalar standard-deviation scaling",
        "variance_scales": variance_scales,
        "fit_split": "source validation",
        "point_predictions_changed": False,
        "valid_primary_metrics_before_calibration": valid_raw_metrics,
        "valid_metrics_after_calibration_by_task": valid_task_metrics,
        "task_definitions": {task: spec["definition"] for task, spec in TASK_SPECS.items()},
    }
    (run_dir / "uncertainty_calibration.json").write_text(
        json.dumps(calibration, indent=2), encoding="utf-8"
    )
    save_prediction_artifacts(test_rows, run_dir, variance_scales)
    save_history_csv(history, run_dir / "training_history.csv")

    sample_batch = next(iter(loaders["valid"] if len(datasets["valid"]) else loaders["test"]))
    complexity = build_complexity_report(
        args, checkpoint["model_state_dict"], sample_batch
    )
    (run_dir / "model_complexity.json").write_text(
        json.dumps(complexity, indent=2), encoding="utf-8"
    )

    valid_runtime = inference_runtime(valid_time, valid_metrics, len(datasets["valid"]))
    test_runtime = inference_runtime(test_time, test_metrics, len(datasets["test"]))
    runtime_report = build_runtime_report(
        data_preparation_time_sec,
        training_time_sec,
        history,
        valid_runtime,
        test_runtime,
    )
    runtime_report["cpu_batch1_latency"] = complexity["cpu_batch1_latency"]
    runtime_summary = comparative_summary(runtime_report, memory_usage)
    runtime_summary.update(
        {
            "trainable_parameters": parameter_count,
            "fp32_model_kib": complexity["fp32_model_kib"],
            "int8_storage_estimate_kib": complexity["int8_storage_estimate_kib"],
            "combined_macs_estimate": complexity["combined_macs_estimate"],
            "cpu_batch1_latency_mean_ms": complexity["cpu_batch1_latency"]["latency_mean_ms"],
        }
    )
    metrics = {
        "integrity_schema_version": INTEGRITY_SCHEMA_VERSION,
        "evaluation_schema_version": EVALUATION_SCHEMA_VERSION,
        "primary_task": PRIMARY_TASK,
        "objective": config["objective"],
        "task_definitions": {task: spec["definition"] for task, spec in TASK_SPECS.items()},
        "best_epoch": int(best_epoch),
        "best_valid_selection_value": float(best_rmse),
        "best_valid_RMSE": float(checkpoint["valid_metrics"].get("RMSE", float("nan"))),
        "best_valid_selection_metric": selection_metric_name(args),
        "parameter_count": int(parameter_count),
        "model_complexity": complexity,
        "valid": valid_metrics,
        "test": test_metrics,
        "valid_by_task": valid_task_metrics,
        "test_by_task": test_task_metrics,
        "test_by_domain": per_domain_metrics[PRIMARY_TASK],
        "test_by_domain_and_task": per_domain_metrics,
        "bootstrap_confidence_intervals": bootstrap,
        "runtime": runtime_report,
        "memory_usage": memory_usage,
        "comparative_summary": runtime_summary,
        "history": history,
    }
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    save_runtime_artifacts(run_dir, runtime_report, memory_usage, runtime_summary)
    log_message(
        "Best epoch: {} | test RMSE: {:.6f} | test MAPE: {:.6f}".format(
            best_epoch, test_metrics["RMSE"], test_metrics["MAPE"]
        ),
        log_path,
    )
    log_message("Artifacts saved to {}".format(run_dir), log_path)
    (run_dir / "run_status.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "integrity_schema_version": INTEGRITY_SCHEMA_VERSION,
                "evaluation_schema_version": EVALUATION_SCHEMA_VERSION,
                "objective_name": OBJECTIVE_NAME,
                "objective_schema_version": OBJECTIVE_SCHEMA_VERSION,
                "run_signature": run_signature(args),
                "best_epoch": int(best_epoch),
                "primary_task": PRIMARY_TASK,
                "primary_test_RMSE": float(test_metrics["RMSE"]),
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    try:
        main()
    except BaseException as exc:
        if ACTIVE_RUN_DIR is not None and ACTIVE_RUN_DIR.exists():
            status = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
            (ACTIVE_RUN_DIR / "run_status.json").write_text(
                json.dumps(
                    {
                        "status": status,
                        "integrity_schema_version": INTEGRITY_SCHEMA_VERSION,
                        "evaluation_schema_version": EVALUATION_SCHEMA_VERSION,
                        "objective_name": OBJECTIVE_NAME,
                        "objective_schema_version": OBJECTIVE_SCHEMA_VERSION,
                        "error_type": type(exc).__name__,
                        "error_message": str(exc),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        raise
