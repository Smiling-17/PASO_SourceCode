import csv
import json
import os
import platform
import time
from pathlib import Path

import torch

try:
    import psutil
except ImportError:  # pragma: no cover - psutil may be absent in minimal envs
    psutil = None


MB = 1024.0 ** 2


def sync_cuda():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def timer_start():
    sync_cuda()
    return time.perf_counter()


def timer_elapsed(start):
    sync_cuda()
    return float(time.perf_counter() - start)


def reset_peak_memory_stats():
    if not torch.cuda.is_available():
        return
    sync_cuda()
    for device_idx in range(torch.cuda.device_count()):
        torch.cuda.reset_peak_memory_stats(device_idx)


def _process_memory_mb():
    if psutil is None:
        return None
    process = psutil.Process(os.getpid())
    memory = process.memory_info()
    return {
        "rss_mb": float(memory.rss / MB),
        "vms_mb": float(memory.vms / MB),
    }


def hardware_snapshot():
    cuda_available = torch.cuda.is_available()
    gpus = []
    if cuda_available:
        for device_idx in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(device_idx)
            gpus.append(
                {
                    "index": int(device_idx),
                    "name": props.name,
                    "total_memory_mb": float(props.total_memory / MB),
                    "major": int(props.major),
                    "minor": int(props.minor),
                    "multi_processor_count": int(props.multi_processor_count),
                }
            )

    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": bool(cuda_available),
        "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "gpu_count": int(torch.cuda.device_count() if cuda_available else 0),
        "gpus": gpus,
    }


def memory_snapshot(stage):
    sync_cuda()
    process_memory = _process_memory_mb()
    cuda_available = torch.cuda.is_available()
    per_device = []

    if cuda_available:
        for device_idx in range(torch.cuda.device_count()):
            per_device.append(
                {
                    "index": int(device_idx),
                    "name": torch.cuda.get_device_name(device_idx),
                    "current_allocated_mb": float(torch.cuda.memory_allocated(device_idx) / MB),
                    "current_reserved_mb": float(torch.cuda.memory_reserved(device_idx) / MB),
                    "peak_allocated_mb": float(torch.cuda.max_memory_allocated(device_idx) / MB),
                    "peak_reserved_mb": float(torch.cuda.max_memory_reserved(device_idx) / MB),
                }
            )

    totals = {
        "current_allocated_mb": float(sum(item["current_allocated_mb"] for item in per_device)),
        "current_reserved_mb": float(sum(item["current_reserved_mb"] for item in per_device)),
        "peak_allocated_mb": float(sum(item["peak_allocated_mb"] for item in per_device)),
        "peak_reserved_mb": float(sum(item["peak_reserved_mb"] for item in per_device)),
        "max_device_peak_allocated_mb": float(
            max([item["peak_allocated_mb"] for item in per_device], default=0.0)
        ),
        "max_device_peak_reserved_mb": float(
            max([item["peak_reserved_mb"] for item in per_device], default=0.0)
        ),
    }

    return {
        "stage": stage,
        "unit": "MB",
        "process": process_memory,
        "cuda_available": bool(cuda_available),
        "per_device": per_device,
        "total": totals,
    }


def _safe_rate(count, elapsed_sec):
    elapsed_sec = float(elapsed_sec)
    if elapsed_sec <= 0:
        return None
    return float(count) / elapsed_sec


def inference_runtime(elapsed_sec, metrics, dataset_pairs):
    unique_cycles = int(metrics.get("count", 0))
    return {
        "time_sec": float(elapsed_sec),
        "time_ms": float(elapsed_sec * 1000.0),
        "dataset_pairs": int(dataset_pairs),
        "unique_cycles": unique_cycles,
        "pairs_per_sec": _safe_rate(dataset_pairs, elapsed_sec),
        "unique_cycles_per_sec": _safe_rate(unique_cycles, elapsed_sec),
    }


def build_runtime_report(
    data_preparation_time_sec,
    training_time_sec,
    history,
    final_valid_runtime,
    test_runtime,
):
    train_epoch_times = [float(item.get("train_epoch_time_sec", 0.0)) for item in history]
    valid_epoch_times = [float(item.get("valid_inference_time_sec", 0.0)) for item in history]
    epochs_completed = len(history)
    pure_training_time_sec = float(sum(train_epoch_times))
    validation_during_training_time_sec = float(sum(valid_epoch_times))
    loop_overhead_time_sec = float(
        max(0.0, training_time_sec - pure_training_time_sec - validation_during_training_time_sec)
    )

    def _mean(values):
        return float(sum(values) / len(values)) if values else 0.0

    return {
        "data_preparation_time_sec": float(data_preparation_time_sec),
        "training_time_sec": float(training_time_sec),
        "training_time_ms": float(training_time_sec * 1000.0),
        "pure_training_time_sec": pure_training_time_sec,
        "pure_training_time_ms": float(pure_training_time_sec * 1000.0),
        "validation_during_training_time_sec": validation_during_training_time_sec,
        "validation_during_training_time_ms": float(validation_during_training_time_sec * 1000.0),
        "loop_overhead_time_sec": loop_overhead_time_sec,
        "epochs_completed": int(epochs_completed),
        "mean_train_epoch_time_sec": _mean(train_epoch_times),
        "mean_valid_inference_time_sec": _mean(valid_epoch_times),
        "final_valid_inference": final_valid_runtime,
        "test_inference": test_runtime,
    }


def comparative_summary(runtime_report, memory_usage):
    training_memory = memory_usage.get("training", {}).get("total", {})
    test_memory = memory_usage.get("test_inference", {}).get("total", {})
    training_process = memory_usage.get("training", {}).get("process") or {}
    test_process = memory_usage.get("test_inference", {}).get("process") or {}
    return {
        "training_time_sec": runtime_report["training_time_sec"],
        "training_time_ms": runtime_report["training_time_ms"],
        "pure_training_time_sec": runtime_report["pure_training_time_sec"],
        "pure_training_time_ms": runtime_report["pure_training_time_ms"],
        "validation_during_training_time_sec": runtime_report[
            "validation_during_training_time_sec"
        ],
        "final_valid_inference_time_sec": runtime_report["final_valid_inference"]["time_sec"],
        "final_valid_inference_time_ms": runtime_report["final_valid_inference"]["time_ms"],
        "test_inference_time_sec": runtime_report["test_inference"]["time_sec"],
        "test_inference_time_ms": runtime_report["test_inference"]["time_ms"],
        "training_peak_allocated_mb_total": training_memory.get("peak_allocated_mb", 0.0),
        "training_peak_reserved_mb_total": training_memory.get("peak_reserved_mb", 0.0),
        "training_peak_allocated_mb_max_device": training_memory.get(
            "max_device_peak_allocated_mb", 0.0
        ),
        "training_peak_reserved_mb_max_device": training_memory.get(
            "max_device_peak_reserved_mb", 0.0
        ),
        "test_peak_allocated_mb_total": test_memory.get("peak_allocated_mb", 0.0),
        "test_peak_reserved_mb_total": test_memory.get("peak_reserved_mb", 0.0),
        "training_process_rss_mb_at_snapshot": training_process.get("rss_mb"),
        "test_process_rss_mb_at_snapshot": test_process.get("rss_mb"),
    }


def save_runtime_artifacts(run_dir, runtime_report, memory_usage, summary):
    run_dir = Path(run_dir)
    payload = {
        "runtime": runtime_report,
        "memory_usage": memory_usage,
        "comparative_summary": summary,
    }
    (run_dir / "runtime_memory.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )

    csv_path = run_dir / "runtime_memory_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "value", "unit", "description"])
        rows = [
            (
                "training_time",
                summary["training_time_sec"],
                "s",
                "Wall-clock time for the training loop, including validation at each epoch.",
            ),
            (
                "training_time",
                summary["training_time_ms"],
                "ms",
                "Same training time converted to milliseconds.",
            ),
            (
                "pure_training_time",
                summary["pure_training_time_sec"],
                "s",
                "Wall-clock time spent in training epochs only, excluding validation calls.",
            ),
            (
                "validation_during_training_time",
                summary["validation_during_training_time_sec"],
                "s",
                "Sum of validation inference time measured during model selection.",
            ),
            (
                "final_valid_inference_time",
                summary["final_valid_inference_time_sec"],
                "s",
                "Wall-clock time for final validation prediction and metric computation.",
            ),
            (
                "test_inference_time",
                summary["test_inference_time_sec"],
                "s",
                "Wall-clock time for final test prediction and metric computation.",
            ),
            (
                "test_inference_time",
                summary["test_inference_time_ms"],
                "ms",
                "Same final test inference time converted to milliseconds.",
            ),
            (
                "training_peak_allocated_memory_total",
                summary["training_peak_allocated_mb_total"],
                "MB",
                "Sum of peak CUDA allocated memory across visible GPUs during training.",
            ),
            (
                "training_peak_reserved_memory_total",
                summary["training_peak_reserved_mb_total"],
                "MB",
                "Sum of peak CUDA reserved memory across visible GPUs during training.",
            ),
            (
                "training_peak_allocated_memory_max_device",
                summary["training_peak_allocated_mb_max_device"],
                "MB",
                "Largest single-GPU peak allocated memory during training.",
            ),
            (
                "training_peak_reserved_memory_max_device",
                summary["training_peak_reserved_mb_max_device"],
                "MB",
                "Largest single-GPU peak reserved memory during training.",
            ),
            (
                "test_peak_allocated_memory_total",
                summary["test_peak_allocated_mb_total"],
                "MB",
                "Sum of peak CUDA allocated memory across visible GPUs during final test.",
            ),
            (
                "test_peak_reserved_memory_total",
                summary["test_peak_reserved_mb_total"],
                "MB",
                "Sum of peak CUDA reserved memory across visible GPUs during final test.",
            ),
            (
                "training_process_rss_at_snapshot",
                summary.get("training_process_rss_mb_at_snapshot"),
                "MB",
                "Host-process resident memory measured immediately after training; not a peak RSS.",
            ),
            (
                "test_process_rss_at_snapshot",
                summary.get("test_process_rss_mb_at_snapshot"),
                "MB",
                "Host-process resident memory measured immediately after test inference; not a peak RSS.",
            ),
        ]
        optional_rows = (
            ("trainable_parameters", "count", "Number of trainable model parameters."),
            ("fp32_model_kib", "KiB", "Serialized tensor storage estimate in FP32."),
            ("int8_storage_estimate_kib", "KiB", "Int8 parameter-storage estimate; not an accuracy benchmark."),
            ("combined_macs_estimate", "MAC", "Counted module MACs plus the analytical monotone-warp estimate for batch 1."),
            ("cpu_batch1_latency_mean_ms", "ms", "Mean CPU latency with batch size 1 and one PyTorch thread."),
        )
        for key, unit, description in optional_rows:
            if key in summary:
                rows.append((key, summary[key], unit, description))
        writer.writerows(rows)
