import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch

try:
    from utils.data_integrity import (
        LABEL_POLICY,
        aggregate_cohort_audit,
        build_source_provenance,
        classify_soh_label,
        new_label_audit,
        validate_cache_provenance,
    )
except ImportError:  # pragma: no cover - package-style imports
    from .data_integrity import (
        LABEL_POLICY,
        aggregate_cohort_audit,
        build_source_provenance,
        classify_soh_label,
        new_label_audit,
        validate_cache_provenance,
    )


TJU_BATCH_DIRS = [
    "Dataset_1_NCA_battery",
    "Dataset_2_NCM_battery",
    "Dataset_3_NCM_NCA_battery",
]
TJU_NOMINAL_CAPACITY_AH = {
    0: 3.5,
    1: 3.5,
    2: 2.5,
}
VOLTAGE_LOW = 3.4
VOLTAGE_HIGH = 3.6
CURRENT_LOW_MA = 100.0
CURRENT_HIGH_MA = 500.0
MIN_CHARGE_CURRENT_MA = 10.0
MIN_VALID_SOH = 0.5
MAX_VALID_SOH = 1.2
REFERENCE_CYCLE = 10
EXTRACTOR_VERSION = 3


def _safe_array(values):
    arr = np.asarray(values, dtype=np.float32)
    arr = arr[np.isfinite(arr)]
    return arr


def _safe_std(arr):
    if arr.size <= 1:
        return 0.0
    return float(np.std(arr, ddof=0))


def _safe_skew(arr):
    if arr.size <= 2:
        return 0.0
    std = np.std(arr, ddof=0)
    if std < 1e-12:
        return 0.0
    z = (arr - np.mean(arr)) / std
    return float(np.mean(z ** 3))


def _safe_kurtosis(arr):
    if arr.size <= 3:
        return 0.0
    std = np.std(arr, ddof=0)
    if std < 1e-12:
        return 0.0
    z = (arr - np.mean(arr)) / std
    return float(np.mean(z ** 4) - 3.0)


def _safe_slope(arr):
    if arr.size <= 1:
        return 0.0
    x = np.arange(arr.size, dtype=np.float32)
    try:
        return float(np.polyfit(x, arr.astype(np.float32), 1)[0])
    except Exception:
        return 0.0


def _safe_entropy(arr, bins=20):
    if arr.size <= 1:
        return 0.0
    hist, _ = np.histogram(arr, bins=bins)
    total = hist.sum()
    if total <= 0:
        return 0.0
    p = hist.astype(np.float64) / float(total)
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def _segment_features(df, value_col, capacity_col="Q charge/mA.h", time_col="time/s"):
    values = _safe_array(df[value_col].values)
    capacity = _safe_array(df[capacity_col].values)
    time = _safe_array(df[time_col].values)

    if values.size == 0:
        return [0.0] * 8

    charge_amount_ah = 0.0
    if capacity.size > 0:
        charge_amount_ah = float((np.nanmax(capacity) - np.nanmin(capacity)) / 1000.0)

    charge_time_s = 0.0
    if time.size > 0:
        charge_time_s = float(np.nanmax(time) - np.nanmin(time))

    return [
        float(np.mean(values)),
        _safe_std(values),
        _safe_kurtosis(values),
        _safe_skew(values),
        charge_amount_ah,
        charge_time_s,
        _safe_slope(values),
        _safe_entropy(values),
    ]


def _interp_curve(values, length):
    arr = np.asarray(values, dtype=np.float32)
    mask = np.isfinite(arr)
    arr = arr[mask]
    if arr.size == 0:
        return None
    if arr.size == 1:
        return np.full(length, float(arr[0]), dtype=np.float32)
    src = np.linspace(0.0, 1.0, arr.size, dtype=np.float32)
    dst = np.linspace(0.0, 1.0, length, dtype=np.float32)
    return np.interp(dst, src, arr).astype(np.float32)


def infer_tju_batch_index(path):
    path = Path(path)
    parts = set(path.parts)
    for idx, dirname in enumerate(TJU_BATCH_DIRS):
        if dirname in parts:
            return idx
    raise ValueError("Could not infer TJU batch index from path: {}".format(path))


def _split_tju_stem(stem):
    match = re.search(r"(?:#|-)(\d+)$", str(stem))
    battery_number = int(match.group(1)) if match else 0
    prefix = re.sub(r"(?:#|-)\d+$", "", str(stem))
    return prefix, battery_number


def tju_battery_sort_key(path):
    path = Path(path)
    prefix, battery_number = _split_tju_stem(path.stem)
    return (path.parent.name, prefix, battery_number, path.name)


def extract_cycle_features(cycle_df, curve_len=100):
    charge_df = cycle_df.loc[cycle_df["<I>/mA"] > MIN_CHARGE_CURRENT_MA].copy()
    if charge_df.empty:
        return None

    charge_df = charge_df.sort_values("time/s").reset_index(drop=True)
    voltage_window = charge_df[
        (charge_df["Ecell/V"] >= VOLTAGE_LOW)
        & (charge_df["Ecell/V"] <= VOLTAGE_HIGH)
    ].copy()
    if len(voltage_window) < 5:
        return None

    current_abs = charge_df["<I>/mA"].abs()
    current_window = charge_df[
        (current_abs >= CURRENT_LOW_MA) & (current_abs <= CURRENT_HIGH_MA)
    ].copy()
    if len(current_window) < 5:
        current_window = voltage_window

    voltage_features = _segment_features(voltage_window, "Ecell/V")
    current_features = _segment_features(current_window, "<I>/mA")
    stats16 = np.asarray(voltage_features + current_features, dtype=np.float32)

    voltage_curve = _interp_curve(voltage_window["Ecell/V"].values, curve_len)
    capacity_curve = _interp_curve(voltage_window["Q charge/mA.h"].values / 1000.0, curve_len)
    if voltage_curve is None or capacity_curve is None:
        return None

    # The discharge-capacity label never decides input eligibility; an invalid
    # label is masked downstream (classify_soh_label), the curve is kept.
    capacity_ah = float(cycle_df["Q discharge/mA.h"].max() / 1000.0)
    if not np.isfinite(capacity_ah) or capacity_ah <= 0:
        capacity_ah = float("nan")

    return {
        "stats16": stats16,
        "voltage_curve": voltage_curve,
        "capacity_curve": capacity_curve,
        "capacity_ah": capacity_ah,
        "rows_voltage_window": int(len(voltage_window)),
        "rows_current_window": int(len(current_window)),
    }


def _resolve_reference(cycle_features, preferred_cycle=10):
    if preferred_cycle in cycle_features:
        return cycle_features[preferred_cycle]
    if not cycle_features:
        return None
    closest = min(cycle_features.keys(), key=lambda c: abs(c - preferred_cycle))
    return cycle_features[closest]


def process_tju_file(path, curve_len=100):
    path = Path(path)
    batch_index = infer_tju_batch_index(path)
    nominal_capacity_ah = TJU_NOMINAL_CAPACITY_AH[batch_index]
    battery_id = "{}__{}".format(TJU_BATCH_DIRS[batch_index], path.stem)
    df = pd.read_csv(path)

    cycle_features = {}
    for cycle, cycle_df in df.groupby("cycle number", sort=True):
        if not np.isfinite(cycle):
            continue
        cycle_int = int(cycle)
        extracted = extract_cycle_features(cycle_df, curve_len=curve_len)
        if extracted is not None:
            cycle_features[cycle_int] = extracted

    if not cycle_features:
        return None
    reference_cycle = (
        int(REFERENCE_CYCLE)
        if REFERENCE_CYCLE in cycle_features
        else int(min(cycle_features.keys(), key=lambda c: (abs(c - REFERENCE_CYCLE), c)))
    )
    reference = cycle_features[reference_cycle]

    cycles = []
    stats = []
    curves = []
    soh = []
    label_valid = []
    capacity_ah_values = []
    rows_voltage = []
    rows_current = []
    cohort_audit = new_label_audit(
        cycles_in_source=int(df["cycle number"].nunique()),
        cycles_with_extractable_window=int(len(cycle_features)),
    )
    ref_v = reference["voltage_curve"]
    ref_q = reference["capacity_curve"]

    for cycle in sorted(cycle_features.keys()):
        item = cycle_features[cycle]
        curve = np.stack(
            [
                item["voltage_curve"],
                item["capacity_curve"],
                item["voltage_curve"] - ref_v,
                item["capacity_curve"] - ref_q,
            ],
            axis=0,
        ).astype(np.float32)
        stats17 = np.concatenate([item["stats16"], np.asarray([float(cycle)], dtype=np.float32)])
        capacity_ah = float(item["capacity_ah"])
        soh_value, is_valid, audit_key = classify_soh_label(
            capacity_ah, nominal_capacity_ah, MIN_VALID_SOH, MAX_VALID_SOH
        )
        cohort_audit[audit_key] += 1
        cohort_audit["kept_input_cycles"] += 1

        cycles.append(int(cycle))
        stats.append(stats17)
        curves.append(curve)
        capacity_ah_values.append(capacity_ah)
        soh.append(soh_value)
        label_valid.append(bool(is_valid))
        rows_voltage.append(item["rows_voltage_window"])
        rows_current.append(item["rows_current_window"])

    if not cycles:
        return None

    return {
        "battery_id": battery_id,
        "source_file": str(path),
        "batch_index": int(batch_index),
        "nominal_capacity_ah": float(nominal_capacity_ah),
        "reference_cycle": int(reference_cycle),
        "label_valid": torch.tensor(label_valid, dtype=torch.bool),
        "cycles": torch.tensor(cycles, dtype=torch.long),
        "stats": torch.tensor(np.asarray(stats, dtype=np.float32), dtype=torch.float32),
        "curves": torch.tensor(np.asarray(curves, dtype=np.float32), dtype=torch.float32),
        "soh": torch.tensor(np.asarray(soh, dtype=np.float32).reshape(-1, 1), dtype=torch.float32),
        "capacity_ah": torch.tensor(np.asarray(capacity_ah_values, dtype=np.float32).reshape(-1, 1), dtype=torch.float32),
        "rows_voltage_window": torch.tensor(rows_voltage, dtype=torch.long),
        "rows_current_window": torch.tensor(rows_current, dtype=torch.long),
        "cohort_filter_audit": cohort_audit,
    }


def _safe_torch_load(path):
    try:
        return torch.load(str(path), map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(str(path), map_location="cpu")


def build_tju_cache(
    raw_root,
    cache_path,
    batch_index=0,
    curve_len=100,
    rebuild=False,
    max_batteries=None,
    cache_hash_mode="metadata",
):
    raw_root = Path(raw_root)
    cache_path = Path(cache_path)
    batch_dir = raw_root / TJU_BATCH_DIRS[int(batch_index)]
    files = sorted(batch_dir.glob("*.csv"), key=tju_battery_sort_key)
    if max_batteries is not None:
        files = files[: int(max_batteries)]
    if not files:
        raise FileNotFoundError("No TJU CSV files found under {}".format(batch_dir))

    provenance = build_source_provenance(
        raw_root=raw_root,
        source_files=files,
        extractor="PASO.no_spline.TJU",
        extractor_version=EXTRACTOR_VERSION,
        parameters={
            "batch_index": int(batch_index),
            "curve_len": int(curve_len),
            "max_batteries": max_batteries,
            "valid_soh_range": [MIN_VALID_SOH, MAX_VALID_SOH],
            "label_policy": "mask",
            "reference_cycle": REFERENCE_CYCLE,
            "voltage_window": [VOLTAGE_LOW, VOLTAGE_HIGH],
            "current_window_mA": [CURRENT_LOW_MA, CURRENT_HIGH_MA],
        },
        hash_mode=cache_hash_mode,
    )
    if cache_path.exists() and not rebuild:
        cached = _safe_torch_load(cache_path)
        validate_cache_provenance(cached, provenance, cache_path)
        return cached

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    batteries = {}
    skipped = []
    for idx, path in enumerate(files, start=1):
        result = process_tju_file(path, curve_len=curve_len)
        if result is None:
            skipped.append(path.name)
            continue
        batteries[result["battery_id"]] = {
            k: v for k, v in result.items() if k != "battery_id"
        }
        print("[{}/{}] processed {} cycles={}".format(idx, len(files), path.name, len(result["cycles"])))

    payload = {
        "config": {
            "raw_root": str(raw_root),
            "batch_index": int(batch_index),
            "batch_dir": TJU_BATCH_DIRS[int(batch_index)],
            "curve_len": int(curve_len),
            "nominal_capacity_ah": TJU_NOMINAL_CAPACITY_AH[int(batch_index)],
            "valid_soh_range": [MIN_VALID_SOH, MAX_VALID_SOH],
            "voltage_window": [VOLTAGE_LOW, VOLTAGE_HIGH],
            "current_window_mA": [CURRENT_LOW_MA, CURRENT_HIGH_MA],
            "max_batteries": max_batteries,
            "label_policy": LABEL_POLICY,
        },
        "batteries": batteries,
        "skipped_files": skipped,
        "cache_provenance": provenance,
        "cohort_filter_audit": aggregate_cohort_audit(batteries),
    }
    torch.save(payload, str(cache_path))

    metadata_path = cache_path.with_suffix(".json")
    metadata = {
        "config": payload["config"],
        "num_batteries": len(batteries),
        "num_cycles": int(sum(len(v["cycles"]) for v in batteries.values())),
        "skipped_files": skipped,
        "cache_provenance": provenance,
        "cohort_filter_audit": payload["cohort_filter_audit"],
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return payload


def default_cache_path(cache_dir, batch_index=0, curve_len=100, max_batteries=None):
    cache_dir = Path(cache_dir)
    suffix = ""
    if max_batteries is not None:
        suffix = "_debug{}".format(int(max_batteries))
    return cache_dir / "tju_curve_cache_v{}_batch{}_L{}{}.pt".format(
        EXTRACTOR_VERSION, int(batch_index), int(curve_len), suffix
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_root", type=str, default="Dataset/TJU")
    parser.add_argument("--cache_dir", type=str, default="PASO_no_spline/cache")
    parser.add_argument("--batch_index", type=int, default=0, choices=[0, 1, 2])
    parser.add_argument("--curve_len", type=int, default=100)
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--cache_hash_mode", choices=["metadata", "sha256"], default="metadata")
    parser.add_argument("--max_batteries", type=int, default=None)
    args = parser.parse_args()

    cache_path = default_cache_path(args.cache_dir, args.batch_index, args.curve_len, args.max_batteries)
    payload = build_tju_cache(
        raw_root=args.raw_root,
        cache_path=cache_path,
        batch_index=args.batch_index,
        curve_len=args.curve_len,
        rebuild=args.rebuild,
        max_batteries=args.max_batteries,
        cache_hash_mode=args.cache_hash_mode,
    )
    print("saved cache:", cache_path)
    print("batteries:", len(payload["batteries"]))


if __name__ == "__main__":
    main()
