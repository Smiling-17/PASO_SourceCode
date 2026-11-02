import argparse
import json
import math
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch

try:
    from utils.data_integrity import build_source_provenance, validate_cache_provenance
except ImportError:  # pragma: no cover - package-style imports
    from .data_integrity import build_source_provenance, validate_cache_provenance


NOMINAL_CAPACITY_MAH = 1100.0
VOLTAGE_LOW = 3.4
VOLTAGE_HIGH = 3.6
CURRENT_LOW_MA = 100.0
CURRENT_HIGH_MA = 500.0


def _is_charge_status(series):
    status = series.astype(str).str.lower()
    return status.str.contains("charge") & ~status.str.contains("discharge")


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


def _segment_features(df, value_col, capacity_col="Capacity (mAh)", time_col="Time (s)"):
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


def extract_cycle_features(cycle_df, curve_len=100):
    charge_df = cycle_df.loc[_is_charge_status(cycle_df["Status"])].copy()
    if charge_df.empty:
        return None

    charge_df = charge_df.sort_values("Time (s)").reset_index(drop=True)
    voltage_window = charge_df[
        (charge_df["Voltage (V)"] >= VOLTAGE_LOW)
        & (charge_df["Voltage (V)"] <= VOLTAGE_HIGH)
    ].copy()
    if len(voltage_window) < 5:
        return None

    current_abs = charge_df["Current (mA)"].abs()
    current_window = charge_df[
        (current_abs >= CURRENT_LOW_MA) & (current_abs <= CURRENT_HIGH_MA)
    ].copy()
    if len(current_window) < 5:
        current_window = voltage_window

    voltage_features = _segment_features(voltage_window, "Voltage (V)")
    current_features = _segment_features(current_window, "Current (mA)")
    stats16 = np.asarray(voltage_features + current_features, dtype=np.float32)

    voltage_curve = _interp_curve(voltage_window["Voltage (V)"].values, curve_len)
    capacity_curve = _interp_curve(voltage_window["Capacity (mAh)"].values / 1000.0, curve_len)
    if voltage_curve is None or capacity_curve is None:
        return None

    return {
        "stats16": stats16,
        "voltage_curve": voltage_curve,
        "capacity_curve": capacity_curve,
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


def process_battery_file(path, curve_len=100):
    with Path(path).open("rb") as f:
        payload = pickle.load(f)

    if len(payload) != 1:
        raise ValueError("Expected one battery per HUST PKL file: {}".format(path))

    battery_id = next(iter(payload.keys()))
    battery = payload[battery_id]
    data = battery["data"]
    dq = battery["dq"]
    rul = battery.get("rul", {})

    cycle_features = {}
    for cycle in sorted(data.keys()):
        extracted = extract_cycle_features(data[cycle], curve_len=curve_len)
        if extracted is not None and cycle in dq:
            cycle_features[int(cycle)] = extracted

    reference = _resolve_reference(cycle_features, preferred_cycle=10)
    if reference is None:
        return None

    cycles = []
    stats = []
    curves = []
    soh = []
    dq_values = []
    rul_values = []
    rows_voltage = []
    rows_current = []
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

        cycle_index = float(cycle)
        stats17 = np.concatenate([item["stats16"], np.asarray([cycle_index], dtype=np.float32)])

        cycles.append(int(cycle))
        stats.append(stats17)
        curves.append(curve)
        dq_float = float(dq[cycle])
        dq_values.append(dq_float)
        soh.append(dq_float / NOMINAL_CAPACITY_MAH)
        rul_values.append(float(rul[cycle]) if cycle in rul else math.nan)
        rows_voltage.append(item["rows_voltage_window"])
        rows_current.append(item["rows_current_window"])

    return {
        "battery_id": battery_id,
        "cycles": torch.tensor(cycles, dtype=torch.long),
        "stats": torch.tensor(np.asarray(stats, dtype=np.float32), dtype=torch.float32),
        "curves": torch.tensor(np.asarray(curves, dtype=np.float32), dtype=torch.float32),
        "soh": torch.tensor(np.asarray(soh, dtype=np.float32).reshape(-1, 1), dtype=torch.float32),
        "dq": torch.tensor(np.asarray(dq_values, dtype=np.float32).reshape(-1, 1), dtype=torch.float32),
        "rul": torch.tensor(np.asarray(rul_values, dtype=np.float32).reshape(-1, 1), dtype=torch.float32),
        "rows_voltage_window": torch.tensor(rows_voltage, dtype=torch.long),
        "rows_current_window": torch.tensor(rows_current, dtype=torch.long),
    }


def _battery_id_from_raw_csv_path(path):
    stem = Path(path).stem
    if stem.endswith("_raw_points"):
        return stem[: -len("_raw_points")]
    return stem


def _discover_hust_csv_files(raw_root):
    raw_root = Path(raw_root)
    if (raw_root / "raw_points").is_dir():
        raw_dir = raw_root / "raw_points"
        labels_dir = raw_root / "labels"
    elif raw_root.name == "raw_points":
        raw_dir = raw_root
        labels_dir = raw_root.parent / "labels"
    else:
        raw_dir = raw_root
        labels_dir = raw_root.parent / "labels"

    files = sorted(raw_dir.glob("*_raw_points.csv"))
    if not files:
        files = sorted(raw_root.rglob("*_raw_points.csv"))
    return files, labels_dir


def _read_hust_labels(labels_path):
    labels_path = Path(labels_path)
    if not labels_path.exists():
        raise FileNotFoundError("Missing HUST labels CSV: {}".format(labels_path))
    labels_df = pd.read_csv(labels_path)
    required = {"cycle_index", "dq_mAh"}
    missing = sorted(required - set(labels_df.columns))
    if missing:
        raise ValueError("{} missing label columns: {}".format(labels_path, missing))

    dq = {}
    rul = {}
    for _, row in labels_df.iterrows():
        cycle = int(row["cycle_index"])
        dq_value = row["dq_mAh"]
        if pd.notna(dq_value):
            dq[cycle] = float(dq_value)
        if "rul" in labels_df.columns and pd.notna(row["rul"]):
            rul[cycle] = float(row["rul"])
    return dq, rul


def process_battery_csv_file(raw_csv_path, labels_csv_path=None, curve_len=100):
    raw_csv_path = Path(raw_csv_path)
    battery_id = _battery_id_from_raw_csv_path(raw_csv_path)
    if labels_csv_path is None:
        labels_csv_path = raw_csv_path.parent.parent / "labels" / "{}_labels.csv".format(battery_id)

    raw_df = pd.read_csv(raw_csv_path)
    required = {
        "battery_id",
        "cycle_index",
        "Status",
        "Current (mA)",
        "Voltage (V)",
        "Capacity (mAh)",
        "Time (s)",
    }
    missing = sorted(required - set(raw_df.columns))
    if missing:
        raise ValueError("{} missing raw columns: {}".format(raw_csv_path, missing))
    if not raw_df.empty:
        battery_id = str(raw_df["battery_id"].iloc[0])

    dq, rul = _read_hust_labels(labels_csv_path)

    cycle_features = {}
    for cycle, cycle_df in raw_df.groupby("cycle_index", sort=True):
        cycle_int = int(cycle)
        if cycle_int not in dq:
            continue
        extracted = extract_cycle_features(cycle_df, curve_len=curve_len)
        if extracted is not None:
            cycle_features[cycle_int] = extracted

    reference = _resolve_reference(cycle_features, preferred_cycle=10)
    if reference is None:
        return None

    cycles = []
    stats = []
    curves = []
    soh = []
    dq_values = []
    rul_values = []
    rows_voltage = []
    rows_current = []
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

        cycle_index = float(cycle)
        stats17 = np.concatenate([item["stats16"], np.asarray([cycle_index], dtype=np.float32)])

        cycles.append(int(cycle))
        stats.append(stats17)
        curves.append(curve)
        dq_float = float(dq[cycle])
        dq_values.append(dq_float)
        soh.append(dq_float / NOMINAL_CAPACITY_MAH)
        rul_values.append(float(rul[cycle]) if cycle in rul else math.nan)
        rows_voltage.append(item["rows_voltage_window"])
        rows_current.append(item["rows_current_window"])

    return {
        "battery_id": battery_id,
        "cycles": torch.tensor(cycles, dtype=torch.long),
        "stats": torch.tensor(np.asarray(stats, dtype=np.float32), dtype=torch.float32),
        "curves": torch.tensor(np.asarray(curves, dtype=np.float32), dtype=torch.float32),
        "soh": torch.tensor(np.asarray(soh, dtype=np.float32).reshape(-1, 1), dtype=torch.float32),
        "dq": torch.tensor(np.asarray(dq_values, dtype=np.float32).reshape(-1, 1), dtype=torch.float32),
        "rul": torch.tensor(np.asarray(rul_values, dtype=np.float32).reshape(-1, 1), dtype=torch.float32),
        "rows_voltage_window": torch.tensor(rows_voltage, dtype=torch.long),
        "rows_current_window": torch.tensor(rows_current, dtype=torch.long),
    }


def build_hust_cache(
    raw_root,
    cache_path,
    curve_len=100,
    rebuild=False,
    max_batteries=None,
    input_format="pkl",
    cache_hash_mode="metadata",
):
    raw_root = Path(raw_root)
    cache_path = Path(cache_path)
    input_format = str(input_format).lower()
    if input_format in ("pkl", "pickle", "raw_pkl"):
        files = sorted(raw_root.glob("*.pkl"))
        labels_dir = None
        processor = process_battery_file
        missing_message = "No HUST PKL files found under {}".format(raw_root)
        source_format = "pkl"
    elif input_format in ("csv", "hust_csv_full", "raw_csv"):
        files, labels_dir = _discover_hust_csv_files(raw_root)
        processor = process_battery_csv_file
        missing_message = "No HUST *_raw_points.csv files found under {}".format(raw_root)
        source_format = "csv"
    else:
        raise ValueError("Unsupported HUST input_format: {}".format(input_format))

    if max_batteries is not None:
        files = files[: int(max_batteries)]
    if not files:
        raise FileNotFoundError(missing_message)

    source_files = list(files)
    if source_format == "csv":
        source_files.extend(
            Path(labels_dir) / "{}_labels.csv".format(_battery_id_from_raw_csv_path(path))
            for path in files
        )
    provenance_root = raw_root.parent if source_format == "csv" and raw_root.name == "raw_points" else raw_root
    provenance = build_source_provenance(
        raw_root=provenance_root,
        source_files=source_files,
        extractor="PASO.no_spline.HUST",
        extractor_version=2,
        parameters={
            "input_format": source_format,
            "curve_len": int(curve_len),
            "max_batteries": max_batteries,
            "voltage_window": [VOLTAGE_LOW, VOLTAGE_HIGH],
            "current_window_mA": [CURRENT_LOW_MA, CURRENT_HIGH_MA],
        },
        hash_mode=cache_hash_mode,
    )
    if cache_path.exists() and not rebuild:
        try:
            cached = torch.load(str(cache_path), map_location="cpu", weights_only=False)
        except TypeError:
            cached = torch.load(str(cache_path), map_location="cpu")
        validate_cache_provenance(cached, provenance, cache_path)
        return cached

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    batteries = {}
    skipped = []
    for idx, path in enumerate(files, start=1):
        if source_format == "csv":
            battery_id = _battery_id_from_raw_csv_path(path)
            labels_path = Path(labels_dir) / "{}_labels.csv".format(battery_id)
            result = processor(path, labels_path, curve_len=curve_len)
        else:
            result = processor(path, curve_len=curve_len)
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
            "input_format": source_format,
            "curve_len": int(curve_len),
            "nominal_capacity_mAh": NOMINAL_CAPACITY_MAH,
            "voltage_window": [VOLTAGE_LOW, VOLTAGE_HIGH],
            "current_window_mA": [CURRENT_LOW_MA, CURRENT_HIGH_MA],
            "max_batteries": max_batteries,
        },
        "batteries": batteries,
        "skipped_files": skipped,
        "cache_provenance": provenance,
    }
    torch.save(payload, str(cache_path))

    metadata_path = cache_path.with_suffix(".json")
    metadata = {
        "config": payload["config"],
        "num_batteries": len(batteries),
        "num_cycles": int(sum(len(v["cycles"]) for v in batteries.values())),
        "skipped_files": skipped,
        "cache_provenance": provenance,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return payload


def default_cache_path(cache_dir, curve_len=100, max_batteries=None, input_format="pkl"):
    cache_dir = Path(cache_dir)
    suffix = ""
    if max_batteries is not None:
        suffix = "_debug{}".format(int(max_batteries))
    input_format = str(input_format).lower()
    source_suffix = ""
    if input_format in ("csv", "hust_csv_full", "raw_csv"):
        source_suffix = "_csv"
    return cache_dir / "hust_curve_cache_wang{}_L{}{}.pt".format(
        source_suffix, curve_len, suffix
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_root", type=str, default="Dataset/HUST")
    parser.add_argument("--cache_dir", type=str, default="PASO_no_spline/cache")
    parser.add_argument("--curve_len", type=int, default=100)
    parser.add_argument("--input_format", type=str, default="pkl", choices=["pkl", "csv"])
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--cache_hash_mode", choices=["metadata", "sha256"], default="metadata")
    parser.add_argument("--max_batteries", type=int, default=None)
    args = parser.parse_args()

    cache_path = default_cache_path(
        args.cache_dir, args.curve_len, args.max_batteries, input_format=args.input_format
    )
    payload = build_hust_cache(
        raw_root=args.raw_root,
        cache_path=cache_path,
        curve_len=args.curve_len,
        rebuild=args.rebuild,
        max_batteries=args.max_batteries,
        input_format=args.input_format,
        cache_hash_mode=args.cache_hash_mode,
    )
    print("saved cache:", cache_path)
    print("batteries:", len(payload["batteries"]))


if __name__ == "__main__":
    main()
