import argparse
import gc
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io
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


XJTU_BATCH_DIRS = [
    "Batch-1",
    "Batch-2",
    "Batch-3",
    "Batch-4",
    "Batch-5",
    "Batch-6",
]
XJTU_BATCH_NAMES = ["2C", "3C", "R2.5", "R3", "RW", "satellite"]
XJTU_BATCH_PROTOCOLS = {
    0: "2C charge and 1C discharge, full depth",
    1: "3C charge and 1C discharge, full depth",
    2: "2C charge and variable discharge to 2.5 V",
    3: "2C charge and variable discharge to 3.0 V plus capacity tests",
    4: "Random-walk discharge plus periodic capacity tests",
    5: "GEO-satellite simulated discharge plus periodic capacity tests",
}

NOMINAL_CAPACITY_AH = 2.0
VOLTAGE_LOW = 4.0
VOLTAGE_HIGH = 4.2
CURRENT_LOW_A = 0.1
CURRENT_HIGH_A = 0.5
MIN_CHARGE_CURRENT_A = 0.01
MIN_VALID_SOH = 0.5
MAX_VALID_SOH = 1.2
REFERENCE_CYCLE = 10
EXTRACTOR_VERSION = 3
RAW_CSV_CHUNKSIZE = 300_000
RAW_CSV_USECOLS = [
    "cycle_index",
    "relative_time_min",
    "voltage_V",
    "current_A",
    "capacity_Ah",
    "description",
]


def _safe_array(values):
    arr = np.asarray(values, dtype=np.float32).reshape(-1)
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


def _segment_features(values, capacity_ah, time_s):
    values = _safe_array(values)
    capacity_ah = _safe_array(capacity_ah)
    time_s = _safe_array(time_s)
    if values.size == 0:
        return [0.0] * 8

    charge_amount_ah = 0.0
    if capacity_ah.size > 0:
        charge_amount_ah = float(np.nanmax(capacity_ah) - np.nanmin(capacity_ah))

    charge_time_s = 0.0
    if time_s.size > 0:
        charge_time_s = float(np.nanmax(time_s) - np.nanmin(time_s))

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
    arr = np.asarray(values, dtype=np.float32).reshape(-1)
    mask = np.isfinite(arr)
    arr = arr[mask]
    if arr.size == 0:
        return None
    if arr.size == 1:
        return np.full(length, float(arr[0]), dtype=np.float32)
    src = np.linspace(0.0, 1.0, arr.size, dtype=np.float32)
    dst = np.linspace(0.0, 1.0, length, dtype=np.float32)
    return np.interp(dst, src, arr).astype(np.float32)


def _as_float_vector(obj, name):
    values = getattr(obj, name, [])
    return np.asarray(values, dtype=np.float32).reshape(-1)


def _description(cycle):
    return str(getattr(cycle, "description", ""))


def infer_xjtu_batch_index(path):
    path = Path(path)
    for idx, dirname in enumerate(XJTU_BATCH_DIRS):
        if dirname in path.parts:
            return idx
    raise ValueError("Could not infer XJTU batch index from path: {}".format(path))


def xjtu_battery_number(path_or_id):
    text = Path(str(path_or_id)).stem
    match = re.search(r"battery-(\d+)$", text)
    if match:
        return int(match.group(1))
    match = re.search(r"(\d+)$", str(path_or_id))
    return int(match.group(1)) if match else 0


def xjtu_battery_sort_key(path):
    path = Path(path)
    return (infer_xjtu_batch_index(path), xjtu_battery_number(path), path.name)


def is_capacity_label_cycle(batch_index, description):
    if int(batch_index) in (0, 1, 2):
        return True
    return "test capacity" in str(description).lower()


def extract_cycle_features_from_vectors(
    voltage,
    current,
    capacity,
    time_min,
    discharge_capacity_ah,
    curve_len=100,
):
    voltage = np.asarray(voltage, dtype=np.float32).reshape(-1)
    current = np.asarray(current, dtype=np.float32).reshape(-1)
    capacity = np.asarray(capacity, dtype=np.float32).reshape(-1)
    time_min = np.asarray(time_min, dtype=np.float32).reshape(-1)
    n = min(len(voltage), len(current), len(capacity), len(time_min))
    if n < 5:
        return None
    voltage = voltage[:n]
    current = current[:n]
    capacity = capacity[:n]
    time_s = time_min[:n] * 60.0

    order = np.argsort(time_s)
    voltage = voltage[order]
    current = current[order]
    capacity = capacity[order]
    time_s = time_s[order]

    charge_mask = current > MIN_CHARGE_CURRENT_A
    voltage_mask = charge_mask & (voltage >= VOLTAGE_LOW) & (voltage <= VOLTAGE_HIGH)
    if int(np.sum(voltage_mask)) < 5:
        return None

    current_abs = np.abs(current)
    current_mask = charge_mask & (current_abs >= CURRENT_LOW_A) & (current_abs <= CURRENT_HIGH_A)
    if int(np.sum(current_mask)) < 5:
        current_mask = voltage_mask

    voltage_features = _segment_features(voltage[voltage_mask], capacity[voltage_mask], time_s[voltage_mask])
    current_features = _segment_features(current[current_mask], capacity[current_mask], time_s[current_mask])
    stats16 = np.asarray(voltage_features + current_features, dtype=np.float32)

    voltage_curve = _interp_curve(voltage[voltage_mask], curve_len)
    capacity_curve = _interp_curve(capacity[voltage_mask], curve_len)
    if voltage_curve is None or capacity_curve is None:
        return None

    # Label validity never decides input eligibility (masked downstream).
    capacity_ah = float(discharge_capacity_ah)
    if not np.isfinite(capacity_ah) or capacity_ah <= 0:
        capacity_ah = float("nan")

    return {
        "stats16": stats16,
        "voltage_curve": voltage_curve,
        "capacity_curve": capacity_curve,
        "capacity_ah": capacity_ah,
        "rows_voltage_window": int(np.sum(voltage_mask)),
        "rows_current_window": int(np.sum(current_mask)),
    }


def extract_cycle_features(cycle, discharge_capacity_ah, curve_len=100):
    return extract_cycle_features_from_vectors(
        voltage=_as_float_vector(cycle, "voltage_V"),
        current=_as_float_vector(cycle, "current_A"),
        capacity=_as_float_vector(cycle, "capacity_Ah"),
        time_min=_as_float_vector(cycle, "relative_time_min"),
        discharge_capacity_ah=discharge_capacity_ah,
        curve_len=curve_len,
    )


def _summary_array(summary, field_name):
    values = getattr(summary, field_name, [])
    return np.asarray(values, dtype=np.float32).reshape(-1)


def _resolve_reference(cycle_features, preferred_cycle=REFERENCE_CYCLE):
    if preferred_cycle in cycle_features:
        return cycle_features[preferred_cycle]
    if not cycle_features:
        return None
    closest = min(cycle_features.keys(), key=lambda c: abs(c - preferred_cycle))
    return cycle_features[closest]


def process_xjtu_file(path, curve_len=100):
    path = Path(path)
    batch_index = infer_xjtu_batch_index(path)
    mat = scipy.io.loadmat(
        path,
        squeeze_me=True,
        struct_as_record=False,
        variable_names=["summary", "data"],
    )
    summary = mat["summary"]
    data = np.atleast_1d(mat["data"])
    discharge_cap = _summary_array(summary, "discharge_capacity_Ah")
    if discharge_cap.size < len(data):
        raise ValueError("Summary discharge capacity length is shorter than data cycles for {}".format(path))

    battery_id = "{}__{}".format(XJTU_BATCH_DIRS[batch_index], path.stem)
    all_cycle_features = {}
    descriptions = {}
    label_cycles = []

    for idx, cycle in enumerate(data, start=1):
        desc = _description(cycle)
        descriptions[idx] = desc
        extracted = extract_cycle_features(
            cycle=cycle,
            discharge_capacity_ah=discharge_cap[idx - 1],
            curve_len=curve_len,
        )
        if extracted is not None:
            all_cycle_features[idx] = extracted
        if is_capacity_label_cycle(batch_index, desc):
            label_cycles.append(idx)

    reference = _resolve_reference(all_cycle_features, preferred_cycle=REFERENCE_CYCLE)
    if reference is None:
        return None

    cycles = []
    stats = []
    curves = []
    soh = []
    label_valid = []
    capacity_ah_values = []
    rows_voltage = []
    rows_current = []
    desc_values = []
    is_capacity_test = []
    ref_v = reference["voltage_curve"]
    ref_q = reference["capacity_curve"]
    cohort_audit = {
        "cycles_in_source": int(len(descriptions)),
        "cycles_eligible_by_protocol": int(len(label_cycles)),
        "cycles_with_extractable_window": int(
            sum(cycle in all_cycle_features for cycle in label_cycles)
        ),
        **new_label_audit(),
    }

    for cycle_number in label_cycles:
        if cycle_number not in all_cycle_features:
            continue
        item = all_cycle_features[cycle_number]
        curve = np.stack(
            [
                item["voltage_curve"],
                item["capacity_curve"],
                item["voltage_curve"] - ref_v,
                item["capacity_curve"] - ref_q,
            ],
            axis=0,
        ).astype(np.float32)
        stats17 = np.concatenate([item["stats16"], np.asarray([float(cycle_number)], dtype=np.float32)])
        capacity_ah = float(item["capacity_ah"])
        soh_value, is_valid, audit_key = classify_soh_label(
            capacity_ah, NOMINAL_CAPACITY_AH, MIN_VALID_SOH, MAX_VALID_SOH
        )
        cohort_audit[audit_key] += 1
        cohort_audit["kept_input_cycles"] += 1

        cycles.append(int(cycle_number))
        stats.append(stats17)
        curves.append(curve)
        capacity_ah_values.append(capacity_ah)
        soh.append(soh_value)
        label_valid.append(bool(is_valid))
        rows_voltage.append(item["rows_voltage_window"])
        rows_current.append(item["rows_current_window"])
        desc_values.append(descriptions.get(cycle_number, ""))
        is_capacity_test.append(bool(is_capacity_label_cycle(batch_index, descriptions.get(cycle_number, ""))))

    del mat, data, summary
    gc.collect()

    if not cycles:
        return None

    return {
        "battery_id": battery_id,
        "source_file": str(path),
        "batch_index": int(batch_index),
        "batch_name": XJTU_BATCH_NAMES[batch_index],
        "protocol": XJTU_BATCH_PROTOCOLS[batch_index],
        "nominal_capacity_ah": float(NOMINAL_CAPACITY_AH),
        "label_cycle_policy": "all cycles" if batch_index in (0, 1, 2) else "description contains test capacity",
        "reference_cycle_used": int(
            min(all_cycle_features.keys(), key=lambda c: (abs(c - REFERENCE_CYCLE), c))
        ),
        "reference_cycle": int(
            min(all_cycle_features.keys(), key=lambda c: (abs(c - REFERENCE_CYCLE), c))
        ),
        "label_valid": torch.tensor(label_valid, dtype=torch.bool),
        "cycles": torch.tensor(cycles, dtype=torch.long),
        "stats": torch.tensor(np.asarray(stats, dtype=np.float32), dtype=torch.float32),
        "curves": torch.tensor(np.asarray(curves, dtype=np.float32), dtype=torch.float32),
        "soh": torch.tensor(np.asarray(soh, dtype=np.float32).reshape(-1, 1), dtype=torch.float32),
        "capacity_ah": torch.tensor(np.asarray(capacity_ah_values, dtype=np.float32).reshape(-1, 1), dtype=torch.float32),
        "rows_voltage_window": torch.tensor(rows_voltage, dtype=torch.long),
        "rows_current_window": torch.tensor(rows_current, dtype=torch.long),
        "description": desc_values,
        "is_capacity_test": torch.tensor(is_capacity_test, dtype=torch.bool),
        "cohort_filter_audit": cohort_audit,
    }


def _battery_id_from_raw_csv_path(path):
    stem = Path(path).stem
    if stem.endswith("_raw_points"):
        return stem[: -len("_raw_points")]
    return stem


def _summary_csv_path_for_raw(raw_csv_path):
    raw_csv_path = Path(raw_csv_path)
    battery_id = _battery_id_from_raw_csv_path(raw_csv_path)
    return (
        raw_csv_path.parents[2]
        / "cycle_summary"
        / raw_csv_path.parent.name
        / "{}_cycle_summary.csv".format(battery_id)
    )


def _iter_cycle_frames_from_raw_csv(raw_csv_path, chunksize=RAW_CSV_CHUNKSIZE):
    pending = None
    dtype = {
        "cycle_index": "int32",
        "relative_time_min": "float32",
        "voltage_V": "float32",
        "current_A": "float32",
        "capacity_Ah": "float32",
        "description": "string",
    }
    for chunk in pd.read_csv(
        raw_csv_path,
        usecols=RAW_CSV_USECOLS,
        dtype=dtype,
        chunksize=int(chunksize),
    ):
        if pending is not None and not pending.empty:
            chunk = pd.concat([pending, chunk], ignore_index=True)
            pending = None
        if chunk.empty:
            continue

        last_cycle = int(chunk["cycle_index"].iloc[-1])
        complete = chunk.loc[chunk["cycle_index"] != last_cycle]
        pending = chunk.loc[chunk["cycle_index"] == last_cycle].copy()

        if not complete.empty:
            for cycle, cycle_df in complete.groupby("cycle_index", sort=True):
                yield int(cycle), cycle_df

    if pending is not None and not pending.empty:
        for cycle, cycle_df in pending.groupby("cycle_index", sort=True):
            yield int(cycle), cycle_df


def _read_summary_csv(summary_csv_path):
    summary_csv_path = Path(summary_csv_path)
    if not summary_csv_path.exists():
        raise FileNotFoundError("Missing XJTU cycle summary CSV: {}".format(summary_csv_path))
    summary_df = pd.read_csv(summary_csv_path)
    required = {"summary_index", "discharge_capacity_Ah"}
    missing = sorted(required - set(summary_df.columns))
    if missing:
        raise ValueError("{} missing summary columns: {}".format(summary_csv_path, missing))

    capacity = {}
    summary_description = {}
    for _, row in summary_df.iterrows():
        cycle = int(row["summary_index"])
        cap = row["discharge_capacity_Ah"]
        if pd.notna(cap):
            capacity[cycle] = float(cap)
        if "description" in summary_df.columns and pd.notna(row["description"]):
            summary_description[cycle] = str(row["description"])
    return capacity, summary_description


def process_xjtu_csv_file(raw_csv_path, summary_csv_path=None, curve_len=100):
    raw_csv_path = Path(raw_csv_path)
    batch_index = infer_xjtu_batch_index(raw_csv_path)
    battery_stem = _battery_id_from_raw_csv_path(raw_csv_path)
    if summary_csv_path is None:
        summary_csv_path = _summary_csv_path_for_raw(raw_csv_path)

    discharge_cap, summary_descriptions = _read_summary_csv(summary_csv_path)
    battery_id = "{}__{}".format(XJTU_BATCH_DIRS[batch_index], battery_stem)
    all_cycle_features = {}
    descriptions = {}
    label_cycles = []

    for cycle_number, cycle_df in _iter_cycle_frames_from_raw_csv(raw_csv_path):
        # A missing summary label does not remove the cycle from the inputs.
        desc_values = cycle_df["description"].dropna()
        if not desc_values.empty:
            desc = str(desc_values.iloc[0])
        else:
            desc = summary_descriptions.get(cycle_number, "")
        descriptions[cycle_number] = desc

        extracted = extract_cycle_features_from_vectors(
            voltage=cycle_df["voltage_V"].to_numpy(dtype=np.float32),
            current=cycle_df["current_A"].to_numpy(dtype=np.float32),
            capacity=cycle_df["capacity_Ah"].to_numpy(dtype=np.float32),
            time_min=cycle_df["relative_time_min"].to_numpy(dtype=np.float32),
            discharge_capacity_ah=discharge_cap.get(cycle_number, float("nan")),
            curve_len=curve_len,
        )
        if extracted is not None:
            all_cycle_features[cycle_number] = extracted
        if is_capacity_label_cycle(batch_index, desc):
            label_cycles.append(cycle_number)

    reference = _resolve_reference(all_cycle_features, preferred_cycle=REFERENCE_CYCLE)
    if reference is None:
        return None

    cycles = []
    stats = []
    curves = []
    soh = []
    label_valid = []
    capacity_ah_values = []
    rows_voltage = []
    rows_current = []
    desc_values = []
    is_capacity_test = []
    ref_v = reference["voltage_curve"]
    ref_q = reference["capacity_curve"]
    cohort_audit = {
        "cycles_in_source": int(len(descriptions)),
        "cycles_eligible_by_protocol": int(len(label_cycles)),
        "cycles_with_extractable_window": int(
            sum(cycle in all_cycle_features for cycle in label_cycles)
        ),
        **new_label_audit(),
    }

    for cycle_number in sorted(label_cycles):
        if cycle_number not in all_cycle_features:
            continue
        item = all_cycle_features[cycle_number]
        curve = np.stack(
            [
                item["voltage_curve"],
                item["capacity_curve"],
                item["voltage_curve"] - ref_v,
                item["capacity_curve"] - ref_q,
            ],
            axis=0,
        ).astype(np.float32)
        stats17 = np.concatenate([item["stats16"], np.asarray([float(cycle_number)], dtype=np.float32)])
        capacity_ah = float(item["capacity_ah"])
        soh_value, is_valid, audit_key = classify_soh_label(
            capacity_ah, NOMINAL_CAPACITY_AH, MIN_VALID_SOH, MAX_VALID_SOH
        )
        cohort_audit[audit_key] += 1
        cohort_audit["kept_input_cycles"] += 1

        desc = descriptions.get(cycle_number, summary_descriptions.get(cycle_number, ""))
        cycles.append(int(cycle_number))
        stats.append(stats17)
        curves.append(curve)
        capacity_ah_values.append(capacity_ah)
        soh.append(soh_value)
        label_valid.append(bool(is_valid))
        rows_voltage.append(item["rows_voltage_window"])
        rows_current.append(item["rows_current_window"])
        desc_values.append(desc)
        is_capacity_test.append(bool(is_capacity_label_cycle(batch_index, desc)))

    gc.collect()

    if not cycles:
        return None

    return {
        "battery_id": battery_id,
        "source_file": str(raw_csv_path),
        "summary_file": str(summary_csv_path),
        "batch_index": int(batch_index),
        "batch_name": XJTU_BATCH_NAMES[batch_index],
        "protocol": XJTU_BATCH_PROTOCOLS[batch_index],
        "nominal_capacity_ah": float(NOMINAL_CAPACITY_AH),
        "label_cycle_policy": "all cycles" if batch_index in (0, 1, 2) else "description contains test capacity",
        "reference_cycle_used": int(
            min(all_cycle_features.keys(), key=lambda c: (abs(c - REFERENCE_CYCLE), c))
        ),
        "reference_cycle": int(
            min(all_cycle_features.keys(), key=lambda c: (abs(c - REFERENCE_CYCLE), c))
        ),
        "label_valid": torch.tensor(label_valid, dtype=torch.bool),
        "cycles": torch.tensor(cycles, dtype=torch.long),
        "stats": torch.tensor(np.asarray(stats, dtype=np.float32), dtype=torch.float32),
        "curves": torch.tensor(np.asarray(curves, dtype=np.float32), dtype=torch.float32),
        "soh": torch.tensor(np.asarray(soh, dtype=np.float32).reshape(-1, 1), dtype=torch.float32),
        "capacity_ah": torch.tensor(np.asarray(capacity_ah_values, dtype=np.float32).reshape(-1, 1), dtype=torch.float32),
        "rows_voltage_window": torch.tensor(rows_voltage, dtype=torch.long),
        "rows_current_window": torch.tensor(rows_current, dtype=torch.long),
        "description": desc_values,
        "is_capacity_test": torch.tensor(is_capacity_test, dtype=torch.bool),
        "cohort_filter_audit": cohort_audit,
    }


def _safe_torch_load(path):
    try:
        return torch.load(str(path), map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(str(path), map_location="cpu")


def build_xjtu_cache(
    raw_root,
    cache_path,
    batch_index=0,
    curve_len=100,
    rebuild=False,
    max_batteries=None,
    input_format="mat",
    cache_hash_mode="metadata",
):
    raw_root = Path(raw_root)
    cache_path = Path(cache_path)
    input_format = str(input_format).lower()
    if input_format in ("mat", "raw_mat"):
        batch_dir = raw_root / XJTU_BATCH_DIRS[int(batch_index)]
        files = sorted(batch_dir.glob("*.mat"), key=xjtu_battery_sort_key)
        processor = process_xjtu_file
        source_format = "mat"
        missing_message = "No XJTU MAT files found under {}".format(batch_dir)
    elif input_format in ("raw_csv_full", "csv_full", "csv"):
        batch_dir = raw_root / "raw_points" / XJTU_BATCH_DIRS[int(batch_index)]
        files = sorted(batch_dir.glob("*_raw_points.csv"), key=xjtu_battery_sort_key)
        processor = process_xjtu_csv_file
        source_format = "raw_csv_full"
        missing_message = "No XJTU raw point CSV files found under {}".format(batch_dir)
    else:
        raise ValueError("Unsupported XJTU input_format: {}".format(input_format))

    if max_batteries is not None:
        files = files[: int(max_batteries)]
    if not files:
        raise FileNotFoundError(missing_message)

    source_files = list(files)
    if source_format == "raw_csv_full":
        source_files.extend(_summary_csv_path_for_raw(path) for path in files)
    provenance = build_source_provenance(
        raw_root=raw_root,
        source_files=source_files,
        extractor="PASO.no_spline.XJTU",
        extractor_version=EXTRACTOR_VERSION,
        parameters={
            "input_format": source_format,
            "batch_index": int(batch_index),
            "curve_len": int(curve_len),
            "max_batteries": max_batteries,
            "valid_soh_range": [MIN_VALID_SOH, MAX_VALID_SOH],
            "voltage_window": [VOLTAGE_LOW, VOLTAGE_HIGH],
            "current_window_A": [CURRENT_LOW_A, CURRENT_HIGH_A],
            "reference_cycle": REFERENCE_CYCLE,
            "label_policy": "mask",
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
            "batch_index": int(batch_index),
            "batch_dir": XJTU_BATCH_DIRS[int(batch_index)],
            "batch_name": XJTU_BATCH_NAMES[int(batch_index)],
            "protocol": XJTU_BATCH_PROTOCOLS[int(batch_index)],
            "curve_len": int(curve_len),
            "nominal_capacity_ah": NOMINAL_CAPACITY_AH,
            "valid_soh_range": [MIN_VALID_SOH, MAX_VALID_SOH],
            "voltage_window": [VOLTAGE_LOW, VOLTAGE_HIGH],
            "current_window_A": [CURRENT_LOW_A, CURRENT_HIGH_A],
            "reference_cycle": REFERENCE_CYCLE,
            "label_cycle_policy": (
                "all cycles"
                if int(batch_index) in (0, 1, 2)
                else "only cycles whose description contains test capacity"
            ),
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


def default_cache_path(cache_dir, batch_index=0, curve_len=100, max_batteries=None, input_format="mat"):
    cache_dir = Path(cache_dir)
    suffix = ""
    if max_batteries is not None:
        suffix = "_debug{}".format(int(max_batteries))
    input_format = str(input_format).lower()
    source_suffix = ""
    if input_format in ("raw_csv_full", "csv_full", "csv"):
        source_suffix = "_rawcsv"
    return cache_dir / "xjtu_curve_cache_v{}{}_batch{}_L{}{}.pt".format(
        EXTRACTOR_VERSION,
        source_suffix,
        int(batch_index),
        int(curve_len),
        suffix,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_root", type=str, default="Dataset/XJTU")
    parser.add_argument("--cache_dir", type=str, default="PASO_no_spline/cache")
    parser.add_argument("--batch_index", type=int, default=0, choices=list(range(6)))
    parser.add_argument("--curve_len", type=int, default=100)
    parser.add_argument("--input_format", type=str, default="mat", choices=["mat", "raw_csv_full"])
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--cache_hash_mode", choices=["metadata", "sha256"], default="metadata")
    parser.add_argument("--max_batteries", type=int, default=None)
    args = parser.parse_args()

    cache_path = default_cache_path(
        args.cache_dir,
        args.batch_index,
        args.curve_len,
        args.max_batteries,
        input_format=args.input_format,
        cache_hash_mode=args.cache_hash_mode,
    )
    payload = build_xjtu_cache(
        raw_root=args.raw_root,
        cache_path=cache_path,
        batch_index=args.batch_index,
        curve_len=args.curve_len,
        rebuild=args.rebuild,
        max_batteries=args.max_batteries,
        input_format=args.input_format,
    )
    print("saved cache:", cache_path)
    print("batteries:", len(payload["batteries"]))


if __name__ == "__main__":
    main()
