import gc
import json
import math
import re
from pathlib import Path

import numpy as np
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


MIT_BATCH_NAME_MAP = {
    "2017-05-12_TESTS": "2017-05-12",
    "2017-06-30_tests": "2017-06-30",
    "2018-04-12_batch8": "2018-04-12",
}

MIT_NOMINAL_CAPACITY_AH = 1.1
VOLTAGE_LOW = 3.4
VOLTAGE_HIGH = 3.6
CURRENT_LOW_A = 0.1
CURRENT_HIGH_A = 0.5
MIN_CHARGE_CURRENT_A = 0.01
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


def _segment_features(values, capacity, duration_s=0.0):
    values = _safe_array(values)
    capacity = _safe_array(capacity)
    if values.size == 0:
        return [0.0] * 8

    charge_amount_ah = 0.0
    if capacity.size > 0:
        charge_amount_ah = float(np.nanmax(capacity) - np.nanmin(capacity))

    return [
        float(np.mean(values)),
        _safe_std(values),
        _safe_kurtosis(values),
        _safe_skew(values),
        charge_amount_ah,
        float(duration_s) if np.isfinite(duration_s) else 0.0,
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


def _window_duration_seconds(elapsed_time_s, mask):
    if elapsed_time_s is None:
        return 0.0
    values = np.asarray(elapsed_time_s, dtype=np.float64)
    selected = values[np.asarray(mask, dtype=bool)]
    selected = selected[np.isfinite(selected)]
    if selected.size < 2:
        return 0.0
    duration = float(np.max(selected) - np.min(selected))
    return duration if np.isfinite(duration) and duration >= 0.0 else 0.0


def _observable_elapsed_time(interpolated):
    """Return within-cycle timestamps only; never use full-cycle summary duration."""

    for key in ("relative_time_s", "time_s", "test_time", "time"):
        if key not in interpolated:
            continue
        try:
            values = np.asarray(interpolated[key], dtype=np.float64).reshape(-1)
        except (TypeError, ValueError):
            continue
        if values.size and np.isfinite(values).any():
            return values, key
    return None, "unavailable_zero_filled"


def _protocol_to_batch_name(protocol):
    raw_batch = str(protocol).replace("/", "\\").split("\\")[0]
    return MIT_BATCH_NAME_MAP.get(raw_batch, raw_batch)


def _read_json_metadata(path):
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        head = f.read(4096)
    protocol_match = re.search(r'"protocol"\s*:\s*"([^"]*)"', head)
    channel_match = re.search(r'"channel_id"\s*:\s*(\d+)', head)
    barcode_match = re.search(r'"barcode"\s*:\s*"([^"]*)"', head)
    protocol = protocol_match.group(1) if protocol_match else ""
    channel_id = int(channel_match.group(1)) if channel_match else -1
    return {
        "path": str(path),
        "source_file": path.name,
        "protocol": protocol,
        "batch_name": _protocol_to_batch_name(protocol),
        "channel_id": channel_id,
        "barcode": barcode_match.group(1) if barcode_match else "",
    }


def discover_mit_json_files(raw_root):
    raw_root = Path(raw_root)
    files = sorted(raw_root.glob("*.json"))
    if not files:
        files = sorted(raw_root.rglob("*.json"))
    if not files:
        raise FileNotFoundError("No MIT JSON files found under {}".format(raw_root))

    metadata = [_read_json_metadata(path) for path in files]
    metadata = sorted(
        metadata,
        key=lambda item: (
            item["batch_name"],
            item["protocol"],
            item["channel_id"],
            item["source_file"],
        ),
    )

    counters = {}
    for source_order, item in enumerate(metadata):
        batch_name = item["batch_name"]
        counters[batch_name] = counters.get(batch_name, 0) + 1
        item["paper_battery_number"] = int(counters[batch_name])
        item["battery_id"] = "{}_battery-{}".format(batch_name, counters[batch_name])
        item["source_order"] = int(source_order)
    return metadata


def _finite_charge_mask(step_type, current, voltage, charge_capacity):
    step = np.asarray(step_type).astype(str)
    charge_mask = np.char.lower(step) == "charge"
    if not np.any(charge_mask):
        charge_mask = current > MIN_CHARGE_CURRENT_A
    return (
        charge_mask
        & np.isfinite(current)
        & np.isfinite(voltage)
        & np.isfinite(charge_capacity)
    )


def extract_cycle_features(
    voltage,
    current,
    charge_capacity,
    step_type,
    elapsed_time_s=None,
    curve_len=100,
):
    charge_mask = _finite_charge_mask(step_type, current, voltage, charge_capacity)
    if int(np.sum(charge_mask)) < 5:
        return None

    voltage_window = charge_mask & (voltage >= VOLTAGE_LOW) & (voltage <= VOLTAGE_HIGH)
    if int(np.sum(voltage_window)) < 5:
        return None

    current_abs = np.abs(current)
    current_window = charge_mask & (current_abs >= CURRENT_LOW_A) & (current_abs <= CURRENT_HIGH_A)
    if int(np.sum(current_window)) < 5:
        current_window = voltage_window

    voltage_duration = _window_duration_seconds(elapsed_time_s, voltage_window)
    current_duration = _window_duration_seconds(elapsed_time_s, current_window)

    voltage_features = _segment_features(
        voltage[voltage_window],
        charge_capacity[voltage_window],
        duration_s=voltage_duration,
    )
    current_features = _segment_features(
        current[current_window],
        charge_capacity[current_window],
        duration_s=current_duration,
    )
    stats16 = np.asarray(voltage_features + current_features, dtype=np.float32)

    voltage_curve = _interp_curve(voltage[voltage_window], curve_len)
    capacity_curve = _interp_curve(charge_capacity[voltage_window], curve_len)
    if voltage_curve is None or capacity_curve is None:
        return None

    return {
        "stats16": stats16,
        "voltage_curve": voltage_curve,
        "capacity_curve": capacity_curve,
        "rows_voltage_window": int(np.sum(voltage_window)),
        "rows_current_window": int(np.sum(current_window)),
    }


def _resolve_reference_cycle(cycle_features, preferred_cycle=REFERENCE_CYCLE):
    if preferred_cycle in cycle_features:
        return int(preferred_cycle)
    if not cycle_features:
        return None
    return int(min(cycle_features.keys(), key=lambda c: (abs(c - preferred_cycle), c)))


def _resolve_reference(cycle_features, preferred_cycle=10):
    if preferred_cycle in cycle_features:
        return cycle_features[preferred_cycle]
    if not cycle_features:
        return None
    closest = min(cycle_features.keys(), key=lambda c: abs(c - preferred_cycle))
    return cycle_features[closest]


def _summary_map(summary, key):
    cycles = summary.get("cycle_index", [])
    values = summary.get(key, [])
    result = {}
    for cycle, value in zip(cycles, values):
        try:
            result[int(cycle)] = float(value)
        except (TypeError, ValueError):
            continue
    return result


def process_mit_json_file(file_info, curve_len=100):
    path = Path(file_info["path"])
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    summary = payload.get("summary", {})
    interpolated = payload.get("cycles_interpolated", {})
    capacity_by_cycle = _summary_map(summary, "discharge_capacity")
    timestamps = summary.get("date_time_iso", []) or []
    first_timestamp = str(timestamps[0]) if len(timestamps) else ""

    required = ["cycle_index", "voltage", "current", "charge_capacity", "step_type"]
    missing = [key for key in required if key not in interpolated]
    if missing:
        raise KeyError("{} is missing cycles_interpolated keys: {}".format(path, missing))

    cycle_index = np.asarray(interpolated["cycle_index"], dtype=np.int64)
    voltage = np.asarray(interpolated["voltage"], dtype=np.float32)
    current = np.asarray(interpolated["current"], dtype=np.float32)
    charge_capacity = np.asarray(interpolated["charge_capacity"], dtype=np.float32)
    step_type = np.asarray(interpolated["step_type"])
    elapsed_time_s, duration_source = _observable_elapsed_time(interpolated)

    n = min(
        len(cycle_index),
        len(voltage),
        len(current),
        len(charge_capacity),
        len(step_type),
    )
    cycle_index = cycle_index[:n]
    voltage = voltage[:n]
    current = current[:n]
    charge_capacity = charge_capacity[:n]
    step_type = step_type[:n]
    if elapsed_time_s is not None:
        if len(elapsed_time_s) < n:
            elapsed_time_s = None
            duration_source = "unavailable_zero_filled"
        else:
            elapsed_time_s = elapsed_time_s[:n]

    if n == 0:
        return None
    if not np.all(cycle_index[:-1] <= cycle_index[1:]):
        order = np.argsort(cycle_index)
        cycle_index = cycle_index[order]
        voltage = voltage[order]
        current = current[order]
        charge_capacity = charge_capacity[order]
        step_type = step_type[order]
        if elapsed_time_s is not None:
            elapsed_time_s = elapsed_time_s[order]

    unique_cycles, starts, counts = np.unique(
        cycle_index,
        return_index=True,
        return_counts=True,
    )

    cycle_features = {}
    for cycle, start, count in zip(unique_cycles, starts, counts):
        cycle_int = int(cycle)
        # Input eligibility depends only on the observed charge window, never on
        # whether a discharge-capacity label exists for this cycle.
        stop = int(start + count)
        extracted = extract_cycle_features(
            voltage[start:stop],
            current[start:stop],
            charge_capacity[start:stop],
            step_type[start:stop],
            elapsed_time_s=(elapsed_time_s[start:stop] if elapsed_time_s is not None else None),
            curve_len=curve_len,
        )
        if extracted is not None:
            cycle_features[cycle_int] = extracted

    reference_cycle = _resolve_reference_cycle(cycle_features, preferred_cycle=REFERENCE_CYCLE)
    if reference_cycle is None:
        return None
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
        cycles_with_discharge_capacity_label=int(len(capacity_by_cycle)),
        cycles_with_extractable_window=int(len(cycle_features)),
    )
    ref_v = reference["voltage_curve"]
    ref_q = reference["capacity_curve"]

    for cycle in sorted(cycle_features.keys()):
        capacity_ah = float(capacity_by_cycle.get(cycle, math.nan))
        soh_value, is_valid, audit_key = classify_soh_label(
            capacity_ah, MIT_NOMINAL_CAPACITY_AH, MIN_VALID_SOH, MAX_VALID_SOH
        )
        cohort_audit[audit_key] += 1
        cohort_audit["kept_input_cycles"] += 1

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

    battery = {
        "battery_id": str(file_info["battery_id"]),
        "source_file": str(path),
        "source_json": str(path.name),
        "batch_name": str(file_info["batch_name"]),
        "paper_battery_number": int(file_info["paper_battery_number"]),
        "protocol": str(payload.get("protocol", file_info.get("protocol", ""))),
        "barcode": str(payload.get("barcode", file_info.get("barcode", ""))),
        "channel_id": int(payload.get("channel_id", file_info.get("channel_id", -1))),
        "nominal_capacity_ah": float(MIT_NOMINAL_CAPACITY_AH),
        "first_timestamp": str(first_timestamp),
        "reference_cycle": int(reference_cycle),
        "label_valid": torch.tensor(label_valid, dtype=torch.bool),
        "merged_records": [],
        "cycles": torch.tensor(cycles, dtype=torch.long),
        "stats": torch.tensor(np.asarray(stats, dtype=np.float32), dtype=torch.float32),
        "curves": torch.tensor(np.asarray(curves, dtype=np.float32), dtype=torch.float32),
        "soh": torch.tensor(np.asarray(soh, dtype=np.float32).reshape(-1, 1), dtype=torch.float32),
        "capacity_ah": torch.tensor(
            np.asarray(capacity_ah_values, dtype=np.float32).reshape(-1, 1),
            dtype=torch.float32,
        ),
        "rows_voltage_window": torch.tensor(rows_voltage, dtype=torch.long),
        "rows_current_window": torch.tensor(rows_current, dtype=torch.long),
        "duration_feature_source": str(duration_source),
        "cohort_filter_audit": cohort_audit,
    }

    del payload
    gc.collect()
    return battery


def merge_physical_cells(batteries):
    """Merge records that share a cell barcode into one physical-cell sequence.

    Five 2017-05-12 cells were stopped and later resumed as separate records
    (cycle index restarts at 0). Following Severson et al., each continuation is
    appended to its first run. Records are ordered by their first recorded
    timestamp (label-independent metadata). Continuation cycles are renumbered
    to follow the first run, the cycle-number context feature is updated, and
    delta channels are recomputed against the first run's reference curve.
    """

    by_barcode = {}
    for battery_id, battery in batteries.items():
        barcode = str(battery.get("barcode", "")).strip()
        key = barcode if barcode else "__no_barcode__::{}".format(battery_id)
        by_barcode.setdefault(key, []).append(battery_id)

    merged = {}
    merge_log = []
    for key, members in sorted(by_barcode.items()):
        members = sorted(
            members,
            key=lambda bid: (str(batteries[bid].get("first_timestamp", "")), str(bid)),
        )
        base = dict(batteries[members[0]])
        if len(members) > 1:
            base_curves = base["curves"]
            ref_v = base_curves[0, 0] - base_curves[0, 2]
            ref_q = base_curves[0, 1] - base_curves[0, 3]
            for other_id in members[1:]:
                other = batteries[other_id]
                offset = int(base["cycles"].max().item()) + 1
                new_cycles = other["cycles"].long() + offset
                curves = other["curves"].clone()
                curves[:, 2] = curves[:, 0] - ref_v
                curves[:, 3] = curves[:, 1] - ref_q
                stats = other["stats"].clone()
                stats[:, 16] = new_cycles.float()
                for name, value in (
                    ("cycles", new_cycles),
                    ("curves", curves),
                    ("stats", stats),
                    ("soh", other["soh"]),
                    ("capacity_ah", other["capacity_ah"]),
                    ("label_valid", other["label_valid"]),
                    ("rows_voltage_window", other["rows_voltage_window"]),
                    ("rows_current_window", other["rows_current_window"]),
                ):
                    base[name] = torch.cat([base[name], value], dim=0)
                audit = dict(base["cohort_filter_audit"])
                for audit_key, audit_value in other["cohort_filter_audit"].items():
                    if isinstance(audit_value, (int, float)) and not isinstance(audit_value, bool):
                        audit[audit_key] = audit.get(audit_key, 0) + int(audit_value)
                base["cohort_filter_audit"] = audit
                base["merged_records"] = list(base.get("merged_records", [])) + [
                    {
                        "battery_id": str(other_id),
                        "source_json": str(other.get("source_json", "")),
                        "first_timestamp": str(other.get("first_timestamp", "")),
                        "cycle_offset": int(offset),
                        "original_cycle_range": [
                            int(other["cycles"].min().item()),
                            int(other["cycles"].max().item()),
                        ],
                    }
                ]
            merge_log.append(
                {
                    "barcode": key,
                    "kept_battery_id": str(members[0]),
                    "merged_battery_ids": [str(item) for item in members[1:]],
                }
            )
        merged[str(members[0])] = base
    return merged, merge_log


def _safe_torch_load(path):
    try:
        return torch.load(str(path), map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(str(path), map_location="cpu")


def default_cache_path(cache_dir, curve_len=100, max_batteries=None):
    cache_dir = Path(cache_dir)
    name = "mit_curve_cache_json_v{}_L{}.pt".format(EXTRACTOR_VERSION, int(curve_len))
    if max_batteries is not None:
        name = "mit_curve_cache_json_v{}_L{}_debug{}.pt".format(
            EXTRACTOR_VERSION, int(curve_len), int(max_batteries)
        )
    return cache_dir / name


def build_mit_cache(
    raw_root,
    cache_path,
    curve_len=100,
    rebuild=False,
    max_batteries=None,
    cache_hash_mode="metadata",
):
    cache_path = Path(cache_path)
    discovered = discover_mit_json_files(raw_root)
    if max_batteries is not None:
        discovered = discovered[: int(max_batteries)]
    provenance = build_source_provenance(
        raw_root=raw_root,
        source_files=[item["path"] for item in discovered],
        extractor="PASO.no_spline.MIT",
        extractor_version=EXTRACTOR_VERSION,
        parameters={
            "curve_len": int(curve_len),
            "max_batteries": max_batteries,
            "valid_soh_range": [MIN_VALID_SOH, MAX_VALID_SOH],
            "label_policy": "mask",
            "physical_cell_merge": "barcode, ordered by first timestamp",
            "reference_cycle": REFERENCE_CYCLE,
            "voltage_window": [VOLTAGE_LOW, VOLTAGE_HIGH],
            "current_window_A": [CURRENT_LOW_A, CURRENT_HIGH_A],
            "duration_policy": "within-window timestamps only; zero if unavailable",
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
    for idx, file_info in enumerate(discovered, start=1):
        print(
            "[MIT cache] {}/{} {}".format(idx, len(discovered), file_info["source_file"]),
            flush=True,
        )
        try:
            battery = process_mit_json_file(file_info, curve_len=curve_len)
        except Exception as exc:  # keep long cache builds inspectable
            skipped.append(
                {
                    "source_file": file_info["source_file"],
                    "battery_id": file_info["battery_id"],
                    "reason": repr(exc),
                }
            )
            continue
        if battery is None:
            skipped.append(
                {
                    "source_file": file_info["source_file"],
                    "battery_id": file_info["battery_id"],
                    "reason": "no valid cycles after extraction",
                }
            )
            continue
        batteries[battery["battery_id"]] = battery

    record_count = len(batteries)
    batteries, merge_log = merge_physical_cells(batteries)

    payload = {
        "dataset": "MIT",
        "raw_root": str(Path(raw_root)),
        "curve_len": int(curve_len),
        "nominal_capacity_ah": float(MIT_NOMINAL_CAPACITY_AH),
        "voltage_window": [float(VOLTAGE_LOW), float(VOLTAGE_HIGH)],
        "current_window_a": [float(CURRENT_LOW_A), float(CURRENT_HIGH_A)],
        "source_json_count": int(len(discovered)),
        "processed_record_count": int(record_count),
        "processed_battery_count": int(len(batteries)),
        "physical_cell_merge_log": merge_log,
        "label_policy": LABEL_POLICY,
        "skipped": skipped,
        "batteries": batteries,
        "file_manifest": discovered,
        "cache_provenance": provenance,
        "cohort_filter_audit": aggregate_cohort_audit(batteries),
        "duration_feature_policy": (
            "Duration statistics use timestamps observed inside the selected partial-charge "
            "window. Full-cycle summary.charge_duration is never used. Missing timestamps "
            "produce zero duration features."
        ),
        "notes": (
            "MIT JSON cycles_interpolated are grouped by cycle_index. Curves use "
            "charge points within 3.4-3.6 V; SOH is summary.discharge_capacity / 1.1 Ah."
        ),
    }
    torch.save(payload, cache_path)
    return payload


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser("Build MIT hybrid cache")
    parser.add_argument("--raw_root", type=str, default="Dataset/MIT")
    parser.add_argument("--cache_dir", type=str, default="PASO_no_spline/cache")
    parser.add_argument("--curve_len", type=int, default=100)
    parser.add_argument("--max_batteries", type=int, default=None)
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--cache_hash_mode", choices=["metadata", "sha256"], default="metadata")
    args = parser.parse_args()

    cache = build_mit_cache(
        raw_root=args.raw_root,
        cache_path=default_cache_path(args.cache_dir, args.curve_len, args.max_batteries),
        curve_len=args.curve_len,
        rebuild=args.rebuild,
        max_batteries=args.max_batteries,
        cache_hash_mode=args.cache_hash_mode,
    )
    print("Processed batteries:", cache["processed_battery_count"])
