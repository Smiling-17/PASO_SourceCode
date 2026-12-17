import hashlib
import json
from pathlib import Path


CACHE_PROVENANCE_SCHEMA = 1


def _canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def sha256_file(path, chunk_size=1024 * 1024):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while True:
            chunk = stream.read(int(chunk_size))
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def build_source_provenance(
    raw_root,
    source_files,
    extractor,
    extractor_version,
    parameters,
    hash_mode="metadata",
):
    """Build a deterministic cache identity before any cached tensors are used.

    ``metadata`` hashes relative paths, sizes and nanosecond mtimes and is the
    practical default for large raw-curve archives. ``sha256`` additionally
    hashes every source byte and is recommended when freezing paper artifacts.
    """

    root = Path(raw_root).expanduser().resolve(strict=True)
    if not root.is_dir():
        raise NotADirectoryError("Raw dataset root is not a directory: {}".format(root))
    mode = str(hash_mode).lower()
    if mode not in ("metadata", "sha256"):
        raise ValueError("Unsupported cache hash mode: {}".format(hash_mode))

    resolved_files = sorted({Path(path).expanduser().resolve(strict=True) for path in source_files})
    if not resolved_files:
        raise FileNotFoundError("No source files were supplied for provenance under {}".format(root))

    records = []
    for path in resolved_files:
        if not path.is_file():
            raise FileNotFoundError("Dataset source is not a file: {}".format(path))
        try:
            relative = path.relative_to(root).as_posix()
        except ValueError as exc:
            raise ValueError("Dataset source {} is outside raw root {}".format(path, root)) from exc
        stat = path.stat()
        record = {
            "relative_path": relative,
            "size_bytes": int(stat.st_size),
            "mtime_ns": int(stat.st_mtime_ns),
        }
        if mode == "sha256":
            record["content_sha256"] = sha256_file(path)
        records.append(record)

    manifest_digest = hashlib.sha256(_canonical_json(records).encode("utf-8")).hexdigest()
    parameter_payload = json.loads(_canonical_json(parameters))
    parameter_digest = hashlib.sha256(
        _canonical_json(parameter_payload).encode("utf-8")
    ).hexdigest()
    return {
        "schema_version": CACHE_PROVENANCE_SCHEMA,
        "extractor": str(extractor),
        "extractor_version": int(extractor_version),
        "raw_root_resolved": str(root),
        "hash_mode": mode,
        "source_file_count": int(len(records)),
        "source_manifest_sha256": manifest_digest,
        "parameter_sha256": parameter_digest,
        "parameters": parameter_payload,
        "source_manifest": records,
    }


def validate_cache_provenance(payload, expected, cache_path):
    observed = payload.get("cache_provenance") if isinstance(payload, dict) else None
    if not observed:
        raise ValueError(
            "Cache {} predates provenance validation. Rebuild it with --rebuild_cache.".format(
                cache_path
            )
        )
    identity_fields = (
        "schema_version",
        "extractor",
        "extractor_version",
        "raw_root_resolved",
        "hash_mode",
        "source_file_count",
        "source_manifest_sha256",
        "parameter_sha256",
    )
    mismatches = {
        key: {"cached": observed.get(key), "requested": expected.get(key)}
        for key in identity_fields
        if observed.get(key) != expected.get(key)
    }
    if mismatches:
        raise ValueError(
            "Cache provenance mismatch for {}: {}. Use a matching dataset/configuration "
            "or pass --rebuild_cache.".format(cache_path, _canonical_json(mismatches))
        )
    return True


LABEL_POLICY = (
    "label-masking: every cycle with an extractable input window is kept as an input "
    "observation; an SOH label outside the valid range (or non-finite) is stored as NaN "
    "with label_valid=False and only excludes that cycle as a training/scoring endpoint."
)


def classify_soh_label(capacity_ah, nominal_capacity_ah, min_valid_soh, max_valid_soh):
    """Return (soh_or_nan, label_valid, audit_key) without discarding the cycle.

    The label never decides whether a cycle's curve enters the input history.
    """

    try:
        soh_value = float(capacity_ah) / float(nominal_capacity_ah)
    except (TypeError, ValueError, ZeroDivisionError):
        soh_value = float("nan")
    if soh_value != soh_value or soh_value in (float("inf"), float("-inf")):
        return float("nan"), False, "masked_label_nonfinite"
    if soh_value < float(min_valid_soh):
        return float("nan"), False, "masked_label_below_min"
    if soh_value > float(max_valid_soh):
        return float("nan"), False, "masked_label_above_max"
    return soh_value, True, "valid_label_cycles"


def new_label_audit(**extra):
    audit = {
        "label_policy": "mask",
        "kept_input_cycles": 0,
        "valid_label_cycles": 0,
        "masked_label_nonfinite": 0,
        "masked_label_below_min": 0,
        "masked_label_above_max": 0,
    }
    audit.update(extra)
    return audit


def aggregate_cohort_audit(batteries):
    totals = {}
    battery_audits = {}
    for battery_id, battery in sorted(batteries.items()):
        audit = dict(battery.get("cohort_filter_audit", {}))
        if not audit:
            continue
        battery_audits[str(battery_id)] = audit
        for key, value in audit.items():
            if isinstance(value, (int, float)):
                totals[key] = totals.get(key, 0) + int(value)
    return {
        "policy": LABEL_POLICY,
        "totals": totals,
        "by_battery": battery_audits,
    }
