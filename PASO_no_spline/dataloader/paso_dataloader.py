import hashlib
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, Dataset, WeightedRandomSampler

try:
    from dataloader.hust_hybrid_dataloader import create_hust_hybrid_loaders
    from dataloader.mit_hybrid_dataloader import create_mit_hybrid_loaders
    from dataloader.tju_hybrid_dataloader import create_tju_hybrid_loaders
    from dataloader.xjtu_hybrid_dataloader import create_xjtu_hybrid_loaders
except ImportError:  # pragma: no cover - package-style imports
    from .hust_hybrid_dataloader import create_hust_hybrid_loaders
    from .mit_hybrid_dataloader import create_mit_hybrid_loaders
    from .tju_hybrid_dataloader import create_tju_hybrid_loaders
    from .xjtu_hybrid_dataloader import create_xjtu_hybrid_loaders


DATASET_NAMES = ("HUST", "MIT", "TJU", "XJTU")
INTEGRITY_SCHEMA_VERSION = 3
EVALUATION_SCHEMA_VERSION = 2
BASE_CONTEXT_DIM = 21
TJU_NOMINAL_AH = {0: 3.5, 1: 3.5, 2: 2.5}
VOLTAGE_WINDOWS = {
    "HUST": (3.4, 3.6),
    "MIT": (3.4, 3.6),
    "TJU": (3.4, 3.6),
    "XJTU": (4.0, 4.2),
}


def load_paper_split_manifest(path):
    if not path:
        return {}, {"provided": False, "mapping_certified": False}
    manifest_path = Path(path).expanduser().resolve(strict=True)
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    certification = payload.get("certification", {}) if isinstance(payload, dict) else {}
    certification_source = str(certification.get("source", "")).strip()
    mapping_certified = bool(certification.get("certified", False) and certification_source)
    domains = payload.get("domains", payload)
    if "certification" in domains:
        domains = {key: value for key, value in domains.items() if key != "certification"}
    mapping = {}
    for domain, value in domains.items():
        if isinstance(value, dict):
            value = value.get("test_battery_ids", [])
        if not isinstance(value, list):
            raise ValueError(
                "Paper split manifest entry {} must be a list or contain test_battery_ids.".format(
                    domain
                )
            )
        mapping[str(domain)] = [str(item) for item in value]
    digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    return mapping, {
        "provided": True,
        "mapping_certified": mapping_certified,
        "certification": certification,
        "certification_requirement": (
            "Set certification.certified=true and provide certification.source only after "
            "independent verification against the reference authors' split or released code."
        ),
        "path": str(manifest_path),
        "sha256": digest,
        "domains": sorted(mapping),
    }


@dataclass
class DomainBundle:
    family: str
    name: str
    domain_id: int
    batteries: dict
    samples: dict
    split: dict
    nominal_capacity_ah: float
    voltage_window: tuple
    current_unit: str
    cache_path: str
    dataset_info: dict


def _safe_scale(value, minimum=1e-6):
    return torch.where(value.abs() < minimum, torch.ones_like(value), value)


def _finite_difference_dqdv(voltage, capacity, eps=1e-3, clip=20.0):
    dv = torch.zeros_like(voltage)
    dq = torch.zeros_like(capacity)
    if voltage.shape[-1] > 1:
        dv[..., 1:-1] = 0.5 * (voltage[..., 2:] - voltage[..., :-2])
        dq[..., 1:-1] = 0.5 * (capacity[..., 2:] - capacity[..., :-2])
        dv[..., 0] = voltage[..., 1] - voltage[..., 0]
        dv[..., -1] = voltage[..., -1] - voltage[..., -2]
        dq[..., 0] = capacity[..., 1] - capacity[..., 0]
        dq[..., -1] = capacity[..., -1] - capacity[..., -2]
    sign = torch.where(dv < 0.0, -torch.ones_like(dv), torch.ones_like(dv))
    denominator = torch.where(dv.abs() < eps, sign * float(eps), dv)
    return torch.clamp(dq / denominator, min=-float(clip), max=float(clip))


def harmonize_curve(
    raw_curve,
    nominal_capacity_ah,
    voltage_window,
    cycle=None,
    reference_cycle=10,
):
    """Convert cached [V,Q,dV,dQ] curves to five dimensionless channels."""
    curve = raw_curve.float()
    v_low, v_high = [float(x) for x in voltage_window]
    v_span = max(v_high - v_low, 1e-6)
    q_nom = max(float(nominal_capacity_ah), 1e-6)
    voltage = (curve[0] - v_low) / v_span
    capacity = curve[1] / q_nom
    delta_v = curve[2] / v_span
    delta_q = curve[3] / q_nom
    if cycle is not None and int(cycle) < int(reference_cycle):
        # Cached deltas use the battery's own reference cycle (cycle 10 when
        # available). Before that cycle, exposing them would leak a future raw
        # curve into the current input.
        delta_v = torch.zeros_like(delta_v)
        delta_q = torch.zeros_like(delta_q)
    dqdv = _finite_difference_dqdv(voltage, capacity)
    output = torch.stack([voltage, capacity, delta_v, delta_q, dqdv], dim=0)
    return torch.nan_to_num(output, nan=0.0, posinf=20.0, neginf=-20.0)


def harmonize_context(
    raw_stats,
    cycle,
    gap,
    nominal_capacity_ah,
    voltage_window,
    current_unit,
):
    """Harmonize Wang's 16 statistics and append five protocol coordinates."""
    stats = raw_stats[:16].float().clone()
    q_nom = max(float(nominal_capacity_ah), 1e-6)
    v_low, v_high = [float(x) for x in voltage_window]
    v_span = max(v_high - v_low, 1e-6)
    v_center = 0.5 * (v_low + v_high)

    # Voltage statistics: mean, std, kurtosis, skewness, charge amount,
    # duration, slope, entropy.
    stats[0] = (stats[0] - v_center) / v_span
    stats[1] = stats[1] / v_span
    stats[4] = stats[4] / q_nom
    stats[5] = torch.log1p(torch.clamp(stats[5], min=0.0))
    stats[6] = stats[6] / v_span

    # HUST and TJU store current in mA; MIT and XJTU store A.
    current_factor = 1e-3 if str(current_unit).lower() == "ma" else 1.0
    stats[8] = stats[8] * current_factor / q_nom
    stats[9] = stats[9] * current_factor / q_nom
    stats[12] = stats[12] / q_nom
    stats[13] = torch.log1p(torch.clamp(stats[13], min=0.0))
    stats[14] = stats[14] * current_factor / q_nom

    stats[2:4] = torch.clamp(stats[2:4], -10.0, 10.0)
    stats[10:12] = torch.clamp(stats[10:12], -10.0, 10.0)
    extras = torch.tensor(
        [
            math.log1p(max(0.0, float(cycle))),
            math.log1p(max(0.0, float(gap))),
            math.log(max(q_nom, 1e-6)),
            v_center / 5.0,
            v_span / 5.0,
        ],
        dtype=torch.float32,
    )
    output = torch.cat([stats, extras], dim=0)
    return torch.nan_to_num(output, nan=0.0, posinf=20.0, neginf=-20.0)


class RobustNormalizer:
    def __init__(self, curve_median, curve_scale, context_median, context_scale, source_manifest):
        self.curve_median = curve_median.float().reshape(5, 1)
        self.curve_scale = _safe_scale(curve_scale.float().reshape(5, 1))
        self.context_median = context_median.float().reshape(-1)
        self.context_scale = _safe_scale(context_scale.float().reshape(-1))
        if self.context_median.numel() != self.context_scale.numel():
            raise ValueError("Context median and scale dimensions do not match.")
        self.context_dim = int(self.context_median.numel())
        self.source_manifest = source_manifest

    def curve(self, value):
        return (value.float() - self.curve_median) / self.curve_scale

    def context(self, value):
        value = value.float().reshape(-1)
        if value.numel() != self.context_dim:
            raise ValueError(
                "Expected {} context features, got {}.".format(self.context_dim, value.numel())
            )
        return (value - self.context_median) / self.context_scale

    def to_dict(self):
        return {
            "method": "source-train median/IQR",
            "curve_median": self.curve_median.reshape(-1).tolist(),
            "curve_scale": self.curve_scale.reshape(-1).tolist(),
            "context_median": self.context_median.tolist(),
            "context_scale": self.context_scale.tolist(),
            "context_dim": self.context_dim,
            "source_manifest": self.source_manifest,
        }


def battery_reference_cycle(battery, default=10):
    return int(battery.get("reference_cycle", default))


def label_valid_mask(battery):
    """Endpoint eligibility: a finite, in-range SOH label. Never used for inputs."""

    soh = battery["soh"].reshape(-1).float()
    valid = torch.isfinite(soh)
    if "label_valid" in battery:
        valid = valid & battery["label_valid"].reshape(-1).bool()
    return valid


def filter_label_valid_samples(batteries, samples):
    kept = []
    removed = 0
    masks = {}
    for bid, pos1, pos2 in samples:
        bid = str(bid)
        if bid not in masks:
            masks[bid] = label_valid_mask(batteries[bid])
        mask = masks[bid]
        if bool(mask[int(pos1)]) and bool(mask[int(pos2)]):
            kept.append((bid, int(pos1), int(pos2)))
        else:
            removed += 1
    return kept, removed


def physical_cell_id(battery, battery_id):
    barcode = str(battery.get("barcode", "") or "").strip()
    return barcode if barcode else str(battery_id)


def _sample_positions(samples, seq_len, seq_stride):
    positions = set()
    for bid, pos1, pos2 in samples:
        positions.add((str(bid), int(pos2)))
        for step in range(int(seq_len)):
            positions.add((str(bid), max(0, int(pos1) - step * int(seq_stride))))
    return sorted(positions)


def fit_source_normalizer(
    bundles,
    seq_len=10,
    seq_stride=3,
    max_curves=50000,
    seed=42,
):
    candidates_by_domain = {}
    source_manifest = []
    for bundle in bundles:
        train_samples = list(bundle.samples.get("train", []))
        domain_candidates = []
        for bid, pos in _sample_positions(train_samples, seq_len, seq_stride):
            domain_candidates.append((bundle, bid, pos))
        candidates_by_domain[bundle.name] = domain_candidates
        source_manifest.append(
            {
                "domain": bundle.name,
                "domain_id": int(bundle.domain_id),
                "train_sample_count": len(train_samples),
                "train_battery_ids": sorted({str(item[0]) for item in train_samples}),
                "normalizer_candidate_count": len(domain_candidates),
            }
        )
    if not any(candidates_by_domain.values()):
        raise ValueError("No source training positions are available for PASO normalization.")

    rng = random.Random(int(seed))
    nonempty = {key: value for key, value in candidates_by_domain.items() if value}
    if len(nonempty) == 1:
        candidates = list(next(iter(nonempty.values())))
        if len(candidates) > int(max_curves):
            candidates = rng.sample(candidates, int(max_curves))
    else:
        target_per_domain = max(
            1,
            min(
                max(len(values) for values in nonempty.values()),
                int(max_curves) // len(nonempty),
            ),
        )
        candidates = []
        for domain in sorted(nonempty):
            values = nonempty[domain]
            if len(values) >= target_per_domain:
                selected = rng.sample(values, target_per_domain)
            else:
                selected = [values[rng.randrange(len(values))] for _ in range(target_per_domain)]
            candidates.extend(selected)
        for item in source_manifest:
            item["normalizer_selected_count"] = (
                target_per_domain if item["domain"] in nonempty else 0
            )
            item["normalizer_domain_balanced"] = True
    if len(nonempty) == 1:
        selected_count = len(candidates)
        for item in source_manifest:
            item["normalizer_selected_count"] = selected_count
            item["normalizer_domain_balanced"] = False

    curves = []
    contexts = []
    for bundle, bid, pos in candidates:
        battery = bundle.batteries[bid]
        cycle = int(battery["cycles"][pos].item())
        prev_cycle = int(battery["cycles"][max(0, pos - 1)].item())
        gap = max(0, cycle - prev_cycle) if pos > 0 else 0
        curves.append(
            harmonize_curve(
                battery["curves"][pos],
                bundle.nominal_capacity_ah,
                bundle.voltage_window,
                cycle=cycle,
                reference_cycle=battery_reference_cycle(battery),
            )
        )
        contexts.append(
            harmonize_context(
                battery["stats"][pos],
                cycle,
                gap,
                bundle.nominal_capacity_ah,
                bundle.voltage_window,
                bundle.current_unit,
            )
        )

    curve_tensor = torch.stack(curves, dim=0)
    context_tensor = torch.stack(contexts, dim=0)
    curve_values = curve_tensor.permute(1, 0, 2).reshape(5, -1)
    curve_median = torch.quantile(curve_values, 0.5, dim=1)
    curve_q1 = torch.quantile(curve_values, 0.25, dim=1)
    curve_q3 = torch.quantile(curve_values, 0.75, dim=1)
    # Keep the voltage coordinate in its physically normalized [0, 1]
    # coordinate system. PASO's monotone warp explicitly uses this channel as
    # an interpolation axis; the remaining morphology channels stay robustly
    # standardized from source-training batteries only.
    curve_median[0] = 0.0
    curve_q1[0] = 0.0
    curve_q3[0] = 1.0
    context_median = torch.quantile(context_tensor, 0.5, dim=0)
    context_q1 = torch.quantile(context_tensor, 0.25, dim=0)
    context_q3 = torch.quantile(context_tensor, 0.75, dim=0)
    return RobustNormalizer(
        curve_median=curve_median,
        curve_scale=curve_q3 - curve_q1,
        context_median=context_median,
        context_scale=context_q3 - context_q1,
        source_manifest=source_manifest,
    )


class PASODataset(Dataset):
    def __init__(self, bundle, samples, normalizer, seq_len=10, seq_stride=3):
        self.bundle = bundle
        self.batteries = bundle.batteries
        self.samples = [(str(b), int(p1), int(p2)) for b, p1, p2 in samples]
        self.normalizer = normalizer
        self.seq_len = int(seq_len)
        self.seq_stride = int(seq_stride)
        self.domain_id = int(bundle.domain_id)

    def __len__(self):
        return len(self.samples)

    def _curve(self, battery, position):
        raw = harmonize_curve(
            battery["curves"][position],
            self.bundle.nominal_capacity_ah,
            self.bundle.voltage_window,
            cycle=int(battery["cycles"][position].item()),
            reference_cycle=battery_reference_cycle(battery),
        )
        return self.normalizer.curve(raw)

    def _context(self, battery_id, battery, position, previous_position=None):
        cycle = int(battery["cycles"][position].item())
        if previous_position is None or position == previous_position:
            gap = 0
        else:
            previous_cycle = int(battery["cycles"][previous_position].item())
            gap = max(0, cycle - previous_cycle)
        raw = harmonize_context(
            battery["stats"][position],
            cycle,
            gap,
            self.bundle.nominal_capacity_ah,
            self.bundle.voltage_window,
            self.bundle.current_unit,
        )
        return self.normalizer.context(raw)

    def __getitem__(self, index):
        bid, pos1, pos2 = self.samples[index]
        battery = self.batteries[bid]
        history_positions = []
        history_mask = []
        for step in range(self.seq_len - 1, -1, -1):
            raw_position = pos1 - step * self.seq_stride
            history_positions.append(max(0, raw_position))
            history_mask.append(raw_position >= 0)

        history_curves = []
        history_context = []
        history_cycles = []
        previous = None
        for position in history_positions:
            history_curves.append(self._curve(battery, position))
            history_context.append(self._context(bid, battery, position, previous))
            history_cycles.append(int(battery["cycles"][position].item()))
            previous = position

        cycle1 = int(battery["cycles"][pos1].item())
        cycle2 = int(battery["cycles"][pos2].item())
        cycle_gap = max(1, cycle2 - cycle1)
        next_context = self._context(bid, battery, pos2, pos1)
        y1 = battery["soh"][pos1].float()
        y2 = battery["soh"][pos2].float()
        capacity_key = "dq" if "dq" in battery else "capacity_ah"
        capacity1 = float(battery[capacity_key][pos1].item())
        capacity2 = float(battery[capacity_key][pos2].item())
        if capacity_key == "dq":
            capacity1 /= 1000.0
            capacity2 /= 1000.0

        return {
            "history_curves": torch.stack(history_curves, dim=0),
            "history_context": torch.stack(history_context, dim=0),
            "history_cycles": torch.tensor(history_cycles, dtype=torch.long),
            "history_mask": torch.tensor(history_mask, dtype=torch.bool),
            "next_curve": self._curve(battery, pos2),
            "next_context": next_context,
            "cycle_gap": torch.tensor([float(cycle_gap)], dtype=torch.float32),
            "y1": y1,
            "y2": y2,
            "domain_id": torch.tensor(self.domain_id, dtype=torch.long),
            "meta": {
                "dataset": self.bundle.family,
                "domain": self.bundle.name,
                "battery_id": bid,
                "cycle1": cycle1,
                "cycle2": cycle2,
                "capacity1": capacity1,
                "capacity2": capacity2,
                "nominal_capacity_ah": float(self.bundle.nominal_capacity_ah),
            },
        }


def _all_samples(bundle):
    samples = []
    for bid in sorted(bundle.batteries):
        battery = bundle.batteries[bid]
        cycles = battery["cycles"].long()
        if bundle.family == "XJTU":
            samples.extend((bid, i, i + 1) for i in range(max(0, len(cycles) - 1)))
        else:
            cycle_to_position = {int(c.item()): i for i, c in enumerate(cycles)}
            for i, cycle in enumerate(cycles[:-1]):
                next_position = cycle_to_position.get(int(cycle.item()) + 1)
                if next_position is not None:
                    samples.append((bid, i, next_position))
    samples, _ = filter_label_valid_samples(bundle.batteries, samples)
    return samples


def _bundle_from_existing(family, name, domain_id, loaders, datasets, split, cache_path, info=None):
    batteries = datasets["train"].batteries
    info = dict(info or {})
    samples = {}
    endpoint_audit = {}
    for phase in ("train", "valid", "test"):
        raw_samples = list(datasets[phase].samples)
        kept, removed = filter_label_valid_samples(batteries, raw_samples)
        samples[phase] = kept
        endpoint_audit[phase] = {
            "adjacent_pairs": len(raw_samples),
            "label_valid_pairs": len(kept),
            "pairs_without_valid_labels": int(removed),
        }
    info["label_mask_endpoint_audit"] = endpoint_audit
    nominal = None
    if family == "HUST":
        nominal = 1.1
    elif info and "nominal_capacity_ah" in info:
        nominal = float(info["nominal_capacity_ah"])
    elif family == "MIT":
        nominal = 1.1
    else:
        raise ValueError("Unable to determine nominal capacity for {}".format(name))
    return DomainBundle(
        family=family,
        name=name,
        domain_id=int(domain_id),
        batteries=batteries,
        samples=samples,
        split=split,
        nominal_capacity_ah=nominal,
        voltage_window=VOLTAGE_WINDOWS[family],
        current_unit="mA" if family in ("HUST", "TJU") else "A",
        cache_path=str(cache_path),
        dataset_info=info,
    )


def build_domain_bundles(
    roots,
    cache_dir,
    curve_len=100,
    seq_len=10,
    seq_stride=3,
    batch_size=256,
    split_mode="battery",
    split_seed=42,
    quick_debug=False,
    rebuild_cache=False,
    num_workers=0,
    hust_format="csv",
    xjtu_format="raw_csv_full",
    selected_dataset=None,
    selected_batch=0,
    cache_hash_mode="metadata",
    paper_test_ids=None,
    families=None,
    all_batches=False,
):
    if selected_dataset is None:
        requested = set(DATASET_NAMES if not families else [str(f).upper() for f in families])
    else:
        requested = {str(selected_dataset).upper()}
    single_batch = selected_dataset is not None and not all_batches
    bundles = []
    domain_id = 0
    common = dict(
        curve_len=curve_len,
        seq_len=seq_len,
        seq_stride=seq_stride,
        batch_size=batch_size,
        seed=split_seed,
        rebuild_cache=rebuild_cache,
        quick_debug=quick_debug,
        split_mode=split_mode,
        num_workers=num_workers,
        cache_hash_mode=cache_hash_mode,
    )

    if "HUST" in requested:
        loaders, datasets, split, _, cache_path = create_hust_hybrid_loaders(
            raw_root=roots["HUST"],
            cache_dir=cache_dir,
            input_format=hust_format,
            paper_test_ids=(paper_test_ids or {}).get("HUST"),
            **common
        )
        bundles.append(_bundle_from_existing("HUST", "HUST", domain_id, loaders, datasets, split, cache_path))
        domain_id += 1

    if "MIT" in requested:
        loaders, datasets, split, _, cache_path, info = create_mit_hybrid_loaders(
            raw_root=roots["MIT"],
            cache_dir=cache_dir,
            paper_test_ids=(paper_test_ids or {}).get("MIT"),
            **common
        )
        bundles.append(_bundle_from_existing("MIT", "MIT", domain_id, loaders, datasets, split, cache_path, info))
        domain_id += 1

    if "TJU" in requested:
        batches = [int(selected_batch)] if single_batch else range(3)
        for batch in batches:
            loaders, datasets, split, _, cache_path, info = create_tju_hybrid_loaders(
                raw_root=roots["TJU"],
                cache_dir=cache_dir,
                batch_index=batch,
                paper_test_ids=(paper_test_ids or {}).get("TJU_batch{}".format(batch)),
                **common
            )
            bundles.append(
                _bundle_from_existing("TJU", "TJU_batch{}".format(batch), domain_id, loaders, datasets, split, cache_path, info)
            )
            domain_id += 1

    if "XJTU" in requested:
        batches = [int(selected_batch)] if single_batch else range(6)
        for batch in batches:
            loaders, datasets, split, _, cache_path, info = create_xjtu_hybrid_loaders(
                raw_root=roots["XJTU"],
                cache_dir=cache_dir,
                batch_index=batch,
                input_format=xjtu_format,
                paper_test_ids=(paper_test_ids or {}).get("XJTU_batch{}".format(batch)),
                **common
            )
            bundles.append(
                _bundle_from_existing("XJTU", "XJTU_batch{}".format(batch), domain_id, loaders, datasets, split, cache_path, info)
            )
            domain_id += 1
    return bundles


def _phase_concat(datasets):
    if not datasets:
        return None
    return datasets[0] if len(datasets) == 1 else ConcatDataset(datasets)


def _balanced_sampler(datasets, seed, soh_bin_width=0.02):
    """Balance domains strongly and batteries/SOH regions conservatively.

    The square-root correction for battery and SOH-bin frequency avoids the
    extreme variance of exact inverse-frequency sampling while preventing long
    cells and dense mid-life regions from dominating optimization.
    """
    records = []
    for dataset in datasets:
        for bid, _, pos2 in dataset.samples:
            soh = float(dataset.batteries[str(bid)]["soh"][int(pos2)].item())
            soh_bin = int(math.floor(soh / max(float(soh_bin_width), 1e-6)))
            records.append((int(dataset.domain_id), str(bid), soh_bin))
    if not records:
        return None, {"enabled": False, "reason": "empty training set"}

    domain_counts = {}
    battery_counts = {}
    bin_counts = {}
    for domain, battery, soh_bin in records:
        domain_counts[domain] = domain_counts.get(domain, 0) + 1
        battery_counts[(domain, battery)] = battery_counts.get((domain, battery), 0) + 1
        bin_counts[(domain, soh_bin)] = bin_counts.get((domain, soh_bin), 0) + 1
    weights = []
    for domain, battery, soh_bin in records:
        weight = 1.0 / domain_counts[domain]
        weight /= math.sqrt(float(battery_counts[(domain, battery)]))
        weight /= math.sqrt(float(bin_counts[(domain, soh_bin)]))
        weights.append(weight)
    weights = np.asarray(weights, dtype=np.float64)
    weights /= max(float(np.mean(weights)), 1e-12)
    # A deterministic cap protects training from a single very rare endpoint.
    weights = np.clip(weights, 0.05, 20.0)
    generator = torch.Generator().manual_seed(int(seed))
    sampler = WeightedRandomSampler(
        weights=torch.as_tensor(weights, dtype=torch.double),
        num_samples=len(weights),
        replacement=True,
        generator=generator,
    )
    audit = {
        "enabled": True,
        "method": "inverse-domain x inverse-sqrt-battery x inverse-sqrt-SOH-bin",
        "soh_bin_width": float(soh_bin_width),
        "weight_min": float(weights.min()),
        "weight_max": float(weights.max()),
        "domain_sample_counts": {str(key): int(value) for key, value in sorted(domain_counts.items())},
        "battery_strata": int(len(battery_counts)),
        "soh_strata": int(len(bin_counts)),
    }
    return sampler, audit


def _quick_subset(samples, limit, seed):
    samples = list(samples)
    if len(samples) <= int(limit):
        return samples
    rng = random.Random(int(seed))
    chosen = rng.sample(range(len(samples)), int(limit))
    return [samples[index] for index in sorted(chosen)]


def _sample_signature(samples):
    identities = sorted(
        "{}|{}|{}".format(str(bid), int(pos1), int(pos2))
        for bid, pos1, pos2 in samples
    )
    digest = hashlib.sha256("\n".join(identities).encode("utf-8")).hexdigest()
    return {
        "count": len(identities),
        "battery_ids": sorted({identity.split("|", 1)[0] for identity in identities}),
        "sha256": digest,
        "preview": identities[:5],
    }


def _overlap_report(left, right):
    overlap = left & right
    return {
        "count": int(len(overlap)),
        "fraction_of_left": float(len(overlap) / max(1, len(left))),
        "fraction_of_right": float(len(overlap) / max(1, len(right))),
        "examples": [list(item) if isinstance(item, tuple) else item for item in sorted(overlap)[:5]],
    }


def _split_audit_samples(samples, seq_len=10, seq_stride=3, physical_ids=None):
    phase_sets = {
        phase: {(str(bid), int(pos1), int(pos2)) for bid, pos1, pos2 in samples[phase]}
        for phase in ("train", "valid", "test")
    }
    battery_sets = {
        phase: {str(item[0]) for item in phase_sets[phase]}
        for phase in phase_sets
    }
    endpoint_sets = {
        phase: {
            (str(bid), int(position))
            for bid, pos1, pos2 in samples[phase]
            for position in (pos1, pos2)
        }
        for phase in phase_sets
    }
    input_position_sets = {
        phase: set(_sample_positions(samples[phase], seq_len, seq_stride))
        for phase in phase_sets
    }
    physical_ids = physical_ids or {}
    physical_sets = {
        phase: {physical_ids.get(bid, bid) for bid in battery_sets[phase]}
        for phase in phase_sets
    }
    comparisons = (("train", "valid"), ("train", "test"), ("valid", "test"))
    report = {
        "sample_overlap_counts": {
            "{}_{}".format(left, right): len(phase_sets[left] & phase_sets[right])
            for left, right in comparisons
        },
        "battery_overlap_counts": {
            "{}_{}".format(left, right): len(battery_sets[left] & battery_sets[right])
            for left, right in comparisons
        },
        "physical_cell_overlap_counts": {
            "{}_{}".format(left, right): len(physical_sets[left] & physical_sets[right])
            for left, right in comparisons
        },
        "physical_cell_id_source": "barcode when available, otherwise battery_id",
        "endpoint_overlap": {
            "{}_{}".format(left, right): _overlap_report(endpoint_sets[left], endpoint_sets[right])
            for left, right in comparisons
        },
        "input_history_overlap": {
            "{}_{}".format(left, right): _overlap_report(
                input_position_sets[left], input_position_sets[right]
            )
            for left, right in comparisons
        },
        "phase_endpoint_counts": {phase: len(values) for phase, values in endpoint_sets.items()},
        "phase_input_position_counts": {
            phase: len(values) for phase, values in input_position_sets.items()
        },
    }
    report["battery_disjoint"] = not any(report["battery_overlap_counts"].values())
    report["physical_cell_disjoint"] = not any(report["physical_cell_overlap_counts"].values())
    report["endpoint_disjoint"] = not any(
        value["count"] for value in report["endpoint_overlap"].values()
    )
    report["input_history_disjoint"] = not any(
        value["count"] for value in report["input_history_overlap"].values()
    )
    report["primary_claim_eligible"] = bool(
        report["battery_disjoint"]
        and report["physical_cell_disjoint"]
        and report["endpoint_disjoint"]
        and report["input_history_disjoint"]
    )
    return report


def _physical_id_map(bundle):
    return {
        str(bid): physical_cell_id(battery, bid) for bid, battery in bundle.batteries.items()
    }


def _split_audit(bundle, seq_len=10, seq_stride=3):
    return _split_audit_samples(
        bundle.samples,
        seq_len=seq_len,
        seq_stride=seq_stride,
        physical_ids=_physical_id_map(bundle),
    )


def _cohort_audit_by_phase(bundle, samples_by_phase):
    """Attribute pre-split target-dependent filtering counts to battery phases.

    Counts are available per battery from the extractor. Battery-disjoint phases
    therefore permit an exact train/validation/test attribution. No rejected
    cycle is silently discarded from the audit trail.
    """

    filtering_applied = str(bundle.family).upper() in ("MIT", "TJU", "XJTU")
    result = {
        "target_dependent_filtering_applied": False,
        "label_mask_applied": filtering_applied,
        "policy": (
            "Label masking: every extractable cycle stays in the input history; SOH labels "
            "outside the valid range are masked and only exclude scoring/training endpoints. "
            "Numeric extractor counters are summed over the batteries assigned to each phase."
            if filtering_applied
            else "No SOH label mask is applied by this extractor."
        ),
        "by_phase": {},
    }
    for phase in ("train", "valid", "test"):
        battery_ids = sorted({str(sample[0]) for sample in samples_by_phase[phase]})
        totals = {}
        missing = []
        for battery_id in battery_ids:
            battery = bundle.batteries.get(battery_id, {})
            audit = battery.get("cohort_filter_audit", {})
            if not audit and filtering_applied:
                missing.append(battery_id)
                continue
            for key, value in audit.items():
                if isinstance(value, (int, float)):
                    totals[key] = totals.get(key, 0) + int(value)
        result["by_phase"][phase] = {
            "battery_ids": battery_ids,
            "totals": totals,
            "batteries_without_filter_counters": missing,
        }
    return result


def create_paso_loaders(
    roots,
    cache_dir,
    experiment="single",
    dataset="HUST",
    batch=0,
    holdout_dataset=None,
    curve_len=100,
    seq_len=10,
    seq_stride=3,
    batch_size=256,
    split_mode="battery",
    split_seed=42,
    training_seed=42,
    quick_debug=False,
    rebuild_cache=False,
    num_workers=0,
    hust_format="csv",
    xjtu_format="raw_csv_full",
    balanced_sampling=True,
    soh_bin_width=0.02,
    cache_hash_mode="metadata",
    paper_split_manifest=None,
    families=None,
    holdout_batch=None,
):
    experiment = str(experiment).lower()
    if experiment not in ("single", "joint", "lodo", "lopo"):
        raise ValueError("Unsupported experiment: {}".format(experiment))
    selected = str(dataset).upper() if experiment in ("single", "lopo") else None
    if experiment == "lopo":
        if selected not in ("TJU", "XJTU") or holdout_batch is None:
            raise ValueError("LOPO needs --dataset TJU|XJTU and --holdout_batch.")
    effective_split = "battery" if experiment in ("lodo", "lopo") else split_mode
    paper_test_ids, paper_manifest_audit = load_paper_split_manifest(paper_split_manifest)
    bundles = build_domain_bundles(
        roots=roots,
        cache_dir=cache_dir,
        curve_len=curve_len,
        seq_len=seq_len,
        seq_stride=seq_stride,
        batch_size=batch_size,
        split_mode=effective_split,
        split_seed=split_seed,
        quick_debug=quick_debug,
        rebuild_cache=rebuild_cache,
        num_workers=num_workers,
        hust_format=hust_format,
        xjtu_format=xjtu_format,
        selected_dataset=selected,
        selected_batch=batch,
        cache_hash_mode=cache_hash_mode,
        paper_test_ids=paper_test_ids,
        families=families,
        all_batches=(experiment == "lopo"),
    )

    if effective_split in ("battery", "paper"):
        for bundle in bundles:
            audit = _split_audit(bundle, seq_len=seq_len, seq_stride=seq_stride)
            if not audit["primary_claim_eligible"]:
                raise ValueError(
                    "Scientifically disjoint split violation in {}: {}".format(
                        bundle.name, audit
                    )
                )

    holdout = str(holdout_dataset).upper() if holdout_dataset else None
    if experiment == "lodo" and holdout not in DATASET_NAMES:
        raise ValueError("--holdout_dataset is required for LODO.")
    if experiment == "lodo":
        source_bundles = [b for b in bundles if b.family != holdout]
        target_bundles = [b for b in bundles if b.family == holdout]
    elif experiment == "lopo":
        holdout_name = "{}_batch{}".format(selected, int(holdout_batch))
        source_bundles = [b for b in bundles if b.name != holdout_name]
        target_bundles = [b for b in bundles if b.name == holdout_name]
        if len(target_bundles) != 1:
            raise ValueError("LOPO holdout {} not found.".format(holdout_name))
    else:
        source_bundles = bundles
        target_bundles = []
    transfer = experiment in ("lodo", "lopo")

    if quick_debug:
        phase_limits = {"train": 256, "valid": 128, "test": 128}
        for domain_offset, bundle in enumerate(source_bundles):
            for phase_offset, phase in enumerate(("train", "valid", "test")):
                bundle.samples[phase] = _quick_subset(
                    bundle.samples[phase],
                    phase_limits[phase],
                    split_seed + 1009 * domain_offset + 37 * phase_offset,
                )

    normalizer = fit_source_normalizer(
        source_bundles,
        seq_len=seq_len,
        seq_stride=seq_stride,
        max_curves=5000 if quick_debug else 50000,
        seed=split_seed,
    )

    phase_datasets = {"train": [], "valid": [], "test": []}
    per_domain = {}
    for bundle in source_bundles:
        per_domain[bundle.name] = {}
        for phase in ("train", "valid", "test"):
            ds = PASODataset(
                bundle,
                bundle.samples[phase],
                normalizer,
                seq_len,
                seq_stride,
            )
            phase_datasets[phase].append(ds)
            per_domain[bundle.name][phase] = ds

    effective_lodo_test = {}
    if transfer:
        phase_datasets["test"] = []
        for domain_offset, bundle in enumerate(target_bundles):
            all_samples = _all_samples(bundle)
            if quick_debug:
                all_samples = _quick_subset(
                    all_samples, 128, split_seed + 7919 + domain_offset
                )
            effective_lodo_test[bundle.name] = list(all_samples)
            ds = PASODataset(
                bundle,
                all_samples,
                normalizer,
                seq_len,
                seq_stride,
            )
            phase_datasets["test"].append(ds)
            per_domain[bundle.name] = {"train": None, "valid": None, "test": ds}

    train_dataset = _phase_concat(phase_datasets["train"])
    valid_dataset = _phase_concat(phase_datasets["valid"])
    test_dataset = _phase_concat(phase_datasets["test"])
    if train_dataset is None or len(train_dataset) == 0:
        raise ValueError("PASO training set is empty.")

    sampler = None
    sampler_audit = {"enabled": False, "reason": "disabled by configuration"}
    shuffle = True
    if balanced_sampling:
        sampler, sampler_audit = _balanced_sampler(
            phase_datasets["train"], training_seed, soh_bin_width=soh_bin_width
        )
        shuffle = False
    loader_kwargs = {
        "batch_size": int(batch_size),
        "num_workers": int(num_workers),
        "pin_memory": torch.cuda.is_available(),
        "persistent_workers": int(num_workers) > 0,
    }
    training_generator = torch.Generator().manual_seed(int(training_seed))
    loaders = {
        "train": DataLoader(
            train_dataset,
            shuffle=shuffle,
            sampler=sampler,
            generator=training_generator,
            **loader_kwargs
        ),
        "valid": DataLoader(valid_dataset, shuffle=False, **loader_kwargs),
        "test": DataLoader(test_dataset, shuffle=False, **loader_kwargs),
    }

    effective_domain_samples = {}
    target_names = {bundle.name for bundle in target_bundles}
    for bundle in bundles:
        if transfer and bundle.name in target_names:
            effective_domain_samples[bundle.name] = {
                "train": [],
                "valid": [],
                "test": effective_lodo_test.get(bundle.name, []),
            }
        elif transfer:
            effective_domain_samples[bundle.name] = {
                "train": list(bundle.samples["train"]),
                "valid": list(bundle.samples["valid"]),
                "test": [],
            }
        else:
            effective_domain_samples[bundle.name] = {
                phase: list(bundle.samples[phase]) for phase in ("train", "valid", "test")
            }

    domain_audits = {
        b.name: _split_audit_samples(
            effective_domain_samples[b.name],
            seq_len=seq_len,
            seq_stride=seq_stride,
            physical_ids=_physical_id_map(b),
        )
        for b in bundles
    }
    fallback_domains = [
        b.name for b in bundles if b.split.get("test_rule_fallback_used", False)
    ]
    externally_attested_mapping = bool(paper_manifest_audit.get("mapping_certified", False))
    uncertified_paper_domains = [
        b.name
        for b in bundles
        if not (
            b.split.get("paper_mapping_certified", False)
            and (b.name not in paper_test_ids or externally_attested_mapping)
        )
    ]
    primary_claim_eligible = bool(
        not quick_debug
        and not fallback_domains
        and all(audit["primary_claim_eligible"] for audit in domain_audits.values())
    )
    paper_comparison_eligible = bool(
        not transfer
        and effective_split == "paper"
        and not quick_debug
        and not fallback_domains
        and not uncertified_paper_domains
        and primary_claim_eligible
    )
    ineligibility_reasons = []
    if quick_debug:
        ineligibility_reasons.append("quick_debug_subsampling")
    if fallback_domains:
        ineligibility_reasons.append(
            "paper_test_rule_fallback:{}".format(",".join(fallback_domains))
        )
    leaking_domains = [
        name for name, audit in domain_audits.items() if not audit["primary_claim_eligible"]
    ]
    if leaking_domains:
        ineligibility_reasons.append(
            "non_disjoint_splits:{}".format(",".join(leaking_domains))
        )

    manifest = {
        "integrity_schema_version": INTEGRITY_SCHEMA_VERSION,
        "evaluation_schema_version": EVALUATION_SCHEMA_VERSION,
        "experiment": experiment,
        "requested_dataset": selected,
        "holdout_dataset": holdout,
        "holdout_batch": None if holdout_batch is None else int(holdout_batch),
        "families": None if not families else [str(f).upper() for f in families],
        "split_mode": effective_split,
        "split_seed": int(split_seed),
        "training_seed": int(training_seed),
        "paper_split_manifest": paper_manifest_audit,
        "source_domains": [b.name for b in source_bundles],
        "target_domains": [b.name for b in target_bundles],
        "domains": {
            b.name: {
                "family": b.family,
                "domain_id": int(b.domain_id),
                "effective_role": "target" if b.name in target_names else "source",
                "cache_path": b.cache_path,
                "dataset_info": b.dataset_info,
                "split": b.split,
                "sample_counts": {
                    phase: len(effective_domain_samples[b.name][phase])
                    for phase in ("train", "valid", "test")
                },
                "sample_identities": {
                    phase: _sample_signature(effective_domain_samples[b.name][phase])
                    for phase in ("train", "valid", "test")
                },
                "original_split_leakage_audit": _split_audit(
                    b, seq_len=seq_len, seq_stride=seq_stride
                ),
                "leakage_audit": domain_audits[b.name],
                "cohort_filter_audit_by_phase": _cohort_audit_by_phase(
                    b, effective_domain_samples[b.name]
                ),
                "effective_test_uses_all_target_pairs": bool(
                    transfer and b.name in target_names
                ),
            }
            for b in bundles
        },
        "aggregate_counts": {
            "train": len(train_dataset),
            "valid": len(valid_dataset),
            "test": len(test_dataset),
        },
        "normalization_source_domains": [item["domain"] for item in normalizer.source_manifest],
        "context_dim": int(normalizer.context_dim),
        "training_sampler": sampler_audit,
        "leakage_audit": domain_audits,
        "primary_claim_eligible": primary_claim_eligible,
        "primary_claim_ineligibility_reasons": ineligibility_reasons,
        "paper_comparison_eligible": paper_comparison_eligible,
        "paper_comparison_scope": (
            "Paper test-battery mapping only. Validation is battery-disjoint and may differ "
            "from a reference implementation that used sample-level validation."
        ),
        "paper_comparison_ineligibility_reasons": (
            ineligibility_reasons
            + (["transfer_is_not_a_within_dataset_paper_comparison"] if transfer else [])
            + (["split_mode_is_not_paper"] if effective_split != "paper" else [])
            + (
                ["uncertified_paper_test_mapping:{}".format(",".join(uncertified_paper_domains))]
                if uncertified_paper_domains
                else []
            )
        ),
        "lodo_guarantees": {
            "target_used_for_normalization": bool(
                set(b.name for b in target_bundles)
                & set(item["domain"] for item in normalizer.source_manifest)
            ),
            "target_used_for_pretraining": False if transfer else None,
            "target_used_for_model_selection": False if transfer else None,
            "target_used_for_calibration": False if transfer else None,
        },
    }
    return loaders, {"train": train_dataset, "valid": valid_dataset, "test": test_dataset}, per_domain, normalizer, manifest


def save_paso_data_artifacts(run_dir, normalizer, manifest):
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "normalizers.json").write_text(
        json.dumps(normalizer.to_dict(), indent=2), encoding="utf-8"
    )
    (run_dir / "split.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
