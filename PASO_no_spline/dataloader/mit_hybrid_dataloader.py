import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

try:
    from sklearn.model_selection import train_test_split
except ImportError:  # pragma: no cover
    train_test_split = None

try:
    from utils.mit_curve_extraction import (
        MIT_NOMINAL_CAPACITY_AH,
        build_mit_cache,
        default_cache_path,
    )
except ImportError:  # pragma: no cover
    from ..utils.mit_curve_extraction import (
        MIT_NOMINAL_CAPACITY_AH,
        build_mit_cache,
        default_cache_path,
    )


def _battery_sort_key(cache_payload, battery_id):
    battery = cache_payload["batteries"][battery_id]
    return (
        str(battery.get("batch_name", "")),
        int(battery.get("paper_battery_number", 0)),
        str(battery_id),
    )


def _ordered_battery_ids(cache_payload, battery_ids):
    return sorted(
        [str(bid) for bid in battery_ids],
        key=lambda bid: _battery_sort_key(cache_payload, bid),
    )


def _sample_battery_ids(samples):
    return sorted({str(item[0]) for item in samples})


def make_mit_split(
    cache_payload,
    battery_ids,
    seed=42,
    valid_fraction=0.1,
    test_ids=None,
    allow_test_fallback=False,
):
    battery_ids = _ordered_battery_ids(cache_payload, battery_ids)
    test = []
    train_candidates = []
    declared_test = set(str(value) for value in test_ids) if test_ids is not None else None
    for bid in battery_ids:
        paper_number = int(cache_payload["batteries"][bid].get("paper_battery_number", 0))
        if (declared_test is not None and bid in declared_test) or (
            declared_test is None and paper_number > 0 and paper_number % 5 == 0
        ):
            test.append(bid)
        else:
            train_candidates.append(bid)

    fallback_used = False
    if not test and allow_test_fallback and len(battery_ids) >= 2:
        test = [battery_ids[-1]]
        train_candidates = battery_ids[:-1]
        fallback_used = True
    elif not test:
        raise ValueError("The MIT paper test rule selected no batteries.")

    rng = random.Random(seed)
    shuffled = train_candidates[:]
    rng.shuffle(shuffled)
    if len(shuffled) <= 1:
        valid = []
        train = sorted(shuffled)
    else:
        n_valid = max(1, int(round(len(shuffled) * float(valid_fraction))))
        n_valid = min(n_valid, len(shuffled) - 1)
        valid = sorted(shuffled[:n_valid])
        train = sorted(shuffled[n_valid:])

    return {
        "train": train,
        "valid": valid,
        "test": sorted(test),
        "test_rule_fallback_used": fallback_used,
        "paper_mapping_certified": test_ids is not None,
    }


def check_split(split):
    train = set(split["train"])
    valid = set(split["valid"])
    test = set(split["test"])
    overlaps = {
        "train_valid": sorted(train & valid),
        "train_test": sorted(train & test),
        "valid_test": sorted(valid & test),
    }
    if any(overlaps.values()):
        raise ValueError("Battery-level split overlaps found: {}".format(overlaps))


def collect_consecutive_samples(cache_payload, battery_ids):
    batteries = cache_payload["batteries"]
    samples = []
    for bid in _ordered_battery_ids(cache_payload, [x for x in battery_ids if str(x) in batteries]):
        cycles = batteries[bid]["cycles"].long()
        cycle_to_pos = {int(c.item()): i for i, c in enumerate(cycles)}
        for i, cycle in enumerate(cycles[:-1]):
            next_cycle = int(cycle.item()) + 1
            if next_cycle in cycle_to_pos:
                samples.append((bid, i, cycle_to_pos[next_cycle]))
    return samples


def make_mit_paper_sample_split(
    cache_payload,
    battery_ids,
    valid_fraction=0.2,
    split_seed=420,
):
    battery_ids = _ordered_battery_ids(cache_payload, battery_ids)
    test = []
    train_candidates = []
    paper_order = []
    for bid in battery_ids:
        battery = cache_payload["batteries"][bid]
        paper_number = int(battery.get("paper_battery_number", 0))
        paper_order.append(
            {
                "battery_id": bid,
                "batch_name": str(battery.get("batch_name", "")),
                "paper_battery_number": paper_number,
                "source_json": str(battery.get("source_json", "")),
            }
        )
        if paper_number > 0 and paper_number % 5 == 0:
            test.append(bid)
        else:
            train_candidates.append(bid)

    if not test and len(battery_ids) >= 2:
        test = [battery_ids[-1]]
        train_candidates = battery_ids[:-1]

    candidate_samples = collect_consecutive_samples(cache_payload, train_candidates)
    test_samples = collect_consecutive_samples(cache_payload, test)

    if len(candidate_samples) <= 1:
        train_samples = candidate_samples
        valid_samples = []
    elif train_test_split is not None:
        train_samples, valid_samples = train_test_split(
            candidate_samples,
            test_size=float(valid_fraction),
            random_state=int(split_seed),
            shuffle=True,
        )
    else:
        n_samples = len(candidate_samples)
        n_valid = int(math.ceil(float(valid_fraction) * n_samples))
        n_valid = min(max(1, n_valid), n_samples - 1)
        rng = np.random.RandomState(int(split_seed))
        permutation = rng.permutation(n_samples)
        valid_indices = permutation[:n_valid]
        train_indices = permutation[n_valid:]
        valid_samples = [candidate_samples[int(i)] for i in valid_indices]
        train_samples = [candidate_samples[int(i)] for i in train_indices]

    sample_splits = {
        "train": list(train_samples),
        "valid": list(valid_samples),
        "test": list(test_samples),
    }
    split = {
        "mode": "paper_sample",
        "description": (
            "MIT split following the original PINN4SOH MIT protocol as closely "
            "as possible on raw JSON files: batteries are ordered within each "
            "MIT protocol group, paper_battery_number % 5 == 0 is held out for "
            "testing, and remaining consecutive-cycle samples are split into "
            "train/validation by train_test_split."
        ),
        "paper_test_rule": "paper_battery_number % 5 == 0",
        "paper_order": paper_order,
        "paper_test_battery_ids": sorted(test),
        "train_candidate_battery_ids": sorted(train_candidates),
        "train_battery_ids": _sample_battery_ids(train_samples),
        "valid_battery_ids": _sample_battery_ids(valid_samples),
        "test_battery_ids": _sample_battery_ids(test_samples),
        "sample_counts": {phase: len(items) for phase, items in sample_splits.items()},
        "valid_fraction": float(valid_fraction),
        "split_seed": int(split_seed),
        "sklearn_train_test_split": train_test_split is not None,
        "fallback_is_sklearn_shuffle_compatible": train_test_split is None,
        "nominal_capacity_ah": float(MIT_NOMINAL_CAPACITY_AH),
    }
    return split, sample_splits


def check_paper_sample_split(split, sample_splits):
    test = set(split["paper_test_battery_ids"])
    train_candidates = set(split["train_candidate_battery_ids"])
    if test & train_candidates:
        raise ValueError("Paper MIT train/test battery overlap found.")

    train_samples = set(sample_splits["train"])
    valid_samples = set(sample_splits["valid"])
    test_samples = set(sample_splits["test"])
    overlaps = {
        "train_valid": sorted(train_samples & valid_samples)[:5],
        "train_test": sorted(train_samples & test_samples)[:5],
        "valid_test": sorted(valid_samples & test_samples)[:5],
    }
    if any(overlaps.values()):
        raise ValueError("Sample-level split overlaps found: {}".format(overlaps))


def fit_train_normalizers(cache_payload, train_ids):
    batteries = cache_payload["batteries"]
    if not train_ids:
        raise ValueError("Cannot fit normalizers without train batteries.")

    stats = torch.cat([batteries[bid]["stats"] for bid in train_ids], dim=0).float()
    curves = torch.cat([batteries[bid]["curves"] for bid in train_ids], dim=0).float()

    stats_mean = stats.mean(dim=0)
    stats_std = stats.std(dim=0, unbiased=False)
    stats_std = torch.where(stats_std < 1e-6, torch.ones_like(stats_std), stats_std)

    curve_mean = curves.mean(dim=(0, 2), keepdim=True)
    curve_std = curves.std(dim=(0, 2), keepdim=True, unbiased=False)
    curve_std = torch.where(curve_std < 1e-6, torch.ones_like(curve_std), curve_std)

    return {
        "stats_mean": stats_mean,
        "stats_std": stats_std,
        "curve_mean": curve_mean,
        "curve_std": curve_std,
        "train_ids": list(train_ids),
    }


def fit_sample_normalizers(cache_payload, sample_items, seq_len=10, seq_stride=3):
    batteries = cache_payload["batteries"]
    if not sample_items:
        raise ValueError("Cannot fit normalizers without train samples.")

    stat_positions = set()
    curve_positions = set()
    for bid, pos1, pos2 in sample_items:
        for pos in (int(pos1), int(pos2)):
            stat_positions.add((bid, pos))
            for step in range(int(seq_len) - 1, -1, -1):
                source_pos = max(0, pos - step * int(seq_stride))
                curve_positions.add((bid, source_pos))

    stats = torch.stack(
        [batteries[bid]["stats"][pos] for bid, pos in sorted(stat_positions)],
        dim=0,
    ).float()
    curves = torch.stack(
        [batteries[bid]["curves"][pos] for bid, pos in sorted(curve_positions)],
        dim=0,
    ).float()

    stats_mean = stats.mean(dim=0)
    stats_std = stats.std(dim=0, unbiased=False)
    stats_std = torch.where(stats_std < 1e-6, torch.ones_like(stats_std), stats_std)

    curve_mean = curves.mean(dim=(0, 2), keepdim=True)
    curve_std = curves.std(dim=(0, 2), keepdim=True, unbiased=False)
    curve_std = torch.where(curve_std < 1e-6, torch.ones_like(curve_std), curve_std)

    return {
        "stats_mean": stats_mean,
        "stats_std": stats_std,
        "curve_mean": curve_mean,
        "curve_std": curve_std,
        "train_ids": _sample_battery_ids(sample_items),
    }


def serialize_normalizers(normalizers):
    return {
        "stats_mean": normalizers["stats_mean"].cpu().tolist(),
        "stats_std": normalizers["stats_std"].cpu().tolist(),
        "curve_mean": normalizers["curve_mean"].reshape(-1).cpu().tolist(),
        "curve_std": normalizers["curve_std"].reshape(-1).cpu().tolist(),
        "train_ids": normalizers["train_ids"],
    }


class MITHybridDataset(Dataset):
    def __init__(
        self,
        cache_payload,
        battery_ids=None,
        normalizers=None,
        seq_len=10,
        seq_stride=3,
        sample_items=None,
    ):
        self.cache_payload = cache_payload
        self.batteries = cache_payload["batteries"]
        if sample_items is None:
            self.battery_ids = _ordered_battery_ids(
                cache_payload,
                [bid for bid in battery_ids if bid in self.batteries],
            )
            self.samples = collect_consecutive_samples(cache_payload, self.battery_ids)
        else:
            self.samples = [
                (str(bid), int(pos1), int(pos2))
                for bid, pos1, pos2 in sample_items
                if str(bid) in self.batteries
            ]
            self.battery_ids = _sample_battery_ids(self.samples)
        self.normalizers = normalizers
        self.seq_len = int(seq_len)
        self.seq_stride = int(seq_stride)

    def __len__(self):
        return len(self.samples)

    def _normalize_stats(self, stats):
        return (stats.float() - self.normalizers["stats_mean"]) / self.normalizers["stats_std"]

    def _normalize_curves(self, curves):
        return (curves.float() - self.normalizers["curve_mean"]) / self.normalizers["curve_std"]

    def _sequence_for_position(self, battery, position):
        positions = []
        for step in range(self.seq_len - 1, -1, -1):
            source_pos = position - step * self.seq_stride
            positions.append(max(0, source_pos))
        curves = battery["curves"][positions]
        return self._normalize_curves(curves)

    def _meta(self, bid, battery, position):
        return {
            "battery_id": bid,
            "cycle": int(battery["cycles"][position].item()),
            "capacity_ah": float(battery["capacity_ah"][position].item()),
            "nominal_capacity_ah": float(battery["nominal_capacity_ah"]),
            "source_file": str(battery["source_file"]),
            "source_json": str(battery.get("source_json", "")),
            "batch_name": str(battery.get("batch_name", "")),
            "paper_battery_number": int(battery.get("paper_battery_number", 0)),
        }

    def __getitem__(self, index):
        bid, pos1, pos2 = self.samples[index]
        battery = self.batteries[bid]
        return {
            "x1": self._normalize_stats(battery["stats"][pos1]),
            "curve1": self._sequence_for_position(battery, pos1),
            "y1": battery["soh"][pos1].float(),
            "x2": self._normalize_stats(battery["stats"][pos2]),
            "curve2": self._sequence_for_position(battery, pos2),
            "y2": battery["soh"][pos2].float(),
            "meta1": self._meta(bid, battery, pos1),
            "meta2": self._meta(bid, battery, pos2),
        }


def save_split(split, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(split, indent=2), encoding="utf-8")


def create_mit_hybrid_loaders(
    raw_root,
    cache_dir,
    curve_len=100,
    seq_len=10,
    seq_stride=3,
    batch_size=256,
    seed=42,
    rebuild_cache=False,
    quick_debug=False,
    valid_fraction=0.1,
    split_mode="battery",
    paper_valid_fraction=0.2,
    paper_split_seed=420,
    num_workers=0,
    cache_hash_mode="metadata",
    paper_test_ids=None,
):
    max_batteries = 2 if quick_debug else None
    cache_path = default_cache_path(
        cache_dir,
        curve_len=curve_len,
        max_batteries=max_batteries,
    )
    cache_payload = build_mit_cache(
        raw_root=raw_root,
        cache_path=cache_path,
        curve_len=curve_len,
        rebuild=rebuild_cache,
        max_batteries=max_batteries,
        cache_hash_mode=cache_hash_mode,
    )

    battery_ids = sorted(cache_payload["batteries"].keys())
    split_mode = str(split_mode).lower()
    if split_mode in ("battery", "battery_level", "paper"):
        is_paper = split_mode == "paper"
        split = make_mit_split(
            cache_payload=cache_payload,
            battery_ids=battery_ids,
            seed=seed,
            valid_fraction=paper_valid_fraction if is_paper else valid_fraction,
            test_ids=paper_test_ids,
            allow_test_fallback=quick_debug,
        )
        split["mode"] = "paper_battery_disjoint" if is_paper else "battery"
        split["paper_test_compatibility"] = (
            "externally certified battery IDs"
            if paper_test_ids is not None
            else "derived paper_battery_number modulo rule; not externally certified"
        )
        split["validation_protocol"] = "battery-disjoint"
        check_split(split)
        normalizers = fit_train_normalizers(cache_payload, split["train"])
        datasets = {
            phase: MITHybridDataset(
                cache_payload=cache_payload,
                battery_ids=split[phase],
                normalizers=normalizers,
                seq_len=seq_len,
                seq_stride=seq_stride,
            )
            for phase in ("train", "valid", "test")
        }
    elif split_mode in ("paper_legacy", "paper_sample_legacy"):
        split, sample_splits = make_mit_paper_sample_split(
            cache_payload=cache_payload,
            battery_ids=battery_ids,
            valid_fraction=paper_valid_fraction,
            split_seed=paper_split_seed,
        )
        check_paper_sample_split(split, sample_splits)
        normalizers = fit_sample_normalizers(
            cache_payload,
            sample_splits["train"],
            seq_len=seq_len,
            seq_stride=seq_stride,
        )
        datasets = {
            phase: MITHybridDataset(
                cache_payload=cache_payload,
                sample_items=sample_splits[phase],
                normalizers=normalizers,
                seq_len=seq_len,
                seq_stride=seq_stride,
            )
            for phase in ("train", "valid", "test")
        }
    else:
        raise ValueError("Unsupported MIT split_mode: {}".format(split_mode))

    generator = torch.Generator()
    generator.manual_seed(int(seed))
    loaders = {
        "train": DataLoader(
            datasets["train"],
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            drop_last=False,
            generator=generator,
        ),
        "valid": DataLoader(
            datasets["valid"],
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            drop_last=False,
        ),
        "test": DataLoader(
            datasets["test"],
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            drop_last=False,
        ),
    }

    batch_counts = {}
    for bid in battery_ids:
        batch_name = str(cache_payload["batteries"][bid].get("batch_name", "unknown"))
        batch_counts[batch_name] = batch_counts.get(batch_name, 0) + 1
    dataset_info = {
        "source": "MIT raw JSON",
        "nominal_capacity_ah": float(MIT_NOMINAL_CAPACITY_AH),
        "raw_root": str(raw_root),
        "source_json_count": int(cache_payload.get("source_json_count", len(battery_ids))),
        "processed_battery_count": int(cache_payload.get("processed_battery_count", len(battery_ids))),
        "batch_counts": batch_counts,
        "skipped": cache_payload.get("skipped", []),
        "cache_provenance": cache_payload.get("cache_provenance", {}),
        "cohort_filter_audit": cache_payload.get("cohort_filter_audit", {}),
        "duration_feature_policy": cache_payload.get("duration_feature_policy", ""),
    }
    return loaders, datasets, split, normalizers, cache_path, dataset_info
