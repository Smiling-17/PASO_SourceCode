import inspect
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch

from PASO_no_spline.Model.ProtocolAdaptiveObserver import (
    PASO_SIZES,
    PASO_VARIANTS,
    build_paso,
    count_fixed_coefficients,
    count_trainable_parameters,
    model_storage_report,
)
from PASO_no_spline.dataloader.paso_dataloader import (
    _split_audit_samples,
    harmonize_curve,
    load_paper_split_manifest,
)
from PASO_no_spline.dataloader.tju_hybrid_dataloader import make_tju_split
from PASO_no_spline.main_PASO import run_signature
from PASO_no_spline.utils.data_integrity import (
    build_source_provenance,
    validate_cache_provenance,
)
from PASO_no_spline.utils.paso_objectives import (
    CORE_OBJECTIVE_COMPONENTS,
    beta_gaussian_nll,
    compute_paso_loss,
)


EXPECTED_PASO_M_PARAMETERS = 8118
PAPER_ABLATIONS = ("no_warp", "no_local", "fixed_gain", "no_recovery")


def synthetic_batch(batch=3, steps=5, length=40):
    history = torch.randn(batch, steps, 5, length)
    history[:, :, 0] = torch.linspace(0.0, 1.0, length)
    next_curve = torch.randn(batch, 5, length)
    next_curve[:, 0] = torch.linspace(0.0, 1.0, length)
    mask = torch.ones(batch, steps, dtype=torch.bool)
    mask[0, :2] = False
    return {
        "history_curves": history,
        "history_context": torch.randn(batch, steps, 21),
        "history_cycles": torch.arange(steps).repeat(batch, 1) * 3 + 1,
        "history_mask": mask,
        "next_curve": next_curve,
        "next_context": torch.randn(batch, 21),
        "cycle_gap": torch.arange(1, batch + 1, dtype=torch.float32).reshape(-1, 1),
        "y1": 0.85 + 0.10 * torch.rand(batch, 1),
        "y2": 0.84 + 0.10 * torch.rand(batch, 1),
        "domain_id": torch.zeros(batch, dtype=torch.long),
    }


def forward(model, batch):
    return model(
        batch["history_curves"],
        batch["history_context"],
        batch["history_cycles"],
        batch["history_mask"],
        batch["next_curve"],
        batch["next_context"],
        batch["cycle_gap"],
    )


def loss_args(variant="full"):
    return SimpleNamespace(
        variant=variant,
        beta_nll=0.5,
        gate_temperature=0.01,
        gate_warmup_epochs=10,
        lambda_observation=0.25,
        lambda_dynamics=0.50,
        lambda_gate=0.05,
    )


def test_primary_model_is_only_paso_m_and_has_frozen_budget():
    assert PASO_SIZES == ("M",)
    model = build_paso(size="M", curve_length=40)
    assert count_trainable_parameters(model) == EXPECTED_PASO_M_PARAMETERS
    assert count_fixed_coefficients(model) == 0


def test_architecture_manifest_matches_runtime_model():
    manifest_path = Path(__file__).resolve().parents[1] / "ARCHITECTURE_MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    model = build_paso(size="M", variant="full")
    report = model_storage_report(model)
    assert manifest["primary_size"] == "M"
    assert manifest["primary_variant"] == "full"
    assert manifest["trainable_parameters"] == report["trainable_parameters"]
    assert manifest["frozen_parameters"] == report["frozen_parameters"]
    assert manifest["registered_buffer_values"] == report["registered_buffer_values"]
    assert manifest["fixed_analysis_coefficients"] == 0
    assert manifest["spline_branch_physically_present"] is False
    assert manifest["objective"]["components"] == list(CORE_OBJECTIVE_COMPONENTS)


def test_spline_branch_is_physically_absent():
    model = build_paso(size="M", curve_length=40)
    named_state = [name.lower() for name, _ in model.named_parameters()]
    named_state += [name.lower() for name, _ in model.named_buffers()]
    named_modules = [name.lower() for name, _ in model.named_modules()]
    assert not any("spline" in name for name in named_state + named_modules)
    report = model_storage_report(model)
    assert not report["spline_branch_physically_present"]
    assert report["fixed_analysis_coefficients"] == 0
    assert report["registered_buffer_values"] == 0


def test_no_spline_is_not_a_misleading_ablation_variant():
    assert "no_spline" not in PASO_VARIANTS
    assert all(variant in PASO_VARIANTS for variant in PAPER_ABLATIONS)


def test_all_supported_variants_forward_backward_with_finite_gradients():
    batch = synthetic_batch(batch=2, steps=4, length=40)
    for variant in PASO_VARIANTS:
        model = build_paso(
            size="M", variant=variant, curve_length=40, dropout=0.0
        )
        outputs = forward(model, batch)
        loss, _ = compute_paso_loss(loss_args(variant), outputs, batch, epoch=10)
        assert torch.isfinite(loss)
        loss.backward()
        gradients = [p.grad for p in model.parameters() if p.grad is not None]
        assert gradients
        assert all(torch.isfinite(gradient).all() for gradient in gradients)


def test_four_loss_objective_has_exact_decomposition():
    batch = synthetic_batch(batch=2, steps=4, length=40)
    outputs = forward(build_paso(curve_length=40, dropout=0.0), batch)
    args = loss_args()
    loss, components = compute_paso_loss(args, outputs, batch, epoch=10)
    assert CORE_OBJECTIVE_COMPONENTS == (
        "estimation",
        "observation",
        "dynamics",
        "gate",
    )
    expected = (
        components["estimation"]
        + args.lambda_observation * components["observation"]
        + args.lambda_dynamics * components["dynamics"]
        + args.lambda_gate * components["gate"]
    )
    torch.testing.assert_close(loss.detach(), expected)
    assert "distillation" not in components
    assert "physics" not in components


def test_gate_weight_warms_up_without_changing_raw_components():
    batch = synthetic_batch(batch=2, steps=4, length=40)
    outputs = forward(build_paso(curve_length=40, dropout=0.0), batch)
    args = loss_args()
    _, early = compute_paso_loss(args, outputs, batch, epoch=1)
    _, mature = compute_paso_loss(args, outputs, batch, epoch=10)
    torch.testing.assert_close(early["effective_lambda_gate"], torch.tensor(0.005))
    torch.testing.assert_close(mature["effective_lambda_gate"], torch.tensor(0.05))
    for name in CORE_OBJECTIVE_COMPONENTS:
        torch.testing.assert_close(early[name], mature[name])


def test_beta_nll_has_finite_mean_and_uncertainty_gradients():
    mean = torch.tensor([[0.90], [0.85]], requires_grad=True)
    std = torch.tensor([[0.02], [0.04]], requires_grad=True)
    target = torch.tensor([[0.88], [0.89]])
    loss = beta_gaussian_nll(mean, std, target, beta=0.5)
    loss.backward()
    assert torch.isfinite(loss)
    assert mean.grad is not None and torch.isfinite(mean.grad).all()
    assert std.grad is not None and torch.isfinite(std.grad).all()


def test_structural_observer_invariants():
    outputs = forward(
        build_paso(size="M", curve_length=40, dropout=0.0),
        synthetic_batch(length=40),
    )
    current = outputs["current"]
    next_output = outputs["next"]
    assert torch.all(next_output["baseline"] <= current["baseline"] + 1e-8)
    assert torch.all(torch.abs(current["recovery"]) <= 0.03 + 1e-7)
    assert torch.all(torch.abs(next_output["recovery"]) <= 0.03 + 1e-7)
    assert torch.all((next_output["gain"] >= 0.0) & (next_output["gain"] <= 1.0))
    assert torch.all(next_output["std"] > 0.0)
    assert torch.all(next_output["warp_min_increment"] >= -1e-7)


def test_one_step_prior_cannot_use_next_curve():
    torch.manual_seed(17)
    model = build_paso(curve_length=40, dropout=0.0).eval()
    batch = synthetic_batch(batch=2, steps=4, length=40)
    changed = {
        key: value.clone() if torch.is_tensor(value) else value
        for key, value in batch.items()
    }
    changed["next_curve"][:, 1:] = torch.randn_like(
        changed["next_curve"][:, 1:]
    ) * 100.0
    with torch.no_grad():
        original = forward(model, batch)["next"]
        modified = forward(model, changed)["next"]
    torch.testing.assert_close(
        original["prior_mean"], modified["prior_mean"], rtol=0.0, atol=0.0
    )
    assert not torch.allclose(original["mean"], modified["mean"])


def test_masked_left_padding_cannot_affect_prediction():
    torch.manual_seed(7)
    model = build_paso(curve_length=40, dropout=0.0).eval()
    batch = synthetic_batch(batch=3, steps=5, length=40)
    changed = {
        key: value.clone() if torch.is_tensor(value) else value
        for key, value in batch.items()
    }
    changed["history_curves"][0, :2] = torch.randn_like(
        changed["history_curves"][0, :2]
    ) * 100.0
    changed["history_context"][0, :2] = torch.randn_like(
        changed["history_context"][0, :2]
    ) * 100.0
    with torch.no_grad():
        original = forward(model, batch)["next"]["mean"]
        modified = forward(model, changed)["next"]["mean"]
    torch.testing.assert_close(original, modified, rtol=0.0, atol=1e-6)


def test_domain_identity_is_not_a_model_input():
    signature = inspect.signature(build_paso().forward)
    assert "domain_id" not in signature.parameters


def test_pre_reference_deltas_are_zeroed_to_prevent_future_leakage():
    raw = torch.randn(4, 40)
    raw[0] = torch.linspace(3.4, 3.6, 40)
    transformed = harmonize_curve(
        raw, 1.1, (3.4, 3.6), cycle=5, reference_cycle=10
    )
    assert torch.count_nonzero(transformed[2]) == 0
    assert torch.count_nonzero(transformed[3]) == 0


def test_battery_disjoint_split_audit_rejects_endpoint_leakage():
    leaky = {
        "train": [("cell", 0, 1)],
        "valid": [("cell", 1, 2)],
        "test": [("test", 0, 1)],
    }
    assert not _split_audit_samples(leaky, seq_len=3, seq_stride=1)[
        "primary_claim_eligible"
    ]
    strict = {
        "train": [("train", 0, 1)],
        "valid": [("valid", 0, 1)],
        "test": [("test", 0, 1)],
    }
    assert _split_audit_samples(strict, seq_len=3, seq_stride=1)[
        "primary_claim_eligible"
    ]


def test_all_tju_batches_have_nonempty_disjoint_battery_splits():
    for batch_index, total, expected_test in ((0, 66, 13), (1, 55, 11), (2, 9, 2)):
        battery_ids = [
            "batch{}-cell{:03d}".format(batch_index, i)
            for i in range(1, total + 1)
        ]
        split = make_tju_split(battery_ids, batch_index=batch_index, seed=42)
        assert len(split["test"]) == expected_test
        assert split["train"] and split["valid"] and split["test"]
        assert not set(split["train"]) & set(split["valid"])
        assert not set(split["train"]) & set(split["test"])
        assert not set(split["valid"]) & set(split["test"])


def test_cache_provenance_rejects_wrong_root():
    with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
        first_path = Path(first) / "cell.csv"
        second_path = Path(second) / "cell.csv"
        first_path.write_text("a,b\n1,2\n", encoding="utf-8")
        second_path.write_text("a,b\n1,2\n", encoding="utf-8")
        cached = build_source_provenance(
            first, [first_path], "test", 1, {"curve_len": 10}
        )
        requested = build_source_provenance(
            second, [second_path], "test", 1, {"curve_len": 10}
        )
        try:
            validate_cache_provenance(
                {"cache_provenance": cached}, requested, "cache.pt"
            )
        except ValueError:
            return
        raise AssertionError("Wrong-root cache provenance was accepted.")


def test_paper_mapping_requires_explicit_source_attestation():
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "split.json"
        path.write_text(
            json.dumps({"domains": {"MIT": ["cell-1"]}}), encoding="utf-8"
        )
        _, audit = load_paper_split_manifest(path)
        assert not audit["mapping_certified"]
        path.write_text(
            json.dumps(
                {
                    "certification": {
                        "certified": True,
                        "source": "official split artifact sha256:example",
                    },
                    "domains": {"MIT": {"test_battery_ids": ["cell-1"]}},
                }
            ),
            encoding="utf-8",
        )
        _, audit = load_paper_split_manifest(path)
        assert audit["mapping_certified"]


def test_split_seed_and_training_seed_both_affect_run_identity():
    base = dict(
        output_dir="results",
        cache_dir="cache",
        overwrite_run=False,
        experiment="single",
        dataset="HUST",
        batch=0,
        holdout_dataset=None,
        size="M",
        variant="full",
        split_mode="battery",
        split_seed=42,
        seed=42,
    )
    first = run_signature(SimpleNamespace(**base))
    assert first != run_signature(SimpleNamespace(**dict(base, split_seed=43)))
    assert first != run_signature(SimpleNamespace(**dict(base, seed=43)))


# --------------------------------------------------------------------------
# Revision: label masking, physical-cell identity, LOPO, resume
# --------------------------------------------------------------------------


def _synthetic_bundle(n_cycles=40, seed=0, soh_override=None, barcode=""):
    from PASO_no_spline.dataloader.paso_dataloader import DomainBundle

    generator = torch.Generator().manual_seed(seed)
    curves = torch.randn(n_cycles, 4, 20, generator=generator)
    curves[:, 0] = torch.linspace(3.4, 3.6, 20)
    stats = torch.rand(n_cycles, 17, generator=generator)
    cycles = torch.arange(1, n_cycles + 1)
    stats[:, 16] = cycles.float()
    soh = torch.linspace(1.0, 0.8, n_cycles).reshape(-1, 1)
    if soh_override is not None:
        soh = soh_override.clone().reshape(-1, 1)
    label_valid = torch.isfinite(soh.reshape(-1)) & (soh.reshape(-1) >= 0.5) & (soh.reshape(-1) <= 1.2)
    soh = torch.where(label_valid.reshape(-1, 1), soh, torch.full_like(soh, float("nan")))
    battery = {
        "cycles": cycles,
        "curves": curves,
        "stats": stats,
        "soh": soh,
        "capacity_ah": soh * 1.1,
        "label_valid": label_valid,
        "reference_cycle": 10,
        "barcode": barcode,
    }
    return DomainBundle(
        family="TJU",
        name="TJU_batch0",
        domain_id=0,
        batteries={"cell": battery},
        samples={"train": [], "valid": [], "test": []},
        split={},
        nominal_capacity_ah=1.1,
        voltage_window=(3.4, 3.6),
        current_unit="mA",
        cache_path="",
        dataset_info={},
    )


def _adjacent_samples(bundle):
    cycles = bundle.batteries["cell"]["cycles"]
    return [("cell", i, i + 1) for i in range(len(cycles) - 1)]


def test_changing_any_label_never_changes_model_inputs():
    from PASO_no_spline.dataloader.paso_dataloader import (
        PASODataset,
        filter_label_valid_samples,
        fit_source_normalizer,
    )

    reference = _synthetic_bundle()
    samples = _adjacent_samples(reference)
    reference.samples["train"] = samples
    normalizer = fit_source_normalizer([reference], seq_len=5, seq_stride=3)
    corrupted_soh = torch.linspace(1.0, 0.8, 40)
    corrupted_soh[[7, 20, 33]] = torch.tensor([0.01, 1.45, float("nan")])
    corrupted_soh[25] = 0.3
    corrupted = _synthetic_bundle(soh_override=corrupted_soh)
    keep, removed = filter_label_valid_samples(corrupted.batteries, samples)
    assert removed > 0
    base_dataset = PASODataset(reference, samples, normalizer, seq_len=5, seq_stride=3)
    changed_dataset = PASODataset(corrupted, samples, normalizer, seq_len=5, seq_stride=3)
    input_keys = (
        "history_curves",
        "history_context",
        "history_cycles",
        "history_mask",
        "next_curve",
        "next_context",
        "cycle_gap",
    )
    for index in range(len(samples)):
        base_item = base_dataset[index]
        changed_item = changed_dataset[index]
        for key in input_keys:
            assert torch.equal(base_item[key], changed_item[key]), (index, key)
    # Invalid labels only remove scoring endpoints; histories still span them.
    for bid, pos1, pos2 in keep:
        for pos in (pos1, pos2):
            assert torch.isfinite(corrupted.batteries[bid]["soh"][pos]).all()
    assert any(pos1 > 7 and pos1 - 3 * 4 <= 7 for _, pos1, _ in keep)


def test_label_classification_masks_instead_of_dropping():
    from PASO_no_spline.utils.data_integrity import classify_soh_label

    assert classify_soh_label(1.0, 1.1, 0.5, 1.2)[1]
    for capacity, key in (
        (0.02, "masked_label_below_min"),
        (1.6, "masked_label_above_max"),
        (float("nan"), "masked_label_nonfinite"),
    ):
        value, valid, audit_key = classify_soh_label(capacity, 1.1, 0.5, 1.2)
        assert not valid and audit_key == key and value != value


def test_reference_cycle_of_each_battery_controls_delta_zeroing():
    raw = torch.randn(4, 40)
    raw[0] = torch.linspace(3.4, 3.6, 40)
    late = harmonize_curve(raw, 1.1, (3.4, 3.6), cycle=11, reference_cycle=12)
    assert torch.count_nonzero(late[2]) == 0 and torch.count_nonzero(late[3]) == 0
    after = harmonize_curve(raw, 1.1, (3.4, 3.6), cycle=12, reference_cycle=12)
    assert torch.count_nonzero(after[2]) > 0


def test_mit_continuation_records_merge_into_one_physical_cell():
    from PASO_no_spline.utils.mit_curve_extraction import merge_physical_cells

    def record(first_timestamp, n, start_cycle, barcode, level):
        curves = torch.rand(n, 4, 10)
        reference = torch.rand(2, 10)
        curves[:, 2] = curves[:, 0] - reference[0]
        curves[:, 3] = curves[:, 1] - reference[1]
        stats = torch.rand(n, 17)
        cycles = torch.arange(start_cycle, start_cycle + n)
        stats[:, 16] = cycles.float()
        return {
            "barcode": barcode,
            "first_timestamp": first_timestamp,
            "cycles": cycles,
            "curves": curves,
            "stats": stats,
            "soh": torch.full((n, 1), level),
            "capacity_ah": torch.full((n, 1), level * 1.1),
            "label_valid": torch.ones(n, dtype=torch.bool),
            "rows_voltage_window": torch.ones(n, dtype=torch.long),
            "rows_current_window": torch.ones(n, dtype=torch.long),
            "cohort_filter_audit": {"kept_input_cycles": n},
            "merged_records": [],
        }

    batteries = {
        "b-1": record("2017-07-01T00:00:00", 5, 0, "EL1", 0.9),
        "b-2": record("2017-05-13T00:00:00", 8, 0, "EL1", 1.0),
        "b-3": record("2017-05-13T00:00:00", 6, 0, "EL2", 1.0),
    }
    merged, log = merge_physical_cells(batteries)
    assert sorted(merged) == ["b-2", "b-3"]
    cell = merged["b-2"]
    assert cell["cycles"].tolist() == list(range(0, 8)) + list(range(8, 13))
    assert torch.equal(cell["stats"][:, 16], cell["cycles"].float())
    first_reference_v = batteries["b-2"]["curves"][0, 0] - batteries["b-2"]["curves"][0, 2]
    assert torch.allclose(cell["curves"][8:, 2], cell["curves"][8:, 0] - first_reference_v)
    assert cell["cohort_filter_audit"]["kept_input_cycles"] == 13
    assert log and log[0]["merged_battery_ids"] == ["b-1"]


def test_split_audit_rejects_shared_barcode_across_partitions():
    samples = {
        "train": [("rec-a", 0, 1)],
        "valid": [("rec-v", 0, 1)],
        "test": [("rec-b", 0, 1)],
    }
    clean = _split_audit_samples(samples, seq_len=3, seq_stride=1)
    assert clean["primary_claim_eligible"]
    shared = _split_audit_samples(
        samples,
        seq_len=3,
        seq_stride=1,
        physical_ids={"rec-a": "EL1", "rec-b": "EL1", "rec-v": "EL2"},
    )
    assert not shared["physical_cell_disjoint"]
    assert not shared["primary_claim_eligible"]


def test_infrastructure_options_do_not_change_run_identity():
    from PASO_no_spline.main_PASO import INFRASTRUCTURE_ARGS

    base = {
        "experiment": "single",
        "dataset": "TJU",
        "batch": 0,
        "seed": 42,
        "split_seed": 42,
        "variant": "full",
        "output_dir": "a",
        "cache_dir": "b",
        "overwrite_run": False,
        "resume": False,
        "resume_from": None,
        "max_train_minutes": 0.0,
        "final_reserve_minutes": 20.0,
        "holdout_batch": None,
        "families": None,
    }
    changed = dict(base, resume=True, resume_from="x", max_train_minutes=600.0, output_dir="z")
    assert {"resume", "resume_from", "max_train_minutes"} <= INFRASTRUCTURE_ARGS
    assert run_signature(SimpleNamespace(**base)) == run_signature(SimpleNamespace(**changed))
    lopo = dict(base, experiment="lopo", dataset="XJTU", holdout_batch=2)
    assert run_signature(SimpleNamespace(**lopo)) != run_signature(SimpleNamespace(**base))


def test_tju_extractor_keeps_cycles_with_broken_capacity_labels():
    import numpy as np
    import pandas as pd
    from PASO_no_spline.utils.tju_curve_extraction import TJU_BATCH_DIRS, process_tju_file

    rows = []
    time_s = 0.0
    for cycle in range(1, 13):
        discharge_q = 3200.0 - cycle
        if cycle == 6:
            discharge_q = 22.0  # recording fault, as in TJU cycles 26, 52, ...
        for v in np.linspace(3.3, 4.2, 30):
            time_s += 10.0
            rows.append(
                {
                    "time/s": time_s,
                    "Ecell/V": v,
                    "<I>/mA": 300.0,
                    "Q charge/mA.h": (v - 3.3) * 3000.0,
                    "Q discharge/mA.h": 0.0,
                    "cycle number": float(cycle),
                }
            )
        rows.append(
            {
                "time/s": time_s + 5.0,
                "Ecell/V": 3.0,
                "<I>/mA": -3500.0,
                "Q charge/mA.h": 0.0,
                "Q discharge/mA.h": discharge_q,
                "cycle number": float(cycle),
            }
        )
    with tempfile.TemporaryDirectory() as root:
        folder = Path(root) / TJU_BATCH_DIRS[0]
        folder.mkdir()
        path = folder / "CY25-05_1-1.csv"
        pd.DataFrame(rows).to_csv(path, index=False)
        result = process_tju_file(path, curve_len=20)
    assert result["cycles"].tolist() == list(range(1, 13))
    assert not bool(result["label_valid"][5]) and bool(result["label_valid"][4])
    assert torch.isnan(result["soh"][5]).all()
    assert result["cohort_filter_audit"]["masked_label_below_min"] == 1
    assert result["reference_cycle"] == 10
