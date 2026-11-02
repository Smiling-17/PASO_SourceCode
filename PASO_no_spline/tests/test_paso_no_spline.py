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
