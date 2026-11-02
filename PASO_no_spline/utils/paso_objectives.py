import math

import torch
import torch.nn.functional as F


OBJECTIVE_NAME = "PASO-4"
OBJECTIVE_SCHEMA_VERSION = 1
CORE_OBJECTIVE_COMPONENTS = ("estimation", "observation", "dynamics", "gate")


def active_core_components(variant):
    disabled = set()
    if variant == "observation_only":
        disabled.update(("dynamics", "gate"))
    elif variant == "dynamics_only":
        disabled.update(("observation", "gate"))
    elif variant in ("fixed_gain", "no_gate_supervision"):
        disabled.add("gate")
    return tuple(name for name in CORE_OBJECTIVE_COMPONENTS if name not in disabled)


def beta_gaussian_nll(mean, std, target, beta=0.5):
    """Heteroscedastic beta-NLL with a detached variance weight.

    beta=0 recovers Gaussian NLL. Increasing beta reduces the tendency of
    low-variance samples to dominate mean learning; beta=0.5 is the PASO-4
    default compromise between point accuracy and uncertainty estimation.
    """
    beta = float(beta)
    if not 0.0 <= beta <= 1.0:
        raise ValueError("beta-NLL beta must be in [0, 1].")

    # Variance, logarithm and division are numerically sensitive in FP16.
    with torch.autocast(device_type=mean.device.type, enabled=False):
        mean = mean.float()
        std = std.float()
        target = target.float()
        variance = torch.clamp(std.square(), min=1e-8)
        nll = 0.5 * (
            torch.log(2.0 * math.pi * variance) + (target - mean).square() / variance
        )
        variance_weight = variance.detach().pow(beta)
        return (variance_weight * nll).mean()


def soft_oracle_gain_target(obs_mean, prior_mean, target, temperature=0.01):
    """Return a detached soft target: one means observation is more accurate."""
    with torch.autocast(device_type=obs_mean.device.type, enabled=False):
        target = target.float()
        obs_error = torch.abs(obs_mean.detach().float() - target)
        prior_error = torch.abs(prior_mean.detach().float() - target)
        return torch.sigmoid(
            (prior_error - obs_error) / max(float(temperature), 1e-6)
        )


def probability_binary_cross_entropy(probability, target):
    """AMP-safe BCE for a probability that is already passed through sigmoid."""
    with torch.autocast(device_type=probability.device.type, enabled=False):
        probability = probability.float().clamp(1e-5, 1.0 - 1e-5)
        return F.binary_cross_entropy(probability, target.float())


def gate_warmup_factor(epoch, warmup_epochs):
    epoch = int(epoch)
    warmup_epochs = int(warmup_epochs)
    if epoch < 1:
        raise ValueError("Training epoch must be >= 1.")
    if warmup_epochs <= 0:
        return 1.0
    return min(float(epoch) / float(warmup_epochs), 1.0)


def compute_paso_loss(args, outputs, batch, epoch):
    """Compute the four-component PASO objective.

    The objectives supervise final filtered SOH, the curve observation branch,
    the one-step dynamics prior, and the sample-specific quality gate.
    """
    current = outputs["current"]
    next_output = outputs["next"]
    estimation_loss = 0.5 * F.smooth_l1_loss(
        current["mean"], batch["y1"], beta=0.01
    )
    estimation_loss = estimation_loss + 0.5 * F.smooth_l1_loss(
        next_output["mean"], batch["y2"], beta=0.01
    )
    observation_loss = 0.5 * beta_gaussian_nll(
        current["obs_mean"], current["obs_std"], batch["y1"], args.beta_nll
    )
    observation_loss = observation_loss + 0.5 * beta_gaussian_nll(
        next_output["obs_mean"],
        next_output["obs_std"],
        batch["y2"],
        args.beta_nll,
    )
    dynamics_loss = beta_gaussian_nll(
        next_output["prior_mean"],
        next_output["prior_std"],
        batch["y2"],
        args.beta_nll,
    )

    current_gate_target = soft_oracle_gain_target(
        current["obs_mean"], current["prior_mean"], batch["y1"], args.gate_temperature
    )
    next_gate_target = soft_oracle_gain_target(
        next_output["obs_mean"], next_output["prior_mean"], batch["y2"], args.gate_temperature
    )
    gate_loss = 0.5 * probability_binary_cross_entropy(
        current["gain"], current_gate_target
    )
    gate_loss = gate_loss + 0.5 * probability_binary_cross_entropy(
        next_output["gain"], next_gate_target
    )
    if args.variant in ("no_gate_supervision", "fixed_gain"):
        gate_loss = gate_loss * 0.0
    if args.variant == "observation_only":
        dynamics_loss = dynamics_loss * 0.0
        gate_loss = gate_loss * 0.0
    if args.variant == "dynamics_only":
        observation_loss = observation_loss * 0.0
        gate_loss = gate_loss * 0.0

    warmup = gate_warmup_factor(epoch, args.gate_warmup_epochs)
    effective_lambda_gate = float(args.lambda_gate) * warmup
    total = (
        estimation_loss
        + args.lambda_observation * observation_loss
        + args.lambda_dynamics * dynamics_loss
        + effective_lambda_gate * gate_loss
    )

    scalar = current["mean"].float().new_tensor
    components = {
        "total": total.detach(),
        "estimation": estimation_loss.detach(),
        "observation": observation_loss.detach(),
        "dynamics": dynamics_loss.detach(),
        "gate": gate_loss.detach(),
        "gate_warmup_factor": scalar(warmup),
        "effective_lambda_gate": scalar(effective_lambda_gate),
        "gain_target_mean": torch.cat(
            [current_gate_target, next_gate_target], dim=0
        ).mean().detach(),
    }
    return total, components
