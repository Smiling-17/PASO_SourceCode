import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


PASO_VARIANTS = (
    "full",
    "observation_only",
    "dynamics_only",
    "no_warp",
    "no_local",
    "no_context",
    "fixed_gain",
    "no_recovery",
    "no_gate_supervision",
)
PASO_SIZES = ("M",)


@dataclass(frozen=True)
class PASOSizeConfig:
    curve_dim: int
    context_hidden: int
    context_embedding: int
    local_channels: int
    warp_bins: int
    micro_dim: int
    temporal_dim: int
    head_hidden: int
    gain_hidden: int


SIZE_CONFIGS = {
    # One frozen architecture prevents post-test capacity selection. The
    # dimensions match the original PASO-M apart from the removed spline path.
    "M": PASOSizeConfig(20, 12, 8, 14, 8, 14, 20, 16, 10),
}


def _inverse_sigmoid(value):
    value = min(max(float(value), 1e-5), 1.0 - 1e-5)
    return math.log(value / (1.0 - value))


class ContextConditioner(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
            nn.LayerNorm(output_dim),
        )

    def forward(self, context):
        return self.net(context)


class ProtocolMonotoneWarp(nn.Module):
    """Predict and apply a monotone voltage-coordinate reparameterization."""

    def __init__(self, context_dim, bins):
        super().__init__()
        self.bins = int(bins)
        self.increment_head = nn.Linear(context_dim, self.bins)
        nn.init.zeros_(self.increment_head.weight)
        nn.init.constant_(self.increment_head.bias, math.log(math.e - 1.0))

    def coordinates(self, context, length, identity=False):
        if identity:
            return torch.linspace(
                0.0, 1.0, int(length), device=context.device, dtype=context.dtype
            ).expand(context.shape[0], -1)
        increments = F.softplus(self.increment_head(context)) + 1e-4
        cumulative = torch.cat(
            [torch.zeros_like(increments[:, :1]), torch.cumsum(increments, dim=-1)], dim=-1
        )
        cumulative = cumulative / cumulative[:, -1:].clamp_min(1e-8)
        return F.interpolate(
            cumulative.unsqueeze(1), size=int(length), mode="linear", align_corners=True
        ).squeeze(1)

    @staticmethod
    def _resample_on_voltage(curves, relative_coordinates):
        # Channel zero is deliberately kept in physical window-normalized units
        # by the PASO data adapter. Search indices are discrete, while the local
        # interpolation remains differentiable with respect to the warp.
        source_voltage = curves[:, 0].float()
        source_voltage = torch.cummax(source_voltage, dim=-1).values
        start = source_voltage[:, :1]
        end = torch.maximum(source_voltage[:, -1:], start + 1e-4)
        target_voltage = start + (end - start) * relative_coordinates.float()
        indices = torch.searchsorted(
            source_voltage.contiguous(), target_voltage.contiguous(), right=False
        )
        high = indices.clamp(1, source_voltage.shape[-1] - 1)
        low = high - 1
        low_v = torch.gather(source_voltage, 1, low)
        high_v = torch.gather(source_voltage, 1, high)
        fraction = (
            (target_voltage - low_v) / (high_v - low_v).clamp_min(1e-6)
        ).clamp(0.0, 1.0)
        gather_low = low.unsqueeze(1).expand(-1, curves.shape[1], -1)
        gather_high = high.unsqueeze(1).expand(-1, curves.shape[1], -1)
        low_value = torch.gather(curves, 2, gather_low)
        high_value = torch.gather(curves, 2, gather_high)
        warped = low_value + fraction.to(curves.dtype).unsqueeze(1) * (high_value - low_value)
        warped[:, 0] = target_voltage.to(curves.dtype)
        return warped

    def forward(self, curves, context, identity=False):
        coordinates = self.coordinates(context, curves.shape[-1], identity=identity)
        warped = self._resample_on_voltage(curves, coordinates)
        uniform = torch.linspace(
            0.0, 1.0, curves.shape[-1], device=curves.device, dtype=coordinates.dtype
        ).reshape(1, -1)
        displacement = torch.mean(torch.abs(coordinates - uniform), dim=-1, keepdim=True)
        return warped, coordinates, displacement


class TinyDepthwiseCurveBlock(nn.Module):
    def __init__(self, input_channels, channels):
        super().__init__()
        self.depthwise1 = nn.Conv1d(
            input_channels, input_channels, kernel_size=5, padding=2, groups=input_channels
        )
        self.pointwise1 = nn.Conv1d(input_channels, channels, kernel_size=1)
        self.depthwise2 = nn.Conv1d(
            channels, channels, kernel_size=3, padding=1, groups=channels
        )
        self.pointwise2 = nn.Conv1d(channels, channels, kernel_size=1)
        self.norm = nn.GroupNorm(1, channels)

    def forward(self, curves):
        hidden = F.silu(self.pointwise1(self.depthwise1(curves)))
        residual = hidden
        hidden = self.pointwise2(self.depthwise2(hidden))
        return F.silu(self.norm(hidden + residual))


class LocalCurveEncoder(nn.Module):
    def __init__(
        self,
        curve_channels,
        context_dim,
        curve_dim,
        local_channels,
        warp_bins,
        dropout,
    ):
        super().__init__()
        self.curve_channels = int(curve_channels)
        self.curve_dim = int(curve_dim)
        self.warper = ProtocolMonotoneWarp(context_dim, warp_bins)
        self.local_block = TinyDepthwiseCurveBlock(curve_channels, local_channels)
        self.local_score = nn.Conv1d(local_channels, 1, kernel_size=1)
        self.local_projection = nn.Linear(local_channels * 3 + 1, curve_dim)
        self.feature_projection = nn.Linear(curve_dim, curve_dim)
        self.film = nn.Linear(context_dim, curve_dim * 2)
        self.output_norm = nn.LayerNorm(curve_dim)
        self.dropout = nn.Dropout(dropout)

    @staticmethod
    def quality_features(curves, cycle_gap=None):
        dqdv = curves[:, 4]
        roughness = torch.mean(torch.abs(torch.diff(dqdv, dim=-1)), dim=-1, keepdim=True)
        dqdv_energy = torch.sqrt(torch.mean(dqdv.square(), dim=-1, keepdim=True) + 1e-8)
        q_span = torch.abs(curves[:, 1, -1:] - curves[:, 1, :1])
        delta_q_span = torch.abs(curves[:, 3, -1:] - curves[:, 3, :1])
        voltage_span = torch.abs(curves[:, 0, -1:] - curves[:, 0, :1])
        quality = torch.cat(
            [
                torch.log1p(roughness),
                torch.log1p(dqdv_energy),
                torch.log1p(q_span),
                torch.log1p(delta_q_span),
                voltage_span,
            ],
            dim=-1,
        )
        return torch.nan_to_num(quality, nan=0.0, posinf=10.0, neginf=-10.0)

    def forward(self, curves, context_embedding, variant="full"):
        warped, coordinates, displacement = self.warper(
            curves, context_embedding, identity=variant == "no_warp"
        )
        feature_map = self.local_block(warped)
        attention = torch.softmax(self.local_score(feature_map), dim=-1)
        coordinate = torch.linspace(
            -1.0, 1.0, feature_map.shape[-1], device=feature_map.device, dtype=feature_map.dtype
        ).reshape(1, 1, -1)
        local_statistics = torch.cat(
            [
                feature_map.mean(dim=-1),
                feature_map.amax(dim=-1),
                torch.sum(feature_map * attention, dim=-1),
                torch.sum(attention * coordinate, dim=-1),
            ],
            dim=-1,
        )
        local_feature = F.silu(self.local_projection(local_statistics))
        if variant == "no_local":
            local_feature = torch.zeros_like(local_feature)

        fused = F.silu(self.feature_projection(local_feature))
        gamma, beta = self.film(context_embedding).chunk(2, dim=-1)
        gamma = 1.0 + 0.5 * torch.tanh(gamma)
        fused = gamma * fused + beta
        embedding = self.output_norm(self.dropout(fused))
        diagnostics = {
            "warp_displacement": displacement,
            "quality": self.quality_features(curves),
            "warp_min_increment": torch.diff(coordinates, dim=-1).amin(dim=-1, keepdim=True),
        }
        return embedding, diagnostics


class GapAwareTemporalBank(nn.Module):
    """Three analytical exponential states plus one micro residual state."""

    def __init__(self, curve_dim, micro_dim, output_dim, dropout):
        super().__init__()
        initial_rho = (0.45, 0.80, 0.96)
        logits = []
        for value in initial_rho:
            normalized = (value - 0.05) / 0.945
            logits.append(torch.full((curve_dim,), _inverse_sigmoid(normalized)))
        self.rho_logits = nn.Parameter(torch.stack(logits, dim=0))
        self.micro_rho_logit = nn.Parameter(torch.tensor(_inverse_sigmoid(0.85)))
        self.micro_cell = nn.Linear(curve_dim + micro_dim, micro_dim * 2)
        self.state_mix = nn.Parameter(torch.ones(3, curve_dim) / 3.0)
        summary_input = curve_dim * 4 + micro_dim
        self.summary = nn.Sequential(
            nn.Linear(summary_input, output_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.LayerNorm(output_dim),
        )
        self.micro_dim = int(micro_dim)

    def _rho(self):
        return 0.05 + 0.945 * torch.sigmoid(self.rho_logits)

    def forward(self, embeddings, cycles, mask):
        batch, steps, width = embeddings.shape
        states = embeddings.new_zeros((batch, 3, width))
        micro = embeddings.new_zeros((batch, self.micro_dim))
        last_embedding = embeddings.new_zeros((batch, width))
        last_cycle = embeddings.new_zeros((batch, 1))
        initialized = torch.zeros((batch, 1), dtype=torch.bool, device=embeddings.device)
        rho = self._rho().unsqueeze(0)
        micro_rho = 0.05 + 0.945 * torch.sigmoid(self.micro_rho_logit)

        for index in range(steps):
            valid = mask[:, index : index + 1].bool()
            current = embeddings[:, index]
            current_cycle = cycles[:, index : index + 1].float()
            gap = torch.where(
                initialized,
                torch.clamp(current_cycle - last_cycle, min=0.0, max=1000.0),
                torch.zeros_like(current_cycle),
            )
            decay = torch.pow(rho, gap.unsqueeze(1))
            updated_states = decay * states + (1.0 - decay) * current.unsqueeze(1)
            updated_states = torch.where(
                initialized.unsqueeze(1), updated_states, current.unsqueeze(1).expand_as(states)
            )

            decayed_micro = torch.pow(micro_rho, gap) * micro
            gate, candidate = self.micro_cell(
                torch.cat([current, decayed_micro], dim=-1)
            ).chunk(2, dim=-1)
            candidate = torch.tanh(candidate)
            updated_micro = decayed_micro + torch.sigmoid(gate) * (candidate - decayed_micro)

            states = torch.where(valid.unsqueeze(1), updated_states, states)
            micro = torch.where(valid, updated_micro, micro)
            last_embedding = torch.where(valid, current, last_embedding)
            last_cycle = torch.where(valid, current_cycle, last_cycle)
            initialized = initialized | valid

        mixed = torch.sum(torch.softmax(self.state_mix, dim=0).unsqueeze(0) * states, dim=1)
        short_long = states[:, 0] - states[:, 2]
        local_slope = last_embedding - states[:, 0]
        summary = self.summary(
            torch.cat([mixed, short_long, local_slope, last_embedding, micro], dim=-1)
        )
        return summary, states, micro, last_embedding


class ProtocolAdaptiveObserver(nn.Module):
    def __init__(
        self,
        size="M",
        variant="full",
        curve_channels=5,
        context_dim=21,
        curve_length=100,
        dropout=0.08,
        max_damage_rate=0.01,
        max_recovery=0.03,
        sigma_min=1e-3,
        sigma_max=0.1,
    ):
        super().__init__()
        size = str(size).upper()
        variant = str(variant).lower()
        if size not in SIZE_CONFIGS:
            raise ValueError("Unknown PASO size: {}".format(size))
        if variant not in PASO_VARIANTS:
            raise ValueError("Unknown PASO variant: {}".format(variant))
        cfg = SIZE_CONFIGS[size]
        self.size = size
        self.variant = variant
        self.max_damage_rate = float(max_damage_rate)
        self.max_recovery = float(max_recovery)
        self.sigma_min = float(sigma_min)
        self.sigma_max = float(sigma_max)
        self.context_encoder = ContextConditioner(
            context_dim, cfg.context_hidden, cfg.context_embedding, dropout
        )
        self.curve_encoder = LocalCurveEncoder(
            curve_channels,
            cfg.context_embedding,
            cfg.curve_dim,
            cfg.local_channels,
            cfg.warp_bins,
            dropout,
        )
        self.temporal_bank = GapAwareTemporalBank(
            cfg.curve_dim, cfg.micro_dim, cfg.temporal_dim, dropout
        )

        state_input = cfg.temporal_dim + cfg.curve_dim + cfg.context_embedding
        transition_input = cfg.temporal_dim + cfg.context_embedding + 2
        observation_input = (
            cfg.curve_dim + cfg.temporal_dim + cfg.context_embedding + 5
        )
        gain_input = cfg.context_embedding + 10
        self.initial_state_head = nn.Sequential(
            nn.Linear(state_input, cfg.head_hidden),
            nn.SiLU(),
            nn.Linear(cfg.head_hidden, 3),
        )
        self.transition_head = nn.Sequential(
            nn.Linear(transition_input, cfg.head_hidden),
            nn.SiLU(),
            nn.Linear(cfg.head_hidden, 4),
        )
        self.observation_head = nn.Sequential(
            nn.Linear(observation_input, cfg.head_hidden),
            nn.SiLU(),
            nn.Linear(cfg.head_hidden, 2),
        )
        self.gain_head = nn.Sequential(
            nn.Linear(gain_input, cfg.gain_hidden),
            nn.SiLU(),
            nn.Linear(cfg.gain_hidden, 1),
        )

    def _context(self, value):
        embedding = self.context_encoder(value)
        return torch.zeros_like(embedding) if self.variant == "no_context" else embedding

    def _bounded_std(self, raw):
        return self.sigma_min + (self.sigma_max - self.sigma_min) * torch.sigmoid(raw)

    @staticmethod
    def _bounded_soh(raw):
        return 0.4 + 0.9 * torch.sigmoid(raw)

    def _initial_state(self, temporal, last_curve, context):
        raw = self.initial_state_head(torch.cat([temporal, last_curve, context], dim=-1))
        baseline = 0.5 + 0.7 * torch.sigmoid(raw[:, :1])
        recovery = (
            torch.zeros_like(baseline)
            if self.variant == "no_recovery"
            else self.max_recovery * torch.tanh(raw[:, 1:2])
        )
        variance = self._bounded_std(raw[:, 2:3]).square()
        return baseline, recovery, variance

    def _transition(self, baseline, recovery, variance, temporal, context, gap):
        raw = self.transition_head(
            torch.cat([baseline, recovery, temporal, context], dim=-1)
        )
        gap = torch.clamp(gap.float(), min=0.0, max=1000.0)
        damage = gap * self.max_damage_rate * torch.sigmoid(raw[:, :1])
        next_baseline = torch.clamp(baseline - damage, min=0.0, max=1.2)
        if self.variant == "no_recovery":
            next_recovery = torch.zeros_like(recovery)
        else:
            persistence = torch.sigmoid(raw[:, 1:2])
            innovation = raw[:, 2:3]
            next_recovery = self.max_recovery * torch.tanh(
                persistence * recovery / max(self.max_recovery, 1e-8) + innovation
            )
        process_std = self._bounded_std(raw[:, 3:4])
        next_variance = torch.clamp(
            variance + process_std.square(),
            min=self.sigma_min ** 2,
            max=self.sigma_max ** 2,
        )
        return next_baseline, next_recovery, next_variance, damage

    def _observation(self, curve, temporal, context, quality):
        raw = self.observation_head(
            torch.cat([curve, temporal, context, quality], dim=-1)
        )
        return self._bounded_soh(raw[:, :1]), self._bounded_std(raw[:, 1:2]).square()

    def _quality_gain(
        self, prior_mean, prior_variance, obs_mean, obs_variance, quality, gap, context
    ):
        prior_std = torch.sqrt(prior_variance.clamp_min(self.sigma_min ** 2))
        obs_std = torch.sqrt(obs_variance.clamp_min(self.sigma_min ** 2))
        innovation = obs_mean - prior_mean
        features = torch.cat(
            [
                innovation,
                torch.abs(innovation),
                prior_std,
                obs_std,
                quality,
                torch.log1p(torch.clamp(gap.float(), min=0.0)),
                context,
            ],
            dim=-1,
        )
        gain = torch.sigmoid(self.gain_head(features))
        if self.variant == "fixed_gain":
            gain = torch.full_like(gain, 0.5)
        elif self.variant == "observation_only":
            gain = torch.ones_like(gain)
        elif self.variant == "dynamics_only":
            gain = torch.zeros_like(gain)
        return gain

    def _update(self, prior_mean, prior_variance, obs_mean, obs_variance, gain):
        mean = prior_mean + gain * (obs_mean - prior_mean)
        variance = torch.clamp(
            (1.0 - gain).square() * prior_variance + gain.square() * obs_variance,
            min=self.sigma_min ** 2,
            max=self.sigma_max ** 2,
        )
        if self.variant == "observation_only":
            return obs_mean, obs_variance
        if self.variant == "dynamics_only":
            return prior_mean, prior_variance
        return mean, variance

    def _correct_recovery(self, filtered_mean, baseline, recovery):
        if self.variant == "no_recovery":
            return torch.zeros_like(recovery)
        residual = filtered_mean - baseline
        return self.max_recovery * torch.tanh(residual / max(self.max_recovery, 1e-8))

    def _pack(
        self,
        obs_mean,
        obs_variance,
        prior_mean,
        prior_variance,
        mean,
        variance,
        gain,
        baseline,
        recovery,
        damage,
        embedding,
        diagnostics,
    ):
        return {
            "obs_mean": obs_mean,
            "obs_std": torch.sqrt(obs_variance.clamp_min(self.sigma_min ** 2)),
            "prior_mean": prior_mean,
            "prior_std": torch.sqrt(prior_variance.clamp_min(self.sigma_min ** 2)),
            "mean": mean,
            "std": torch.sqrt(variance.clamp_min(self.sigma_min ** 2)),
            "gain": gain,
            "baseline": baseline,
            "recovery": recovery,
            "damage": damage,
            "embedding": embedding,
            "quality": diagnostics["quality"],
            "warp_displacement": diagnostics["warp_displacement"],
            "warp_min_increment": diagnostics["warp_min_increment"],
        }

    def forward(
        self,
        history_curves,
        history_context,
        history_cycles,
        history_mask,
        next_curve,
        next_context,
        cycle_gap,
    ):
        if history_curves.dim() != 4:
            raise ValueError("history_curves must have shape [B,T,5,L].")
        if not torch.all(history_mask.bool().any(dim=1)):
            raise ValueError("Every PASO history must contain at least one valid curve.")
        batch, steps, channels, length = history_curves.shape
        history_context_embedding = self._context(history_context.reshape(batch * steps, -1))
        history_embedding, history_diagnostics = self.curve_encoder(
            history_curves.reshape(batch * steps, channels, length),
            history_context_embedding,
            variant=self.variant,
        )
        history_embedding = history_embedding.reshape(batch, steps, -1)
        history_context_embedding = history_context_embedding.reshape(batch, steps, -1)
        temporal, _, micro, last_curve = self.temporal_bank(
            history_embedding, history_cycles, history_mask
        )

        # Select diagnostics and context from the final non-padded history item.
        # Histories are left padded, so the final valid item is always the last
        # time position; using an explicit gather also supports future masks.
        reverse_index = torch.argmax(history_mask.long() * torch.arange(
            1, steps + 1, device=history_mask.device
        ).reshape(1, -1), dim=1)
        batch_index = torch.arange(batch, device=history_curves.device)
        last_context = history_context_embedding[batch_index, reverse_index]
        diagnostic_shapes = {
            key: value.reshape(batch, steps, -1)
            for key, value in history_diagnostics.items()
        }
        current_diagnostics = {
            key: value[batch_index, reverse_index] for key, value in diagnostic_shapes.items()
        }
        baseline, recovery, current_prior_variance = self._initial_state(
            temporal, last_curve, last_context
        )
        current_prior_mean = baseline + recovery
        current_obs_mean, current_obs_variance = self._observation(
            last_curve, temporal, last_context, current_diagnostics["quality"]
        )
        zero_gap = torch.zeros_like(cycle_gap)
        current_gain = self._quality_gain(
            current_prior_mean,
            current_prior_variance,
            current_obs_mean,
            current_obs_variance,
            current_diagnostics["quality"],
            zero_gap,
            last_context,
        )
        current_mean, current_variance = self._update(
            current_prior_mean,
            current_prior_variance,
            current_obs_mean,
            current_obs_variance,
            current_gain,
        )
        corrected_recovery = self._correct_recovery(current_mean, baseline, recovery)
        current = self._pack(
            current_obs_mean,
            current_obs_variance,
            current_prior_mean,
            current_prior_variance,
            current_mean,
            current_variance,
            current_gain,
            baseline,
            corrected_recovery,
            torch.zeros_like(baseline),
            torch.cat([temporal, micro], dim=-1),
            current_diagnostics,
        )

        next_context_embedding = self._context(next_context)
        next_embedding, next_diagnostics = self.curve_encoder(
            next_curve, next_context_embedding, variant=self.variant
        )
        next_baseline, next_recovery, next_prior_variance, damage = self._transition(
            baseline,
            corrected_recovery,
            current_variance,
            temporal,
            last_context,
            cycle_gap,
        )
        next_prior_mean = next_baseline + next_recovery
        next_obs_mean, next_obs_variance = self._observation(
            next_embedding,
            temporal,
            next_context_embedding,
            next_diagnostics["quality"],
        )
        next_gain = self._quality_gain(
            next_prior_mean,
            next_prior_variance,
            next_obs_mean,
            next_obs_variance,
            next_diagnostics["quality"],
            cycle_gap,
            next_context_embedding,
        )
        next_mean, next_variance = self._update(
            next_prior_mean,
            next_prior_variance,
            next_obs_mean,
            next_obs_variance,
            next_gain,
        )
        next_corrected_recovery = self._correct_recovery(
            next_mean, next_baseline, next_recovery
        )
        next_output = self._pack(
            next_obs_mean,
            next_obs_variance,
            next_prior_mean,
            next_prior_variance,
            next_mean,
            next_variance,
            next_gain,
            next_baseline,
            next_corrected_recovery,
            damage,
            torch.cat([temporal, micro], dim=-1),
            next_diagnostics,
        )
        return {"current": current, "next": next_output}


def build_paso(size="M", variant="full", **kwargs):
    return ProtocolAdaptiveObserver(size=size, variant=variant, **kwargs)


def count_trainable_parameters(model):
    return int(sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad))


def count_fixed_coefficients(model):
    return 0


def model_storage_report(model):
    trainable = count_trainable_parameters(model)
    frozen_parameters = int(
        sum(parameter.numel() for parameter in model.parameters() if not parameter.requires_grad)
    )
    buffer_count = int(sum(buffer.numel() for buffer in model.buffers()))
    fp32_bytes = int(
        sum(parameter.numel() * parameter.element_size() for parameter in model.parameters())
        + sum(buffer.numel() * buffer.element_size() for buffer in model.buffers())
    )
    # This is a storage estimate, not a post-training quantization benchmark.
    int8_bytes_estimate = int(trainable + (frozen_parameters + buffer_count) * 4)
    return {
        "trainable_parameters": trainable,
        "frozen_parameters": frozen_parameters,
        "fixed_analysis_coefficients": count_fixed_coefficients(model),
        "spline_branch_physically_present": False,
        "registered_buffer_values": buffer_count,
        "fp32_model_bytes": fp32_bytes,
        "fp32_model_kib": fp32_bytes / 1024.0,
        "int8_storage_estimate_bytes": int8_bytes_estimate,
        "int8_storage_estimate_kib": int8_bytes_estimate / 1024.0,
        "int8_note": "Storage estimate only; accuracy requires calibrated post-training quantization evaluation.",
    }
