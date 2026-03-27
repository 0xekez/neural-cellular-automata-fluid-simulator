from __future__ import annotations

import math
import shutil
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
STABLE_FLUIDS_DIR = ROOT / "stable-fluids"
if str(STABLE_FLUIDS_DIR) not in sys.path:
    sys.path.insert(0, str(STABLE_FLUIDS_DIR))

from fluid import Fluid  # noqa: E402

VISIBLE_CHANNELS = 3


@dataclass
class FluidLossConfig:
    velocity_scale: float = 2.0
    velocity_weight: float = 1.0
    dye_weight: float = 0.5
    curl_weight: float = 0.0
    divergence_weight: float = 0.0
    dye_gradient_weight: float = 0.0
    energy_weight: float = 0.0
    energy_growth_weight: float = 0.0
    hidden_weight: float = 0.0
    dye_range_weight: float = 0.0
    velocity_beta: float = 0.05
    dye_beta: float = 0.02
    energy_beta: float = 0.02


IDENT = torch.tensor([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
SOBEL_X = torch.tensor([[-3.0, 0.0, 3.0], [-10.0, 0.0, 10.0], [-3.0, 0.0, 3.0]])
SOBEL_Y = SOBEL_X.T
LAPLACIAN = torch.tensor([[1.0, 2.0, 1.0], [2.0, -12.0, 2.0], [1.0, 2.0, 1.0]])


def spatial_pad(
    x: torch.Tensor, padding: int, padding_mode: str = "constant"
) -> torch.Tensor:
    if padding <= 0:
        return x
    if padding_mode == "constant":
        return F.pad(x, (padding, padding, padding, padding), mode=padding_mode, value=0.0)
    if padding_mode in {"circular", "reflect", "replicate"}:
        return F.pad(x, (padding, padding, padding, padding), mode=padding_mode)
    raise ValueError(f"Unsupported padding mode: {padding_mode}")


def perchannel_conv(
    x: torch.Tensor, filters: torch.Tensor, padding_mode: str = "constant"
) -> torch.Tensor:
    batch, channels, height, width = x.shape
    x = x.reshape(batch * channels, 1, height, width)
    x = spatial_pad(x, 1, padding_mode=padding_mode)
    x = F.conv2d(x, filters[:, None])
    return x.reshape(batch, -1, height, width)


def gradient_y(field: torch.Tensor) -> torch.Tensor:
    return torch.gradient(field, dim=-2)[0]


def gradient_x(field: torch.Tensor) -> torch.Tensor:
    return torch.gradient(field, dim=-1)[0]


def divergence_field(velocity: torch.Tensor) -> torch.Tensor:
    return gradient_y(velocity[:, 0]) + gradient_x(velocity[:, 1])


def curl_field(velocity: torch.Tensor) -> torch.Tensor:
    return gradient_x(velocity[:, 0]) - gradient_y(velocity[:, 1])


def dye_gradients(dye: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    field = dye[:, 0]
    return gradient_y(field), gradient_x(field)


def kinetic_energy(velocity: torch.Tensor) -> torch.Tensor:
    return 0.5 * velocity.square().sum(dim=1).mean(dim=(-2, -1))


class FluidNCA(torch.nn.Module):
    def __init__(
        self,
        visible_channels: int = VISIBLE_CHANNELS,
        hidden_channels: int = 13,
        hidden_width: int = 96,
        update_depth: int = 1,
        fire_rate: float = 0.5,
        padding_mode: str = "constant",
        perception_scales: tuple[int, ...] = (1,),
    ) -> None:
        super().__init__()
        self.visible_channels = visible_channels
        self.hidden_channels = hidden_channels
        self.total_channels = visible_channels + hidden_channels
        self.hidden_width = hidden_width
        if update_depth < 1:
            raise ValueError(f"Invalid update depth: {update_depth}")
        self.update_depth = update_depth
        self.fire_rate = fire_rate
        self.padding_mode = padding_mode
        scales = tuple(sorted({int(scale) for scale in perception_scales}))
        if not scales or any(scale < 1 for scale in scales):
            raise ValueError(f"Invalid perception scales: {perception_scales}")
        self.perception_scales = scales
        kernels = torch.stack([IDENT, SOBEL_X, SOBEL_Y, LAPLACIAN]).float()
        self.register_buffer("perception_kernels", kernels)
        self.l1 = torch.nn.Conv2d(
            self.total_channels * 4 * len(self.perception_scales), hidden_width, 1
        )
        self.hidden_layers = torch.nn.ModuleList(
            [torch.nn.Conv2d(hidden_width, hidden_width, 1) for _ in range(update_depth - 1)]
        )
        self.l2 = torch.nn.Conv2d(hidden_width, self.total_channels, 1)
        torch.nn.init.zeros_(self.l2.weight)
        torch.nn.init.zeros_(self.l2.bias)

    def visible(self, state: torch.Tensor) -> torch.Tensor:
        return state[:, : self.visible_channels]

    def seed(self, visible_state: torch.Tensor) -> torch.Tensor:
        if visible_state.shape[1] != self.visible_channels:
            raise ValueError(
                f"Expected {self.visible_channels} visible channels, got {visible_state.shape[1]}."
            )
        if self.hidden_channels == 0:
            return visible_state
        hidden = torch.zeros(
            visible_state.shape[0],
            self.hidden_channels,
            visible_state.shape[2],
            visible_state.shape[3],
            device=visible_state.device,
            dtype=visible_state.dtype,
        )
        return torch.cat([visible_state, hidden], dim=1)

    def step(self, state: torch.Tensor, stochastic: bool | None = None) -> torch.Tensor:
        if stochastic is None:
            stochastic = self.training
        kernels = self.perception_kernels.to(dtype=state.dtype)
        sensed_parts = []
        for scale in self.perception_scales:
            if scale == 1:
                scaled_state = state
            else:
                scaled_state = F.avg_pool2d(state, kernel_size=scale, stride=scale, ceil_mode=True)
            sensed_scale = perchannel_conv(scaled_state, kernels, padding_mode=self.padding_mode)
            if sensed_scale.shape[-2:] != state.shape[-2:]:
                sensed_scale = F.interpolate(
                    sensed_scale,
                    size=state.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )
            sensed_parts.append(sensed_scale)
        sensed = torch.cat(sensed_parts, dim=1)
        hidden = self.l1(sensed).relu()
        for layer in self.hidden_layers:
            hidden = layer(hidden).relu()
        delta = self.l2(hidden)
        if stochastic:
            mask = (
                torch.rand(
                    state.shape[0],
                    1,
                    state.shape[2],
                    state.shape[3],
                    device=state.device,
                    dtype=state.dtype,
                )
                <= self.fire_rate
            )
            delta = delta * mask
        else:
            delta = delta * self.fire_rate
        return state + delta

    def forward(
        self, state: torch.Tensor, steps: int = 1, stochastic: bool | None = None
    ) -> torch.Tensor:
        for _ in range(steps):
            state = self.step(state, stochastic=stochastic)
        return state

    def rollout(
        self, state: torch.Tensor, steps: int, stochastic: bool | None = None
    ) -> list[torch.Tensor]:
        states = [state]
        for _ in range(steps):
            state = self.step(state, stochastic=stochastic)
            states.append(state)
        return states


def decode_visible(
    visible_state: torch.Tensor, velocity_scale: float
) -> tuple[torch.Tensor, torch.Tensor]:
    velocity = visible_state[:, :2] * velocity_scale
    dye = visible_state[:, 2:3]
    return velocity, dye


def compute_loss(
    predicted_state: torch.Tensor,
    target_visible: torch.Tensor,
    config: FluidLossConfig,
) -> dict[str, torch.Tensor]:
    predicted_visible = predicted_state[:, :VISIBLE_CHANNELS]
    predicted_velocity, predicted_dye = decode_visible(
        predicted_visible, config.velocity_scale
    )
    target_velocity, target_dye = decode_visible(target_visible, config.velocity_scale)

    velocity_loss = F.smooth_l1_loss(
        predicted_velocity, target_velocity, beta=config.velocity_beta
    )
    dye_loss = F.smooth_l1_loss(predicted_dye, target_dye, beta=config.dye_beta)
    predicted_curl = curl_field(predicted_velocity)
    target_curl = curl_field(target_velocity)
    curl_loss = F.smooth_l1_loss(predicted_curl, target_curl, beta=config.velocity_beta)
    divergence_loss = divergence_field(predicted_velocity).square().mean()
    predicted_dy, predicted_dx = dye_gradients(predicted_dye)
    target_dy, target_dx = dye_gradients(target_dye)
    predicted_energy = kinetic_energy(predicted_velocity)
    target_energy = kinetic_energy(target_velocity)
    energy_loss = F.smooth_l1_loss(predicted_energy, target_energy, beta=config.energy_beta)
    dye_gradient_loss = 0.5 * (
        F.smooth_l1_loss(predicted_dy, target_dy, beta=config.dye_beta)
        + F.smooth_l1_loss(predicted_dx, target_dx, beta=config.dye_beta)
    )
    hidden_loss = (
        predicted_state[:, VISIBLE_CHANNELS:].square().mean()
        if predicted_state.shape[1] > VISIBLE_CHANNELS
        else predicted_state.new_tensor(0.0)
    )
    dye_range_loss = (predicted_dye.clamp(0.0, 1.0) - predicted_dye).square().mean()

    total_loss = (
        config.velocity_weight * velocity_loss
        + config.dye_weight * dye_loss
        + config.curl_weight * curl_loss
        + config.divergence_weight * divergence_loss
        + config.dye_gradient_weight * dye_gradient_loss
        + config.energy_weight * energy_loss
        + config.hidden_weight * hidden_loss
        + config.dye_range_weight * dye_range_loss
    )
    return {
        "total": total_loss,
        "velocity": velocity_loss,
        "dye": dye_loss,
        "curl": curl_loss,
        "divergence": divergence_loss,
        "dye_gradient": dye_gradient_loss,
        "energy": energy_loss,
        "hidden": hidden_loss,
        "dye_range": dye_range_loss,
    }


def tensor_loss_to_floats(losses: dict[str, torch.Tensor]) -> dict[str, float]:
    return {name: float(value.detach().cpu()) for name, value in losses.items()}


def rollout_nca_predictions(
    model: FluidNCA,
    initial_visible: torch.Tensor,
    rollout_length: int,
    nca_steps: int,
    stochastic: bool | None = None,
) -> list[torch.Tensor]:
    state = model.seed(initial_visible)
    predicted_states = []
    for _ in range(rollout_length):
        state = model(state, steps=nca_steps, stochastic=stochastic)
        predicted_states.append(state)
    return predicted_states


def energy_growth_excess_loss(
    previous_pred_visible: torch.Tensor,
    current_pred_visible: torch.Tensor,
    previous_target_visible: torch.Tensor,
    current_target_visible: torch.Tensor,
    config: FluidLossConfig,
) -> torch.Tensor:
    previous_pred_velocity, _ = decode_visible(previous_pred_visible, config.velocity_scale)
    current_pred_velocity, _ = decode_visible(current_pred_visible, config.velocity_scale)
    previous_target_velocity, _ = decode_visible(previous_target_visible, config.velocity_scale)
    current_target_velocity, _ = decode_visible(current_target_visible, config.velocity_scale)

    predicted_growth = kinetic_energy(current_pred_velocity) - kinetic_energy(previous_pred_velocity)
    target_growth = kinetic_energy(current_target_velocity) - kinetic_energy(previous_target_velocity)
    return F.relu(predicted_growth - target_growth).square().mean()


def compute_rollout_loss(
    model: FluidNCA,
    initial_visible: torch.Tensor,
    target_rollout: torch.Tensor,
    nca_steps: int,
    config: FluidLossConfig,
    stochastic: bool | None = None,
) -> tuple[dict[str, torch.Tensor], list[torch.Tensor]]:
    predicted_states = rollout_nca_predictions(
        model=model,
        initial_visible=initial_visible,
        rollout_length=target_rollout.shape[1],
        nca_steps=nca_steps,
        stochastic=stochastic,
    )
    accumulated: dict[str, torch.Tensor] | None = None
    previous_pred_visible = initial_visible
    previous_target_visible = initial_visible
    for step, predicted_state in enumerate(predicted_states):
        losses = compute_loss(predicted_state, target_rollout[:, step], config)
        if config.energy_growth_weight > 0.0:
            energy_growth_loss = energy_growth_excess_loss(
                previous_pred_visible=previous_pred_visible[:, :VISIBLE_CHANNELS],
                current_pred_visible=predicted_state[:, :VISIBLE_CHANNELS],
                previous_target_visible=previous_target_visible,
                current_target_visible=target_rollout[:, step],
                config=config,
            )
        else:
            energy_growth_loss = predicted_state.new_tensor(0.0)
        losses["energy_growth"] = energy_growth_loss
        losses["total"] = losses["total"] + config.energy_growth_weight * energy_growth_loss
        if accumulated is None:
            accumulated = {name: value for name, value in losses.items()}
        else:
            for name, value in losses.items():
                accumulated[name] = accumulated[name] + value
        previous_pred_visible = predicted_state[:, :VISIBLE_CHANNELS]
        previous_target_visible = target_rollout[:, step]
    if accumulated is None:
        raise ValueError("Rollout loss requires at least one target step.")
    scale = float(target_rollout.shape[1])
    averaged = {name: value / scale for name, value in accumulated.items()}
    return averaged, predicted_states


def overwrite_control_channels(
    state: torch.Tensor, control_visible: torch.Tensor | None
) -> torch.Tensor:
    if control_visible is None or control_visible.shape[1] == 0:
        return state
    updated = state.clone()
    channel_end = VISIBLE_CHANNELS + control_visible.shape[1]
    updated[:, VISIBLE_CHANNELS:channel_end] = control_visible
    return updated


def controlled_nca_step(
    model: FluidNCA,
    state: torch.Tensor,
    control_visible: torch.Tensor,
    nca_steps: int,
    stochastic: bool | None = None,
) -> torch.Tensor:
    state = overwrite_control_channels(state, control_visible)
    for _ in range(nca_steps):
        state = model.step(state, stochastic=stochastic)
        state = overwrite_control_channels(state, control_visible)
    return state


def compute_controlled_rollout_loss(
    model: FluidNCA,
    initial_fluid: torch.Tensor,
    control_rollout: torch.Tensor,
    target_rollout: torch.Tensor,
    nca_steps: int,
    config: FluidLossConfig,
    stochastic: bool | None = None,
) -> tuple[dict[str, torch.Tensor], list[torch.Tensor]]:
    if control_rollout.shape[1] != target_rollout.shape[1]:
        raise ValueError("Control rollout and target rollout must have the same horizon.")
    state = model.seed(torch.cat([initial_fluid, control_rollout[:, 0]], dim=1))
    predicted_states = []
    accumulated: dict[str, torch.Tensor] | None = None
    previous_pred_visible = initial_fluid
    previous_target_visible = initial_fluid
    for step in range(target_rollout.shape[1]):
        state = controlled_nca_step(
            model=model,
            state=state,
            control_visible=control_rollout[:, step],
            nca_steps=nca_steps,
            stochastic=stochastic,
        )
        predicted_states.append(state)
        losses = compute_loss(state, target_rollout[:, step], config)
        if config.energy_growth_weight > 0.0:
            energy_growth_loss = energy_growth_excess_loss(
                previous_pred_visible=previous_pred_visible,
                current_pred_visible=state[:, :VISIBLE_CHANNELS],
                previous_target_visible=previous_target_visible,
                current_target_visible=target_rollout[:, step],
                config=config,
            )
        else:
            energy_growth_loss = state.new_tensor(0.0)
        losses["energy_growth"] = energy_growth_loss
        losses["total"] = losses["total"] + config.energy_growth_weight * energy_growth_loss
        if accumulated is None:
            accumulated = {name: value for name, value in losses.items()}
        else:
            for name, value in losses.items():
                accumulated[name] = accumulated[name] + value
        previous_pred_visible = state[:, :VISIBLE_CHANNELS]
        previous_target_visible = target_rollout[:, step]
    if accumulated is None:
        raise ValueError("Controlled rollout loss requires at least one target step.")
    scale = float(target_rollout.shape[1])
    averaged = {name: value / scale for name, value in accumulated.items()}
    return averaged, predicted_states


@torch.no_grad()
def predict_visible_rollout(
    model: FluidNCA,
    initial_visible: torch.Tensor,
    rollout_length: int,
    nca_steps: int,
    stochastic: bool | None = None,
) -> torch.Tensor:
    predicted_states = rollout_nca_predictions(
        model=model,
        initial_visible=initial_visible,
        rollout_length=rollout_length,
        nca_steps=nca_steps,
        stochastic=stochastic,
    )
    rollout = [initial_visible] + [state[:, :VISIBLE_CHANNELS] for state in predicted_states]
    return torch.stack(rollout, dim=1)


@torch.no_grad()
def predict_controlled_visible_rollout(
    model: FluidNCA,
    initial_fluid: torch.Tensor,
    control_rollout: torch.Tensor,
    nca_steps: int,
    stochastic: bool | None = None,
) -> torch.Tensor:
    if control_rollout.shape[1] == 0:
        raise ValueError("Controlled rollout prediction requires at least one control step.")
    state = model.seed(torch.cat([initial_fluid, control_rollout[:, 0]], dim=1))
    rollout = [initial_fluid]
    for step in range(control_rollout.shape[1]):
        state = controlled_nca_step(
            model=model,
            state=state,
            control_visible=control_rollout[:, step],
            nca_steps=nca_steps,
            stochastic=stochastic,
        )
        rollout.append(state[:, :VISIBLE_CHANNELS])
    return torch.stack(rollout, dim=1)


def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def choose_device(device: str = "auto") -> tuple[torch.device, str]:
    requested = device.lower()
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda"), torch.cuda.get_device_name(0)
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps"), "Apple Metal"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_built():
            return (
                torch.device("cpu"),
                "Falling back to CPU because PyTorch reports MPS is unavailable on this host.",
            )
        return torch.device("cpu"), "CPU"
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested, but torch.cuda.is_available() is False.")
        return torch.device("cuda"), torch.cuda.get_device_name(0)
    if requested == "mps":
        if not hasattr(torch.backends, "mps") or not torch.backends.mps.is_available():
            raise RuntimeError("MPS was requested, but torch.backends.mps.is_available() is False.")
        return torch.device("mps"), "Apple Metal"
    if requested == "cpu":
        return torch.device("cpu"), "CPU"
    raise ValueError(f"Unsupported device option: {device}")


def encode_fluid_state(fluid: Fluid, velocity_scale: float) -> np.ndarray:
    visible = np.empty((VISIBLE_CHANNELS, *fluid.shape), dtype=np.float32)
    visible[0] = fluid.velocity[0] / velocity_scale
    visible[1] = fluid.velocity[1] / velocity_scale
    visible[2] = fluid.dye
    return visible


def encode_forcing_fields(
    forcing_velocity: np.ndarray, forcing_dye: np.ndarray, velocity_scale: float
) -> np.ndarray:
    visible = np.empty((VISIBLE_CHANNELS, *forcing_dye.shape), dtype=np.float32)
    visible[0] = forcing_velocity[0] / velocity_scale
    visible[1] = forcing_velocity[1] / velocity_scale
    visible[2] = forcing_dye
    return visible


def gaussian_field(
    shape: tuple[int, int], center: tuple[float, float] | np.ndarray, sigma: float
) -> np.ndarray:
    yy, xx = np.indices(shape).astype(np.float32)
    center_y, center_x = float(center[0]), float(center[1])
    dy = yy - center_y
    dx = xx - center_x
    return np.exp(-(dy * dy + dx * dx) / (2.0 * sigma * sigma)).astype(np.float32)


def standardize_field(field: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    centered = field.astype(np.float32) - float(field.mean())
    std = float(centered.std())
    if std < eps:
        return np.zeros_like(centered, dtype=np.float32)
    return centered / std


def spectral_noise_field(
    shape: tuple[int, int],
    rng: np.random.Generator,
    min_radius: float,
    max_radius: float,
    exponent: float,
) -> np.ndarray:
    height, width = shape
    ky = np.fft.fftfreq(height)[:, None] * height
    kx = np.fft.rfftfreq(width)[None, :] * width
    radius = np.sqrt(ky * ky + kx * kx)
    envelope = np.zeros_like(radius, dtype=np.float32)
    active = (radius >= min_radius) & (radius <= max_radius)
    envelope[active] = 1.0 / np.maximum(radius[active], 1.0) ** exponent
    phase = rng.uniform(-math.pi, math.pi, size=envelope.shape)
    amplitude = rng.normal(size=envelope.shape).astype(np.float32) * envelope
    spectrum = amplitude * (np.cos(phase) + 1j * np.sin(phase))
    spectrum[0, 0] = 0.0
    field = np.fft.irfft2(spectrum, s=shape).astype(np.float32)
    return standardize_field(field)


def velocity_from_streamfunction(streamfunction: np.ndarray) -> np.ndarray:
    grad_y, grad_x = np.gradient(streamfunction.astype(np.float32))
    velocity = np.empty((2, *streamfunction.shape), dtype=np.float32)
    velocity[0] = grad_x.astype(np.float32)
    velocity[1] = (-grad_y).astype(np.float32)
    return velocity


def scale_velocity_rms(
    velocity: np.ndarray, target_rms: float, max_speed: float | None = None, eps: float = 1e-6
) -> np.ndarray:
    speed = np.sqrt(np.sum(velocity * velocity, axis=0))
    rms = float(np.sqrt(np.mean(speed * speed)))
    if rms < eps:
        scaled = np.zeros_like(velocity, dtype=np.float32)
    else:
        scaled = velocity * (float(target_rms) / rms)
    if max_speed is not None:
        speed = np.sqrt(np.sum(scaled * scaled, axis=0))
        factor = np.minimum(1.0, float(max_speed) / np.maximum(speed, eps)).astype(np.float32)
        scaled = scaled * factor[None]
    return scaled.astype(np.float32)


def add_velocity_blob(
    velocity: np.ndarray,
    center: tuple[float, float] | np.ndarray,
    sigma: float,
    vector: tuple[float, float] | np.ndarray,
    amplitude: float = 1.0,
) -> None:
    mask = gaussian_field(velocity.shape[1:], center, sigma)
    velocity[0] += float(amplitude) * float(vector[0]) * mask
    velocity[1] += float(amplitude) * float(vector[1]) * mask


def add_dye_blob(
    dye: np.ndarray,
    center: tuple[float, float] | np.ndarray,
    sigma: float,
    amplitude: float,
) -> None:
    dye += float(amplitude) * gaussian_field(dye.shape, center, sigma)


def add_vortex_blob(
    velocity: np.ndarray,
    center: tuple[float, float] | np.ndarray,
    sigma: float,
    strength: float,
    clockwise: bool,
) -> None:
    yy, xx = np.indices(velocity.shape[1:]).astype(np.float32)
    center_y, center_x = float(center[0]), float(center[1])
    dy = yy - center_y
    dx = xx - center_x
    radius = np.sqrt(dx * dx + dy * dy) + 1e-4
    tangent_y = -dx / radius
    tangent_x = dy / radius
    if clockwise:
        tangent_y = -tangent_y
        tangent_x = -tangent_x
    falloff = (radius / max(sigma, 1e-3)) * gaussian_field(velocity.shape[1:], center, sigma)
    velocity[0] += float(strength) * tangent_y * falloff
    velocity[1] += float(strength) * tangent_x * falloff


def make_radial_inflow(
    shape: tuple[int, int], rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, int]:
    center = np.array(shape, dtype=np.float32) / 2.0
    jitter = rng.uniform(-0.1, 0.1, size=2) * min(shape)
    center = center + jitter
    padding = rng.integers(max(3, min(shape) // 10), max(5, min(shape) // 4))
    radius = max(4.0, np.min(np.minimum(center, np.array(shape) - center)) - padding)
    jet_count = int(rng.integers(3, 7))
    phase = rng.uniform(-np.pi, np.pi)
    jet_radius = float(rng.uniform(max(1.5, min(shape) / 24.0), max(3.0, min(shape) / 10.0)))
    jet_velocity = float(rng.uniform(0.4, 1.0))
    inflow_duration = int(rng.integers(10, 28))

    indices = np.indices(shape)
    inflow_velocity = np.zeros((2, *shape), dtype=np.float32)
    inflow_dye = np.zeros(shape, dtype=np.float32)
    points = np.linspace(-np.pi, np.pi, jet_count, endpoint=False) + phase
    for angle in points:
        direction = np.array((math.cos(angle), math.sin(angle)), dtype=np.float32)
        point = radius * direction + center
        normal = -direction
        mask = np.linalg.norm(indices - point[:, None, None], axis=0) <= jet_radius
        inflow_velocity[:, mask] += normal[:, None] * jet_velocity
        inflow_dye[mask] = 1.0
    return inflow_velocity, inflow_dye, inflow_duration


@dataclass
class GaussianForcingEmitter:
    kind: str
    center: np.ndarray
    drift: np.ndarray
    sigma: float
    amplitude: float
    direction: np.ndarray
    dye_strength: float
    start_step: int
    end_step: int
    pulse_period: float
    pulse_phase: float
    pulse_bias: float
    swirl: float = 1.0


def normalize_vector(vector: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm < eps:
        return np.zeros_like(vector, dtype=np.float32)
    return (vector / norm).astype(np.float32)


def gaussian_mask(
    indices: np.ndarray, center: np.ndarray, sigma: float, shape: tuple[int, int]
) -> np.ndarray:
    clipped_center = np.clip(center, (0.0, 0.0), np.array(shape, dtype=np.float32) - 1.0)
    dy = indices[0] - clipped_center[0]
    dx = indices[1] - clipped_center[1]
    return np.exp(-(dy * dy + dx * dx) / (2.0 * sigma * sigma)).astype(np.float32)


def boundary_emitter_params(
    shape: tuple[int, int], rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    side = int(rng.integers(0, 4))
    height, width = shape
    if side == 0:
        center = np.array((rng.uniform(2.0, height - 3.0), 1.5), dtype=np.float32)
        normal = np.array((0.0, 1.0), dtype=np.float32)
        tangent = np.array((1.0, 0.0), dtype=np.float32)
    elif side == 1:
        center = np.array((rng.uniform(2.0, height - 3.0), width - 2.5), dtype=np.float32)
        normal = np.array((0.0, -1.0), dtype=np.float32)
        tangent = np.array((1.0, 0.0), dtype=np.float32)
    elif side == 2:
        center = np.array((1.5, rng.uniform(2.0, width - 3.0)), dtype=np.float32)
        normal = np.array((1.0, 0.0), dtype=np.float32)
        tangent = np.array((0.0, 1.0), dtype=np.float32)
    else:
        center = np.array((height - 2.5, rng.uniform(2.0, width - 3.0)), dtype=np.float32)
        normal = np.array((-1.0, 0.0), dtype=np.float32)
        tangent = np.array((0.0, 1.0), dtype=np.float32)
    return center, normal, tangent


def random_emitter_interval(
    rng: np.random.Generator, rollout_length: int
) -> tuple[int, int]:
    start = int(rng.integers(0, max(2, rollout_length // 2)))
    duration_low = max(6, rollout_length // 6)
    duration_high = max(duration_low + 1, rollout_length)
    duration = int(rng.integers(duration_low, duration_high))
    end = min(rollout_length, start + duration)
    return start, max(start + 1, end)


def build_random_emitters(
    shape: tuple[int, int], rollout_length: int, rng: np.random.Generator
) -> list[GaussianForcingEmitter]:
    emitter_count = int(rng.integers(2, 6))
    emitters: list[GaussianForcingEmitter] = []
    height, width = shape
    for _ in range(emitter_count):
        start_step, end_step = random_emitter_interval(rng, rollout_length)
        pulse_period = float(rng.uniform(3.0, 14.0))
        pulse_phase = float(rng.uniform(-math.pi, math.pi))
        pulse_bias = float(rng.uniform(0.25, 0.85))
        if rng.random() < 0.55:
            center, normal, tangent = boundary_emitter_params(shape, rng)
            direction = normalize_vector(
                normal + float(rng.uniform(-0.75, 0.75)) * tangent
            )
            drift = tangent * float(rng.uniform(-0.35, 0.35))
            emitters.append(
                GaussianForcingEmitter(
                    kind="jet",
                    center=center,
                    drift=drift.astype(np.float32),
                    sigma=float(rng.uniform(1.4, max(2.5, min(shape) / 7.0))),
                    amplitude=float(rng.uniform(0.18, 0.9)),
                    direction=direction,
                    dye_strength=float(rng.uniform(0.3, 1.0)),
                    start_step=start_step,
                    end_step=end_step,
                    pulse_period=pulse_period,
                    pulse_phase=pulse_phase,
                    pulse_bias=pulse_bias,
                )
            )
        else:
            center = np.array(
                (
                    rng.uniform(height * 0.18, height * 0.82),
                    rng.uniform(width * 0.18, width * 0.82),
                ),
                dtype=np.float32,
            )
            drift = np.array(
                (rng.uniform(-0.2, 0.2), rng.uniform(-0.2, 0.2)), dtype=np.float32
            )
            emitters.append(
                GaussianForcingEmitter(
                    kind="swirl",
                    center=center,
                    drift=drift,
                    sigma=float(rng.uniform(2.2, max(3.0, min(shape) / 5.0))),
                    amplitude=float(rng.uniform(0.12, 0.55)),
                    direction=np.zeros(2, dtype=np.float32),
                    dye_strength=float(rng.uniform(0.15, 0.7)),
                    start_step=start_step,
                    end_step=end_step,
                    pulse_period=pulse_period,
                    pulse_phase=pulse_phase,
                    pulse_bias=pulse_bias,
                    swirl=float(rng.choice((-1.0, 1.0))),
                )
            )
    return emitters


def emitter_forcing(
    emitter: GaussianForcingEmitter,
    indices: np.ndarray,
    shape: tuple[int, int],
    step: int,
) -> tuple[np.ndarray, np.ndarray]:
    if step < emitter.start_step or step >= emitter.end_step:
        return np.zeros((2, *shape), dtype=np.float32), np.zeros(shape, dtype=np.float32)
    local_step = float(step - emitter.start_step)
    center = emitter.center + emitter.drift * local_step
    mask = gaussian_mask(indices, center, emitter.sigma, shape)
    phase = 2.0 * math.pi * local_step / emitter.pulse_period + emitter.pulse_phase
    modulation = emitter.pulse_bias + (1.0 - emitter.pulse_bias) * 0.5 * (1.0 + math.sin(phase))
    velocity = np.zeros((2, *shape), dtype=np.float32)
    if emitter.kind == "jet":
        velocity += emitter.amplitude * modulation * emitter.direction[:, None, None] * mask[None]
    elif emitter.kind == "swirl":
        dy = indices[0] - center[0]
        dx = indices[1] - center[1]
        radius = np.sqrt(dy * dy + dx * dx) + 1e-4
        tangent = np.stack((-dx / radius, dy / radius)).astype(np.float32)
        velocity += emitter.amplitude * emitter.swirl * modulation * tangent * mask[None]
    else:
        raise ValueError(f"Unsupported emitter kind: {emitter.kind}")
    dye = emitter.dye_strength * modulation * mask
    return velocity, dye.astype(np.float32)


def build_collision_free_decay_fluid(shape: tuple[int, int], rng: np.random.Generator) -> Fluid:
    fluid = Fluid(shape, "dye")
    center = np.array(shape, dtype=np.float32) / 2.0
    center += rng.uniform(-0.08, 0.08, size=2).astype(np.float32) * min(shape)
    ring_radius = float(rng.uniform(min(shape) * 0.24, min(shape) * 0.38))
    jet_count = int(rng.integers(3, 8))
    jet_radius = float(rng.uniform(max(1.6, min(shape) * 0.025), max(3.2, min(shape) * 0.075)))
    jet_speed = float(rng.uniform(0.7, 1.25))
    inflow_steps = int(rng.integers(8, 22))
    angle_offset = float(rng.uniform(-math.pi, math.pi))
    tangential_bias = float(rng.uniform(-0.55, 0.55))

    inflow_velocity = np.zeros_like(fluid.velocity)
    inflow_dye = np.zeros(fluid.shape, dtype=np.float32)
    angles = np.linspace(-math.pi, math.pi, jet_count, endpoint=False) + angle_offset
    for angle in angles:
        radial = np.array((math.cos(angle), math.sin(angle)), dtype=np.float32)
        tangent = np.array((-radial[1], radial[0]), dtype=np.float32)
        direction = normalize_vector(-radial + tangential_bias * tangent)
        point = center + ring_radius * radial
        mask = gaussian_field(shape, point, jet_radius)
        inflow_velocity[0] += direction[0] * jet_speed * mask
        inflow_velocity[1] += direction[1] * jet_speed * mask
        inflow_dye += mask

    for _ in range(inflow_steps):
        fluid.velocity += inflow_velocity
        fluid.dye += inflow_dye
        fluid.step()
    return fluid


def build_blob_collision_free_decay_fluid(
    shape: tuple[int, int], rng: np.random.Generator
) -> Fluid:
    fluid = Fluid(shape, "dye")
    center = np.array(shape, dtype=np.float32) / 2.0
    blob_count = int(rng.integers(2, 5))
    for index in range(blob_count):
        blob_center = np.array(
            (
                rng.uniform(shape[0] * 0.22, shape[0] * 0.78),
                rng.uniform(shape[1] * 0.22, shape[1] * 0.78),
            ),
            dtype=np.float32,
        )
        sigma = float(rng.uniform(min(shape) * 0.05, min(shape) * 0.12))
        toward_center = center - blob_center
        tangent = np.array((-toward_center[1], toward_center[0]), dtype=np.float32)
        tangent_weight = float(rng.uniform(-0.6, 0.6))
        direction = normalize_vector(toward_center + tangent_weight * tangent)
        speed = float(rng.uniform(0.55, 1.15))
        add_velocity_blob(fluid.velocity, blob_center, sigma, direction, amplitude=speed)
        add_dye_blob(fluid.dye, blob_center, sigma * float(rng.uniform(0.85, 1.15)), amplitude=float(rng.uniform(0.6, 1.2)))
        if index == 0:
            offset = rng.uniform(-0.12, 0.12, size=2).astype(np.float32) * min(shape)
            add_dye_blob(fluid.dye, blob_center + offset, sigma * 0.75, amplitude=0.35)
    return fluid


def build_vortex_pair_free_decay_fluid(shape: tuple[int, int], rng: np.random.Generator) -> Fluid:
    fluid = Fluid(shape, "dye")
    center = np.array(shape, dtype=np.float32) / 2.0
    orientation = float(rng.uniform(-math.pi, math.pi))
    direction = np.array((math.sin(orientation), math.cos(orientation)), dtype=np.float32)
    separation = float(rng.uniform(min(shape) * 0.16, min(shape) * 0.26))
    offset = 0.5 * separation * direction
    sigma = float(rng.uniform(min(shape) * 0.09, min(shape) * 0.14))
    strength = float(rng.uniform(1.0, 1.45))
    first = center - offset
    second = center + offset
    add_vortex_blob(fluid.velocity, first, sigma, strength, clockwise=False)
    add_vortex_blob(fluid.velocity, second, sigma, strength, clockwise=True)
    travel = np.array((-direction[1], direction[0]), dtype=np.float32)
    bias = float(rng.uniform(0.12, 0.28))
    fluid.velocity[0] += bias * travel[0]
    fluid.velocity[1] += bias * travel[1]
    add_dye_blob(fluid.dye, first + 0.18 * sigma * travel, sigma * 0.48, amplitude=1.0)
    add_dye_blob(fluid.dye, second - 0.18 * sigma * travel, sigma * 0.48, amplitude=1.0)
    if rng.random() < 0.7:
        passive_center = center + rng.uniform(-0.18, 0.18, size=2).astype(np.float32) * min(shape)
        add_dye_blob(fluid.dye, passive_center, sigma * 0.42, amplitude=float(rng.uniform(0.25, 0.55)))
    return fluid


def build_shear_free_decay_fluid(shape: tuple[int, int], rng: np.random.Generator) -> Fluid:
    fluid = Fluid(shape, "dye")
    yy, xx = np.indices(shape).astype(np.float32)
    horizontal = bool(rng.random() < 0.5)
    band = float(rng.uniform(min(shape) * 0.06, min(shape) * 0.10))
    speed = float(rng.uniform(0.65, 1.0))
    phase = float(rng.uniform(-math.pi, math.pi))
    wave_amp = float(rng.uniform(2.0, 5.0))
    wave_freq = float(rng.uniform(2.2, 4.2))
    if horizontal:
        center_line = float(rng.uniform(shape[0] * 0.38, shape[0] * 0.62))
        wave = np.sin(xx / shape[1] * wave_freq * math.pi + phase)
        signed = (yy - center_line - wave_amp * wave) / band
        top_mask = 0.5 * (1.0 - np.tanh(signed))
        bottom_mask = 1.0 - top_mask
        fluid.velocity[1] += speed * top_mask
        fluid.velocity[1] -= speed * bottom_mask
        fluid.velocity[0] += 0.24 * wave * np.exp(-(signed * signed) / 2.0)
    else:
        center_line = float(rng.uniform(shape[1] * 0.38, shape[1] * 0.62))
        wave = np.sin(yy / shape[0] * wave_freq * math.pi + phase)
        signed = (xx - center_line - wave_amp * wave) / band
        left_mask = 0.5 * (1.0 - np.tanh(signed))
        right_mask = 1.0 - left_mask
        fluid.velocity[0] += speed * left_mask
        fluid.velocity[0] -= speed * right_mask
        fluid.velocity[1] += 0.24 * wave * np.exp(-(signed * signed) / 2.0)
    fluid.dye += (0.5 + 0.45 * np.tanh(-signed)).astype(np.float32)
    for _ in range(int(rng.integers(1, 4))):
        blob_center = np.array(
            (
                rng.uniform(shape[0] * 0.18, shape[0] * 0.82),
                rng.uniform(shape[1] * 0.18, shape[1] * 0.82),
            ),
            dtype=np.float32,
        )
        add_dye_blob(
            fluid.dye,
            blob_center,
            sigma=float(rng.uniform(min(shape) * 0.035, min(shape) * 0.065)),
            amplitude=float(rng.uniform(-0.25, 0.35)),
        )
    return fluid


def build_random_free_decay_fluid(shape: tuple[int, int], rng: np.random.Generator) -> Fluid:
    choice = int(rng.integers(0, 4))
    if choice == 0:
        return build_collision_free_decay_fluid(shape, rng)
    if choice == 1:
        return build_blob_collision_free_decay_fluid(shape, rng)
    if choice == 2:
        return build_vortex_pair_free_decay_fluid(shape, rng)
    return build_shear_free_decay_fluid(shape, rng)


def build_randomized_free_decay_fluid(shape: tuple[int, int], rng: np.random.Generator) -> Fluid:
    fluid = Fluid(shape, "dye")

    coarse_stream = spectral_noise_field(
        shape=shape,
        rng=rng,
        min_radius=0.8,
        max_radius=float(rng.uniform(2.8, 4.6)),
        exponent=float(rng.uniform(1.2, 2.0)),
    )
    detail_stream = spectral_noise_field(
        shape=shape,
        rng=rng,
        min_radius=2.0,
        max_radius=float(rng.uniform(4.5, 9.0)),
        exponent=float(rng.uniform(1.6, 2.6)),
    )
    streamfunction = coarse_stream + float(rng.uniform(0.18, 0.45)) * detail_stream
    fluid.velocity[...] = scale_velocity_rms(
        velocity_from_streamfunction(streamfunction),
        target_rms=float(rng.uniform(0.22, 0.42)),
        max_speed=float(rng.uniform(0.85, 1.25)),
    )

    for _ in range(int(rng.integers(0, 4))):
        center = np.array(
            (
                rng.uniform(shape[0] * 0.12, shape[0] * 0.88),
                rng.uniform(shape[1] * 0.12, shape[1] * 0.88),
            ),
            dtype=np.float32,
        )
        sigma = float(rng.uniform(min(shape) * 0.045, min(shape) * 0.12))
        if rng.random() < 0.5:
            angle = float(rng.uniform(-math.pi, math.pi))
            direction = np.array((math.sin(angle), math.cos(angle)), dtype=np.float32)
            add_velocity_blob(
                fluid.velocity,
                center,
                sigma,
                direction,
                amplitude=float(rng.uniform(0.12, 0.45)),
            )
        else:
            add_vortex_blob(
                fluid.velocity,
                center,
                sigma,
                strength=float(rng.uniform(0.2, 0.65)),
                clockwise=bool(rng.integers(0, 2)),
            )

    if rng.random() < 0.45:
        shear_axis = bool(rng.integers(0, 2))
        phase = float(rng.uniform(-math.pi, math.pi))
        band = float(rng.uniform(min(shape) * 0.06, min(shape) * 0.12))
        if shear_axis:
            yy, xx = np.indices(shape).astype(np.float32)
            center_line = float(rng.uniform(shape[0] * 0.30, shape[0] * 0.70))
            mask = np.exp(-((yy - center_line) ** 2) / (2.0 * band * band)).astype(np.float32)
            fluid.velocity[1] += (
                float(rng.uniform(0.08, 0.28))
                * np.sin(xx / shape[1] * rng.uniform(1.5, 4.2) * math.pi + phase)
                * mask
            )
        else:
            yy, xx = np.indices(shape).astype(np.float32)
            center_line = float(rng.uniform(shape[1] * 0.30, shape[1] * 0.70))
            mask = np.exp(-((xx - center_line) ** 2) / (2.0 * band * band)).astype(np.float32)
            fluid.velocity[0] += (
                float(rng.uniform(0.08, 0.28))
                * np.sin(yy / shape[0] * rng.uniform(1.5, 4.2) * math.pi + phase)
                * mask
            )

    fluid.velocity[...] = scale_velocity_rms(
        fluid.velocity,
        target_rms=float(rng.uniform(0.24, 0.48)),
        max_speed=float(rng.uniform(0.9, 1.35)),
    )

    dye_field = spectral_noise_field(
        shape=shape,
        rng=rng,
        min_radius=0.5,
        max_radius=float(rng.uniform(2.2, 5.6)),
        exponent=float(rng.uniform(1.4, 2.4)),
    )
    contrast = float(rng.uniform(0.9, 1.9))
    bias = float(rng.uniform(-0.45, 0.45))
    fluid.dye[...] = (0.5 + 0.5 * np.tanh(contrast * (dye_field - bias))).astype(np.float32)
    for _ in range(int(rng.integers(1, 5))):
        add_dye_blob(
            fluid.dye,
            center=np.array(
                (
                    rng.uniform(shape[0] * 0.10, shape[0] * 0.90),
                    rng.uniform(shape[1] * 0.10, shape[1] * 0.90),
                ),
                dtype=np.float32,
            ),
            sigma=float(rng.uniform(min(shape) * 0.035, min(shape) * 0.13)),
            amplitude=float(rng.uniform(-0.28, 0.42)),
        )
    fluid.dye[...] = np.clip(fluid.dye, 0.0, 1.0)
    return fluid


class DiverseFluidTrajectory:
    def __init__(
        self,
        shape: tuple[int, int],
        velocity_scale: float,
        seed: int,
        rollout_steps_range: tuple[int, int] = (48, 128),
        warmup_steps_range: tuple[int, int] = (4, 20),
        min_activity: float = 0.02,
    ) -> None:
        self.shape = shape
        self.velocity_scale = velocity_scale
        self.rng = np.random.default_rng(seed)
        self.rollout_steps_range = rollout_steps_range
        self.warmup_steps_range = warmup_steps_range
        self.min_activity = min_activity
        self.indices = np.indices(shape).astype(np.float32)
        self.reset()

    def reset(self) -> None:
        self.fluid = Fluid(self.shape, "dye")
        self.rollout_length = int(self.rng.integers(*self.rollout_steps_range))
        self.current_step = 0
        self.emitters = build_random_emitters(self.shape, self.rollout_length, self.rng)
        warmup_low, warmup_high = self.warmup_steps_range
        capped_high = min(warmup_high, max(warmup_low + 1, self.rollout_length // 2))
        if capped_high <= warmup_low:
            warmup_steps = warmup_low
        else:
            warmup_steps = int(self.rng.integers(warmup_low, capped_high))
        for _ in range(warmup_steps):
            self.apply_forcing(self.current_step)
            self.fluid.step()
            self.current_step += 1
            if self.current_step >= self.rollout_length:
                break
        if self.activity() < self.min_activity:
            inflow_velocity, inflow_dye, inflow_duration = make_radial_inflow(
                self.shape, self.rng
            )
            extra_steps = min(inflow_duration, max(4, self.rollout_length - self.current_step))
            for _ in range(extra_steps):
                self.fluid.velocity += inflow_velocity
                self.fluid.dye += inflow_dye
                self.fluid.step()
                self.current_step += 1
                if self.current_step >= self.rollout_length:
                    break

    def remaining_steps(self) -> int:
        return self.rollout_length - self.current_step

    def forcing_fields(self, step: int) -> tuple[np.ndarray, np.ndarray]:
        total_velocity = np.zeros((2, *self.shape), dtype=np.float32)
        total_dye = np.zeros(self.shape, dtype=np.float32)
        for emitter in self.emitters:
            velocity, dye = emitter_forcing(emitter, self.indices, self.shape, step)
            total_velocity += velocity
            total_dye += dye
        return total_velocity, total_dye

    def forcing_visible(self, step: int) -> np.ndarray:
        forcing_velocity, forcing_dye = self.forcing_fields(step)
        return encode_forcing_fields(forcing_velocity, forcing_dye, self.velocity_scale)

    def apply_forcing(self, step: int) -> None:
        total_velocity, total_dye = self.forcing_fields(step)
        self.fluid.velocity += total_velocity
        self.fluid.dye += total_dye

    def activity(self) -> float:
        speed = np.linalg.norm(self.fluid.velocity, axis=0).mean()
        return float(speed + self.fluid.dye.mean())

    def current_visible(self) -> np.ndarray:
        return encode_fluid_state(self.fluid, self.velocity_scale)

    def next_rollout(self, horizon: int) -> np.ndarray:
        attempts = 0
        while self.remaining_steps() < horizon or (
            self.current_step >= 8 and self.activity() < self.min_activity
        ):
            self.reset()
            attempts += 1
            if attempts >= 4:
                break
        rollout = [self.current_visible()]
        for _ in range(horizon):
            self.apply_forcing(self.current_step)
            self.fluid.step()
            self.current_step += 1
            rollout.append(self.current_visible())
        if self.remaining_steps() < 1 or (
            self.current_step >= 8 and self.activity() < self.min_activity
        ):
            self.reset()
        return np.stack(rollout)

    def next_conditioned_rollout(self, horizon: int) -> tuple[np.ndarray, np.ndarray]:
        attempts = 0
        while self.remaining_steps() < horizon or (
            self.current_step >= 8 and self.activity() < self.min_activity
        ):
            self.reset()
            attempts += 1
            if attempts >= 4:
                break
        rollout = [self.current_visible()]
        controls = []
        for _ in range(horizon):
            controls.append(self.forcing_visible(self.current_step))
            self.apply_forcing(self.current_step)
            self.fluid.step()
            self.current_step += 1
            rollout.append(self.current_visible())
        if self.remaining_steps() < 1 or (
            self.current_step >= 8 and self.activity() < self.min_activity
        ):
            self.reset()
        return np.stack(rollout), np.stack(controls)


class DiverseFreeDecayTrajectory:
    def __init__(
        self,
        shape: tuple[int, int],
        velocity_scale: float,
        seed: int,
        rollout_steps_range: tuple[int, int] = (64, 160),
        warmup_steps_range: tuple[int, int] = (0, 24),
        min_activity: float = 0.02,
    ) -> None:
        self.shape = shape
        self.velocity_scale = velocity_scale
        self.rng = np.random.default_rng(seed)
        self.rollout_steps_range = rollout_steps_range
        self.warmup_steps_range = warmup_steps_range
        self.min_activity = min_activity
        self.reset()

    def reset(self) -> None:
        attempts = 0
        while True:
            self.fluid = build_random_free_decay_fluid(self.shape, self.rng)
            self.rollout_length = int(self.rng.integers(*self.rollout_steps_range))
            self.current_step = 0
            warmup_low, warmup_high = self.warmup_steps_range
            capped_high = min(warmup_high, max(warmup_low + 1, self.rollout_length // 3))
            if capped_high <= warmup_low:
                warmup_steps = warmup_low
            else:
                warmup_steps = int(self.rng.integers(warmup_low, capped_high))
            for _ in range(warmup_steps):
                self.fluid.step()
                self.current_step += 1
                if self.current_step >= self.rollout_length:
                    break
            if self.activity() >= self.min_activity or attempts >= 4:
                break
            attempts += 1

    def remaining_steps(self) -> int:
        return self.rollout_length - self.current_step

    def activity(self) -> float:
        speed = np.linalg.norm(self.fluid.velocity, axis=0).mean()
        return float(speed + self.fluid.dye.mean())

    def current_visible(self) -> np.ndarray:
        return encode_fluid_state(self.fluid, self.velocity_scale)

    def next_rollout(self, horizon: int) -> np.ndarray:
        attempts = 0
        while self.remaining_steps() < horizon or (
            self.current_step >= 8 and self.activity() < self.min_activity
        ):
            self.reset()
            attempts += 1
            if attempts >= 4:
                break
        rollout = [self.current_visible()]
        for _ in range(horizon):
            self.fluid.step()
            self.current_step += 1
            rollout.append(self.current_visible())
        if self.remaining_steps() < 1 or (
            self.current_step >= 8 and self.activity() < self.min_activity
        ):
            self.reset()
        return np.stack(rollout)


class RandomizedFreeDecayTrajectory:
    def __init__(
        self,
        shape: tuple[int, int],
        velocity_scale: float,
        seed: int,
        rollout_steps_range: tuple[int, int] = (64, 160),
        warmup_steps_range: tuple[int, int] = (0, 24),
        min_activity: float = 0.02,
    ) -> None:
        self.shape = shape
        self.velocity_scale = velocity_scale
        self.rng = np.random.default_rng(seed)
        self.rollout_steps_range = rollout_steps_range
        self.warmup_steps_range = warmup_steps_range
        self.min_activity = min_activity
        self.reset()

    def reset(self) -> None:
        attempts = 0
        while True:
            self.fluid = build_randomized_free_decay_fluid(self.shape, self.rng)
            self.rollout_length = int(self.rng.integers(*self.rollout_steps_range))
            self.current_step = 0
            warmup_low, warmup_high = self.warmup_steps_range
            capped_high = min(warmup_high, max(warmup_low + 1, self.rollout_length // 3))
            if capped_high <= warmup_low:
                warmup_steps = warmup_low
            else:
                warmup_steps = int(self.rng.integers(warmup_low, capped_high))
            for _ in range(warmup_steps):
                self.fluid.step()
                self.current_step += 1
                if self.current_step >= self.rollout_length:
                    break
            if self.activity() >= self.min_activity or attempts >= 4:
                break
            attempts += 1

    def remaining_steps(self) -> int:
        return self.rollout_length - self.current_step

    def activity(self) -> float:
        speed = np.linalg.norm(self.fluid.velocity, axis=0).mean()
        return float(speed + self.fluid.dye.mean())

    def current_visible(self) -> np.ndarray:
        return encode_fluid_state(self.fluid, self.velocity_scale)

    def next_rollout(self, horizon: int) -> np.ndarray:
        attempts = 0
        while self.remaining_steps() < horizon or (
            self.current_step >= 8 and self.activity() < self.min_activity
        ):
            self.reset()
            attempts += 1
            if attempts >= 4:
                break
        rollout = [self.current_visible()]
        for _ in range(horizon):
            self.fluid.step()
            self.current_step += 1
            rollout.append(self.current_visible())
        if self.remaining_steps() < 1 or (
            self.current_step >= 8 and self.activity() < self.min_activity
        ):
            self.reset()
        return np.stack(rollout)


class FreeDecayTrajectory:
    def __init__(
        self,
        shape: tuple[int, int],
        velocity_scale: float,
        seed: int,
        free_steps_range: tuple[int, int] = (8, 24),
        min_activity: float = 0.03,
    ) -> None:
        self.shape = shape
        self.velocity_scale = velocity_scale
        self.rng = np.random.default_rng(seed)
        self.free_steps_range = free_steps_range
        self.min_activity = min_activity
        self.reset()

    def reset(self) -> None:
        self.fluid = Fluid(self.shape, "dye")
        inflow_velocity, inflow_dye, inflow_duration = make_radial_inflow(
            self.shape, self.rng
        )
        for _ in range(inflow_duration):
            self.fluid.velocity += inflow_velocity
            self.fluid.dye += inflow_dye
            self.fluid.step()
        self.remaining_steps = int(self.rng.integers(*self.free_steps_range))

    def activity(self) -> float:
        speed = np.linalg.norm(self.fluid.velocity, axis=0).mean()
        return float(speed + self.fluid.dye.mean())

    def current_visible(self) -> np.ndarray:
        return encode_fluid_state(self.fluid, self.velocity_scale)

    def next_pair(self) -> tuple[np.ndarray, np.ndarray]:
        current = self.current_visible()
        self.fluid.step()
        target = self.current_visible()
        self.remaining_steps -= 1
        if self.remaining_steps <= 0 or self.activity() < self.min_activity:
            self.reset()
        return current, target


class FluidSamplePool:
    def __init__(
        self,
        pool_size: int,
        shape: tuple[int, int],
        velocity_scale: float,
        seed: int,
        rollout_steps_range: tuple[int, int] = (48, 128),
        warmup_steps_range: tuple[int, int] = (4, 20),
        sampler: str = "forced",
    ) -> None:
        self.rng = np.random.default_rng(seed)
        self.sampler = sampler
        if sampler == "forced":
            trajectory_cls = DiverseFluidTrajectory
        elif sampler == "free_decay":
            trajectory_cls = DiverseFreeDecayTrajectory
        elif sampler == "free_decay_random":
            trajectory_cls = RandomizedFreeDecayTrajectory
        else:
            raise ValueError(f"Unsupported sampler: {sampler}")
        self.trajectories = [
            trajectory_cls(
                shape=shape,
                velocity_scale=velocity_scale,
                seed=int(seed + index * 17),
                rollout_steps_range=rollout_steps_range,
                warmup_steps_range=warmup_steps_range,
            )
            for index in range(pool_size)
        ]

    def sample_batch(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        current_tensor, target_rollout = self.sample_rollout_batch(batch_size, rollout_length=1)
        return current_tensor, target_rollout[:, 0]

    def sample_rollout_batch(
        self, batch_size: int, rollout_length: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        indices = self.rng.integers(0, len(self.trajectories), size=batch_size)
        rollout_batch = []
        for index in indices:
            rollout = self.trajectories[int(index)].next_rollout(rollout_length)
            rollout_batch.append(rollout)
        rollout_tensor = torch.from_numpy(np.stack(rollout_batch))
        initial_visible = rollout_tensor[:, 0]
        target_rollout = rollout_tensor[:, 1:]
        return initial_visible, target_rollout

    def fixed_batch(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.sample_batch(batch_size)

    def fixed_rollout_batch(
        self, batch_size: int, rollout_length: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.sample_rollout_batch(batch_size, rollout_length)

    def sample_controlled_rollout_batch(
        self, batch_size: int, rollout_length: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.sampler != "forced":
            raise ValueError("Controlled rollout sampling is only available for the forced sampler.")
        indices = self.rng.integers(0, len(self.trajectories), size=batch_size)
        fluid_rollout_batch = []
        control_rollout_batch = []
        for index in indices:
            fluid_rollout, control_rollout = self.trajectories[int(index)].next_conditioned_rollout(
                rollout_length
            )
            fluid_rollout_batch.append(fluid_rollout)
            control_rollout_batch.append(control_rollout)
        fluid_tensor = torch.from_numpy(np.stack(fluid_rollout_batch))
        control_tensor = torch.from_numpy(np.stack(control_rollout_batch))
        initial_fluid = fluid_tensor[:, 0]
        target_rollout = fluid_tensor[:, 1:]
        return initial_fluid, control_tensor, target_rollout

    def fixed_controlled_rollout_batch(
        self, batch_size: int, rollout_length: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.sample_controlled_rollout_batch(batch_size, rollout_length)


def checkpoint_payload(
    model: FluidNCA,
    train_args: dict[str, Any],
    loss_config: FluidLossConfig,
    initial_validation: dict[str, float],
    final_validation: dict[str, float],
    example_current: torch.Tensor | None = None,
    example_target: torch.Tensor | None = None,
) -> dict[str, Any]:
    payload = {
        "model": model.state_dict(),
        "model_config": {
            "visible_channels": model.visible_channels,
            "hidden_channels": model.hidden_channels,
            "hidden_width": model.hidden_width,
            "update_depth": model.update_depth,
            "fire_rate": model.fire_rate,
            "padding_mode": model.padding_mode,
            "perception_scales": model.perception_scales,
        },
        "train_args": train_args,
        "loss_config": asdict(loss_config),
        "initial_validation": initial_validation,
        "final_validation": final_validation,
    }
    if example_current is not None:
        payload["example_current"] = example_current.detach().cpu()
    if example_target is not None:
        payload["example_target"] = example_target.detach().cpu()
    return payload


def load_checkpoint(
    checkpoint_path: str | Path, device: torch.device | str = "cpu"
) -> tuple[FluidNCA, dict[str, Any]]:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    config = checkpoint["model_config"]
    model = FluidNCA(**config)
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    return model, checkpoint


def visible_to_numpy(visible_state: torch.Tensor | np.ndarray) -> np.ndarray:
    if isinstance(visible_state, torch.Tensor):
        return visible_state.detach().cpu().numpy()
    return visible_state


def render_visible_state(
    visible_state: torch.Tensor | np.ndarray,
    velocity_scale: float,
    upscale: int = 6,
) -> Image.Image:
    visible_np = visible_to_numpy(visible_state).astype(np.float32)
    velocity = visible_np[:2] * velocity_scale
    dye = np.clip(visible_np[2], 0.0, 1.0)
    curl = np.gradient(velocity[0], axis=1) - np.gradient(velocity[1], axis=0)
    hue = (np.vectorize(math.erf, otypes=[np.float32])(curl * 2.0) + 1.0) / 4.0
    hsv = np.stack([np.clip(hue, 0.0, 1.0), np.ones_like(dye), dye], axis=-1)
    image = Image.fromarray((hsv * 255).astype(np.uint8), mode="HSV").convert("RGB")
    if upscale > 1:
        image = image.resize(
            (image.width * upscale, image.height * upscale), Image.Resampling.NEAREST
        )
    return image


def label_image(image: Image.Image, label: str) -> Image.Image:
    canvas = Image.new("RGB", (image.width, image.height + 24), "white")
    canvas.paste(image, (0, 24))
    draw = ImageDraw.Draw(canvas)
    draw.text((6, 6), label, fill="black")
    return canvas


def join_horizontally(images: list[Image.Image], gap: int = 8) -> Image.Image:
    width = sum(image.width for image in images) + gap * (len(images) - 1)
    height = max(image.height for image in images)
    canvas = Image.new("RGB", (width, height), "white")
    x = 0
    for image in images:
        canvas.paste(image, (x, 0))
        x += image.width + gap
    return canvas


def join_vertically(images: list[Image.Image], gap: int = 8) -> Image.Image:
    width = max(image.width for image in images)
    height = sum(image.height for image in images) + gap * (len(images) - 1)
    canvas = Image.new("RGB", (width, height), "white")
    y = 0
    for image in images:
        canvas.paste(image, (0, y))
        y += image.height + gap
    return canvas


def make_growth_strip(
    rollout: list[np.ndarray],
    target: np.ndarray,
    velocity_scale: float,
    selected_steps: list[int],
    upscale: int = 6,
) -> Image.Image:
    panels = []
    for step in selected_steps:
        image = render_visible_state(rollout[step], velocity_scale, upscale=upscale)
        panels.append(label_image(image, f"NCA step {step}"))
    panels.append(label_image(render_visible_state(target, velocity_scale, upscale=upscale), "Stable fluids next"))
    return join_horizontally(panels)


def make_growth_gif_frames(
    rollout: list[np.ndarray],
    target: np.ndarray,
    velocity_scale: float,
    upscale: int = 6,
) -> list[Image.Image]:
    target_panel = label_image(
        render_visible_state(target, velocity_scale, upscale=upscale), "Stable fluids next"
    )
    frames = []
    for step, visible in enumerate(rollout):
        prediction_panel = label_image(
            render_visible_state(visible, velocity_scale, upscale=upscale), f"NCA step {step}"
        )
        frames.append(join_horizontally([prediction_panel, target_panel]))
    return frames


def make_rollout_comparison_strip(
    stable_rollout: list[np.ndarray] | np.ndarray,
    nca_rollout: list[np.ndarray] | np.ndarray,
    velocity_scale: float,
    upscale: int = 4,
) -> Image.Image:
    stable_panels = []
    nca_panels = []
    for step, visible in enumerate(stable_rollout):
        stable_panels.append(
            label_image(render_visible_state(visible, velocity_scale, upscale=upscale), f"Stable t={step}")
        )
    for step, visible in enumerate(nca_rollout):
        nca_panels.append(
            label_image(render_visible_state(visible, velocity_scale, upscale=upscale), f"NCA t={step}")
        )
    return join_vertically(
        [join_horizontally(stable_panels), join_horizontally(nca_panels)],
        gap=16,
    )


def save_growth_video(frames: list[Image.Image], output_path: str | Path, fps: int = 6) -> bool:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        return False
    output_path = Path(output_path)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir)
        for index, frame in enumerate(frames):
            frame.save(tmpdir_path / f"frame_{index:04d}.png")
        command = [
            ffmpeg,
            "-y",
            "-framerate",
            str(fps),
            "-i",
            str(tmpdir_path / "frame_%04d.png"),
            "-pix_fmt",
            "yuv420p",
            str(output_path),
        ]
        result = subprocess.run(command, capture_output=True, text=True)
        return result.returncode == 0


def save_loss_plot(
    train_history: list[dict[str, float | int]],
    validation_history: list[dict[str, float | int]],
    output_path: str | Path,
    width: int = 1200,
    height: int = 720,
) -> None:
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    margin_left = 80
    margin_right = 30
    margin_top = 40
    margin_bottom = 70
    plot_width = width - margin_left - margin_right
    plot_height = height - margin_top - margin_bottom
    x0 = margin_left
    y0 = height - margin_bottom
    x1 = width - margin_right
    y1 = margin_top

    train_points = [(int(row["step"]), float(row["total"])) for row in train_history]
    validation_points = [(int(row["step"]), float(row["total"])) for row in validation_history]
    if not train_points and not validation_points:
        image.save(output_path)
        return

    max_step = max([point[0] for point in train_points + validation_points] + [1])
    max_loss = max([point[1] for point in train_points + validation_points] + [1e-6])
    min_loss = min([point[1] for point in train_points + validation_points] + [0.0])
    if abs(max_loss - min_loss) < 1e-9:
        max_loss = min_loss + 1.0

    def map_point(step: int, loss: float) -> tuple[int, int]:
        x = x0 + int(plot_width * step / max_step)
        y = y0 - int(plot_height * (loss - min_loss) / (max_loss - min_loss))
        return x, y

    draw.rectangle((x0, y1, x1, y0), outline="black", width=1)
    for tick in range(6):
        y = y0 - int(plot_height * tick / 5)
        loss = min_loss + (max_loss - min_loss) * tick / 5
        draw.line((x0, y, x1, y), fill=(230, 230, 230), width=1)
        draw.text((10, y - 8), f"{loss:.4f}", fill="black")
    for tick in range(6):
        x = x0 + int(plot_width * tick / 5)
        step = int(max_step * tick / 5)
        draw.line((x, y1, x, y0), fill=(235, 235, 235), width=1)
        draw.text((x - 10, y0 + 12), str(step), fill="black")

    if len(train_points) >= 2:
        draw.line([map_point(step, loss) for step, loss in train_points], fill=(48, 97, 214), width=3)
    if len(validation_points) >= 2:
        draw.line(
            [map_point(step, loss) for step, loss in validation_points],
            fill=(214, 97, 48),
            width=3,
        )
    elif len(validation_points) == 1:
        x, y = map_point(*validation_points[0])
        draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=(214, 97, 48))

    draw.text((margin_left, 10), "Fluid NCA Loss Over Time", fill="black")
    draw.text((margin_left, height - 30), "step", fill="black")
    draw.text((width - 250, 12), "blue=train total", fill=(48, 97, 214))
    draw.text((width - 250, 32), "orange=validation total", fill=(214, 97, 48))
    image.save(output_path)
