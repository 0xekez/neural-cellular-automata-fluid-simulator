from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from fluid_nca import (
    Fluid,
    encode_fluid_state,
    join_horizontally,
    label_image,
    render_visible_state,
    save_growth_video,
)


@dataclass(frozen=True)
class EffectScenario:
    slug: str
    title: str
    description: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render four stable-fluids free-decay effects with no per-step forcing."
    )
    parser.add_argument("--output-dir", default="artifacts/free_decay_effects")
    parser.add_argument("--resolution", type=int, default=96)
    parser.add_argument("--steps", type=int, default=140)
    parser.add_argument("--upscale", type=int, default=4)
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--velocity-scale", type=float, default=2.0)
    return parser.parse_args()


def clone_fluid(source: Fluid) -> Fluid:
    clone = Fluid(source.shape, "dye")
    clone.velocity[...] = source.velocity
    clone.dye[...] = source.dye
    return clone


def gaussian(shape: tuple[int, int], center: tuple[float, float], sigma: float) -> np.ndarray:
    yy, xx = np.indices(shape).astype(np.float32)
    dy = yy - float(center[0])
    dx = xx - float(center[1])
    return np.exp(-(dx * dx + dy * dy) / (2.0 * sigma * sigma)).astype(np.float32)


def add_blob(
    field: np.ndarray,
    center: tuple[float, float],
    sigma: float,
    amplitude: float,
) -> None:
    field += amplitude * gaussian(field.shape, center, sigma)


def add_velocity_blob(
    velocity: np.ndarray,
    center: tuple[float, float],
    sigma: float,
    vector: tuple[float, float],
    amplitude: float = 1.0,
) -> None:
    mask = gaussian(velocity.shape[1:], center, sigma)
    velocity[0] += amplitude * float(vector[0]) * mask
    velocity[1] += amplitude * float(vector[1]) * mask


def add_vortex(
    velocity: np.ndarray,
    center: tuple[float, float],
    sigma: float,
    strength: float,
    clockwise: bool,
) -> None:
    yy, xx = np.indices(velocity.shape[1:]).astype(np.float32)
    dy = yy - float(center[0])
    dx = xx - float(center[1])
    radius = np.sqrt(dx * dx + dy * dy) + 1e-4
    tangent_y = -dx / radius
    tangent_x = dy / radius
    if clockwise:
        tangent_y = -tangent_y
        tangent_x = -tangent_x
    mask = gaussian(velocity.shape[1:], center, sigma)
    falloff = (radius / max(sigma, 1e-3)) * mask
    velocity[0] += strength * tangent_y * falloff
    velocity[1] += strength * tangent_x * falloff


def add_jet_ring(
    fluid: Fluid,
    center: tuple[float, float],
    ring_radius: float,
    jet_count: int,
    jet_radius: float,
    jet_speed: float,
    dye_strength: float,
) -> None:
    angles = np.linspace(-math.pi, math.pi, jet_count, endpoint=False)
    for angle in angles:
        direction = np.array((math.sin(angle), math.cos(angle)), dtype=np.float32)
        jet_center = (
            center[0] + ring_radius * math.sin(angle),
            center[1] + ring_radius * math.cos(angle),
        )
        mask = gaussian(fluid.shape, jet_center, jet_radius)
        fluid.velocity[0] += -jet_speed * direction[0] * mask
        fluid.velocity[1] += -jet_speed * direction[1] * mask
        fluid.dye += dye_strength * mask


def build_starburst(shape: tuple[int, int]) -> Fluid:
    fluid = Fluid(shape, "dye")
    center = (shape[0] * 0.52, shape[1] * 0.48)
    add_jet_ring(
        fluid,
        center=center,
        ring_radius=min(shape) * 0.34,
        jet_count=6,
        jet_radius=min(shape) * 0.035,
        jet_speed=1.25,
        dye_strength=1.0,
    )
    add_blob(fluid.dye, center, sigma=min(shape) * 0.10, amplitude=0.6)
    return fluid


def build_offset_collision(shape: tuple[int, int]) -> Fluid:
    fluid = Fluid(shape, "dye")
    left = (shape[0] * 0.34, shape[1] * 0.30)
    right = (shape[0] * 0.60, shape[1] * 0.74)
    add_velocity_blob(fluid.velocity, left, sigma=min(shape) * 0.08, vector=(0.7, 1.0), amplitude=1.2)
    add_velocity_blob(fluid.velocity, right, sigma=min(shape) * 0.09, vector=(-0.9, -1.0), amplitude=1.1)
    add_blob(fluid.dye, left, sigma=min(shape) * 0.085, amplitude=1.2)
    add_blob(fluid.dye, right, sigma=min(shape) * 0.09, amplitude=0.85)
    add_blob(fluid.dye, (shape[0] * 0.72, shape[1] * 0.24), sigma=min(shape) * 0.06, amplitude=0.5)
    return fluid


def build_vortex_pair(shape: tuple[int, int]) -> Fluid:
    fluid = Fluid(shape, "dye")
    left = (shape[0] * 0.44, shape[1] * 0.32)
    right = (shape[0] * 0.52, shape[1] * 0.68)
    add_vortex(fluid.velocity, left, sigma=min(shape) * 0.12, strength=1.25, clockwise=False)
    add_vortex(fluid.velocity, right, sigma=min(shape) * 0.12, strength=1.25, clockwise=True)
    add_blob(fluid.dye, (shape[0] * 0.48, shape[1] * 0.28), sigma=min(shape) * 0.055, amplitude=1.0)
    add_blob(fluid.dye, (shape[0] * 0.48, shape[1] * 0.72), sigma=min(shape) * 0.055, amplitude=1.0)
    add_blob(fluid.dye, (shape[0] * 0.70, shape[1] * 0.50), sigma=min(shape) * 0.045, amplitude=0.55)
    return fluid


def build_shear_billows(shape: tuple[int, int]) -> Fluid:
    fluid = Fluid(shape, "dye")
    yy, xx = np.indices(shape).astype(np.float32)
    center_y = shape[0] * 0.50
    band = min(shape) * 0.08
    top_mask = 0.5 * (1.0 - np.tanh((yy - center_y) / band))
    bottom_mask = 1.0 - top_mask
    fluid.velocity[1] += 0.75 * top_mask
    fluid.velocity[1] -= 0.75 * bottom_mask
    wave = np.sin(xx / shape[1] * 3.0 * math.pi)
    fluid.velocity[0] += 0.22 * wave * np.exp(-((yy - center_y) ** 2) / (2.0 * (band * 1.3) ** 2))
    dye_interface = 0.5 + 0.45 * np.tanh((yy - center_y - 3.0 * wave) / (band * 0.75))
    fluid.dye += dye_interface.astype(np.float32)
    add_blob(fluid.dye, (shape[0] * 0.38, shape[1] * 0.22), sigma=min(shape) * 0.05, amplitude=0.4)
    add_blob(fluid.dye, (shape[0] * 0.62, shape[1] * 0.78), sigma=min(shape) * 0.05, amplitude=-0.2)
    return fluid


def scenarios() -> list[EffectScenario]:
    return [
        EffectScenario(
            slug="starburst_collapse",
            title="Starburst Collapse",
            description="Six inward jets are baked into the initial state, then allowed to decay.",
        ),
        EffectScenario(
            slug="offset_blob_collision",
            title="Offset Blob Collision",
            description="Two asymmetric momentum blobs crash and stretch into curved filaments.",
        ),
        EffectScenario(
            slug="vortex_pair_dance",
            title="Vortex Pair Dance",
            description="A counter-rotating vortex pair advects dye into long spiral arms.",
        ),
        EffectScenario(
            slug="shear_layer_billows",
            title="Shear Layer Billows",
            description="A one-shot shear layer rolls up into Kelvin-Helmholtz-like billows.",
        ),
    ]


def build_scenario(shape: tuple[int, int], slug: str) -> Fluid:
    if slug == "starburst_collapse":
        return build_starburst(shape)
    if slug == "offset_blob_collision":
        return build_offset_collision(shape)
    if slug == "vortex_pair_dance":
        return build_vortex_pair(shape)
    if slug == "shear_layer_billows":
        return build_shear_billows(shape)
    raise ValueError(f"Unknown scenario slug: {slug}")


def render_preview_strip(
    rollout: list[np.ndarray],
    velocity_scale: float,
    selected_steps: list[int],
    upscale: int,
) -> Image.Image:
    panels = []
    for step in selected_steps:
        panels.append(
            label_image(
                render_visible_state(rollout[step], velocity_scale, upscale=upscale),
                f"t={step}",
            )
        )
    return join_horizontally(panels, gap=10)


def simulate_rollout(
    fluid: Fluid,
    steps: int,
    velocity_scale: float,
) -> list[np.ndarray]:
    rollout = [encode_fluid_state(fluid, velocity_scale)]
    for _ in range(steps):
        fluid.step()
        rollout.append(encode_fluid_state(fluid, velocity_scale))
    return rollout


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    summary = []
    shape = (args.resolution, args.resolution)
    selected_steps = sorted(
        {0, min(12, args.steps), min(36, args.steps), min(72, args.steps), args.steps}
    )

    for scenario in scenarios():
        scenario_dir = output_dir / scenario.slug
        scenario_dir.mkdir(parents=True, exist_ok=True)

        initial_fluid = build_scenario(shape, scenario.slug)
        rollout = simulate_rollout(clone_fluid(initial_fluid), args.steps, args.velocity_scale)
        frames = [
            label_image(
                render_visible_state(visible, args.velocity_scale, upscale=args.upscale),
                f"{scenario.title} | t={step}",
            )
            for step, visible in enumerate(rollout)
        ]

        gif_path = scenario_dir / f"{scenario.slug}.gif"
        mp4_path = scenario_dir / f"{scenario.slug}.mp4"
        preview_path = scenario_dir / f"{scenario.slug}_preview.png"

        frames[0].save(
            gif_path,
            save_all=True,
            append_images=frames[1:],
            duration=int(1000 / max(args.fps, 1)),
            loop=0,
        )
        saved_mp4 = save_growth_video(frames, mp4_path, fps=args.fps)
        render_preview_strip(rollout, args.velocity_scale, selected_steps, args.upscale).save(
            preview_path
        )

        summary.append(
            {
                "slug": scenario.slug,
                "title": scenario.title,
                "description": scenario.description,
                "gif": str(gif_path),
                "mp4": str(mp4_path) if saved_mp4 else "",
                "preview": str(preview_path),
            }
        )
        print(f"Rendered {scenario.title} to {scenario_dir}")

    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"Saved summary to {summary_path}")


if __name__ == "__main__":
    main()
