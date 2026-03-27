from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from fluid_nca import (
    Fluid,
    choose_device,
    encode_fluid_state,
    join_horizontally,
    join_vertically,
    label_image,
    load_checkpoint,
    render_visible_state,
    save_growth_video,
)


@dataclass(frozen=True)
class CollisionScenario:
    name: str
    inflow_steps: int
    jet_count: int
    jet_radius: float
    jet_speed: float
    padding: int
    angle_offset: float = 0.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render three long collision rollouts comparing the NCA and stable-fluids."
    )
    parser.add_argument("--checkpoint", default="artifacts/fluid_nca_wide_3000/fluid_nca.pt")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--output-dir", default="artifacts/fluid_nca_wide_3000")
    parser.add_argument("--resolution", type=int, default=48)
    parser.add_argument("--macro-steps", type=int, default=120)
    parser.add_argument("--upscale", type=int, default=4)
    parser.add_argument("--fps", type=int, default=8)
    parser.add_argument(
        "--persistent-hidden",
        action="store_true",
        help="Carry hidden state across macro steps instead of re-seeding from visible state each step.",
    )
    return parser.parse_args()


def build_collision_fluid(
    shape: tuple[int, int],
    inflow_steps: int,
    jet_count: int,
    jet_radius: float,
    jet_speed: float,
    padding: int,
    angle_offset: float,
) -> Fluid:
    fluid = Fluid(shape, "dye")
    center = np.floor_divide(shape, 2)
    radius = np.min(center) - padding
    angles = np.linspace(-np.pi, np.pi, jet_count, endpoint=False) + angle_offset
    points = tuple(np.array((np.cos(angle), np.sin(angle))) for angle in angles)
    normals = tuple(-point for point in points)
    points = tuple(radius * point + center for point in points)

    inflow_velocity = np.zeros_like(fluid.velocity)
    inflow_dye = np.zeros(fluid.shape)
    for point, normal in zip(points, normals):
        mask = np.linalg.norm(fluid.indices - point[:, None, None], axis=0) <= jet_radius
        inflow_velocity[:, mask] += normal[:, None] * jet_speed
        inflow_dye[mask] = 1.0

    for _ in range(inflow_steps):
        fluid.velocity += inflow_velocity
        fluid.dye += inflow_dye
        fluid.step()
    return fluid


def clone_fluid(source: Fluid) -> Fluid:
    clone = Fluid(source.shape, "dye")
    clone.velocity[...] = source.velocity
    clone.dye[...] = source.dye
    return clone


def scenario_pair(
    scenario_name: str,
    predicted_visible: np.ndarray,
    target_visible: np.ndarray,
    velocity_scale: float,
    macro_step: int,
    upscale: int,
) -> Image.Image:
    nca_panel = label_image(
        render_visible_state(predicted_visible, velocity_scale, upscale=upscale),
        f"{scenario_name} | NCA macro step {macro_step}",
    )
    target_panel = label_image(
        render_visible_state(target_visible, velocity_scale, upscale=upscale),
        f"{scenario_name} | Stable fluids macro step {macro_step}",
    )
    return join_horizontally([nca_panel, target_panel], gap=12)


def add_metrics_banner(image: Image.Image, text: str) -> Image.Image:
    canvas = Image.new("RGB", (image.width, image.height + 26), "white")
    canvas.paste(image, (0, 26))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 6), text, fill="black")
    return canvas


def preview_strip(frames: list[Image.Image], selected_steps: list[int], thumb_width: int = 240) -> Image.Image:
    thumbs = []
    for step in selected_steps:
        frame = frames[step]
        height = int(frame.height * thumb_width / frame.width)
        thumbs.append(frame.resize((thumb_width, height), Image.Resampling.BILINEAR))
    return join_horizontally(thumbs, gap=10)


def scenario_configs() -> list[CollisionScenario]:
    return [
        CollisionScenario(
            name="Collision A",
            inflow_steps=12,
            jet_count=4,
            jet_radius=2.6,
            jet_speed=0.95,
            padding=6,
            angle_offset=0.00,
        ),
        CollisionScenario(
            name="Collision B",
            inflow_steps=16,
            jet_count=5,
            jet_radius=2.4,
            jet_speed=1.05,
            padding=5,
            angle_offset=0.18,
        ),
        CollisionScenario(
            name="Collision C",
            inflow_steps=18,
            jet_count=6,
            jet_radius=2.1,
            jet_speed=1.10,
            padding=7,
            angle_offset=0.33,
        ),
    ]


@torch.no_grad()
def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device, device_description = choose_device(args.device)
    print(f"Using device: {device} ({device_description})")

    model, checkpoint = load_checkpoint(args.checkpoint, device=device)
    model.eval()
    train_args = checkpoint["train_args"]
    nca_steps = int(train_args["nca_steps"])
    velocity_scale = float(train_args["velocity_scale"])

    scenario_states = []
    for config in scenario_configs():
        initial_fluid = build_collision_fluid(
            shape=(args.resolution, args.resolution),
            inflow_steps=config.inflow_steps,
            jet_count=config.jet_count,
            jet_radius=config.jet_radius,
            jet_speed=config.jet_speed,
            padding=config.padding,
            angle_offset=config.angle_offset,
        )
        target_fluid = clone_fluid(initial_fluid)
        current_visible = encode_fluid_state(initial_fluid, velocity_scale)
        scenario_states.append(
            {
                "config": config,
                "current_visible": current_visible,
                "target_fluid": target_fluid,
                "mse": [],
            }
        )

    frames = []
    for macro_step in range(args.macro_steps + 1):
        rows = []
        mse_parts = []
        for scenario in scenario_states:
            target_visible = encode_fluid_state(scenario["target_fluid"], velocity_scale)
            current_visible = scenario["current_visible"]
            mse = float(np.mean((current_visible - target_visible) ** 2))
            scenario["mse"].append((macro_step, mse))
            rows.append(
                scenario_pair(
                    scenario_name=scenario["config"].name,
                    predicted_visible=current_visible,
                    target_visible=target_visible,
                    velocity_scale=velocity_scale,
                    macro_step=macro_step,
                    upscale=args.upscale,
                )
            )
            mse_parts.append(f"{scenario['config'].name[-1]} mse={mse:.5f}")

        frame = join_vertically(rows, gap=14)
        frame = add_metrics_banner(frame, f"macro step {macro_step}   " + "   ".join(mse_parts))
        frames.append(frame)
        if macro_step == args.macro_steps:
            break

        for scenario in scenario_states:
            input_tensor = torch.from_numpy(scenario["current_visible"][None]).to(device)
            if args.persistent_hidden:
                nca_state = scenario.get("nca_state")
                if nca_state is None:
                    nca_state = model.seed(input_tensor)
                else:
                    nca_state = torch.cat([input_tensor, nca_state[:, 3:]], dim=1)
                nca_state = model(nca_state, steps=nca_steps, stochastic=False)
                scenario["nca_state"] = nca_state
                scenario["current_visible"] = nca_state[0, :3].detach().cpu().numpy()
            else:
                predicted = model(model.seed(input_tensor), steps=nca_steps, stochastic=False)
                scenario["current_visible"] = predicted[0, :3].detach().cpu().numpy()
            scenario["target_fluid"].step()

    mp4_path = output_dir / "multi_collision_rollouts.mp4"
    gif_path = output_dir / "multi_collision_rollouts.gif"
    preview_path = output_dir / "multi_collision_rollouts_preview.png"
    metrics_path = output_dir / "multi_collision_rollouts_metrics.npy"

    frames[0].save(
        gif_path,
        save_all=True,
        append_images=frames[1:],
        duration=int(1000 / max(args.fps, 1)),
        loop=0,
    )
    saved_mp4 = save_growth_video(frames, mp4_path, fps=args.fps)
    selected_steps = sorted(
        {
            0,
            min(12, args.macro_steps),
            min(24, args.macro_steps),
            min(48, args.macro_steps),
            min(72, args.macro_steps),
            args.macro_steps,
        }
    )
    preview_strip(frames, selected_steps).save(preview_path)
    metrics = {
        scenario["config"].name: np.array(scenario["mse"], dtype=np.float32)
        for scenario in scenario_states
    }
    np.save(metrics_path, metrics, allow_pickle=True)

    print(f"Saved gif to {gif_path}")
    if saved_mp4:
        print(f"Saved mp4 to {mp4_path}")
    else:
        print("ffmpeg not available; skipped mp4 export.")
    print(f"Saved preview to {preview_path}")
    print(f"Saved metrics to {metrics_path}")


if __name__ == "__main__":
    main()
