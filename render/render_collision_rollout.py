from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from fluid_nca import (
    Fluid,
    choose_device,
    encode_fluid_state,
    join_horizontally,
    label_image,
    load_checkpoint,
    render_visible_state,
    save_growth_video,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render a long NCA rollout from a multi-blob collision setup."
    )
    parser.add_argument("--checkpoint", default="artifacts/fluid_nca_full/fluid_nca.pt")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--output-dir", default="artifacts/fluid_nca_full")
    parser.add_argument("--resolution", type=int, default=48)
    parser.add_argument("--macro-steps", type=int, default=120)
    parser.add_argument("--inflow-steps", type=int, default=14)
    parser.add_argument("--jet-count", type=int, default=5)
    parser.add_argument("--jet-radius", type=float, default=2.5)
    parser.add_argument("--jet-speed", type=float, default=1.0)
    parser.add_argument("--padding", type=int, default=5)
    parser.add_argument("--upscale", type=int, default=8)
    parser.add_argument("--fps", type=int, default=8)
    return parser.parse_args()


def build_collision_fluid(
    shape: tuple[int, int],
    inflow_steps: int,
    jet_count: int,
    jet_radius: float,
    jet_speed: float,
    padding: int,
) -> Fluid:
    fluid = Fluid(shape, "dye")
    center = np.floor_divide(shape, 2)
    radius = np.min(center) - padding
    angles = np.linspace(-np.pi, np.pi, jet_count, endpoint=False)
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


def frame_pair(
    predicted_visible: np.ndarray,
    target_visible: np.ndarray,
    velocity_scale: float,
    macro_step: int,
    upscale: int,
) -> Image.Image:
    nca_panel = label_image(
        render_visible_state(predicted_visible, velocity_scale, upscale=upscale),
        f"NCA macro step {macro_step}",
    )
    target_panel = label_image(
        render_visible_state(target_visible, velocity_scale, upscale=upscale),
        f"Stable fluids macro step {macro_step}",
    )
    return join_horizontally([nca_panel, target_panel], gap=12)


def preview_strip(frames: list[Image.Image], selected_steps: list[int], thumb_width: int = 260) -> Image.Image:
    thumbs = []
    for step in selected_steps:
        frame = frames[step]
        height = int(frame.height * thumb_width / frame.width)
        thumbs.append(frame.resize((thumb_width, height), Image.Resampling.BILINEAR))
    return join_horizontally(thumbs, gap=10)


def add_metrics_banner(image: Image.Image, text: str) -> Image.Image:
    canvas = Image.new("RGB", (image.width, image.height + 26), "white")
    canvas.paste(image, (0, 26))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 6), text, fill="black")
    return canvas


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

    initial_fluid = build_collision_fluid(
        shape=(args.resolution, args.resolution),
        inflow_steps=args.inflow_steps,
        jet_count=args.jet_count,
        jet_radius=args.jet_radius,
        jet_speed=args.jet_speed,
        padding=args.padding,
    )
    target_fluid = clone_fluid(initial_fluid)
    current_visible = encode_fluid_state(initial_fluid, velocity_scale)

    frames = []
    per_step_mse = []
    for macro_step in range(args.macro_steps + 1):
        target_visible = encode_fluid_state(target_fluid, velocity_scale)
        mse = float(np.mean((current_visible - target_visible) ** 2))
        frame = frame_pair(
            predicted_visible=current_visible,
            target_visible=target_visible,
            velocity_scale=velocity_scale,
            macro_step=macro_step,
            upscale=args.upscale,
        )
        frame = add_metrics_banner(frame, f"macro step {macro_step}   visible-state mse={mse:.5f}")
        frames.append(frame)
        per_step_mse.append({"macro_step": macro_step, "visible_mse": mse})
        if macro_step == args.macro_steps:
            break

        input_tensor = torch.from_numpy(current_visible[None]).to(device)
        predicted = model(model.seed(input_tensor), steps=nca_steps, stochastic=False)
        current_visible = predicted[0, :3].detach().cpu().numpy()
        target_fluid.step()

    mp4_path = output_dir / "collision_rollout.mp4"
    gif_path = output_dir / "collision_rollout.gif"
    preview_path = output_dir / "collision_rollout_preview.png"
    metrics_path = output_dir / "collision_rollout_metrics.npy"

    frames[0].save(
        gif_path,
        save_all=True,
        append_images=frames[1:],
        duration=int(1000 / max(args.fps, 1)),
        loop=0,
    )
    saved_mp4 = save_growth_video(frames, mp4_path, fps=args.fps)
    selected_steps = sorted({0, min(12, args.macro_steps), min(24, args.macro_steps), min(48, args.macro_steps), min(72, args.macro_steps), args.macro_steps})
    preview_strip(frames, selected_steps).save(preview_path)
    np.save(metrics_path, np.array([[row["macro_step"], row["visible_mse"]] for row in per_step_mse], dtype=np.float32))

    print(f"Saved gif to {gif_path}")
    if saved_mp4:
        print(f"Saved mp4 to {mp4_path}")
    else:
        print("ffmpeg not available; skipped mp4 export.")
    print(f"Saved preview to {preview_path}")
    print(f"Saved metrics to {metrics_path}")


if __name__ == "__main__":
    main()
