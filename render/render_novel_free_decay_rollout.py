from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from fluid_nca import (
    Fluid,
    choose_device,
    compute_loss,
    encode_fluid_state,
    join_horizontally,
    label_image,
    load_checkpoint,
    render_visible_state,
    save_growth_video,
    FluidLossConfig,
    predict_visible_rollout,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render a stable-fluids vs NCA comparison from a hand-crafted novel free-decay initial state."
    )
    parser.add_argument(
        "--checkpoint",
        default="artifacts/fluid_nca_free_decay_3000/fluid_nca.pt",
    )
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument(
        "--output-dir",
        default="artifacts/fluid_nca_free_decay_3000/novel_rollout",
    )
    parser.add_argument("--resolution", type=int, default=48)
    parser.add_argument("--macro-steps", type=int, default=64)
    parser.add_argument("--upscale", type=int, default=5)
    parser.add_argument("--fps", type=int, default=10)
    return parser.parse_args()


def gaussian(shape: tuple[int, int], center: tuple[float, float], sigma: float) -> np.ndarray:
    yy, xx = np.indices(shape).astype(np.float32)
    dy = yy - float(center[0])
    dx = xx - float(center[1])
    return np.exp(-(dx * dx + dy * dy) / (2.0 * sigma * sigma)).astype(np.float32)


def build_novel_fluid(shape: tuple[int, int]) -> Fluid:
    fluid = Fluid(shape, "dye")
    yy, xx = np.indices(shape).astype(np.float32)

    center_y = shape[0] * 0.56
    center_x = shape[1] * 0.47
    angle = math.radians(22.0)
    cos_a = math.cos(angle)
    sin_a = math.sin(angle)
    rel_y = yy - center_y
    rel_x = xx - center_x
    rot_y = cos_a * rel_y + sin_a * rel_x
    rot_x = -sin_a * rel_y + cos_a * rel_x
    elliptical_radius = np.sqrt((rot_y / (shape[0] * 0.24)) ** 2 + (rot_x / (shape[1] * 0.18)) ** 2)
    ring = np.exp(-((elliptical_radius - 1.0) ** 2) / 0.045).astype(np.float32)
    cavity = np.exp(-(elliptical_radius**2) / 0.28).astype(np.float32)
    notch = gaussian(shape, (shape[0] * 0.38, shape[1] * 0.58), sigma=shape[0] * 0.055)
    fluid.dye += 0.95 * ring
    fluid.dye -= 0.45 * cavity
    fluid.dye -= 0.35 * notch
    fluid.dye += 0.28 * gaussian(shape, (shape[0] * 0.24, shape[1] * 0.28), sigma=shape[0] * 0.05)
    fluid.dye += 0.22 * gaussian(shape, (shape[0] * 0.76, shape[1] * 0.78), sigma=shape[0] * 0.05)
    fluid.dye = np.clip(fluid.dye, 0.0, 1.0)

    radial = np.sqrt(rel_x * rel_x + rel_y * rel_y) + 1e-4
    tangent_y = -rel_x / radial
    tangent_x = rel_y / radial
    swirl_envelope = np.exp(-((elliptical_radius - 1.0) ** 2) / 0.12).astype(np.float32)
    angular_mod = 0.65 + 0.35 * np.cos(3.0 * np.arctan2(rel_y, rel_x) - 0.7)
    fluid.velocity[0] += 0.95 * tangent_y * swirl_envelope * angular_mod
    fluid.velocity[1] += 0.95 * tangent_x * swirl_envelope * angular_mod

    sat1 = gaussian(shape, (shape[0] * 0.24, shape[1] * 0.30), sigma=shape[0] * 0.07)
    sat2 = gaussian(shape, (shape[0] * 0.76, shape[1] * 0.70), sigma=shape[0] * 0.065)
    fluid.velocity[0] += -0.70 * sat1 + 0.58 * sat2
    fluid.velocity[1] += 0.50 * sat1 - 0.64 * sat2

    shear_band = np.exp(-((yy - shape[0] * 0.50) ** 2) / (2.0 * (shape[0] * 0.07) ** 2)).astype(np.float32)
    fluid.velocity[1] += 0.22 * np.sin(xx / shape[1] * 2.5 * math.pi + 0.3) * shear_band
    fluid.velocity[0] += 0.12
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
    total_loss: float,
) -> Image.Image:
    nca_panel = label_image(
        render_visible_state(predicted_visible, velocity_scale, upscale=upscale),
        f"NCA t={macro_step}",
    )
    target_panel = label_image(
        render_visible_state(target_visible, velocity_scale, upscale=upscale),
        f"Stable fluids t={macro_step}",
    )
    frame = join_horizontally([target_panel, nca_panel], gap=12)
    canvas = Image.new("RGB", (frame.width, frame.height + 26), "white")
    canvas.paste(frame, (0, 26))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (8, 6),
        f"Novel initial state: eccentric annulus with asymmetric satellite vortices | total loss={total_loss:.5f}",
        fill="black",
    )
    return canvas


def preview_strip(frames: list[Image.Image], selected_steps: list[int], thumb_width: int = 240) -> Image.Image:
    thumbs = []
    for step in selected_steps:
        frame = frames[step]
        height = int(frame.height * thumb_width / frame.width)
        thumbs.append(frame.resize((thumb_width, height), Image.Resampling.BILINEAR))
    return join_horizontally(thumbs, gap=10)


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
    velocity_scale = float(train_args["velocity_scale"])
    nca_steps = int(train_args["nca_steps"])

    initial_fluid = build_novel_fluid((args.resolution, args.resolution))
    stable_fluid = clone_fluid(initial_fluid)
    stable_rollout = [encode_fluid_state(stable_fluid, velocity_scale)]
    for _ in range(args.macro_steps):
        stable_fluid.step()
        stable_rollout.append(encode_fluid_state(stable_fluid, velocity_scale))
    stable_rollout_np = np.stack(stable_rollout)

    predicted_rollout = predict_visible_rollout(
        model=model,
        initial_visible=torch.from_numpy(stable_rollout_np[None, 0]).to(device),
        rollout_length=args.macro_steps,
        nca_steps=nca_steps,
        stochastic=False,
    )[0].detach().cpu().numpy()

    loss_config = FluidLossConfig(
        velocity_scale=velocity_scale,
        velocity_weight=1.0,
        dye_weight=0.5,
        curl_weight=0.03,
        divergence_weight=0.1,
        dye_gradient_weight=0.03,
        hidden_weight=0.0,
        dye_range_weight=0.01,
    )
    frames = []
    metrics = []
    for step in range(args.macro_steps + 1):
        target = torch.from_numpy(stable_rollout_np[step][None])
        pred = torch.from_numpy(predicted_rollout[step][None])
        losses = compute_loss(pred, target, loss_config)
        total_loss = float(losses["total"])
        metrics.append(
            {
                "step": step,
                "total": total_loss,
                "velocity": float(losses["velocity"]),
                "dye": float(losses["dye"]),
            }
        )
        frames.append(
            frame_pair(
                predicted_visible=predicted_rollout[step],
                target_visible=stable_rollout_np[step],
                velocity_scale=velocity_scale,
                macro_step=step,
                upscale=args.upscale,
                total_loss=total_loss,
            )
        )

    mp4_path = output_dir / "novel_free_decay_compare.mp4"
    gif_path = output_dir / "novel_free_decay_compare.gif"
    preview_path = output_dir / "novel_free_decay_compare_preview.png"
    metrics_path = output_dir / "novel_free_decay_compare_metrics.json"

    frames[0].save(
        gif_path,
        save_all=True,
        append_images=frames[1:],
        duration=int(1000 / max(args.fps, 1)),
        loop=0,
    )
    saved_mp4 = save_growth_video(frames, mp4_path, fps=args.fps)
    selected_steps = sorted({0, min(8, args.macro_steps), min(16, args.macro_steps), min(32, args.macro_steps), args.macro_steps})
    preview_strip(frames, selected_steps).save(preview_path)
    metrics_path.write_text(json.dumps(metrics, indent=2))

    print(f"Saved gif to {gif_path}")
    if saved_mp4:
        print(f"Saved mp4 to {mp4_path}")
    else:
        print("ffmpeg not available; skipped mp4 export.")
    print(f"Saved preview to {preview_path}")
    print(f"Saved metrics to {metrics_path}")


if __name__ == "__main__":
    main()
