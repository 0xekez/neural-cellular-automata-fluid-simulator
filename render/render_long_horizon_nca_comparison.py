from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from fluid_nca import (
    FluidLossConfig,
    choose_device,
    compute_loss,
    decode_visible,
    divergence_field,
    encode_fluid_state,
    join_horizontally,
    label_image,
    load_checkpoint,
    predict_visible_rollout,
    render_visible_state,
)
from render.render_novel_free_decay_rollout import build_novel_fluid, clone_fluid


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render a long-horizon comparison between the current local NCA and the multiscale NCA."
    )
    parser.add_argument(
        "--current-checkpoint",
        default="artifacts/fluid_nca_free_decay_random_local_w128_d3_5000/fluid_nca.pt",
    )
    parser.add_argument(
        "--multiscale-checkpoint",
        default="artifacts/fluid_nca_free_decay_random_multiscale_w128_hreg01_3000/fluid_nca.pt",
    )
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument(
        "--output-dir",
        default="artifacts/long_horizon_nca_noise",
    )
    parser.add_argument("--seconds", type=int, default=60)
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--upscale", type=int, default=6)
    return parser.parse_args()


def build_eval_loss_config(velocity_scale: float) -> FluidLossConfig:
    return FluidLossConfig(
        velocity_scale=velocity_scale,
        velocity_weight=1.0,
        dye_weight=0.5,
        curl_weight=0.03,
        divergence_weight=0.1,
        dye_gradient_weight=0.03,
        hidden_weight=0.0,
        dye_range_weight=0.01,
    )


def rollout_from_fluid(fluid, velocity_scale: float, steps: int) -> np.ndarray:
    rollout = [encode_fluid_state(fluid, velocity_scale)]
    for _ in range(steps):
        fluid.step()
        rollout.append(encode_fluid_state(fluid, velocity_scale))
    return np.stack(rollout)


def visible_stats(visible: np.ndarray, velocity_scale: float) -> dict[str, float]:
    visible_tensor = torch.from_numpy(visible[None])
    velocity, dye = decode_visible(visible_tensor, velocity_scale)
    divergence = divergence_field(velocity)
    speed = torch.linalg.vector_norm(velocity, dim=1)
    return {
        "speed_rms": float(torch.sqrt(speed.square().mean())),
        "divergence_rms": float(torch.sqrt(divergence.square().mean())),
        "dye_mean": float(dye.mean()),
    }


def make_frame(
    title: str,
    step: int,
    fps: int,
    current_visible: np.ndarray,
    multiscale_visible: np.ndarray,
    velocity_scale: float,
    current_total: float,
    multiscale_total: float,
    current_stats: dict[str, float],
    multiscale_stats: dict[str, float],
    upscale: int,
) -> Image.Image:
    current_panel = label_image(
        render_visible_state(current_visible, velocity_scale, upscale=upscale),
        f"Current local NCA | t={step}",
    )
    multiscale_panel = label_image(
        render_visible_state(multiscale_visible, velocity_scale, upscale=upscale),
        f"Multiscale NCA | t={step}",
    )
    row = join_horizontally([current_panel, multiscale_panel], gap=12)
    canvas = Image.new("RGB", (row.width, row.height + 42), "white")
    canvas.paste(row, (0, 42))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (8, 6),
        f"{title} | {step / fps:05.1f}s / {step} macro steps",
        fill="black",
    )
    draw.text(
        (8, 22),
        (
            f"vs stable: current={current_total:.4f}, multiscale={multiscale_total:.4f} | "
            f"div rms: {current_stats['divergence_rms']:.4f} / {multiscale_stats['divergence_rms']:.4f}"
        ),
        fill="black",
    )
    return canvas


def make_preview(frames_by_step: dict[int, Image.Image], selected_steps: list[int], thumb_width: int = 260) -> Image.Image:
    thumbs = []
    for step in selected_steps:
        frame = frames_by_step[step]
        height = int(frame.height * thumb_width / frame.width)
        thumbs.append(frame.resize((thumb_width, height), Image.Resampling.BILINEAR))
    return join_horizontally(thumbs, gap=10)


def export_mp4(frame_dir: Path, output_path: Path, fps: int) -> bool:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        return False
    command = [
        ffmpeg,
        "-y",
        "-framerate",
        str(fps),
        "-i",
        str(frame_dir / "frame_%04d.png"),
        "-pix_fmt",
        "yuv420p",
        str(output_path),
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        print(result.stderr)
        return False
    return True


@torch.no_grad()
def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    frame_count = args.seconds * args.fps
    if frame_count < 2:
        raise ValueError("seconds * fps must produce at least two frames.")
    macro_steps = frame_count - 1

    device, device_description = choose_device(args.device)
    print(f"Using device: {device} ({device_description})")

    current_model, current_payload = load_checkpoint(args.current_checkpoint, device=device)
    multiscale_model, multiscale_payload = load_checkpoint(args.multiscale_checkpoint, device=device)
    current_model.eval()
    multiscale_model.eval()

    current_train_args = current_payload["train_args"]
    multiscale_train_args = multiscale_payload["train_args"]
    resolution = int(current_train_args["resolution"])
    velocity_scale = float(current_train_args["velocity_scale"])
    current_nca_steps = int(current_train_args["nca_steps"])
    multiscale_nca_steps = int(multiscale_train_args["nca_steps"])
    loss_config = build_eval_loss_config(velocity_scale)

    initial_fluid = build_novel_fluid((resolution, resolution))
    stable_rollout = rollout_from_fluid(clone_fluid(initial_fluid), velocity_scale, macro_steps)
    initial_visible = torch.from_numpy(stable_rollout[None, 0]).to(device)

    current_rollout = predict_visible_rollout(
        model=current_model,
        initial_visible=initial_visible,
        rollout_length=macro_steps,
        nca_steps=current_nca_steps,
        stochastic=False,
    )[0].detach().cpu().numpy()
    multiscale_rollout = predict_visible_rollout(
        model=multiscale_model,
        initial_visible=initial_visible,
        rollout_length=macro_steps,
        nca_steps=multiscale_nca_steps,
        stochastic=False,
    )[0].detach().cpu().numpy()

    metrics = []
    preview_steps = sorted(
        {
            0,
            frame_count // 6,
            frame_count // 3,
            frame_count // 2,
            (2 * frame_count) // 3,
            (5 * frame_count) // 6,
            frame_count - 1,
        }
    )
    preview_frames: dict[int, Image.Image] = {}
    title = "Novel free decay: tilted annulus, satellites, and cross-shear"

    with tempfile.TemporaryDirectory() as tmpdir:
        frame_dir = Path(tmpdir)
        for step in range(frame_count):
            stable = torch.from_numpy(stable_rollout[step][None])
            current = torch.from_numpy(current_rollout[step][None])
            multiscale = torch.from_numpy(multiscale_rollout[step][None])
            current_losses = compute_loss(current, stable, loss_config)
            multiscale_losses = compute_loss(multiscale, stable, loss_config)
            current_stats = visible_stats(current_rollout[step], velocity_scale)
            multiscale_stats = visible_stats(multiscale_rollout[step], velocity_scale)

            metrics.append(
                {
                    "step": step,
                    "seconds": step / args.fps,
                    "current_total": float(current_losses["total"]),
                    "multiscale_total": float(multiscale_losses["total"]),
                    "current_velocity": float(current_losses["velocity"]),
                    "multiscale_velocity": float(multiscale_losses["velocity"]),
                    "current_dye": float(current_losses["dye"]),
                    "multiscale_dye": float(multiscale_losses["dye"]),
                    "current_speed_rms": current_stats["speed_rms"],
                    "multiscale_speed_rms": multiscale_stats["speed_rms"],
                    "current_divergence_rms": current_stats["divergence_rms"],
                    "multiscale_divergence_rms": multiscale_stats["divergence_rms"],
                    "current_dye_mean": current_stats["dye_mean"],
                    "multiscale_dye_mean": multiscale_stats["dye_mean"],
                }
            )

            frame = make_frame(
                title=title,
                step=step,
                fps=args.fps,
                current_visible=current_rollout[step],
                multiscale_visible=multiscale_rollout[step],
                velocity_scale=velocity_scale,
                current_total=float(current_losses["total"]),
                multiscale_total=float(multiscale_losses["total"]),
                current_stats=current_stats,
                multiscale_stats=multiscale_stats,
                upscale=args.upscale,
            )
            frame.save(frame_dir / f"frame_{step:04d}.png")
            if step in preview_steps:
                preview_frames[step] = frame.copy()

        mp4_path = output_dir / "novel_long_horizon_nca_compare.mp4"
        preview_path = output_dir / "novel_long_horizon_nca_compare_preview.png"
        metrics_path = output_dir / "novel_long_horizon_nca_compare_metrics.json"

        preview = make_preview(preview_frames, preview_steps)
        preview.save(preview_path)
        metrics_path.write_text(json.dumps(metrics, indent=2))

        if not export_mp4(frame_dir, mp4_path, fps=args.fps):
            raise RuntimeError("ffmpeg export failed.")

    summary = {
        "title": title,
        "seconds": args.seconds,
        "fps": args.fps,
        "frame_count": frame_count,
        "macro_steps": macro_steps,
        "current_checkpoint": str(Path(args.current_checkpoint)),
        "multiscale_checkpoint": str(Path(args.multiscale_checkpoint)),
        "mp4": str(mp4_path),
        "preview": str(preview_path),
        "metrics": str(metrics_path),
        "final_current_total": metrics[-1]["current_total"],
        "final_multiscale_total": metrics[-1]["multiscale_total"],
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))

    print(f"Saved mp4 to {mp4_path}")
    print(f"Saved preview to {preview_path}")
    print(f"Saved metrics to {metrics_path}")
    print(f"Saved summary to {summary_path}")


if __name__ == "__main__":
    main()
