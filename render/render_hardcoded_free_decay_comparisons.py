from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from fluid_nca import (
    FluidLossConfig,
    choose_device,
    compute_loss,
    encode_fluid_state,
    join_horizontally,
    label_image,
    load_checkpoint,
    predict_visible_rollout,
    render_visible_state,
    save_growth_video,
)
from render.render_free_decay_effects import build_scenario, clone_fluid, scenarios


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render stable-fluids vs NCA videos on the four hand-coded free-decay scenarios."
    )
    parser.add_argument("--checkpoint", default="artifacts/fluid_nca_free_decay_random_3000/fluid_nca.pt")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--steps", type=int, default=96)
    parser.add_argument("--upscale", type=int, default=5)
    parser.add_argument("--fps", type=int, default=10)
    return parser.parse_args()


def build_loss_config(train_args: dict[str, object]) -> FluidLossConfig:
    return FluidLossConfig(
        velocity_scale=float(train_args["velocity_scale"]),
        velocity_weight=float(train_args.get("velocity_weight", 1.0)),
        dye_weight=float(train_args.get("dye_weight", 0.5)),
        curl_weight=float(train_args.get("curl_weight", 0.0)),
        divergence_weight=float(train_args.get("divergence_weight", 0.0)),
        dye_gradient_weight=float(train_args.get("dye_gradient_weight", 0.0)),
        energy_weight=float(train_args.get("energy_weight", 0.0)),
        hidden_weight=float(train_args.get("hidden_weight", 0.0)),
        dye_range_weight=float(train_args.get("dye_range_weight", 0.0)),
    )


def make_frame(
    title: str,
    stable_visible: np.ndarray,
    predicted_visible: np.ndarray,
    velocity_scale: float,
    step: int,
    total_loss: float,
    upscale: int,
) -> Image.Image:
    stable_panel = label_image(
        render_visible_state(stable_visible, velocity_scale, upscale=upscale),
        f"Stable fluids t={step}",
    )
    nca_panel = label_image(
        render_visible_state(predicted_visible, velocity_scale, upscale=upscale),
        f"NCA t={step}",
    )
    pair = join_horizontally([stable_panel, nca_panel], gap=12)
    canvas = Image.new("RGB", (pair.width, pair.height + 26), "white")
    canvas.paste(pair, (0, 26))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 6), f"{title} | total loss={total_loss:.5f}", fill="black")
    return canvas


def make_preview(frames: list[Image.Image], selected_steps: list[int], thumb_width: int = 240) -> Image.Image:
    thumbs = []
    for step in selected_steps:
        frame = frames[step]
        height = int(frame.height * thumb_width / frame.width)
        thumbs.append(frame.resize((thumb_width, height), Image.Resampling.BILINEAR))
    return join_horizontally(thumbs, gap=10)


@torch.no_grad()
def main() -> None:
    args = parse_args()
    checkpoint_path = Path(args.checkpoint)
    output_dir = Path(args.output_dir) if args.output_dir else checkpoint_path.parent / "hardcoded_rollouts"
    output_dir.mkdir(parents=True, exist_ok=True)

    device, device_description = choose_device(args.device)
    print(f"Using device: {device} ({device_description})")

    model, checkpoint = load_checkpoint(checkpoint_path, device=device)
    model.eval()
    train_args = checkpoint["train_args"]
    resolution = int(train_args["resolution"])
    velocity_scale = float(train_args["velocity_scale"])
    nca_steps = int(train_args["nca_steps"])
    loss_config = build_loss_config(train_args)

    summary: list[dict[str, object]] = []
    selected_steps = sorted({0, min(12, args.steps), min(32, args.steps), min(64, args.steps), args.steps})

    for scenario in scenarios():
        scenario_dir = output_dir / scenario.slug
        scenario_dir.mkdir(parents=True, exist_ok=True)

        fluid = build_scenario((resolution, resolution), scenario.slug)
        stable_fluid = clone_fluid(fluid)
        stable_rollout = [encode_fluid_state(stable_fluid, velocity_scale)]
        for _ in range(args.steps):
            stable_fluid.step()
            stable_rollout.append(encode_fluid_state(stable_fluid, velocity_scale))
        stable_rollout_np = np.stack(stable_rollout)

        predicted_rollout = predict_visible_rollout(
            model=model,
            initial_visible=torch.from_numpy(stable_rollout_np[None, 0]).to(device),
            rollout_length=args.steps,
            nca_steps=nca_steps,
            stochastic=False,
        )[0].detach().cpu().numpy()

        frames = []
        metrics = []
        for step in range(args.steps + 1):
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
                make_frame(
                    title=scenario.title,
                    stable_visible=stable_rollout_np[step],
                    predicted_visible=predicted_rollout[step],
                    velocity_scale=velocity_scale,
                    step=step,
                    total_loss=total_loss,
                    upscale=args.upscale,
                )
            )

        gif_path = scenario_dir / f"{scenario.slug}_compare.gif"
        mp4_path = scenario_dir / f"{scenario.slug}_compare.mp4"
        preview_path = scenario_dir / f"{scenario.slug}_compare_preview.png"
        metrics_path = scenario_dir / f"{scenario.slug}_compare_metrics.json"

        frames[0].save(
            gif_path,
            save_all=True,
            append_images=frames[1:],
            duration=int(1000 / max(args.fps, 1)),
            loop=0,
        )
        saved_mp4 = save_growth_video(frames, mp4_path, fps=args.fps)
        make_preview(frames, selected_steps).save(preview_path)
        metrics_path.write_text(json.dumps(metrics, indent=2))

        summary.append(
            {
                "slug": scenario.slug,
                "title": scenario.title,
                "gif": str(gif_path),
                "mp4": str(mp4_path) if saved_mp4 else "",
                "preview": str(preview_path),
                "metrics": str(metrics_path),
                "final_total": metrics[-1]["total"],
            }
        )
        print(f"Saved {scenario.slug} comparison to {scenario_dir}")

    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"Saved summary to {summary_path}")


if __name__ == "__main__":
    main()
