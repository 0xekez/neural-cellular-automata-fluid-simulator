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
        description="Render stable-fluids, baseline NCA, and multiscale NCA side-by-side on hard-coded free-decay scenarios."
    )
    parser.add_argument(
        "--baseline-checkpoint",
        default="artifacts/fluid_nca_free_decay_random_3000/fluid_nca.pt",
    )
    parser.add_argument(
        "--candidate-checkpoint",
        default="artifacts/fluid_nca_free_decay_random_multiscale_5000/fluid_nca.pt",
    )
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
    baseline_visible: np.ndarray,
    candidate_visible: np.ndarray,
    velocity_scale: float,
    step: int,
    baseline_loss: float,
    candidate_loss: float,
    upscale: int,
) -> Image.Image:
    stable_panel = label_image(
        render_visible_state(stable_visible, velocity_scale, upscale=upscale),
        f"Stable fluids t={step}",
    )
    baseline_panel = label_image(
        render_visible_state(baseline_visible, velocity_scale, upscale=upscale),
        f"Current NCA t={step}",
    )
    candidate_panel = label_image(
        render_visible_state(candidate_visible, velocity_scale, upscale=upscale),
        f"Multiscale NCA t={step}",
    )
    row = join_horizontally([stable_panel, baseline_panel, candidate_panel], gap=12)
    canvas = Image.new("RGB", (row.width, row.height + 26), "white")
    canvas.paste(row, (0, 26))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (8, 6),
        f"{title} | current loss={baseline_loss:.5f} | multiscale loss={candidate_loss:.5f}",
        fill="black",
    )
    return canvas


def make_preview(frames: list[Image.Image], selected_steps: list[int], thumb_width: int = 260) -> Image.Image:
    thumbs = []
    for step in selected_steps:
        frame = frames[step]
        height = int(frame.height * thumb_width / frame.width)
        thumbs.append(frame.resize((thumb_width, height), Image.Resampling.BILINEAR))
    return join_horizontally(thumbs, gap=10)


def rollout_from_fluid(
    fluid,
    velocity_scale: float,
    steps: int,
) -> np.ndarray:
    rollout = [encode_fluid_state(fluid, velocity_scale)]
    for _ in range(steps):
        fluid.step()
        rollout.append(encode_fluid_state(fluid, velocity_scale))
    return np.stack(rollout)


@torch.no_grad()
def main() -> None:
    args = parse_args()
    baseline_checkpoint = Path(args.baseline_checkpoint)
    candidate_checkpoint = Path(args.candidate_checkpoint)
    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else candidate_checkpoint.parent / "hardcoded_three_way"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    device, device_description = choose_device(args.device)
    print(f"Using device: {device} ({device_description})")

    baseline_model, baseline_payload = load_checkpoint(baseline_checkpoint, device=device)
    candidate_model, candidate_payload = load_checkpoint(candidate_checkpoint, device=device)
    baseline_model.eval()
    candidate_model.eval()

    baseline_train_args = baseline_payload["train_args"]
    candidate_train_args = candidate_payload["train_args"]
    resolution = int(candidate_train_args["resolution"])
    velocity_scale = float(candidate_train_args["velocity_scale"])
    baseline_nca_steps = int(baseline_train_args["nca_steps"])
    candidate_nca_steps = int(candidate_train_args["nca_steps"])
    baseline_loss_config = build_loss_config(baseline_train_args)
    candidate_loss_config = build_loss_config(candidate_train_args)

    summary: list[dict[str, object]] = []
    selected_steps = sorted({0, min(12, args.steps), min(32, args.steps), min(64, args.steps), args.steps})

    for scenario in scenarios():
        scenario_dir = output_dir / scenario.slug
        scenario_dir.mkdir(parents=True, exist_ok=True)

        initial_fluid = build_scenario((resolution, resolution), scenario.slug)
        stable_rollout = rollout_from_fluid(clone_fluid(initial_fluid), velocity_scale, args.steps)

        initial_visible = torch.from_numpy(stable_rollout[None, 0]).to(device)
        baseline_rollout = predict_visible_rollout(
            model=baseline_model,
            initial_visible=initial_visible,
            rollout_length=args.steps,
            nca_steps=baseline_nca_steps,
            stochastic=False,
        )[0].detach().cpu().numpy()
        candidate_rollout = predict_visible_rollout(
            model=candidate_model,
            initial_visible=initial_visible,
            rollout_length=args.steps,
            nca_steps=candidate_nca_steps,
            stochastic=False,
        )[0].detach().cpu().numpy()

        frames = []
        metrics = []
        for step in range(args.steps + 1):
            target = torch.from_numpy(stable_rollout[step][None])
            baseline = torch.from_numpy(baseline_rollout[step][None])
            candidate = torch.from_numpy(candidate_rollout[step][None])
            baseline_losses = compute_loss(baseline, target, baseline_loss_config)
            candidate_losses = compute_loss(candidate, target, candidate_loss_config)
            baseline_total = float(baseline_losses["total"])
            candidate_total = float(candidate_losses["total"])
            metrics.append(
                {
                    "step": step,
                    "current_total": baseline_total,
                    "multiscale_total": candidate_total,
                    "current_velocity": float(baseline_losses["velocity"]),
                    "multiscale_velocity": float(candidate_losses["velocity"]),
                    "current_dye": float(baseline_losses["dye"]),
                    "multiscale_dye": float(candidate_losses["dye"]),
                }
            )
            frames.append(
                make_frame(
                    title=scenario.title,
                    stable_visible=stable_rollout[step],
                    baseline_visible=baseline_rollout[step],
                    candidate_visible=candidate_rollout[step],
                    velocity_scale=velocity_scale,
                    step=step,
                    baseline_loss=baseline_total,
                    candidate_loss=candidate_total,
                    upscale=args.upscale,
                )
            )

        gif_path = scenario_dir / f"{scenario.slug}_three_way.gif"
        mp4_path = scenario_dir / f"{scenario.slug}_three_way.mp4"
        preview_path = scenario_dir / f"{scenario.slug}_three_way_preview.png"
        metrics_path = scenario_dir / f"{scenario.slug}_three_way_metrics.json"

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
                "current_final_total": metrics[-1]["current_total"],
                "multiscale_final_total": metrics[-1]["multiscale_total"],
            }
        )
        print(f"Saved {scenario.slug} three-way comparison to {scenario_dir}")

    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"Saved summary to {summary_path}")


if __name__ == "__main__":
    main()
