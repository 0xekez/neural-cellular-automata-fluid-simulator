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
        description="Render stable-fluids and three NCA checkpoints side-by-side on hard-coded free-decay scenarios."
    )
    parser.add_argument(
        "--current-checkpoint",
        default="artifacts/fluid_nca_free_decay_random_3000/fluid_nca.pt",
    )
    parser.add_argument(
        "--multiscale-checkpoint",
        default="artifacts/fluid_nca_free_decay_random_multiscale_w128_hreg01_3000/fluid_nca.pt",
    )
    parser.add_argument("--local-checkpoint", required=True)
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
    current_visible: np.ndarray,
    multiscale_visible: np.ndarray,
    local_visible: np.ndarray,
    velocity_scale: float,
    step: int,
    current_loss: float,
    multiscale_loss: float,
    local_loss: float,
    upscale: int,
) -> Image.Image:
    stable_panel = label_image(
        render_visible_state(stable_visible, velocity_scale, upscale=upscale),
        f"Stable fluids t={step}",
    )
    current_panel = label_image(
        render_visible_state(current_visible, velocity_scale, upscale=upscale),
        f"Current NCA t={step}",
    )
    multiscale_panel = label_image(
        render_visible_state(multiscale_visible, velocity_scale, upscale=upscale),
        f"Multiscale NCA t={step}",
    )
    local_panel = label_image(
        render_visible_state(local_visible, velocity_scale, upscale=upscale),
        f"Local+wide NCA t={step}",
    )
    row = join_horizontally([stable_panel, current_panel, multiscale_panel, local_panel], gap=12)
    canvas = Image.new("RGB", (row.width, row.height + 26), "white")
    canvas.paste(row, (0, 26))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (8, 6),
        (
            f"{title} | current={current_loss:.5f} | multiscale={multiscale_loss:.5f}"
            f" | local+wide={local_loss:.5f}"
        ),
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


def rollout_from_fluid(fluid, velocity_scale: float, steps: int) -> np.ndarray:
    rollout = [encode_fluid_state(fluid, velocity_scale)]
    for _ in range(steps):
        fluid.step()
        rollout.append(encode_fluid_state(fluid, velocity_scale))
    return np.stack(rollout)


@torch.no_grad()
def main() -> None:
    args = parse_args()
    current_checkpoint = Path(args.current_checkpoint)
    multiscale_checkpoint = Path(args.multiscale_checkpoint)
    local_checkpoint = Path(args.local_checkpoint)
    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else local_checkpoint.parent / "hardcoded_four_way"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    device, device_description = choose_device(args.device)
    print(f"Using device: {device} ({device_description})")

    current_model, current_payload = load_checkpoint(current_checkpoint, device=device)
    multiscale_model, multiscale_payload = load_checkpoint(multiscale_checkpoint, device=device)
    local_model, local_payload = load_checkpoint(local_checkpoint, device=device)
    current_model.eval()
    multiscale_model.eval()
    local_model.eval()

    current_train_args = current_payload["train_args"]
    multiscale_train_args = multiscale_payload["train_args"]
    local_train_args = local_payload["train_args"]
    resolution = int(local_train_args["resolution"])
    velocity_scale = float(local_train_args["velocity_scale"])
    current_nca_steps = int(current_train_args["nca_steps"])
    multiscale_nca_steps = int(multiscale_train_args["nca_steps"])
    local_nca_steps = int(local_train_args["nca_steps"])
    current_loss_config = build_loss_config(current_train_args)
    multiscale_loss_config = build_loss_config(multiscale_train_args)
    local_loss_config = build_loss_config(local_train_args)

    summary: list[dict[str, object]] = []
    selected_steps = sorted({0, min(12, args.steps), min(32, args.steps), min(64, args.steps), args.steps})

    for scenario in scenarios():
        scenario_dir = output_dir / scenario.slug
        scenario_dir.mkdir(parents=True, exist_ok=True)

        initial_fluid = build_scenario((resolution, resolution), scenario.slug)
        stable_rollout = rollout_from_fluid(clone_fluid(initial_fluid), velocity_scale, args.steps)

        initial_visible = torch.from_numpy(stable_rollout[None, 0]).to(device)
        current_rollout = predict_visible_rollout(
            model=current_model,
            initial_visible=initial_visible,
            rollout_length=args.steps,
            nca_steps=current_nca_steps,
            stochastic=False,
        )[0].detach().cpu().numpy()
        multiscale_rollout = predict_visible_rollout(
            model=multiscale_model,
            initial_visible=initial_visible,
            rollout_length=args.steps,
            nca_steps=multiscale_nca_steps,
            stochastic=False,
        )[0].detach().cpu().numpy()
        local_rollout = predict_visible_rollout(
            model=local_model,
            initial_visible=initial_visible,
            rollout_length=args.steps,
            nca_steps=local_nca_steps,
            stochastic=False,
        )[0].detach().cpu().numpy()

        frames = []
        metrics = []
        for step in range(args.steps + 1):
            target = torch.from_numpy(stable_rollout[step][None])
            current = torch.from_numpy(current_rollout[step][None])
            multiscale = torch.from_numpy(multiscale_rollout[step][None])
            local = torch.from_numpy(local_rollout[step][None])
            current_losses = compute_loss(current, target, current_loss_config)
            multiscale_losses = compute_loss(multiscale, target, multiscale_loss_config)
            local_losses = compute_loss(local, target, local_loss_config)
            current_total = float(current_losses["total"])
            multiscale_total = float(multiscale_losses["total"])
            local_total = float(local_losses["total"])
            metrics.append(
                {
                    "step": step,
                    "current_total": current_total,
                    "multiscale_total": multiscale_total,
                    "local_total": local_total,
                }
            )
            frames.append(
                make_frame(
                    title=scenario.title,
                    stable_visible=stable_rollout[step],
                    current_visible=current_rollout[step],
                    multiscale_visible=multiscale_rollout[step],
                    local_visible=local_rollout[step],
                    velocity_scale=velocity_scale,
                    step=step,
                    current_loss=current_total,
                    multiscale_loss=multiscale_total,
                    local_loss=local_total,
                    upscale=args.upscale,
                )
            )

        gif_path = scenario_dir / f"{scenario.slug}_four_way.gif"
        mp4_path = scenario_dir / f"{scenario.slug}_four_way.mp4"
        preview_path = scenario_dir / f"{scenario.slug}_four_way_preview.png"
        metrics_path = scenario_dir / f"{scenario.slug}_four_way_metrics.json"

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
                "local_final_total": metrics[-1]["local_total"],
            }
        )
        print(f"Saved {scenario.slug} four-way comparison to {scenario_dir}")

    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"Saved summary to {summary_path}")


if __name__ == "__main__":
    main()
