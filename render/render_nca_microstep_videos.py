from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from fluid_nca import (
    choose_device,
    encode_fluid_state,
    load_checkpoint,
    render_visible_state,
    save_growth_video,
)
from render.render_free_decay_effects import build_scenario as build_free_decay_scenario
from render.render_free_decay_effects import scenarios as free_decay_scenarios
from render.render_multi_collision_rollout import (
    build_collision_fluid,
    scenario_configs as forced_scenarios,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render NCA-only videos with one microstep per frame."
    )
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--output-dir", default="artifacts/nca_microsteps")
    parser.add_argument("--forced-checkpoint", default="artifacts/fluid_nca_wide_3000/fluid_nca.pt")
    parser.add_argument("--free-decay-checkpoint", default="artifacts/fluid_nca_free_decay_3000/fluid_nca.pt")
    parser.add_argument(
        "--forced-scenarios",
        default="a,c",
        help="Comma-separated forced-model scenarios from {a,b,c}.",
    )
    parser.add_argument(
        "--free-decay-scenarios",
        default="starburst_collapse,shear_layer_billows",
        help="Comma-separated free-decay scenario slugs.",
    )
    parser.add_argument(
        "--macro-steps",
        type=int,
        default=8,
        help="Number of model macrosteps to unfold; each contributes nca_steps microstep frames.",
    )
    parser.add_argument("--upscale", type=int, default=6)
    parser.add_argument("--fps", type=int, default=12)
    return parser.parse_args()


def parse_csv(text: str) -> list[str]:
    return [part.strip() for part in text.split(",") if part.strip()]


def forced_initial_visible(scenario_key: str, resolution: int, velocity_scale: float) -> tuple[str, np.ndarray]:
    configs = {config.name.split()[-1].lower(): config for config in forced_scenarios()}
    config = configs[scenario_key.lower()]
    fluid = build_collision_fluid(
        shape=(resolution, resolution),
        inflow_steps=config.inflow_steps,
        jet_count=config.jet_count,
        jet_radius=config.jet_radius,
        jet_speed=config.jet_speed,
        padding=config.padding,
        angle_offset=config.angle_offset,
    )
    return config.name, encode_fluid_state(fluid, velocity_scale)


def free_decay_initial_visible(
    scenario_slug: str, resolution: int, velocity_scale: float
) -> tuple[str, np.ndarray]:
    scenarios = {scenario.slug: scenario for scenario in free_decay_scenarios()}
    scenario = scenarios[scenario_slug]
    fluid = build_free_decay_scenario((resolution, resolution), scenario.slug)
    return scenario.title, encode_fluid_state(fluid, velocity_scale)


def make_frame(
    title: str,
    visible: np.ndarray,
    velocity_scale: float,
    macro_step: int,
    micro_step: int,
    nca_steps: int,
    total_micro: int,
    upscale: int,
) -> Image.Image:
    image = render_visible_state(visible, velocity_scale, upscale=upscale)
    canvas = Image.new("RGB", (image.width, image.height + 26), "white")
    canvas.paste(image, (0, 26))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (8, 6),
        f"{title} | macro {macro_step} | micro {micro_step}/{nca_steps} | total {total_micro}",
        fill="black",
    )
    return canvas


@torch.no_grad()
def render_microstep_video(
    checkpoint_path: str,
    device: torch.device,
    output_dir: Path,
    title_prefix: str,
    scenario_entries: list[tuple[str, np.ndarray]],
    macro_steps: int,
    upscale: int,
    fps: int,
) -> list[dict[str, str]]:
    model, checkpoint = load_checkpoint(checkpoint_path, device=device)
    model.eval()
    train_args = checkpoint["train_args"]
    velocity_scale = float(train_args["velocity_scale"])
    nca_steps = int(train_args["nca_steps"])

    saved = []
    for scenario_name, initial_visible in scenario_entries:
        current_visible = initial_visible.copy()
        title = f"{title_prefix} | {scenario_name}"
        frames = [
            make_frame(
                title=title,
                visible=current_visible,
                velocity_scale=velocity_scale,
                macro_step=0,
                micro_step=0,
                nca_steps=nca_steps,
                total_micro=0,
                upscale=upscale,
            )
        ]
        state = None
        total_micro = 0
        for macro_step in range(1, macro_steps + 1):
            input_tensor = torch.from_numpy(current_visible[None]).to(device)
            state = model.seed(input_tensor)
            for micro_step in range(1, nca_steps + 1):
                state = model.step(state, stochastic=False)
                total_micro += 1
                current_visible = state[0, :3].detach().cpu().numpy()
                frames.append(
                    make_frame(
                        title=title,
                        visible=current_visible,
                        velocity_scale=velocity_scale,
                        macro_step=macro_step,
                        micro_step=micro_step,
                        nca_steps=nca_steps,
                        total_micro=total_micro,
                        upscale=upscale,
                    )
                )

        slug = (
            scenario_name.lower()
            .replace(" | ", "_")
            .replace(" ", "_")
            .replace("-", "_")
        )
        scenario_dir = output_dir / slug
        scenario_dir.mkdir(parents=True, exist_ok=True)
        gif_path = scenario_dir / f"{slug}_microsteps.gif"
        mp4_path = scenario_dir / f"{slug}_microsteps.mp4"
        summary_path = scenario_dir / f"{slug}_microsteps_summary.json"

        frames[0].save(
            gif_path,
            save_all=True,
            append_images=frames[1:],
            duration=int(1000 / max(fps, 1)),
            loop=0,
        )
        saved_mp4 = save_growth_video(frames, mp4_path, fps=fps)
        summary_path.write_text(
            json.dumps(
                {
                    "title": title,
                    "checkpoint": checkpoint_path,
                    "macro_steps": macro_steps,
                    "nca_steps": nca_steps,
                    "total_frames": len(frames),
                    "gif": str(gif_path),
                    "mp4": str(mp4_path) if saved_mp4 else "",
                },
                indent=2,
            )
        )
        print(f"Saved microstep render for {title} to {scenario_dir}")
        saved.append(
            {
                "title": title,
                "gif": str(gif_path),
                "mp4": str(mp4_path) if saved_mp4 else "",
                "summary": str(summary_path),
            }
        )
    return saved


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device, device_description = choose_device(args.device)
    print(f"Using device: {device} ({device_description})")

    forced_model, forced_checkpoint = load_checkpoint(args.forced_checkpoint, device=device)
    forced_model.eval()
    forced_resolution = int(forced_checkpoint["train_args"]["resolution"])
    forced_velocity_scale = float(forced_checkpoint["train_args"]["velocity_scale"])

    free_model, free_checkpoint = load_checkpoint(args.free_decay_checkpoint, device=device)
    free_model.eval()
    free_resolution = int(free_checkpoint["train_args"]["resolution"])
    free_velocity_scale = float(free_checkpoint["train_args"]["velocity_scale"])

    forced_entries = [
        forced_initial_visible(key, forced_resolution, forced_velocity_scale)
        for key in parse_csv(args.forced_scenarios)
    ]
    free_entries = [
        free_decay_initial_visible(slug, free_resolution, free_velocity_scale)
        for slug in parse_csv(args.free_decay_scenarios)
    ]

    summary = []
    summary.extend(
        render_microstep_video(
            checkpoint_path=args.forced_checkpoint,
            device=device,
            output_dir=output_dir / "forced_model",
            title_prefix="Forced model",
            scenario_entries=forced_entries,
            macro_steps=args.macro_steps,
            upscale=args.upscale,
            fps=args.fps,
        )
    )
    summary.extend(
        render_microstep_video(
            checkpoint_path=args.free_decay_checkpoint,
            device=device,
            output_dir=output_dir / "free_decay_model",
            title_prefix="Free-decay model",
            scenario_entries=free_entries,
            macro_steps=args.macro_steps,
            upscale=args.upscale,
            fps=args.fps,
        )
    )

    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"Saved summary to {summary_path}")


if __name__ == "__main__":
    main()
