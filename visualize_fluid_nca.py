from __future__ import annotations

import argparse
from pathlib import Path

import torch

from fluid_nca import (
    FreeDecayTrajectory,
    choose_device,
    load_checkpoint,
    make_growth_gif_frames,
    make_growth_strip,
    save_growth_video,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualize the NCA rollout from a stable-fluids state to the next state."
    )
    parser.add_argument("--checkpoint", default="artifacts/fluid_nca/fluid_nca.pt")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output-dir", default="artifacts/fluid_nca")
    parser.add_argument("--upscale", type=int, default=6)
    return parser.parse_args()


def unique_steps(max_step: int) -> list[int]:
    picks = [0, 1, 2, 4, max_step // 2, max_step]
    return sorted({step for step in picks if 0 <= step <= max_step})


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
    resolution = int(train_args["resolution"])
    nca_steps = int(train_args["nca_steps"])

    if "example_current" in checkpoint and "example_target" in checkpoint:
        current_visible = checkpoint["example_current"][0].detach().cpu().numpy()
        target_visible = checkpoint["example_target"][0].detach().cpu().numpy()
    else:
        trajectory = FreeDecayTrajectory(
            shape=(resolution, resolution),
            velocity_scale=velocity_scale,
            seed=args.seed,
            free_steps_range=(24, 25),
        )
        current_visible = trajectory.current_visible()
        trajectory.fluid.step()
        target_visible = trajectory.current_visible()

    current_tensor = torch.from_numpy(current_visible[None]).to(device)
    rollout_states = model.rollout(model.seed(current_tensor), nca_steps, stochastic=False)
    rollout_visible = [state[0, :3].detach().cpu().numpy() for state in rollout_states]

    strip = make_growth_strip(
        rollout=rollout_visible,
        target=target_visible,
        velocity_scale=velocity_scale,
        selected_steps=unique_steps(nca_steps),
        upscale=args.upscale,
    )
    strip_path = output_dir / "growth_strip.png"
    strip.save(strip_path)

    gif_frames = make_growth_gif_frames(
        rollout=rollout_visible,
        target=target_visible,
        velocity_scale=velocity_scale,
        upscale=args.upscale,
    )
    gif_path = output_dir / "growth.gif"
    gif_frames[0].save(
        gif_path,
        save_all=True,
        append_images=gif_frames[1:],
        duration=180,
        loop=0,
    )
    mp4_path = output_dir / "growth.mp4"
    saved_video = save_growth_video(gif_frames, mp4_path, fps=6)
    print(f"Saved strip to {strip_path}")
    print(f"Saved gif to {gif_path}")
    if saved_video:
        print(f"Saved mp4 to {mp4_path}")
    else:
        print("ffmpeg not available; skipped mp4 export.")


if __name__ == "__main__":
    main()
