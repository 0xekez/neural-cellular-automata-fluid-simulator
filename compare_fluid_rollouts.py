from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from fluid_nca import (
    DiverseFreeDecayTrajectory,
    DiverseFluidTrajectory,
    RandomizedFreeDecayTrajectory,
    choose_device,
    load_checkpoint,
    make_rollout_comparison_strip,
    predict_controlled_visible_rollout,
    predict_visible_rollout,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render side-by-side stable-fluids and NCA rollout comparisons."
    )
    parser.add_argument("--checkpoint", default="artifacts/fluid_nca/fluid_nca.pt")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--rollout-length", type=int, default=6)
    parser.add_argument("--seeds", default="7,19,31")
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--upscale", type=int, default=4)
    return parser.parse_args()


def parse_seed_text(seed_text: str) -> list[int]:
    return [int(part.strip()) for part in seed_text.split(",") if part.strip()]


def main() -> None:
    args = parse_args()
    checkpoint_path = Path(args.checkpoint)
    output_dir = Path(args.output_dir) if args.output_dir else checkpoint_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    device, device_description = choose_device(args.device)
    print(f"Using device: {device} ({device_description})")

    model, checkpoint = load_checkpoint(checkpoint_path, device=device)
    model.eval()
    train_args = checkpoint["train_args"]
    velocity_scale = float(train_args["velocity_scale"])
    resolution = int(train_args["resolution"])
    nca_steps = int(train_args["nca_steps"])
    rollout_min = int(train_args.get("pool_rollout_min_steps", args.rollout_length + 24))
    rollout_max = int(train_args.get("pool_rollout_max_steps", args.rollout_length + 64))
    warmup_min = int(train_args.get("pool_warmup_min_steps", 4))
    warmup_max = int(train_args.get("pool_warmup_max_steps", 20))
    forcing_controls = bool(train_args.get("forcing_controls", False))
    sampler = str(train_args.get("sampler", "forced"))

    saved_paths = []
    for index, seed in enumerate(parse_seed_text(args.seeds), start=1):
        if sampler == "forced":
            trajectory_cls = DiverseFluidTrajectory
        elif sampler == "free_decay_random":
            trajectory_cls = RandomizedFreeDecayTrajectory
        else:
            trajectory_cls = DiverseFreeDecayTrajectory
        trajectory = trajectory_cls(
            shape=(resolution, resolution),
            velocity_scale=velocity_scale,
            seed=seed,
            rollout_steps_range=(rollout_min, rollout_max),
            warmup_steps_range=(warmup_min, warmup_max),
        )
        if forcing_controls:
            stable_rollout, control_rollout = trajectory.next_conditioned_rollout(
                args.rollout_length
            )
            predicted_rollout = predict_controlled_visible_rollout(
                model=model,
                initial_fluid=torch.from_numpy(stable_rollout[None, 0]).to(device),
                control_rollout=torch.from_numpy(control_rollout[None]).to(device),
                nca_steps=nca_steps,
                stochastic=False,
            )[0].detach().cpu().numpy()
        else:
            stable_rollout = trajectory.next_rollout(args.rollout_length)
            initial_visible = torch.from_numpy(stable_rollout[None, 0]).to(device)
            predicted_rollout = predict_visible_rollout(
                model=model,
                initial_visible=initial_visible,
                rollout_length=args.rollout_length,
                nca_steps=nca_steps,
                stochastic=False,
            )[0].detach().cpu().numpy()

        strip = make_rollout_comparison_strip(
            stable_rollout=stable_rollout,
            nca_rollout=predicted_rollout,
            velocity_scale=velocity_scale,
            upscale=args.upscale,
        )
        output_path = output_dir / f"rollout_compare_{index}.png"
        strip.save(output_path)
        saved_paths.append(str(output_path))
        print(f"Saved rollout comparison to {output_path}")

    summary_path = output_dir / "rollout_compare_summary.json"
    summary_path.write_text(json.dumps({"files": saved_paths}, indent=2))
    print(f"Saved summary to {summary_path}")


if __name__ == "__main__":
    main()
