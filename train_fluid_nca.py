from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

from fluid_nca import (
    FluidLossConfig,
    FluidNCA,
    FluidSamplePool,
    VISIBLE_CHANNELS,
    checkpoint_payload,
    choose_device,
    compute_controlled_rollout_loss,
    compute_rollout_loss,
    save_loss_plot,
    seed_everything,
    tensor_loss_to_floats,
)


def parse_perception_scales(text: str) -> tuple[int, ...]:
    scales = tuple(int(part.strip()) for part in text.split(",") if part.strip())
    if not scales:
        raise argparse.ArgumentTypeError("At least one perception scale is required.")
    if any(scale < 1 for scale in scales):
        raise argparse.ArgumentTypeError("Perception scales must be positive integers.")
    return scales


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a neural cellular automata model to emulate stable-fluids rollouts."
    )
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--resolution", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--pool-size", type=int, default=12)
    parser.add_argument("--train-steps", type=int, default=24)
    parser.add_argument("--nca-steps", type=int, default=8)
    parser.add_argument("--nca-jitter", type=int, default=2)
    parser.add_argument("--train-rollout-length", type=int, default=4)
    parser.add_argument("--train-rollout-jitter", type=int, default=1)
    parser.add_argument("--validation-rollout-length", type=int, default=6)
    parser.add_argument(
        "--sampler",
        default="forced",
        choices=["forced", "free_decay", "free_decay_random"],
        help="Choose whether the simulator rollouts are driven by ongoing forcing or pure free decay.",
    )
    parser.add_argument(
        "--forcing-controls",
        action="store_true",
        help="Expose simulator forcing fields to the NCA as extra visible control channels.",
    )
    parser.add_argument(
        "--rollout-curriculum-steps",
        type=int,
        default=250,
        help="Ramp the simulator rollout length from 1 up to --train-rollout-length over this many optimization steps.",
    )
    parser.add_argument("--hidden-channels", type=int, default=13)
    parser.add_argument("--hidden-width", type=int, default=96)
    parser.add_argument("--update-depth", type=int, default=1)
    parser.add_argument("--fire-rate", type=float, default=0.5)
    parser.add_argument(
        "--perception-scales",
        type=parse_perception_scales,
        default=(1,),
        help="Comma-separated downsample scales used for NCA perception, e.g. 1,2,4.",
    )
    parser.add_argument(
        "--padding-mode",
        default="constant",
        choices=["constant", "circular", "replicate", "reflect"],
    )
    parser.add_argument("--velocity-scale", type=float, default=2.0)
    parser.add_argument("--velocity-weight", type=float, default=1.0)
    parser.add_argument("--dye-weight", type=float, default=0.5)
    parser.add_argument("--curl-weight", type=float, default=0.0)
    parser.add_argument("--divergence-weight", type=float, default=0.0)
    parser.add_argument("--dye-gradient-weight", type=float, default=0.0)
    parser.add_argument("--energy-weight", type=float, default=0.0)
    parser.add_argument(
        "--energy-growth-weight",
        type=float,
        default=0.0,
        help="Penalize rollout energy growth beyond the target rollout's energy change.",
    )
    parser.add_argument("--hidden-weight", type=float, default=0.0)
    parser.add_argument("--dye-range-weight", type=float, default=0.0)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--validation-batch-size", type=int, default=8)
    parser.add_argument(
        "--eval-every",
        type=int,
        default=0,
        help="Run validation every N train steps. 0 disables intermediate validation.",
    )
    parser.add_argument(
        "--min-train-steps",
        type=int,
        default=0,
        help="Do not early-stop before this many optimization steps.",
    )
    parser.add_argument(
        "--plateau-patience",
        type=int,
        default=0,
        help="Stop after this many non-improving validations. 0 disables early stopping.",
    )
    parser.add_argument(
        "--plateau-delta",
        type=float,
        default=1e-4,
        help="Minimum validation improvement to reset plateau patience.",
    )
    parser.add_argument(
        "--freeze-batch",
        action="store_true",
        help="Reuse one simulator batch for every optimization step as a smoke test.",
    )
    parser.add_argument("--pool-rollout-min-steps", type=int, default=48)
    parser.add_argument("--pool-rollout-max-steps", type=int, default=128)
    parser.add_argument("--pool-warmup-min-steps", type=int, default=4)
    parser.add_argument("--pool-warmup-max-steps", type=int, default=20)
    parser.add_argument("--output-dir", default="artifacts/fluid_nca")
    return parser.parse_args()


@torch.no_grad()
def evaluate(
    model: FluidNCA,
    validation_initial: torch.Tensor,
    validation_rollout: torch.Tensor,
    validation_controls: torch.Tensor | None,
    nca_steps: int,
    loss_config: FluidLossConfig,
) -> dict[str, float]:
    model.eval()
    if validation_controls is None:
        losses, _ = compute_rollout_loss(
            model=model,
            initial_visible=validation_initial,
            target_rollout=validation_rollout,
            nca_steps=nca_steps,
            config=loss_config,
            stochastic=False,
        )
    else:
        losses, _ = compute_controlled_rollout_loss(
            model=model,
            initial_fluid=validation_initial,
            control_rollout=validation_controls,
            target_rollout=validation_rollout,
            nca_steps=nca_steps,
            config=loss_config,
            stochastic=False,
        )
    return tensor_loss_to_floats(losses)


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    seed_everything(args.seed)
    device, device_description = choose_device(args.device)
    print(f"Using device: {device} ({device_description})")
    if args.forcing_controls and args.sampler != "forced":
        raise ValueError("--forcing-controls requires --sampler forced.")

    loss_config = FluidLossConfig(
        velocity_scale=args.velocity_scale,
        velocity_weight=args.velocity_weight,
        dye_weight=args.dye_weight,
        curl_weight=args.curl_weight,
        divergence_weight=args.divergence_weight,
        dye_gradient_weight=args.dye_gradient_weight,
        energy_weight=args.energy_weight,
        energy_growth_weight=args.energy_growth_weight,
        hidden_weight=args.hidden_weight,
        dye_range_weight=args.dye_range_weight,
    )
    model = FluidNCA(
        visible_channels=VISIBLE_CHANNELS + (VISIBLE_CHANNELS if args.forcing_controls else 0),
        hidden_channels=args.hidden_channels,
        hidden_width=args.hidden_width,
        update_depth=args.update_depth,
        fire_rate=args.fire_rate,
        padding_mode=args.padding_mode,
        perception_scales=args.perception_scales,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    pool = FluidSamplePool(
        pool_size=args.pool_size,
        shape=(args.resolution, args.resolution),
        velocity_scale=args.velocity_scale,
        seed=args.seed,
        rollout_steps_range=(args.pool_rollout_min_steps, args.pool_rollout_max_steps),
        warmup_steps_range=(args.pool_warmup_min_steps, args.pool_warmup_max_steps),
        sampler=args.sampler,
    )
    if args.freeze_batch:
        frozen_size = max(args.batch_size, args.validation_batch_size)
        frozen_rollout = max(args.train_rollout_length, args.validation_rollout_length)
        if args.forcing_controls:
            frozen_initial, frozen_controls, frozen_targets = pool.fixed_controlled_rollout_batch(
                frozen_size, frozen_rollout
            )
            validation_initial = frozen_initial[: args.validation_batch_size]
            validation_controls = frozen_controls[
                : args.validation_batch_size, : args.validation_rollout_length
            ]
            validation_rollout = frozen_targets[
                : args.validation_batch_size, : args.validation_rollout_length
            ]
            train_initial = frozen_initial[: args.batch_size].to(device)
            train_controls = frozen_controls[: args.batch_size].to(device)
            train_rollout = frozen_targets[: args.batch_size].to(device)
        else:
            frozen_initial, frozen_targets = pool.fixed_rollout_batch(frozen_size, frozen_rollout)
            validation_initial = frozen_initial[: args.validation_batch_size]
            validation_controls = None
            validation_rollout = frozen_targets[: args.validation_batch_size, : args.validation_rollout_length]
            train_initial = frozen_initial[: args.batch_size].to(device)
            train_controls = None
            train_rollout = frozen_targets[: args.batch_size].to(device)
    else:
        if args.forcing_controls:
            validation_initial, validation_controls, validation_rollout = pool.fixed_controlled_rollout_batch(
                args.validation_batch_size, args.validation_rollout_length
            )
        else:
            validation_initial, validation_rollout = pool.fixed_rollout_batch(
                args.validation_batch_size, args.validation_rollout_length
            )
            validation_controls = None
        train_initial = None
        train_controls = None
        train_rollout = None
    validation_initial = validation_initial.to(device)
    if validation_controls is not None:
        validation_controls = validation_controls.to(device)
    validation_rollout = validation_rollout.to(device)
    initial_validation = evaluate(
        model,
        validation_initial,
        validation_rollout,
        validation_controls,
        args.nca_steps,
        loss_config,
    )
    print(
        "Initial validation "
        f"total={initial_validation['total']:.6f} "
        f"velocity={initial_validation['velocity']:.6f} "
        f"dye={initial_validation['dye']:.6f}"
    )
    validation_history: list[dict[str, float | int]] = [
        {"step": 0, **initial_validation},
    ]
    best_validation = initial_validation
    best_step = 0
    best_state = {
        name: tensor.detach().cpu().clone()
        for name, tensor in model.state_dict().items()
    }
    plateau_count = 0

    history: list[dict[str, float | int]] = []
    stopped_early = False
    for step in range(args.train_steps):
        model.train()
        max_rollout_length = args.train_rollout_length
        if args.rollout_curriculum_steps > 0:
            progress = min(1.0, float(step + 1) / float(args.rollout_curriculum_steps))
            max_rollout_length = max(
                1, int(round(1 + progress * (args.train_rollout_length - 1)))
            )
        rollout_length = max_rollout_length
        if args.train_rollout_jitter > 0:
            low = max(1, max_rollout_length - args.train_rollout_jitter)
            rollout_length = int(torch.randint(low, max_rollout_length + 1, ()).item())
        if args.freeze_batch:
            current_visible = train_initial
            current_controls = (
                train_controls[:, :rollout_length] if train_controls is not None else None
            )
            target_rollout = train_rollout[:, :rollout_length]
        else:
            if args.forcing_controls:
                current_visible, current_controls, target_rollout = pool.sample_controlled_rollout_batch(
                    args.batch_size, rollout_length
                )
                current_controls = current_controls.to(device)
            else:
                current_visible, target_rollout = pool.sample_rollout_batch(
                    args.batch_size, rollout_length
                )
                current_controls = None
            current_visible = current_visible.to(device)
            target_rollout = target_rollout.to(device)

        nca_steps = args.nca_steps
        if args.nca_jitter > 0:
            low = max(1, args.nca_steps - args.nca_jitter)
            high = args.nca_steps + args.nca_jitter
            nca_steps = int(torch.randint(low, high + 1, ()).item())

        optimizer.zero_grad(set_to_none=True)
        if current_controls is None:
            losses, _ = compute_rollout_loss(
                model=model,
                initial_visible=current_visible,
                target_rollout=target_rollout,
                nca_steps=nca_steps,
                config=loss_config,
                stochastic=True,
            )
        else:
            losses, _ = compute_controlled_rollout_loss(
                model=model,
                initial_fluid=current_visible,
                control_rollout=current_controls,
                target_rollout=target_rollout,
                nca_steps=nca_steps,
                config=loss_config,
                stochastic=True,
            )
        losses["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()

        loss_row = {"step": step, "nca_steps": nca_steps, "rollout_length": rollout_length}
        loss_row.update(tensor_loss_to_floats(losses))
        history.append(loss_row)
        print(
            f"step={step:04d} nca={nca_steps:02d} sim_rollout={rollout_length:02d} "
            f"total={loss_row['total']:.6f} velocity={loss_row['velocity']:.6f} "
            f"dye={loss_row['dye']:.6f} curl={loss_row['curl']:.6f} "
            f"div={loss_row['divergence']:.6f}"
        )

        should_eval = args.eval_every > 0 and (step + 1) % args.eval_every == 0
        if should_eval:
            validation = evaluate(
                model,
                validation_initial,
                validation_rollout,
                validation_controls,
                args.nca_steps,
                loss_config,
            )
            validation_history.append({"step": step + 1, **validation})
            print(
                f"validation step={step + 1:05d} total={validation['total']:.6f} "
                f"velocity={validation['velocity']:.6f} dye={validation['dye']:.6f}"
            )
            if validation["total"] < best_validation["total"] - args.plateau_delta:
                best_validation = validation
                best_step = step + 1
                best_state = {
                    name: tensor.detach().cpu().clone()
                    for name, tensor in model.state_dict().items()
                }
                plateau_count = 0
            else:
                plateau_count += 1
            if (
                args.plateau_patience > 0
                and step + 1 >= args.min_train_steps
                and plateau_count >= args.plateau_patience
            ):
                stopped_early = True
                print(
                    f"Early stopping at step {step + 1} after "
                    f"{plateau_count} plateaued validations."
                )
                break

    completed_steps = len(history)
    final_candidate = evaluate(
        model,
        validation_initial,
        validation_rollout,
        validation_controls,
        args.nca_steps,
        loss_config,
    )
    if not validation_history or validation_history[-1]["step"] != completed_steps:
        validation_history.append({"step": completed_steps, **final_candidate})
    if (
        args.eval_every == 0
        or final_candidate["total"] < best_validation["total"] - args.plateau_delta
    ):
        best_validation = final_candidate
        best_step = completed_steps
        best_state = {
            name: tensor.detach().cpu().clone()
            for name, tensor in model.state_dict().items()
        }

    model.load_state_dict(best_state)
    final_validation = evaluate(
        model,
        validation_initial,
        validation_rollout,
        validation_controls,
        args.nca_steps,
        loss_config,
    )
    print(
        "Final validation "
        f"total={final_validation['total']:.6f} "
        f"velocity={final_validation['velocity']:.6f} "
        f"dye={final_validation['dye']:.6f}"
    )
    print(
        "Validation delta "
        f"{final_validation['total'] - initial_validation['total']:+.6f}"
    )

    checkpoint_path = output_dir / "fluid_nca.pt"
    payload = checkpoint_payload(
        model=model,
        train_args=vars(args),
        loss_config=loss_config,
        initial_validation=initial_validation,
        final_validation=final_validation,
        example_current=validation_initial[:1],
        example_target=validation_rollout[:1, 0],
    )
    torch.save(payload, checkpoint_path)
    history_path = output_dir / "training_history.json"
    history_path.write_text(
        json.dumps({"train": history, "validation": validation_history}, indent=2)
    )
    loss_plot_path = output_dir / "loss_plot.png"
    save_loss_plot(history, validation_history, loss_plot_path)
    summary_path = output_dir / "training_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "device": str(device),
                "device_description": device_description,
                "initial_validation": initial_validation,
                "final_validation": final_validation,
                "best_validation": best_validation,
                "best_step": best_step,
                "stopped_early": stopped_early,
                "train_args": vars(args),
                "loss_config": asdict(loss_config),
                "checkpoint": str(checkpoint_path),
                "history": str(history_path),
                "loss_plot": str(loss_plot_path),
            },
            indent=2,
        )
    )
    print(f"Saved checkpoint to {checkpoint_path}")
    print(f"Saved history to {history_path}")
    print(f"Saved loss plot to {loss_plot_path}")


if __name__ == "__main__":
    main()
