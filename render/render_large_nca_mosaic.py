from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from fluid_nca import (
    Fluid,
    add_dye_blob,
    add_vortex_blob,
    build_blob_collision_free_decay_fluid,
    build_collision_free_decay_fluid,
    build_randomized_free_decay_fluid,
    build_shear_free_decay_fluid,
    build_vortex_pair_free_decay_fluid,
    choose_device,
    encode_fluid_state,
    load_checkpoint,
    render_visible_state,
    save_growth_video,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render a large tiled NCA rollout from many different free-decay seed states."
    )
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument(
        "--checkpoint",
        default="artifacts/fluid_nca_free_decay_random_local_w128_d3_5000/fluid_nca.pt",
    )
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--grid-size", type=int, default=1024)
    parser.add_argument("--rows", type=int, default=7)
    parser.add_argument("--cols", type=int, default=7)
    parser.add_argument("--tile-size", type=int, default=128)
    parser.add_argument("--gap", type=int, default=16)
    parser.add_argument("--border", type=int, default=16)
    parser.add_argument("--feather", type=int, default=12)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument(
        "--microsteps-per-frame",
        type=int,
        default=1,
        help="How many NCA microsteps to apply between saved frames.",
    )
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--preview-upscale", type=int, default=1)
    parser.add_argument("--preview-panel-size", type=int, default=256)
    parser.add_argument("--save-gif", action="store_true")
    return parser.parse_args()


def make_annulus_satellite_fluid(shape: tuple[int, int], rng: np.random.Generator) -> Fluid:
    fluid = Fluid(shape, "dye")
    center = np.array(shape, dtype=np.float32) / 2.0
    center += rng.uniform(-0.08, 0.08, size=2).astype(np.float32) * min(shape)
    radius = float(rng.uniform(min(shape) * 0.16, min(shape) * 0.24))
    ring_sigma = float(rng.uniform(min(shape) * 0.035, min(shape) * 0.06))
    yy, xx = np.indices(shape).astype(np.float32)
    dy = yy - center[0]
    dx = xx - center[1]
    radial = np.sqrt(dx * dx + dy * dy)
    annulus = np.exp(-((radial - radius) ** 2) / (2.0 * ring_sigma * ring_sigma)).astype(np.float32)
    tangent = np.stack((-dx / (radial + 1e-4), dy / (radial + 1e-4))).astype(np.float32)
    strength = float(rng.uniform(0.35, 0.7))
    fluid.velocity += strength * tangent * annulus[None]
    fluid.dye += annulus

    satellite_count = int(rng.integers(3, 6))
    for index in range(satellite_count):
        angle = float(index / satellite_count * 2.0 * np.pi + rng.uniform(-0.35, 0.35))
        distance = float(rng.uniform(radius * 0.45, radius * 1.35))
        satellite = center + distance * np.array((np.sin(angle), np.cos(angle)), dtype=np.float32)
        sigma = float(rng.uniform(min(shape) * 0.035, min(shape) * 0.07))
        add_vortex_blob(
            fluid.velocity,
            satellite,
            sigma=sigma,
            strength=float(rng.uniform(0.25, 0.75)),
            clockwise=bool(rng.integers(0, 2)),
        )
        add_dye_blob(
            fluid.dye,
            satellite,
            sigma=sigma * float(rng.uniform(0.7, 1.1)),
            amplitude=float(rng.uniform(0.3, 0.85)),
        )
    return fluid


def make_quad_vortex_fluid(shape: tuple[int, int], rng: np.random.Generator) -> Fluid:
    fluid = Fluid(shape, "dye")
    center = np.array(shape, dtype=np.float32) / 2.0
    span = float(rng.uniform(min(shape) * 0.16, min(shape) * 0.24))
    sigma = float(rng.uniform(min(shape) * 0.06, min(shape) * 0.095))
    offsets = [
        np.array((-span, -span), dtype=np.float32),
        np.array((-span, span), dtype=np.float32),
        np.array((span, -span), dtype=np.float32),
        np.array((span, span), dtype=np.float32),
    ]
    for index, offset in enumerate(offsets):
        add_vortex_blob(
            fluid.velocity,
            center + offset,
            sigma=sigma,
            strength=float(rng.uniform(0.45, 0.9)),
            clockwise=bool(index % 2),
        )
        add_dye_blob(
            fluid.dye,
            center + 0.82 * offset,
            sigma=sigma * 0.56,
            amplitude=float(rng.uniform(0.45, 1.0)),
        )
    fluid.velocity[0] += float(rng.uniform(-0.18, 0.18))
    fluid.velocity[1] += float(rng.uniform(-0.18, 0.18))
    return fluid


def make_jet_pinwheel_fluid(shape: tuple[int, int], rng: np.random.Generator) -> Fluid:
    fluid = Fluid(shape, "dye")
    center = np.array(shape, dtype=np.float32) / 2.0
    center += rng.uniform(-0.06, 0.06, size=2).astype(np.float32) * min(shape)
    arm_count = int(rng.integers(4, 7))
    arm_radius = float(rng.uniform(min(shape) * 0.18, min(shape) * 0.28))
    sigma = float(rng.uniform(min(shape) * 0.03, min(shape) * 0.055))
    speed = float(rng.uniform(0.45, 0.9))
    twist = float(rng.uniform(0.35, 0.95))
    for arm_index in range(arm_count):
        angle = float(2.0 * np.pi * arm_index / arm_count + rng.uniform(-0.2, 0.2))
        radial = np.array((np.sin(angle), np.cos(angle)), dtype=np.float32)
        tangent = np.array((-radial[1], radial[0]), dtype=np.float32)
        location = center + arm_radius * radial
        direction = -radial + twist * tangent
        direction /= max(np.linalg.norm(direction), 1e-6)
        yy, xx = np.indices(shape).astype(np.float32)
        dy = yy - location[0]
        dx = xx - location[1]
        mask = np.exp(-(dx * dx + dy * dy) / (2.0 * sigma * sigma)).astype(np.float32)
        fluid.velocity[0] += speed * direction[0] * mask
        fluid.velocity[1] += speed * direction[1] * mask
        fluid.dye += float(rng.uniform(0.55, 1.0)) * mask
    add_dye_blob(fluid.dye, center, sigma=min(shape) * 0.08, amplitude=float(rng.uniform(0.2, 0.5)))
    return fluid


def tile_generators() -> list[tuple[str, callable]]:
    return [
        ("collision_ring", build_collision_free_decay_fluid),
        ("blob_collision", build_blob_collision_free_decay_fluid),
        ("vortex_pair", build_vortex_pair_free_decay_fluid),
        ("shear_layer", build_shear_free_decay_fluid),
        ("spectral_random", build_randomized_free_decay_fluid),
        ("annulus_satellites", make_annulus_satellite_fluid),
        ("jet_pinwheel", make_jet_pinwheel_fluid),
        ("quad_vortex", make_quad_vortex_fluid),
    ]


def edge_fade_mask(size: int, feather: int) -> np.ndarray:
    if feather <= 0:
        return np.ones((size, size), dtype=np.float32)
    ramp = np.ones(size, dtype=np.float32)
    feather = min(feather, size // 2)
    if feather <= 0:
        return np.ones((size, size), dtype=np.float32)
    phase = np.linspace(0.0, np.pi / 2.0, feather, endpoint=False, dtype=np.float32)
    edge = np.sin(phase).astype(np.float32)
    ramp[:feather] = edge
    ramp[-feather:] = edge[::-1]
    mask = ramp[:, None] * ramp[None, :]
    return mask.astype(np.float32)


def mosaic_layout(
    rows: int,
    cols: int,
    tile_size: int,
    gap: int,
    border: int,
) -> list[tuple[int, int]]:
    positions = []
    for row in range(rows):
        for col in range(cols):
            y = border + row * (tile_size + gap)
            x = border + col * (tile_size + gap)
            positions.append((y, x))
    return positions


def validate_canvas(args: argparse.Namespace) -> None:
    height = 2 * args.border + args.rows * args.tile_size + (args.rows - 1) * args.gap
    width = 2 * args.border + args.cols * args.tile_size + (args.cols - 1) * args.gap
    if height != args.grid_size or width != args.grid_size:
        raise ValueError(
            f"Layout produces {height}x{width}, expected {args.grid_size}x{args.grid_size}."
        )


def build_large_visible_seed(
    canvas_size: int,
    rows: int,
    cols: int,
    tile_size: int,
    gap: int,
    border: int,
    feather: int,
    velocity_scale: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, list[dict[str, object]]]:
    visible = np.zeros((3, canvas_size, canvas_size), dtype=np.float32)
    mask = edge_fade_mask(tile_size, feather)
    placements = []
    generators = tile_generators()

    family_entries = [family for family in generators for _ in range((rows * cols) // len(generators))]
    while len(family_entries) < rows * cols:
        family_entries.append(generators[len(family_entries) % len(generators)])
    rng.shuffle(family_entries)

    for tile_index, ((y, x), (family_name, builder)) in enumerate(
        zip(mosaic_layout(rows, cols, tile_size, gap, border), family_entries)
    ):
        tile_rng = np.random.default_rng(int(rng.integers(0, 2**31 - 1)))
        fluid = builder((tile_size, tile_size), tile_rng)
        tile_visible = encode_fluid_state(fluid, velocity_scale)
        visible[:, y : y + tile_size, x : x + tile_size] = tile_visible * mask[None]
        placements.append(
            {
                "index": tile_index,
                "row": tile_index // cols,
                "col": tile_index % cols,
                "family": family_name,
                "y": y,
                "x": x,
            }
        )
    return visible, placements


def frame_with_label(
    visible: np.ndarray,
    velocity_scale: float,
    step: int,
    microsteps_per_frame: int,
    total_steps: int,
    preview_upscale: int,
) -> Image.Image:
    image = render_visible_state(visible, velocity_scale, upscale=preview_upscale)
    canvas = Image.new("RGB", (image.width, image.height + 28), "white")
    canvas.paste(image, (0, 28))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (8, 7),
        f"Local+wide NCA | 1024x1024 mosaic | frame {step}/{total_steps} | {microsteps_per_frame} microstep(s) per frame",
        fill="black",
    )
    return canvas


def preview_strip(
    rollout: list[np.ndarray],
    velocity_scale: float,
    selected_steps: list[int],
    preview_panel_size: int,
) -> Image.Image:
    panels = []
    for step in selected_steps:
        panel = render_visible_state(rollout[step], velocity_scale, upscale=1)
        if preview_panel_size > 0 and panel.width != preview_panel_size:
            panel = panel.resize((preview_panel_size, preview_panel_size), Image.Resampling.BILINEAR)
        labeled = Image.new("RGB", (panel.width, panel.height + 24), "white")
        labeled.paste(panel, (0, 24))
        draw = ImageDraw.Draw(labeled)
        draw.text((8, 6), f"step {step}", fill="black")
        panels.append(labeled)

    width = sum(panel.width for panel in panels)
    height = max(panel.height for panel in panels)
    canvas = Image.new("RGB", (width, height), "white")
    x = 0
    for panel in panels:
        canvas.paste(panel, (x, 0))
        x += panel.width
    return canvas


@torch.no_grad()
def render_mosaic_rollout(
    checkpoint_path: Path,
    output_dir: Path,
    device: torch.device,
    grid_size: int,
    rows: int,
    cols: int,
    tile_size: int,
    gap: int,
    border: int,
    feather: int,
    steps: int,
    microsteps_per_frame: int,
    fps: int,
    seed: int,
    preview_upscale: int,
    preview_panel_size: int,
    save_gif: bool,
) -> dict[str, object]:
    model, checkpoint = load_checkpoint(checkpoint_path, device=device)
    model.eval()
    velocity_scale = float(checkpoint["train_args"]["velocity_scale"])
    checkpoint_nca_steps = int(checkpoint["train_args"]["nca_steps"])
    rng = np.random.default_rng(seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    initial_visible, placements = build_large_visible_seed(
        canvas_size=grid_size,
        rows=rows,
        cols=cols,
        tile_size=tile_size,
        gap=gap,
        border=border,
        feather=feather,
        velocity_scale=velocity_scale,
        rng=rng,
    )

    frames = [
        frame_with_label(
            initial_visible,
            velocity_scale,
            0,
            microsteps_per_frame,
            steps,
            preview_upscale,
        )
    ]
    rollout = [initial_visible]
    state = model.seed(torch.from_numpy(initial_visible[None]).to(device))
    for step in range(1, steps + 1):
        state = model(state, steps=microsteps_per_frame, stochastic=False)
        visible = state[0, :3].detach().cpu().numpy()
        rollout.append(visible)
        frames.append(
            frame_with_label(
                visible,
                velocity_scale,
                step,
                microsteps_per_frame,
                steps,
                preview_upscale,
            )
        )
        if step == 1 or step == steps or step % 4 == 0:
            print(f"Rendered frame {step}/{steps}", flush=True)

    selected_steps = sorted({0, min(8, steps), min(16, steps), min(32, steps), min(48, steps), steps})
    preview = preview_strip(rollout, velocity_scale, selected_steps, preview_panel_size)

    mp4_path = output_dir / "local_wide_mosaic_1024.mp4"
    preview_path = output_dir / "local_wide_mosaic_1024_preview.png"
    summary_path = output_dir / "local_wide_mosaic_1024_summary.json"

    preview.save(preview_path)
    saved_mp4 = save_growth_video(frames, mp4_path, fps=fps)
    gif_path = output_dir / "local_wide_mosaic_1024.gif"
    if save_gif:
        frames[0].save(
            gif_path,
            save_all=True,
            append_images=frames[1:],
            duration=int(1000 / max(fps, 1)),
            loop=0,
        )

    family_counts: dict[str, int] = {}
    for placement in placements:
        family = str(placement["family"])
        family_counts[family] = family_counts.get(family, 0) + 1

    summary = {
        "checkpoint": str(checkpoint_path),
        "device": str(device),
        "grid_size": grid_size,
        "rows": rows,
        "cols": cols,
        "tile_size": tile_size,
        "gap": gap,
        "border": border,
        "feather": feather,
        "steps": steps,
        "fps": fps,
        "seed": seed,
        "checkpoint_nca_steps": checkpoint_nca_steps,
        "microsteps_per_frame": microsteps_per_frame,
        "mp4": str(mp4_path) if saved_mp4 else "",
        "gif": str(gif_path) if save_gif else "",
        "preview": str(preview_path),
        "family_counts": family_counts,
        "placements": placements,
    }
    summary_path.write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    args = parse_args()
    validate_canvas(args)

    checkpoint_path = Path(args.checkpoint)
    output_dir = Path(args.output_dir) if args.output_dir else checkpoint_path.parent / "large_mosaic"
    device, device_description = choose_device(args.device)
    print(f"Using device: {device} ({device_description})")

    summary = render_mosaic_rollout(
        checkpoint_path=checkpoint_path,
        output_dir=output_dir,
        device=device,
        grid_size=args.grid_size,
        rows=args.rows,
        cols=args.cols,
        tile_size=args.tile_size,
        gap=args.gap,
        border=args.border,
        feather=args.feather,
        steps=args.steps,
        microsteps_per_frame=args.microsteps_per_frame,
        fps=args.fps,
        seed=args.seed,
        preview_upscale=args.preview_upscale,
        preview_panel_size=args.preview_panel_size,
        save_gif=args.save_gif,
    )
    print(f"Saved mosaic render to {output_dir}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
