from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from fluid_nca import (
    Fluid,
    choose_device,
    encode_fluid_state,
    load_checkpoint,
    render_visible_state,
)


LETTER_WIDTH_IN = 8.5
LETTER_HEIGHT_IN = 11.0


@dataclass(frozen=True)
class CollisionScenario:
    key: str
    name: str
    inflow_steps: int
    jet_count: int
    jet_radius: float
    jet_speed: float
    padding: int
    angle_offset: float = 0.0


def scenario_configs() -> dict[str, CollisionScenario]:
    return {
        "a": CollisionScenario(
            key="a",
            name="Collision A",
            inflow_steps=12,
            jet_count=4,
            jet_radius=2.6,
            jet_speed=0.95,
            padding=6,
            angle_offset=0.00,
        ),
        "b": CollisionScenario(
            key="b",
            name="Collision B",
            inflow_steps=16,
            jet_count=5,
            jet_radius=2.4,
            jet_speed=1.05,
            padding=5,
            angle_offset=0.18,
        ),
        "c": CollisionScenario(
            key="c",
            name="Collision C",
            inflow_steps=18,
            jet_count=6,
            jet_radius=2.1,
            jet_speed=1.10,
            padding=7,
            angle_offset=0.33,
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render a full-page collision poster sheet from a 48x48 rollout."
    )
    parser.add_argument("--checkpoint", default="artifacts/fluid_nca_wide_3000/fluid_nca.pt")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--output-dir", default="artifacts/fluid_nca_wide_3000/collision_posters")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument(
        "--page-size",
        default="letter-portrait",
        choices=["letter-portrait", "letter-landscape"],
    )
    parser.add_argument(
        "--scenario",
        default="all",
        choices=["a", "b", "c", "all"],
        help="Which collision setup to render.",
    )
    parser.add_argument("--resolution", type=int, default=48)
    parser.add_argument(
        "--tile-size",
        type=int,
        default=420,
        help="Square tile size in output pixels. Right and bottom remainder strips are left black.",
    )
    parser.add_argument(
        "--rows",
        type=int,
        default=None,
        help="Optional full-tile row count. Tiles are uniformly shrunk if needed to fit.",
    )
    parser.add_argument(
        "--cols",
        type=int,
        default=None,
        help="Optional full-tile column count. Tiles are uniformly shrunk if needed to fit.",
    )
    parser.add_argument(
        "--frame-upscale",
        type=int,
        default=10,
        help="Internal render upscale before fitting each tile.",
    )
    parser.add_argument("--start-frame", type=int, default=1)
    parser.add_argument(
        "--end-frame",
        type=int,
        default=None,
        help="Optional inclusive last frame. If omitted, enough frames are rendered to fill the page.",
    )
    parser.add_argument(
        "--frame-step",
        type=int,
        default=1,
        help="Increment between displayed rollout frames.",
    )
    parser.add_argument(
        "--font-name",
        default="Arial.ttf",
        help="TrueType font used for frame numbers.",
    )
    parser.add_argument(
        "--font-scale",
        type=float,
        default=0.12,
        help="Font size as a fraction of tile size.",
    )
    parser.add_argument(
        "--label-padding-scale",
        type=float,
        default=0.04,
        help="Top-left padding for frame labels as a fraction of tile size.",
    )
    return parser.parse_args()


def page_pixels(page_size: str, dpi: int) -> tuple[int, int]:
    width = int(round(LETTER_WIDTH_IN * dpi))
    height = int(round(LETTER_HEIGHT_IN * dpi))
    if page_size == "letter-portrait":
        return width, height
    return height, width


def compute_layout(
    page_width: int,
    page_height: int,
    nominal_tile_size: int,
    rows_override: int | None,
    cols_override: int | None,
) -> tuple[int, int, int]:
    if nominal_tile_size <= 0:
        raise ValueError("--tile-size must be positive.")

    cols = cols_override if cols_override is not None else page_width // nominal_tile_size
    rows = rows_override if rows_override is not None else page_height // nominal_tile_size
    if cols <= 0 or rows <= 0:
        raise ValueError("Requested grid does not fit on the page.")

    fitted_tile_size = min(nominal_tile_size, page_width // cols, page_height // rows)
    if fitted_tile_size <= 0:
        raise ValueError("Requested grid is too dense for the page size.")
    return cols, rows, fitted_tile_size


def build_collision_fluid(shape: tuple[int, int], config: CollisionScenario) -> Fluid:
    fluid = Fluid(shape, "dye")
    center = np.floor_divide(shape, 2)
    radius = np.min(center) - config.padding
    angles = np.linspace(-np.pi, np.pi, config.jet_count, endpoint=False) + config.angle_offset
    points = tuple(np.array((np.cos(angle), np.sin(angle))) for angle in angles)
    normals = tuple(-point for point in points)
    points = tuple(radius * point + center for point in points)

    inflow_velocity = np.zeros_like(fluid.velocity)
    inflow_dye = np.zeros(fluid.shape)
    for point, normal in zip(points, normals):
        mask = np.linalg.norm(fluid.indices - point[:, None, None], axis=0) <= config.jet_radius
        inflow_velocity[:, mask] += normal[:, None] * config.jet_speed
        inflow_dye[mask] = 1.0

    for _ in range(config.inflow_steps):
        fluid.velocity += inflow_velocity
        fluid.dye += inflow_dye
        fluid.step()
    return fluid


def load_font(font_name: str, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    try:
        return ImageFont.truetype(font_name, size)
    except OSError:
        return ImageFont.load_default()


def frame_sequence(
    start_frame: int, end_frame: int | None, frame_step: int, slot_count: int
) -> list[int]:
    if frame_step <= 0:
        raise ValueError("--frame-step must be positive.")
    if slot_count <= 0:
        raise ValueError("Poster layout must contain at least one full tile.")
    if end_frame is None:
        return [start_frame + frame_step * index for index in range(slot_count)]
    if end_frame < start_frame:
        raise ValueError("--end-frame must be greater than or equal to --start-frame.")
    frames = list(range(start_frame, end_frame + 1, frame_step))
    if not frames:
        raise ValueError("Requested frame range is empty.")
    return frames


def render_rollout_frames(
    model,
    device: torch.device,
    nca_steps: int,
    velocity_scale: float,
    scenario: CollisionScenario,
    resolution: int,
    max_frame: int,
    frame_upscale: int,
) -> dict[int, Image.Image]:
    initial_fluid = build_collision_fluid((resolution, resolution), scenario)
    current_visible = encode_fluid_state(initial_fluid, velocity_scale)
    rendered = {
        0: render_visible_state(current_visible, velocity_scale, upscale=frame_upscale).convert("RGB")
    }
    for frame_index in range(1, max_frame + 1):
        input_tensor = torch.from_numpy(current_visible[None]).to(device)
        predicted = model(model.seed(input_tensor), steps=nca_steps, stochastic=False)
        current_visible = predicted[0, :3].detach().cpu().numpy()
        rendered[frame_index] = render_visible_state(
            current_visible, velocity_scale, upscale=frame_upscale
        ).convert("RGB")
    return rendered


def fit_tile(image: Image.Image, tile_size: int) -> Image.Image:
    if image.width == tile_size and image.height == tile_size:
        return image
    return image.resize((tile_size, tile_size), Image.Resampling.BILINEAR)


def choose_frame_number(slot_index: int, requested_frames: list[int]) -> int:
    if slot_index < len(requested_frames):
        return requested_frames[slot_index]
    return requested_frames[-1]


def draw_frame_number(
    image: Image.Image,
    frame_number: int,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    padding: int,
    stroke_width: int,
) -> None:
    draw = ImageDraw.Draw(image)
    draw.text(
        (padding, padding),
        str(frame_number),
        font=font,
        fill="white",
        stroke_width=stroke_width,
        stroke_fill="black",
    )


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
    nca_steps = int(train_args["nca_steps"])
    velocity_scale = float(train_args["velocity_scale"])

    page_width, page_height = page_pixels(args.page_size, args.dpi)
    cols, rows, fitted_tile_size = compute_layout(
        page_width,
        page_height,
        args.tile_size,
        args.rows,
        args.cols,
    )
    slot_count = cols * rows
    scenarios = scenario_configs()
    scenario_list = list(scenarios.values()) if args.scenario == "all" else [scenarios[args.scenario]]

    for scenario in scenario_list:
        requested_frames = frame_sequence(
            args.start_frame,
            args.end_frame,
            args.frame_step,
            slot_count=slot_count,
        )
        max_frame = requested_frames[-1]
        rendered_frames = render_rollout_frames(
            model=model,
            device=device,
            nca_steps=nca_steps,
            velocity_scale=velocity_scale,
            scenario=scenario,
            resolution=args.resolution,
            max_frame=max_frame,
            frame_upscale=args.frame_upscale,
        )

        canvas = Image.new("RGB", (page_width, page_height), "black")
        font_size = max(12, int(round(fitted_tile_size * args.font_scale)))
        label_padding = max(6, int(round(fitted_tile_size * args.label_padding_scale)))
        stroke_width = max(1, font_size // 14)
        font = load_font(args.font_name, font_size)
        x_offset = (page_width - cols * fitted_tile_size) // 2
        y_offset = (page_height - rows * fitted_tile_size) // 2

        for slot_index in range(slot_count):
            frame_number = choose_frame_number(slot_index, requested_frames)
            tile = fit_tile(rendered_frames[frame_number].copy(), fitted_tile_size)
            draw_frame_number(tile, frame_number, font, label_padding, stroke_width)
            x = x_offset + (slot_index % cols) * fitted_tile_size
            y = y_offset + (slot_index // cols) * fitted_tile_size
            canvas.paste(tile, (x, y))

        end_frame = requested_frames[-1]
        stem = (
            f"collision_{scenario.key}_poster_{args.page_size}_dpi{args.dpi}_"
            f"tile{args.tile_size}_grid{cols}x{rows}_fit{fitted_tile_size}_"
            f"frames{args.start_frame}-{end_frame}_step{args.frame_step}"
        )
        png_path = output_dir / f"{stem}.png"
        pdf_path = output_dir / f"{stem}.pdf"
        canvas.save(png_path, dpi=(args.dpi, args.dpi))
        canvas.save(pdf_path, resolution=args.dpi)

        print(f"Saved poster png to {png_path}")
        print(f"Saved poster pdf to {pdf_path}")
        print(
            f"{scenario.name}: layout {cols}x{rows} tiles, nominal_tile={args.tile_size}, "
            f"fit_tile={fitted_tile_size}, "
            f"page={page_width}x{page_height}, frames={args.start_frame}..{end_frame}"
        )


if __name__ == "__main__":
    main()
