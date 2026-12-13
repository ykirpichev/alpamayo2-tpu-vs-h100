"""Deterministic procedural 6-camera Autonomous Driving (AV) dataset for Alpamayo 2 Edge SFT.

Matches the exact 6-camera, 22-frame PhysicalAI-AV Edge driving profile from
NVlabs/alpamayo-recipes/recipes/alpamayo2edge_sft/configs/sft_base.yaml:
  - 4 side/rear cameras (IDs 0, 2, 3, 5): 3 frames at [-1.0, -0.1, 0.0]s,
    pixel bounds [81920, 98304] -> 224x416 (91 visual tokens / 364 patches per frame)
  - 2 front cameras (IDs 1, 6): 5 frames at [-2.0, -1.0, -0.5, -0.1, 0.0]s,
    pixel bounds [163840, 196608] -> 320x576 (180 visual tokens / 720 patches per frame)
  - Total: 22 frames, 2,892 visual tokens (11,568 raw patches) per sample (2.35x robotics)
  - Ego trajectory: 10 Hz history + 64 future steps (6.4 s) in current ego frame
  - Native nav_cot supervision: navigation instruction + Chain-of-Causation (CoC) reasoning +
    128 discrete future trajectory tokens + continuous (64, 2) unicycle action targets.

CPU-side static collation precomputes:
  - Fused discrete history/future trajectory tokens (`fuse_traj_tokens` in CPU FP32)
  - Continuous unicycle `(accel, curvature)` targets (`traj_to_action` in CPU FP32)
  - Left-padded fixed-length `input_ids`, `attention_mask`, `mm_token_type_ids`
  - Flat `image_token_indices` (avoids boolean masked_scatter on TPU)
  - 3D mRoPE `position_ids` (3, B, L)
  - Static right-tail CE labels/weights (`tail_labels`, `tail_loss_weights`, `tail_sup_mask`)
  - Static `anchor_columns` for detached-KV expert conditioning
"""

from __future__ import annotations

import contextlib
import io
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw

IGNORE_INDEX = -100
TIME_STEP_S = 0.1
TIME_STEP_US = 100_000
FUTURE_STEPS = 64
DEFAULT_HISTORY_STEPS = 20  # overridden from model_config.tokens_per_history_traj // 3 + 1
DEFAULT_FRAME_WIDTH = 640   # exact 16:9 (230,400 px > 196,608) -> identical smart_resize to 1920x1080
DEFAULT_FRAME_HEIGHT = 360
DEFAULT_SUP_TAIL = 256

CAMERA_NAMES_TO_INDICES: dict[str, int] = {
    "camera_cross_left_120fov": 0,
    "camera_front_wide_120fov": 1,
    "camera_cross_right_120fov": 2,
    "camera_rear_left_70fov": 3,
    "camera_rear_right_70fov": 5,
    "camera_front_tele_30fov": 6,
}

# Ordered by camera_id (matches PhysicalAIDataset sorted camera-major layout)
AV_CAMERA_SPECS: list[tuple[int, str, tuple[float, ...], tuple[int, int]]] = [
    (0, "camera_cross_left_120fov", (-1.0, -0.1, 0.0), (81920, 98304)),
    (1, "camera_front_wide_120fov", (-2.0, -1.0, -0.5, -0.1, 0.0), (163840, 196608)),
    (2, "camera_cross_right_120fov", (-1.0, -0.1, 0.0), (81920, 98304)),
    (3, "camera_rear_left_70fov", (-1.0, -0.1, 0.0), (81920, 98304)),
    (5, "camera_rear_right_70fov", (-1.0, -0.1, 0.0), (81920, 98304)),
    (6, "camera_front_tele_30fov", (-2.0, -1.0, -0.5, -0.1, 0.0), (163840, 196608)),
]

NUM_CAMERAS = len(AV_CAMERA_SPECS)
FRAMES_PER_SAMPLE = sum(len(offsets) for _, _, offsets, _ in AV_CAMERA_SPECS)  # 22

CAMERA_PIXEL_BOUNDS: dict[int, tuple[int, int]] = {
    cam_id: bounds for cam_id, _, _, bounds in AV_CAMERA_SPECS
}

# Native Alpamayo 2 Edge driving scenarios (nav_text, CoC reasoning, signal RGB, v0 m/s, accel m/s^2, curvature 1/m)
AV_SCENARIOS: list[tuple[str, str, tuple[int, int, int], float, float, float]] = [
    (
        "Go straight in 25m",
        "The traffic light ahead is green and the lane is clear, so maintain speed and continue straight.",
        (45, 200, 75),
        10.0,
        0.15,
        0.000,
    ),
    (
        "Turn left in 15m",
        "The left-turn signal is green and oncoming traffic is clear, so decelerate smoothly and turn left.",
        (45, 200, 75),
        8.5,
        -0.35,
        0.032,
    ),
    (
        "Turn right in 18m",
        "The right lane and crosswalk are clear, so slow down and execute a smooth right turn.",
        (45, 200, 75),
        8.0,
        -0.30,
        -0.034,
    ),
    (
        "Keep left in 40m",
        "The left lane is open with sufficient gap, so steer gently left to follow the planned route.",
        (235, 190, 40),
        12.5,
        0.10,
        0.012,
    ),
    (
        "Keep right in 35m",
        "Traffic to the right is clear, so merge gently right toward the upcoming exit ramp.",
        (235, 190, 40),
        11.5,
        -0.10,
        -0.014,
    ),
    (
        "Yield at intersection in 20m",
        "The signal ahead is amber and lead traffic is slowing, so decelerate smoothly while staying centered.",
        (225, 70, 50),
        9.5,
        -0.75,
        0.002,
    ),
]


def smart_resize_dimensions(
    height: int,
    width: int,
    factor: int = 32,
    min_pixels: int = 81920,
    max_pixels: int = 98304,
) -> tuple[int, int]:
    """Match transformers.models.qwen2_vl.image_processing_qwen2_vl.smart_resize."""
    try:
        from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize

        return smart_resize(height, width, factor=factor, min_pixels=min_pixels, max_pixels=max_pixels)
    except Exception:
        pass
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return int(h_bar), int(w_bar)


def expected_visual_tokens_per_sample(
    height: int = DEFAULT_FRAME_HEIGHT,
    width: int = DEFAULT_FRAME_WIDTH,
    patch_size: int = 16,
    merge_size: int = 2,
) -> tuple[int, int]:
    """Return (merged_visual_tokens, raw_patches) per 6-camera 22-frame sample."""
    factor = patch_size * merge_size
    total_tokens = 0
    total_patches = 0
    for _, _, offsets, (lo, hi) in AV_CAMERA_SPECS:
        rh, rw = smart_resize_dimensions(height, width, factor=factor, min_pixels=lo, max_pixels=hi)
        patches_per_frame = (rh // patch_size) * (rw // patch_size)
        tokens_per_frame = patches_per_frame // (merge_size * merge_size)
        total_patches += patches_per_frame * len(offsets)
        total_tokens += tokens_per_frame * len(offsets)
    return total_tokens, total_patches


def simulate_unicycle_trajectory(
    v0: float,
    accel: float,
    curvature: float,
    num_history_steps: int,
    num_future_steps: int = FUTURE_STEPS,
    dt: float = TIME_STEP_S,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Simulate smooth planar unicycle motion anchored at t0 = 0 in ego frame (+x fwd, +y left, +z up).

    Returns:
      ego_history_xyz: (1, num_history_steps, 3) float32
      ego_history_rot: (1, num_history_steps, 3, 3) float32
      ego_future_xyz:  (1, num_future_steps, 3) float32
      ego_future_rot:  (1, num_future_steps, 3, 3) float32
    """
    total = num_history_steps + num_future_steps
    idx0 = num_history_steps - 1
    x = np.zeros(total, dtype=np.float64)
    y = np.zeros(total, dtype=np.float64)
    yaw = np.zeros(total, dtype=np.float64)

    # Integrate forward from idx0
    v = v0
    for i in range(idx0, total - 1):
        t_rel = (i - idx0) * dt
        # Smooth curvature ramp after t0 so steering enters gradually
        k_t = curvature * min(1.0, max(0.0, t_rel / 1.5))
        v_next = max(1.8, v + accel * dt)
        v_mid = 0.5 * (v + v_next)
        dyaw = v_mid * k_t * dt
        yaw_mid = yaw[i] + 0.5 * dyaw
        x[i + 1] = x[i] + v_mid * math.cos(yaw_mid) * dt
        y[i + 1] = y[i] + v_mid * math.sin(yaw_mid) * dt
        yaw[i + 1] = yaw[i] + dyaw
        v = v_next

    # Integrate backward from idx0 for history (straight/gentle pre-maneuver approach)
    v = v0
    for i in range(idx0, 0, -1):
        v_prev = max(1.8, v - 0.25 * accel * dt)
        v_mid = 0.5 * (v + v_prev)
        dyaw = v_mid * (0.15 * curvature) * dt
        yaw_mid = yaw[i] - 0.5 * dyaw
        x[i - 1] = x[i] - v_mid * math.cos(yaw_mid) * dt
        y[i - 1] = y[i] - v_mid * math.sin(yaw_mid) * dt
        yaw[i - 1] = yaw[i] - dyaw
        v = v_prev

    xyz = np.stack([x, y, np.zeros_like(x)], axis=-1).astype(np.float32)
    c = np.cos(yaw)
    s = np.sin(yaw)
    rot = np.zeros((total, 3, 3), dtype=np.float32)
    rot[:, 0, 0] = c
    rot[:, 0, 1] = -s
    rot[:, 1, 0] = s
    rot[:, 1, 1] = c
    rot[:, 2, 2] = 1.0

    hist_xyz = xyz[:num_history_steps][None, ...]
    hist_rot = rot[:num_history_steps][None, ...]
    fut_xyz = xyz[num_history_steps:][None, ...]
    fut_rot = rot[num_history_steps:][None, ...]
    return hist_xyz, hist_rot, fut_xyz, fut_rot


def render_surround_camera_frame(
    camera_id: int,
    time_offset_s: float,
    signal_rgb: tuple[int, int, int],
    curvature: float,
    speed_mps: float,
    rng: np.random.Generator,
    width: int = DEFAULT_FRAME_WIDTH,
    height: int = DEFAULT_FRAME_HEIGHT,
) -> bytes:
    """Render a lightweight perspective road view tailored to one of the 6 surround cameras."""
    rw, rh = 320, 180
    # Camera-specific sky/road tint so each surround view has distinct visual statistics
    cam_tints = {
        0: (-10, 0, 8),   # cross_left
        1: (0, 4, 12),    # front_wide
        2: (8, -2, -6),   # cross_right
        3: (-8, -6, 6),   # rear_left
        5: (6, -8, -4),   # rear_right
        6: (4, 8, 16),    # front_tele
    }
    tr, tg, tb = cam_tints.get(camera_id, (0, 0, 0))
    noise = int(rng.integers(-6, 7))
    sky = (
        int(np.clip(145 + tr + noise, 0, 255)),
        int(np.clip(182 + tg + noise, 0, 255)),
        int(np.clip(222 + tb + noise, 0, 255)),
    )
    road = (
        int(np.clip(74 + noise, 0, 255)),
        int(np.clip(76 + noise, 0, 255)),
        int(np.clip(82 + noise, 0, 255)),
    )
    img = Image.new("RGB", (rw, rh), sky)
    draw = ImageDraw.Draw(img)

    horizon_y = int(rh * (0.46 if camera_id in (1, 6) else 0.50))
    # Zoom factor for front_tele vs wide/side/rear
    zoom = 2.0 if camera_id == 6 else 1.0
    # Horizontal vanishing shift reflects camera yaw + road curvature + time evolution
    cam_yaw_shift = {0: -0.28, 1: 0.0, 2: 0.28, 3: -0.18, 5: 0.18, 6: 0.0}.get(camera_id, 0.0)
    prog = (time_offset_s + 2.0) / 2.0  # 0.0 at -2.0s -> 1.0 at 0.0s
    vanish_x = int(rw * np.clip(0.5 + cam_yaw_shift - curvature * 5.0 * zoom * (0.4 + 0.6 * prog), 0.12, 0.88))

    # Ground / sidewalk & asphalt road trapezoid
    draw.rectangle([0, horizon_y, rw, rh], fill=(98, 108, 92))
    road_half_bottom = int(rw * (0.42 if camera_id in (1, 6) else 0.48))
    road_half_top = max(14, int(22 * zoom))
    draw.polygon(
        [
            (vanish_x - road_half_top, horizon_y),
            (vanish_x + road_half_top, horizon_y),
            (rw // 2 + road_half_bottom, rh),
            (rw // 2 - road_half_bottom, rh),
        ],
        fill=road,
    )

    # Moving lane dashes (phase shifts with speed * time_offset_s)
    dash_phase = (speed_mps * (time_offset_s + 2.5)) % 4.0
    for k in range(5):
        frac = ((k + dash_phase * 0.25) % 5.0) / 5.0
        y0 = horizon_y + int((rh - horizon_y) * (frac**1.6))
        y1 = min(rh - 1, y0 + max(4, int(18 * frac)))
        x_center = int(vanish_x + (rw // 2 - vanish_x) * frac)
        draw.line([(x_center, y0), (x_center, y1)], fill=(235, 225, 130), width=max(1, int(2 * frac)))

    # Front cameras show traffic signal + lead vehicle cue; side/rear show curb buildings & adjacent lane marker
    if camera_id in (1, 6):
        pole_x = int(vanish_x + 32 * zoom)
        box_w = int(12 * zoom)
        box_h = int(26 * zoom)
        box_y = max(6, horizon_y - int(48 * zoom))
        draw.rectangle([pole_x - box_w // 2, box_y, pole_x + box_w // 2, box_y + box_h], fill=(35, 35, 40))
        r = max(3, int(4 * zoom))
        draw.ellipse([pole_x - r, box_y + box_h // 2 - r, pole_x + r, box_y + box_h // 2 + r], fill=signal_rgb)
        # Lead car silhouette
        car_scale = (0.35 + 0.35 * prog) * (1.4 if camera_id == 6 else 1.0)
        cw = max(16, int(34 * car_scale))
        ch = max(10, int(20 * car_scale))
        cx = vanish_x - int(curvature * 120 * prog)
        cy = horizon_y + int(22 * car_scale)
        draw.rectangle([cx - cw // 2, cy - ch, cx + cw // 2, cy], fill=(60, 75, 105), outline=(25, 25, 30))
    else:
        # Side/rear urban buildings & crosswalk cues
        b_h = 34 + (camera_id * 7) % 24
        draw.rectangle([12, horizon_y - b_h, 96, horizon_y], fill=(135, 132, 128))
        draw.rectangle([rw - 104, horizon_y - b_h + 6, rw - 10, horizon_y], fill=(122, 128, 134))

    if (rw, rh) != (width, height):
        img = img.resize((width, height), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def generate_av_dataset(
    out_dir: str | Path,
    num_clips: int = 32,
    seed: int = 43,
    num_history_steps: int = DEFAULT_HISTORY_STEPS,
    num_future_steps: int = FUTURE_STEPS,
    width: int = DEFAULT_FRAME_WIDTH,
    height: int = DEFAULT_FRAME_HEIGHT,
) -> Path:
    """Generate a deterministic 6-camera 22-frame AV driving dataset on disk.

    Each clip stores:
      - 22 concatenated JPEG frames in camera-major chronological order
      - Exact ego history/future poses (xyz, rot) at 10 Hz
      - Navigation text + Chain-of-Causation (CoC) reasoning annotation
    """
    out = Path(out_dir)
    manifest_path = out / "manifest.json"
    if manifest_path.is_file():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            existing.get("num_clips") == num_clips
            and existing.get("num_history_steps") == num_history_steps
            and existing.get("num_future_steps") == num_future_steps
            and existing.get("frame_width") == width
            and existing.get("frame_height") == height
            and existing.get("seed") == seed
        ):
            return out

    (out / "frames").mkdir(parents=True, exist_ok=True)
    clips_meta: list[dict[str, Any]] = []
    hist_xyz_all: list[np.ndarray] = []
    hist_rot_all: list[np.ndarray] = []
    fut_xyz_all: list[np.ndarray] = []
    fut_rot_all: list[np.ndarray] = []
    spans_all: list[list[tuple[int, int]]] = []

    cam_ids_template: list[int] = []
    offsets_us_template: list[int] = []
    for cam_id, _, offsets, _ in AV_CAMERA_SPECS:
        for off in offsets:
            cam_ids_template.append(cam_id)
            offsets_us_template.append(int(round(off * 1_000_000)))

    for clip_idx in range(num_clips):
        rng = np.random.default_rng(seed * 100_000 + clip_idx)
        nav_text, cot_text, signal_rgb, base_v0, base_accel, base_curv = AV_SCENARIOS[
            clip_idx % len(AV_SCENARIOS)
        ]
        v0 = float(base_v0 + rng.uniform(-0.8, 0.8))
        accel = float(base_accel + rng.uniform(-0.10, 0.10))
        curv = float(base_curv + rng.uniform(-0.004, 0.004))
        t0_us = 5_000_000 + int(rng.integers(0, 60)) * 100_000
        clip_id = f"av6cam_{clip_idx:04d}"

        h_xyz, h_rot, f_xyz, f_rot = simulate_unicycle_trajectory(
            v0=v0,
            accel=accel,
            curvature=curv,
            num_history_steps=num_history_steps,
            num_future_steps=num_future_steps,
        )
        hist_xyz_all.append(h_xyz)
        hist_rot_all.append(h_rot)
        fut_xyz_all.append(f_xyz)
        fut_rot_all.append(f_rot)

        frames_path = out / "frames" / f"{clip_id}.jpegs"
        offset = 0
        clip_spans: list[tuple[int, int]] = []
        with open(frames_path, "wb") as f:
            for cam_id, _, offsets, _ in AV_CAMERA_SPECS:
                for off_s in offsets:
                    jpg = render_surround_camera_frame(
                        camera_id=cam_id,
                        time_offset_s=off_s,
                        signal_rgb=signal_rgb,
                        curvature=curv,
                        speed_mps=v0,
                        rng=rng,
                        width=width,
                        height=height,
                    )
                    f.write(jpg)
                    clip_spans.append((offset, offset + len(jpg)))
                    offset += len(jpg)
        spans_all.append(clip_spans)

        clips_meta.append(
            {
                "clip_id": clip_id,
                "t0_us": t0_us,
                "nav_text": nav_text,
                "cot": cot_text,
                "v0": round(v0, 4),
                "accel": round(accel, 4),
                "curvature": round(curv, 5),
            }
        )

    np.save(out / "ego_history_xyz.npy", np.stack(hist_xyz_all, axis=0))
    np.save(out / "ego_history_rot.npy", np.stack(hist_rot_all, axis=0))
    np.save(out / "ego_future_xyz.npy", np.stack(fut_xyz_all, axis=0))
    np.save(out / "ego_future_rot.npy", np.stack(fut_rot_all, axis=0))
    np.save(out / "frame_spans.npy", np.asarray(spans_all, dtype=np.int64))
    np.save(out / "camera_ids.npy", np.asarray(cam_ids_template, dtype=np.int64))
    np.save(out / "frame_offsets_us.npy", np.asarray(offsets_us_template, dtype=np.int64))

    with open(out / "clips.jsonl", "w", encoding="utf-8") as f:
        for entry in clips_meta:
            f.write(json.dumps(entry) + "\n")

    vis_tokens, vis_patches = expected_visual_tokens_per_sample(height=height, width=width)
    manifest = {
        "format": "alpamayo2edge_av6cam_sft_v1",
        "num_clips": len(clips_meta),
        "num_cameras": NUM_CAMERAS,
        "frames_per_sample": FRAMES_PER_SAMPLE,
        "expected_visual_tokens": vis_tokens,
        "expected_visual_patches": vis_patches,
        "num_history_steps": num_history_steps,
        "num_future_steps": num_future_steps,
        "frame_width": width,
        "frame_height": height,
        "seed": seed,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return out


class AV6CamSampleDataset(torch.utils.data.Dataset):
    """Loads prepared 6-camera, 22-frame procedural AV driving samples."""

    def __init__(self, folder: str | Path) -> None:
        self.folder = Path(folder)
        with open(self.folder / "clips.jsonl", encoding="utf-8") as f:
            self.clips = [json.loads(line) for line in f if line.strip()]
        self.ego_history_xyz = np.load(self.folder / "ego_history_xyz.npy", mmap_mode="r")
        self.ego_history_rot = np.load(self.folder / "ego_history_rot.npy", mmap_mode="r")
        self.ego_future_xyz = np.load(self.folder / "ego_future_xyz.npy", mmap_mode="r")
        self.ego_future_rot = np.load(self.folder / "ego_future_rot.npy", mmap_mode="r")
        self.frame_spans = np.load(self.folder / "frame_spans.npy", mmap_mode="r")
        self.camera_ids = np.load(self.folder / "camera_ids.npy")
        self.frame_offsets_us = np.load(self.folder / "frame_offsets_us.npy")

    def __len__(self) -> int:
        return len(self.clips)

    def __getitem__(self, index: int) -> dict[str, Any]:
        meta = self.clips[index]
        frames_path = self.folder / "frames" / f"{meta['clip_id']}.jpegs"
        spans = self.frame_spans[index]
        imgs: list[torch.Tensor] = []
        with open(frames_path, "rb") as f:
            for start, end in spans:
                f.seek(int(start))
                img = Image.open(io.BytesIO(f.read(int(end) - int(start)))).convert("RGB")
                arr = np.asarray(img, dtype=np.uint8)
                imgs.append(torch.from_numpy(arr.copy()).permute(2, 0, 1).unsqueeze(0))
        image_frames = torch.stack(imgs, dim=0)  # (22, 1, 3, H, W) uint8
        abs_ts = torch.as_tensor(int(meta["t0_us"]) + self.frame_offsets_us, dtype=torch.int64)
        return {
            "clip_id": meta["clip_id"],
            "image_frames": image_frames,
            "camera_indices": torch.as_tensor(self.camera_ids, dtype=torch.int64),
            "absolute_timestamps": abs_ts,
            "camera_pixel_bounds": CAMERA_PIXEL_BOUNDS,
            "nav_text": [meta["nav_text"]],
            "cot": meta["cot"],
            "ego_history_xyz": torch.as_tensor(np.array(self.ego_history_xyz[index]), dtype=torch.float32),
            "ego_history_rot": torch.as_tensor(np.array(self.ego_history_rot[index]), dtype=torch.float32),
            "ego_future_xyz": torch.as_tensor(np.array(self.ego_future_xyz[index]), dtype=torch.float32),
            "ego_future_rot": torch.as_tensor(np.array(self.ego_future_rot[index]), dtype=torch.float32),
        }


def build_av_conversation(
    sample: dict[str, Any],
    *,
    num_tokens_per_history_traj: int,
    num_tokens_per_future_traj: int,
    include_camera_ids: bool = True,
    frame_label: str = "relative_time",
    system_prompt: str | None = None,
    include_nav: bool = True,
    include_cot: bool = True,
) -> list[dict[str, Any]]:
    """Build native Alpamayo 2 Edge nav_cot conversation matching recipes/alpamayo2edge_sft/conversation.py."""
    from alpamayo2_edge.chat_template import (
        CAMERA_DISPLAY_NAMES,
        DEFAULT_SYSTEM_PROMPT,
        relative_time_labels,
    )

    def _text(val: str) -> dict[str, str]:
        return {"type": "text", "text": val}

    images = sample["image_frames"]
    cameras = sample["camera_indices"]
    timestamps = sample["absolute_timestamps"].reshape(-1)
    labels = relative_time_labels(timestamps) if frame_label == "relative_time" else None

    img_content: list[dict[str, Any]] = []
    prev_cam = None
    for idx, (image, cam) in enumerate(zip(images, cameras.tolist(), strict=True)):
        if cam != prev_cam:
            if include_camera_ids:
                img_content.append(_text(CAMERA_DISPLAY_NAMES[cam] + ": "))
        if labels is not None:
            img_content.append(_text(labels[idx]))
        img_content.append({"type": "image", "image": image, "camera_id": int(cam)})
        prev_cam = cam

    user_parts: list[list[dict[str, Any]]] = [
        img_content,
        [_text("<|traj_history_start|>" + "<|traj_history|>" * num_tokens_per_history_traj + "<|traj_history_end|>")],
    ]
    if include_nav:
        user_parts.append([_text("Navigation input is: " + sample["nav_text"][0])])

    if include_cot:
        task_str = (
            "Your task: output the chain-of-thought reasoning of the driving process, "
            "then output the future trajectory."
        )
    else:
        task_str = "Your task: output the future trajectory."
    user_parts.append([_text(task_str)])

    user_content: list[dict[str, Any]] = []
    for part in user_parts:
        if user_content:
            user_content.append(_text("\n"))
        user_content.extend(part)

    asst_chunks: list[str] = []
    if include_cot:
        asst_chunks.append(sample["cot"])
    asst_chunks.append(
        "<|traj_future_start|>" + "<|traj_future|>" * num_tokens_per_future_traj + "<|traj_future_end|>"
    )
    asst_text = "\n".join(asst_chunks)

    eff_system = DEFAULT_SYSTEM_PROMPT if system_prompt is None else str(system_prompt)
    return [
        {"role": "system", "content": [_text(eff_system)]},
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": [_text(asst_text)]},
    ]


def normalize_image_patches(patches: torch.Tensor, image_processor: Any) -> torch.Tensor:
    """Normalize uint8 Cosmos3-Edge image patches in FP32 (exact recipes/alpamayo2edge_sft math)."""
    channels = len(image_processor.image_mean)
    temporal = image_processor.temporal_patch_size
    patch_dim = image_processor.patch_size**2 * channels * temporal
    scale = 1.0 / image_processor.rescale_factor
    mean = patches.new_tensor(image_processor.image_mean, dtype=torch.float32) * scale
    std = patches.new_tensor(image_processor.image_std, dtype=torch.float32) * scale
    result = patches.float().reshape(-1, image_processor.patch_size**2, channels, temporal)
    result.sub_(mean.reshape(1, 1, channels, 1)).div_(std.reshape(1, 1, channels, 1))
    return result.reshape(-1, patch_dim)


def get_assistant_mask(tokens: torch.Tensor, tokenizer: Any) -> torch.Tensor:
    """Supervise complete ChatML assistant message through closing <|im_end|>."""
    header = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
    start_id = tokenizer.convert_tokens_to_ids("<|im_start|>")
    end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    starts = (tokens == start_id).nonzero(as_tuple=True)[0].tolist()
    ends = (tokens == end_id).nonzero(as_tuple=True)[0].tolist()
    mask = torch.zeros_like(tokens, dtype=torch.bool)
    for start, end in zip(starts, ends, strict=True):
        if tokens[start : start + len(header)].tolist() == header:
            mask[start + len(header) : end + 1] = True
    if not mask.any():
        raise ValueError("Assistant supervision mask is empty")
    return mask


def future_traj_loss_mask(
    labels: torch.Tensor,
    traj_ids: dict[str, int],
    future_vocab_size: int,
    eos_token_id: int | list[int] | None,
) -> torch.Tensor:
    """Select future trajectory tokens, their delimiters, and immediate closing EOS."""
    mask = (
        ((labels >= traj_ids["future_id0"]) & (labels < traj_ids["future_id0"] + future_vocab_size))
        | labels.eq(traj_ids["future_start"])
        | labels.eq(traj_ids["future_end"])
    )
    if eos_token_id is not None:
        eos_ids = [eos_token_id] if isinstance(eos_token_id, int) else list(eos_token_id)
        is_eos = torch.zeros_like(labels, dtype=torch.bool)
        for tid in eos_ids:
            is_eos |= labels.eq(tid)
        mask[:, 1:] |= labels[:, :-1].eq(traj_ids["future_end"]) & is_eos[:, 1:]
    return mask


def _replace_trajectory_tokens(
    input_ids: torch.Tensor, new_ids: torch.Tensor, placeholder_id: int
) -> torch.Tensor:
    mask = input_ids.eq(placeholder_id)
    counts = mask.sum(dim=1)
    expected = new_ids.shape[1]
    if ((counts != 0) & (counts != expected)).any():
        raise ValueError(f"Trajectory placeholder count mismatch: {counts.tolist()} vs {expected}")
    replacements = new_ids[counts != 0].to(device=input_ids.device, dtype=input_ids.dtype)
    return input_ids.masked_scatter(mask, replacements)


@contextlib.contextmanager
def _cpu_fp32_buffers(obj: Any):
    """Temporarily move any non-CPU tensor buffers on obj (and obj.action_space) to CPU FP32."""
    saved: list[tuple[Any, str, torch.Tensor]] = []
    targets = [obj]
    if hasattr(obj, "action_space"):
        targets.append(obj.action_space)
    for t in targets:
        if t is None:
            continue
        for attr in list(vars(t).keys()):
            val = getattr(t, attr, None)
            if isinstance(val, torch.Tensor) and val.device.type != "cpu":
                saved.append((t, attr, val))
                setattr(t, attr, val.detach().to("cpu", dtype=torch.float32 if val.is_floating_point() else val.dtype))
        if isinstance(t, torch.nn.Module):
            for name, buf in list(t._buffers.items()):
                if isinstance(buf, torch.Tensor) and buf.device.type != "cpu":
                    saved.append((t._buffers, name, buf))
                    t._buffers[name] = buf.detach().to(
                        "cpu", dtype=torch.float32 if buf.is_floating_point() else buf.dtype
                    )
    try:
        yield
    finally:
        for container, key, orig in saved:
            if isinstance(container, dict):
                container[key] = orig
            else:
                setattr(container, key, orig)


@torch.no_grad()
def fuse_traj_tokens_cpu(
    history_traj_tokenizer: Any,
    future_traj_tokenizer: Any,
    input_ids: torch.Tensor,
    traj_data: dict[str, torch.Tensor],
    traj_ids: dict[str, int],
) -> torch.Tensor:
    """Replace history and future trajectory placeholders on CPU in FP32."""
    bsz = input_ids.shape[0]
    hist_xyz = traj_data["ego_history_xyz"].cpu().flatten(0, 1).float()
    hist_rot = traj_data["ego_history_rot"].cpu().flatten(0, 1).float()
    fut_xyz = traj_data["ego_future_xyz"].cpu().flatten(0, 1).float()
    fut_rot = traj_data["ego_future_rot"].cpu().flatten(0, 1).float()

    out_ids = input_ids.clone()
    if bool(out_ids.eq(traj_ids["history_pad"]).any()):
        with _cpu_fp32_buffers(history_traj_tokenizer):
            hist_ids = history_traj_tokenizer.encode(
                hist_xyz=hist_xyz[:, :1],
                hist_rot=hist_rot[:, :1],
                fut_xyz=hist_xyz,
                fut_rot=hist_rot,
            )
        hist_ids = hist_ids.reshape(bsz, -1) + traj_ids["history_id0"]
        out_ids = _replace_trajectory_tokens(out_ids, hist_ids, traj_ids["history_pad"])

    if bool(out_ids.eq(traj_ids["future_pad"]).any()):
        with _cpu_fp32_buffers(future_traj_tokenizer):
            fut_ids = future_traj_tokenizer.encode(
                hist_xyz=hist_xyz,
                hist_rot=hist_rot,
                fut_xyz=fut_xyz,
                fut_rot=fut_rot,
            )
        fut_ids = fut_ids.reshape(bsz, -1) + traj_ids["future_id0"]
        out_ids = _replace_trajectory_tokens(out_ids, fut_ids, traj_ids["future_pad"])

    return out_ids


def _resize_chw_uint8_bicubic(frame_chw: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Resize a (3, H, W) CPU uint8 tensor with PIL bicubic (zero torchvision dependency)."""
    hwc = frame_chw.permute(1, 2, 0).contiguous().numpy()
    pil = Image.fromarray(hwc, mode="RGB").resize((width, height), Image.Resampling.BICUBIC)
    out = np.asarray(pil, dtype=np.uint8)
    return torch.from_numpy(out.copy()).permute(2, 0, 1).contiguous()


@dataclass
class FixedShapeAVCollator:
    """Collate 6-camera AV samples with CPU-side trajectory fusion, action fitting, and static padding."""

    model_dir: str
    model: Any
    pad_to_len: int | None = 3584
    precompute_static_indices: bool = True
    sup_tail: int = DEFAULT_SUP_TAIL
    include_nav: bool = True
    include_cot: bool = True
    traj_token_weight: float = 1.0
    text_token_weight: float = 0.2

    def __post_init__(self) -> None:
        from alpamayo2_edge.config import build_alpamayo2_edge_tokenizer
        from alpamayo2_edge.helper import get_processor

        cfg = self.model.config
        self.model_config = cfg
        tokenizer = build_alpamayo2_edge_tokenizer(
            self.model_dir,
            cfg.history_vocab_size,
            cfg.future_vocab_size,
        )
        tokenizer.padding_side = "left"
        self.tokenizer = tokenizer
        self.processor = get_processor(tokenizer, cfg)
        self.processor.image_processor.size["shortest_edge"] = cfg.min_pixels
        self.processor.image_processor.size["longest_edge"] = cfg.max_pixels
        self.image_token_id = cfg.vlm_config.image_token_id
        self.eos_token_id = cfg.vlm_config.text_config.eos_token_id

        # Keep CPU copies of action_space/tokenizers for safe FP32 CPU Cholesky
        self._action_dims = self.model.expert.action_space.get_action_space_dims()

    def _preprocess_one(self, sample: dict[str, Any]) -> dict[str, torch.Tensor]:
        cfg = self.model_config
        messages = build_av_conversation(
            sample,
            num_tokens_per_history_traj=cfg.tokens_per_history_traj,
            num_tokens_per_future_traj=cfg.tokens_per_future_traj,
            include_camera_ids=getattr(cfg, "include_camera_ids", True),
            frame_label=getattr(cfg, "frame_label", "relative_time"),
            system_prompt=getattr(cfg, "system_prompt", None),
            include_nav=self.include_nav,
            include_cot=self.include_cot,
        )
        text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False,
            add_vision_id=False,
            continue_final_message=False,
            enable_thinking=False,
        )
        image_entries = [
            entry
            for msg in messages
            for entry in msg["content"]
            if entry.get("type") == "image"
        ]
        img_proc = self.processor.image_processor
        factor = img_proc.patch_size * img_proc.merge_size
        default_bounds = (img_proc.size["shortest_edge"], img_proc.size["longest_edge"])
        bounds = sample.get("camera_pixel_bounds", CAMERA_PIXEL_BOUNDS)

        resized_images: list[torch.Tensor] = []
        for entry in image_entries:
            frame = entry["image"]
            if frame.ndim == 4:
                frame = frame[0]
            lo, hi = bounds.get(entry.get("camera_id"), default_bounds)
            rh, rw = smart_resize_dimensions(
                int(frame.shape[-2]), int(frame.shape[-1]), factor=factor, min_pixels=lo, max_pixels=hi
            )
            resized_images.append(_resize_chw_uint8_bicubic(frame, rh, rw))

        tok = dict(
            self.processor(
                text=text,
                images=resized_images,
                padding=False,
                return_tensors="pt",
                return_mm_token_type_ids=True,
                do_resize=False,
                do_rescale=False,
                do_normalize=False,
            )
        )
        tok["pixel_values"] = normalize_image_patches(tok["pixel_values"], img_proc)
        return tok

    def _compute_target_actions_cpu(self, traj_data: dict[str, torch.Tensor]) -> torch.Tensor:
        """Compute continuous (B, 64, 2) unicycle action targets in FP32 on CPU."""
        action_space = self.model.expert.action_space
        # Temporarily evaluate on CPU tensors; action_space buffers may live on device,
        # so copy scalar normalization constants to CPU without mutating model state.
        h_xyz = traj_data["ego_history_xyz"].cpu().float()
        h_rot = traj_data["ego_history_rot"].cpu().float()
        f_xyz = traj_data["ego_future_xyz"].cpu().float()
        f_rot = traj_data["ego_future_rot"].cpu().float()

        saved_bufs: dict[str, torch.Tensor] = {}
        for name in ("accel_mean", "accel_std", "curvature_mean", "curvature_std"):
            buf = getattr(action_space, name, None)
            if isinstance(buf, torch.Tensor) and buf.device.type != "cpu":
                saved_bufs[name] = buf
                setattr(action_space, name, buf.detach().to("cpu", dtype=torch.float32))
        try:
            with torch.no_grad():
                action = action_space.traj_to_action(
                    traj_history_xyz=h_xyz,
                    traj_history_rot=h_rot,
                    traj_future_xyz=f_xyz,
                    traj_future_rot=f_rot,
                )
        finally:
            for name, orig in saved_bufs.items():
                setattr(action_space, name, orig)
        return action.reshape(-1, *self._action_dims).float().cpu()

    def __call__(self, samples: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        tok_list = [self._preprocess_one(s) for s in samples]
        text_inputs = [
            {"input_ids": t.pop("input_ids")[0], "attention_mask": t.pop("attention_mask")[0]}
            for t in tok_list
        ]
        longest = max(ti["input_ids"].shape[0] for ti in text_inputs)
        if self.pad_to_len is not None:
            if longest > self.pad_to_len:
                raise ValueError(f"AV sequence length {longest} exceeds pad_to_len={self.pad_to_len}")
            pad_kwargs: dict[str, Any] = {"padding": "max_length", "max_length": self.pad_to_len}
        else:
            pad_kwargs = {"padding": True}

        batch = dict(self.tokenizer.pad(text_inputs, return_tensors="pt", **pad_kwargs))
        padded_len = int(batch["input_ids"].shape[1])

        mm_list = [t.pop("mm_token_type_ids") for t in tok_list]
        batch["mm_token_type_ids"] = torch.stack(
            [torch.nn.functional.pad(m[0], (padded_len - m.shape[1], 0), value=0) for m in mm_list]
        )
        for key in list(tok_list[0].keys()):
            batch[key] = torch.cat([t[key] for t in tok_list], dim=0)

        traj_data = {
            "ego_history_xyz": torch.stack([s["ego_history_xyz"] for s in samples]),
            "ego_history_rot": torch.stack([s["ego_history_rot"] for s in samples]),
            "ego_future_xyz": torch.stack([s["ego_future_xyz"] for s in samples]),
            "ego_future_rot": torch.stack([s["ego_future_rot"] for s in samples]),
        }

        # Fuse discrete history/future trajectory tokens on CPU in FP32
        batch["input_ids"] = fuse_traj_tokens_cpu(
            self.model.history_traj_tokenizer,
            self.model.future_traj_tokenizer,
            batch["input_ids"],
            traj_data,
            self.model_config.traj_ids,
        )
        # Precompute continuous unicycle (64, 2) targets on CPU in FP32
        batch["target_actions"] = self._compute_target_actions_cpu(traj_data)
        batch["ego_history_xyz"] = traj_data["ego_history_xyz"]
        batch["ego_history_rot"] = traj_data["ego_history_rot"]
        batch["ego_future_xyz"] = traj_data["ego_future_xyz"]
        batch["ego_future_rot"] = traj_data["ego_future_rot"]

        # Full assistant supervision mask
        labels_mask = torch.stack(
            [get_assistant_mask(row, self.tokenizer) for row in batch["input_ids"]]
        )
        batch["labels_mask"] = labels_mask

        # Anchor column for <|traj_future_start|>
        future_start_id = self.model_config.traj_ids["future_start"]
        anchors = batch["input_ids"].eq(future_start_id) & batch["attention_mask"].bool()
        if not bool(anchors.sum(dim=1).eq(1).all()):
            raise ValueError("Every AV sample must have exactly one <|traj_future_start|> token")
        batch["anchor_columns"] = anchors.long().argmax(dim=1)

        if self.precompute_static_indices:
            img_mask = (batch["input_ids"] == self.image_token_id).reshape(-1)
            batch["image_token_indices"] = torch.nonzero(img_mask, as_tuple=False).squeeze(-1).to(torch.int64)

            position_ids, _ = self.model.vlm.model.get_rope_index(
                input_ids=batch["input_ids"],
                mm_token_type_ids=batch["mm_token_type_ids"],
                image_grid_thw=batch["image_grid_thw"],
                attention_mask=batch["attention_mask"].bool(),
            )
            if position_ids.ndim == 2:
                position_ids = position_ids.unsqueeze(0).expand(3, -1, -1).contiguous()
            batch["position_ids"] = position_ids

            # Build static right-tail supervision tensors for zero-boolean-indexing CE loss
            sup_tail = min(self.sup_tail, padded_len - 1)
            labels_full = torch.where(labels_mask, batch["input_ids"], IGNORE_INDEX)
            # Verify all supervised tokens fall inside the static right tail [L - sup_tail, L)
            if bool(labels_full[:, : padded_len - sup_tail].ne(IGNORE_INDEX).any()):
                raise ValueError(
                    f"Supervised assistant tokens extend before static sup_tail={sup_tail}; increase --sup-tail"
                )
            traj_mask_full = future_traj_loss_mask(
                labels_full,
                self.model_config.traj_ids,
                self.model_config.future_vocab_size,
                self.eos_token_id,
            )
            tail_labels = labels_full[:, -sup_tail:].contiguous()
            tail_sup = tail_labels.ne(IGNORE_INDEX)
            tail_traj = traj_mask_full[:, -sup_tail:] & tail_sup
            tail_weights = torch.where(
                tail_sup,
                torch.where(tail_traj, self.traj_token_weight, self.text_token_weight),
                0.0,
            ).float()
            batch["tail_labels"] = tail_labels
            batch["tail_loss_weights"] = tail_weights
            batch["tail_sup_mask"] = tail_sup.float()
            batch["tail_traj_mask"] = tail_traj.float()

        return batch
