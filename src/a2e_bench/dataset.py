"""Deterministic procedural indoor navigation dataset in Alpamayo 2 Edge prepared format.

Generates 1280x720 RGB frames matching the Unitree G1 head camera resolution (so
Alpamayo2EdgeRoboticsProcessor produces the exact same visual token count as real G1
indoor episodes), paired with physically consistent planar navigation trajectories and
8-step body-frame waypoint labels [forward_m, left_m, yaw_rad].

Supports both:
- Standard variable-history episodes (matching NVlabs/alpamayo-recipes PreparedEpisodes)
- Fixed-shape collator with left-padding and precomputed static image scatter indices
  for zero-recompilation execution on Cloud TPU v6e (TorchTPU / XLA).
"""

from __future__ import annotations

import io
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw

WAYPOINTS = 8
HISTORY_FRAMES = 8
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720

# Distinct indoor navigation scenarios with matching visual beacon colors and motions.
SCENARIOS = [
    ("Walk straight ahead toward the red doorway and stop.", (210, 55, 55), 0.00),
    ("Turn gently left toward the blue pillar and stop.", (50, 110, 215), 0.065),
    ("Turn gently right toward the green table and stop.", (55, 175, 85), -0.065),
    ("Curve left past the yellow sofa toward the corner and stop.", (220, 185, 45), 0.095),
    ("Curve right past the purple cabinet toward the hall and stop.", (155, 75, 195), -0.095),
    ("Move forward along the corridor toward the orange sign and stop.", (225, 125, 40), 0.015),
]


def waypoints_from_planar(
    x: np.ndarray, y: np.ndarray, yaw: np.ndarray, row: int, horizon: int = WAYPOINTS
) -> np.ndarray:
    """Compute (horizon, 3) body-frame waypoints [forward_m, left_m, yaw_rad] from planar poses.

    Matches a2e_robotics_rendering.labels.waypoints_from_poses:
    - Last row is the stop pose (all zeros).
    - Future poses past the end repeat the last pose.
    - Frame at `row`: +x forward, +y left, yaw counter-clockwise in [-pi, pi).
    """
    n = len(x)
    if row >= n - 1:
        return np.zeros((horizon, 3), dtype=np.float32)
    x0, y0, yaw0 = float(x[row]), float(y[row]), float(yaw[row])
    c, s = math.cos(yaw0), math.sin(yaw0)
    out = np.zeros((horizon, 3), dtype=np.float32)
    for k in range(1, horizon + 1):
        idx = min(row + k, n - 1)
        dx = float(x[idx]) - x0
        dy = float(y[idx]) - y0
        fwd = c * dx + s * dy
        left = -s * dx + c * dy
        dyaw = ((float(yaw[idx]) - yaw0 + math.pi) % (2.0 * math.pi)) - math.pi
        out[k - 1] = (fwd, left, dyaw)
    return out


def render_corridor_frame(
    beacon_rgb: tuple[int, int, int],
    progress: float,
    turn_rate: float,
    rng: np.random.Generator,
    width: int = FRAME_WIDTH,
    height: int = FRAME_HEIGHT,
) -> bytes:
    """Render a lightweight perspective hallway frame with a moving target beacon as JPEG bytes."""
    # Render at 320x180 and upsample to 1280x720 so dataset generation takes <1s on CPU
    # while preserving exact 16:9 aspect ratio and realistic visual content.
    rw, rh = 320, 180
    img = Image.new("RGB", (rw, rh), (185, 192, 200))
    draw = ImageDraw.Draw(img)

    # Floor & ceiling perspective trapezoids
    horizon_y = int(rh * 0.48)
    vanish_x = int(rw * (0.5 - np.clip(turn_rate * 2.2, -0.25, 0.25)))
    floor_tint = int(rng.integers(-8, 9))
    wall_tint = int(rng.integers(-8, 9))
    draw.rectangle([0, 0, rw, horizon_y], fill=(205 + wall_tint, 210 + wall_tint, 215 + wall_tint))
    draw.rectangle([0, horizon_y, rw, rh], fill=(118 + floor_tint, 112 + floor_tint, 105 + floor_tint))
    # Side walls
    draw.polygon([(0, 0), (vanish_x - 35, horizon_y - 18), (vanish_x - 35, horizon_y + 22), (0, rh)],
                 fill=(165 + wall_tint, 168 + wall_tint, 174 + wall_tint))
    draw.polygon([(rw, 0), (vanish_x + 35, horizon_y - 18), (vanish_x + 35, horizon_y + 22), (rw, rh)],
                 fill=(155 + wall_tint, 158 + wall_tint, 164 + wall_tint))
    # Floor perspective lines
    for frac in (-0.45, -0.2, 0.0, 0.2, 0.45):
        draw.line([(vanish_x, horizon_y), (int(rw * (0.5 + frac)), rh)], fill=(95, 90, 85), width=1)

    # Target beacon grows larger as progress -> 1.0 and shifts horizontally with turn_rate
    scale = 0.25 + 0.75 * progress
    bx = int(vanish_x - turn_rate * 240.0 * (1.0 - 0.5 * progress))
    bw = max(12, int(36 * scale))
    bh = max(18, int(64 * scale))
    by = horizon_y + int(16 * scale)
    draw.rectangle([bx - bw // 2, by - bh, bx + bw // 2, by], fill=beacon_rgb, outline=(30, 30, 30))

    # Resize to exact target camera resolution (1280x720)
    if (rw, rh) != (width, height):
        img = img.resize((width, height), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def generate_prepared_dataset(
    out_dir: str | Path,
    num_episodes: int = 32,
    rows_per_episode: int = 24,
    seed: int = 43,
    width: int = FRAME_WIDTH,
    height: int = FRAME_HEIGHT,
) -> Path:
    """Generate a deterministic prepared dataset folder compatible with Alpamayo 2 Edge SFT.

    Writes:
      - manifest.json
      - episodes.jsonl
      - waypoints.npy          float32 (total_rows, 8, 3)
      - frame_spans.npy        int64   (total_rows, 2)
      - frames/<episode>.jpegs concatenated JPEG bytes
    """
    out = Path(out_dir)
    if (out / "manifest.json").is_file():
        return out
    (out / "frames").mkdir(parents=True, exist_ok=True)

    episodes_meta: list[dict[str, Any]] = []
    all_waypoints: list[np.ndarray] = []
    all_spans: list[tuple[int, int]] = []

    for ep in range(num_episodes):
        rng = np.random.default_rng(seed * 10_000 + ep)
        goal_base, beacon_rgb, base_turn = SCENARIOS[ep % len(SCENARIOS)]
        turn_rate = base_turn + float(rng.uniform(-0.015, 0.015))
        step_m = float(rng.uniform(0.18, 0.26))
        ep_id = f"synth_{ep:04d}"

        yaw = turn_rate * np.arange(rows_per_episode, dtype=np.float64)
        x = step_m * np.concatenate([[0.0], np.cumsum(np.cos(yaw[:-1]))])
        y = step_m * np.concatenate([[0.0], np.cumsum(np.sin(yaw[:-1]))])

        ep_wp = np.stack(
            [waypoints_from_planar(x, y, yaw, r) for r in range(rows_per_episode)], axis=0
        )
        all_waypoints.append(ep_wp)

        frames_path = out / "frames" / f"{ep_id}.jpegs"
        offset = 0
        with open(frames_path, "wb") as f:
            for r in range(rows_per_episode):
                prog = r / max(1, rows_per_episode - 1)
                jpg = render_corridor_frame(beacon_rgb, prog, turn_rate, rng, width=width, height=height)
                f.write(jpg)
                all_spans.append((offset, offset + len(jpg)))
                offset += len(jpg)

        episodes_meta.append(
            {
                "episode_id": ep_id,
                "goal": goal_base,
                "rows": rows_per_episode,
            }
        )

    waypoints_arr = np.concatenate(all_waypoints, axis=0).astype(np.float32)
    spans_arr = np.asarray(all_spans, dtype=np.int64)
    np.save(out / "waypoints.npy", waypoints_arr)
    np.save(out / "frame_spans.npy", spans_arr)
    with open(out / "episodes.jsonl", "w", encoding="utf-8") as f:
        for entry in episodes_meta:
            f.write(json.dumps(entry) + "\n")
    manifest = {
        "format": "alpamayo2edge_robotics_sft_v1",
        "episodes": len(episodes_meta),
        "rows": int(waypoints_arr.shape[0]),
        "waypoints_per_row": WAYPOINTS,
        "frame_width": width,
        "frame_height": height,
        "seed": seed,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return out


def history_frame_indices(current_index: int) -> list[int]:
    """Exact copy of alpamayo2_edge_robotics.prompt.history_frame_indices."""
    earlier = min(current_index, HISTORY_FRAMES - 1)
    if not earlier:
        return [current_index]
    spread = np.linspace(0, current_index - 1, earlier, dtype=np.int32)
    return np.unique(spread).tolist() + [current_index]


class RoboticsSampleDataset(torch.utils.data.Dataset):
    """Loads prepared episodes; optionally filters to rows with full 8-frame history.

    Setting `full_history_only=True` restricts to rows >= 7 (plus 5x last-row stop copies)
    so every sample has the exact same 8-frame visual token budget (~1,648 visual tokens),
    guaranteeing 100% static image tensor shapes on Cloud TPU v6e with zero dummy vision work.
    """

    def __init__(
        self,
        folder: str | Path,
        last_row_extra_copies: int = 5,
        full_history_only: bool = True,
    ) -> None:
        self.folder = Path(folder)
        with open(self.folder / "episodes.jsonl", encoding="utf-8") as f:
            self.episodes = [json.loads(line) for line in f if line.strip()]
        rows_per_ep = [e["rows"] for e in self.episodes]
        self._first_row = np.cumsum(rows_per_ep) - rows_per_ep
        self.waypoints = np.load(self.folder / "waypoints.npy", mmap_mode="r")
        self.frame_spans = np.load(self.folder / "frame_spans.npy", mmap_mode="r")

        samples: list[tuple[int, int]] = []
        min_row = (HISTORY_FRAMES - 1) if full_history_only else 0
        for ep_idx, n_rows in enumerate(rows_per_ep):
            for r in range(min_row, n_rows):
                samples.append((ep_idx, r))
            if n_rows - 1 >= min_row:
                for _ in range(last_row_extra_copies):
                    samples.append((ep_idx, n_rows - 1))
        self.samples = np.asarray(samples, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        ep_idx, row = int(self.samples[index, 0]), int(self.samples[index, 1])
        entry = self.episodes[ep_idx]
        first_row = int(self._first_row[ep_idx])
        frame_indices = history_frame_indices(row)
        frames: list[np.ndarray] = []
        frames_path = self.folder / "frames" / f"{entry['episode_id']}.jpegs"
        with open(frames_path, "rb") as f:
            for fi in frame_indices:
                start, end = int(self.frame_spans[first_row + fi, 0]), int(self.frame_spans[first_row + fi, 1])
                f.seek(start)
                img = Image.open(io.BytesIO(f.read(end - start))).convert("RGB")
                frames.append(np.asarray(img))
        return {
            "goal": entry["goal"],
            "frames": frames,
            "frame_indices": frame_indices,
            "waypoints": np.array(self.waypoints[first_row + row], dtype=np.float32),
        }


@dataclass
class FixedShapeCollator:
    """Collates samples into batches using Alpamayo2EdgeRoboticsProcessor.

    When `pad_to_len` is set (e.g. 2048), left-pads `input_ids`, `attention_mask`, and
    `mm_token_type_ids` to exactly `pad_to_len` AND precomputes `position_ids` (3, B, L)
    and flat `image_token_indices` (N_vis_tokens,) on CPU so the device forward pass has
    zero dynamic shapes and zero device-to-host syncs.
    """

    processor: Any
    model_config: Any
    embodiment: str = "indoor"
    pad_to_len: int | None = None
    precompute_static_indices: bool = False
    vlm_model_for_rope: Any = None

    def __post_init__(self) -> None:
        self.embodiment_id = self.model_config.embodiment_id(self.embodiment)
        self.pose_history_horizon = self.model_config.pose_history_horizon
        self.pad_token_id = self.processor.tokenizer.pad_token_id
        self.image_token_id = self.model_config.vlm_config.image_token_id

    def __call__(self, samples: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        from alpamayo2_edge_robotics.prompt import build_conversation

        batch = self.processor(
            [build_conversation(s["goal"], s["frames"], s["frame_indices"]) for s in samples]
        )
        bsz, seq_len = batch["input_ids"].shape
        if self.pad_to_len is not None:
            if seq_len > self.pad_to_len:
                raise ValueError(f"Sequence length {seq_len} exceeds pad_to_len={self.pad_to_len}")
            pad = self.pad_to_len - seq_len
            if pad > 0:
                batch["input_ids"] = torch.cat(
                    [torch.full((bsz, pad), self.pad_token_id, dtype=batch["input_ids"].dtype), batch["input_ids"]],
                    dim=1,
                )
                batch["attention_mask"] = torch.cat(
                    [torch.zeros((bsz, pad), dtype=batch["attention_mask"].dtype), batch["attention_mask"]],
                    dim=1,
                )
                batch["mm_token_type_ids"] = torch.cat(
                    [torch.zeros((bsz, pad), dtype=batch["mm_token_type_ids"].dtype), batch["mm_token_type_ids"]],
                    dim=1,
                )

        if self.precompute_static_indices:
            # Flat indices into (B * L, D) where vision tokens go -> avoids boolean masked_scatter on TPU.
            img_mask = (batch["input_ids"] == self.image_token_id).reshape(-1)
            batch["image_token_indices"] = torch.nonzero(img_mask, as_tuple=False).squeeze(-1).to(torch.int64)
            if self.vlm_model_for_rope is not None:
                position_ids, _ = self.vlm_model_for_rope.get_rope_index(
                    batch["input_ids"],
                    mm_token_type_ids=batch["mm_token_type_ids"],
                    image_grid_thw=batch["image_grid_thw"],
                    attention_mask=batch["attention_mask"],
                )
                batch["position_ids"] = position_ids

        poses = self.pose_history_horizon
        waypoints = np.stack([s["waypoints"] for s in samples])
        batch.update(
            embodiment_id=torch.full((bsz,), self.embodiment_id, dtype=torch.int64),
            action_interval_s=torch.zeros(bsz, dtype=torch.float32),
            pose_history=torch.zeros(bsz, poses, 3, dtype=torch.float32),
            pose_history_mask=torch.zeros(bsz, poses, 3, dtype=torch.bool),
            pose_history_time_s=torch.zeros(bsz, poses, dtype=torch.float32),
            pose_history_time_mask=torch.zeros(bsz, poses, dtype=torch.bool),
            waypoints=torch.as_tensor(waypoints, dtype=torch.float32),
        )
        return batch
