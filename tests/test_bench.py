"""Unit tests for procedural robotics dataset, dense vs packed equivalence, and pricing."""

from pathlib import Path

import numpy as np
import pytest

from a2e_bench.dataset import (
    RoboticsSampleDataset,
    generate_prepared_dataset,
    waypoints_from_planar,
)
from a2e_bench.pricing import (
    OFFICIAL_FULL_SFT_SAMPLES,
    cost_per_1k_samples,
    modal_container_hourly_usd,
    projected_full_sft_cost,
)


def test_waypoints_straight_and_stop():
    x = np.arange(12, dtype=np.float64) * 0.25
    y = np.zeros(12, dtype=np.float64)
    yaw = np.zeros(12, dtype=np.float64)
    wp0 = waypoints_from_planar(x, y, yaw, 0)
    assert wp0.shape == (8, 3)
    np.testing.assert_allclose(wp0[:, 0], np.arange(1, 9) * 0.25, atol=1e-5)
    np.testing.assert_allclose(wp0[:, 1:], 0.0, atol=1e-5)
    # Last row is all zeros (stop)
    wp_last = waypoints_from_planar(x, y, yaw, 11)
    np.testing.assert_allclose(wp_last, 0.0, atol=1e-6)


def test_generate_and_load_dataset(tmp_path: Path):
    out = generate_prepared_dataset(tmp_path / "prep", num_episodes=4, rows_per_episode=12, width=160, height=90)
    ds = RoboticsSampleDataset(out, last_row_extra_copies=5, full_history_only=True)
    # Rows 7..11 (5 rows) + 5 extra stop copies = 10 samples per episode * 4 = 40
    assert len(ds) == 40
    sample = ds[0]
    assert len(sample["frames"]) == 8
    assert sample["frames"][0].shape == (90, 160, 3)
    assert sample["waypoints"].shape == (8, 3)


def test_pricing_math():
    c = cost_per_1k_samples(3.6, 1.0)
    assert pytest.approx(c, rel=1e-6) == 1.0
    hrs, usd = projected_full_sft_cost(2.70, 10.0, total_samples=36000)
    assert pytest.approx(hrs, rel=1e-6) == 1.0
    assert pytest.approx(usd, rel=1e-6) == 2.70
    assert modal_container_hourly_usd(8, 64, 1) > 4.5
    assert OFFICIAL_FULL_SFT_SAMPLES == 2048000
