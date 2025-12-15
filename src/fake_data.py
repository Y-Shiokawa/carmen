"""Generate phase-separated deterministic pseudo sensor data (no noise)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

print("### USING THIS fake_data.py ###")

@dataclass
class FakeDataConfig:
    duration_seconds: float = 30.0
    sample_rate: float = 50.0


def smoothstep(x: np.ndarray) -> np.ndarray:
    """0..1 -> smooth 0..1"""
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def ramp(time: np.ndarray, start: float, end: float, start_val: float, end_val: float) -> np.ndarray:
    """Smooth linear ramp using smoothstep."""
    y = np.full_like(time, start_val)
    mask = (time >= start) & (time <= end)
    if mask.any():
        t = (time[mask] - start) / (end - start)
        y[mask] = start_val + (end_val - start_val) * smoothstep(t)
    y[time > end] = end_val
    return y


def generate_fake_dataset(config: Optional[FakeDataConfig] = None) -> Dict[str, np.ndarray]:
    config = config or FakeDataConfig()
    samples = int(config.duration_seconds * config.sample_rate)
    time = np.arange(samples) / config.sample_rate

    # 初期状態：すべて固定
    press = np.zeros_like(time)
    stretch = np.zeros_like(time)
    twist = np.zeros_like(time)

    # --- Phase 1 (5–10s): press only ---
    press = np.maximum(
        press,
        ramp(time, 5.0, 10.0, 0.0, 0.6)
    )

    # --- Phase 2 (10–15s): stretch only ---
    stretch = np.maximum(
        stretch,
        ramp(time, 10.0, 15.0, 0.0, 1.0)
    )

    # --- Phase 3 (15–20s): press stronger ---
    press += ramp(time, 15.0, 20.0, 0.0, 0.3)  # 0.6 → 0.9 にしたいので +0.3
    press = np.clip(press, 0.0, 1.0)

    # --- Phase 4 (20–25s): twist only ---
    twist_mask = (time >= 20.0) & (time <= 25.0)
    twist[twist_mask] = np.sin(2 * np.pi * 0.8 * (time[twist_mask] - 20.0))

    # --- Phase 5 (25–30s): release (all return to zero) ---
    press *= 1.0 - smoothstep((time - 25.0) / 5.0)
    stretch *= 1.0 - smoothstep((time - 25.0) / 5.0)
    twist *= 1.0 - smoothstep((time - 25.0) / 5.0)

    return {
        "time": time,
        "press": np.clip(press, 0.0, 1.0),
        "stretch": np.clip(stretch, 0.0, 1.0),
        "twist": np.clip(twist, -1.0, 1.0),
    }
