"""Generate phase-separated deterministic pseudo sensor data (no noise)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional
import numpy as np


@dataclass
class FakeDataConfig:
    duration_seconds: float = 30.0
    sample_rate: float = 50.0


def smoothstep(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def ramp(time: np.ndarray, start: float, end: float,
         start_val: float, end_val: float) -> np.ndarray:
    y = np.zeros_like(time)
    mask = (time >= start) & (time <= end)
    if mask.any():
        t = (time[mask] - start) / (end - start)
        y[mask] = start_val + (end_val - start_val) * smoothstep(t)
    y[time > end] = end_val
    return y


def generate_fake_dataset(
    config: Optional[FakeDataConfig] = None
) -> Dict[str, np.ndarray]:

    config = config or FakeDataConfig()
    samples = int(config.duration_seconds * config.sample_rate)
    time = np.arange(samples) / config.sample_rate

    # =====================
    # press
    # =====================
    press = np.zeros_like(time)

    # 0-5s: 0 → 0.9
    press += ramp(time, 0, 5.0, 0.0, 0.9)

    # 25–30s: release
    press *= 1.0 - smoothstep((time - 25.0) / 5.0)
    press = np.clip(press, 0.0, 1.0)

    # =====================
    # stretch（前回仕様）
    # =====================
    stretch = np.zeros_like(time)

    # 10–15s: 0 → 1
    stretch += ramp(time, 10.0, 15.0, 0.0, 1.0)

    # 25–30s: release
    stretch *= 1.0 - smoothstep((time - 25.0) / 5.0)
    stretch = np.clip(stretch, 0.0, 1.0)

    # =====================
    # twist（前回仕様）
    # =====================
    twist = np.zeros_like(time)

    # 20–25s: oscillation
    mask = (time >= 20.0) & (time <= 25.0)
    twist[mask] = np.sin(2 * np.pi * 0.8 * (time[mask] - 20.0))

    # 25–30s: release
    twist *= 1.0 - smoothstep((time - 25.0) / 5.0)
    twist = np.clip(twist, -1.0, 1.0)

    return {
        "time": time,
        "press": press,
        "stretch": stretch,
        "twist": twist,
    }
