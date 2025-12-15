"""Generate phase-separated deterministic pseudo sensor data (with optional noise)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional
import numpy as np


@dataclass
class FakeDataConfig:
    duration_seconds: float = 30.0
    sample_rate: float = 50.0
    noise_level: float = 0.02   # 0.01〜0.05くらいで調整
    seed: int = 7               # 再現性（毎回同じノイズ）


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
    press += ramp(time, 0, 5.0, 0.0, 0.9)
    press *= 1.0 - smoothstep((time - 25.0) / 5.0)

    # =====================
    # stretch
    # =====================
    stretch = np.zeros_like(time)
    stretch += ramp(time, 5.0, 15.0, 0.0, 1.0)
    stretch *= 1.0 - smoothstep((time - 25.0) / 5.0)

    # =====================
    # twist
    # =====================
    twist = np.zeros_like(time)
    mask = (time >= 20.0) & (time <= 25.0)
    twist[mask] = np.sin(2 * np.pi * 0.8 * (time[mask] - 20.0))
    twist *= 1.0 - smoothstep((time - 25.0) / 5.0)

    # =====================
    # add noise (hand jitter)
    # =====================
    if config.noise_level > 0.0:
        rng = np.random.default_rng(config.seed)
        press += rng.normal(0.0, config.noise_level, size=press.shape)
        stretch += rng.normal(0.0, config.noise_level, size=stretch.shape)
        twist += rng.normal(0.0, config.noise_level * 2.0, size=twist.shape)

    # clip at the end
    press = np.clip(press, 0.0, 1.0)
    stretch = np.clip(stretch, 0.0, 1.0)
    twist = np.clip(twist, -1.0, 1.0)

    return {
        "time": time,
        "press": press,
        "stretch": stretch,
        "twist": twist,
    }
