"""Generate deterministic pseudo sensor data for development."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import numpy as np


@dataclass
class FakeDataConfig:
    duration_seconds: float = 30.0
    sample_rate: float = 50.0
    noise_level: float = 0.02
    seed: int = 7


def _sin_segment(time: np.ndarray, start: float, end: float, amplitude: float) -> np.ndarray:
    mask = (time >= start) & (time < end)
    segment = np.zeros_like(time)
    if mask.any():
        norm = (time[mask] - start) / (end - start)
        segment[mask] = amplitude * np.sin(np.pi * norm)
    return segment


def generate_fake_dataset(config: Optional[FakeDataConfig] = None) -> Dict[str, np.ndarray]:
    config = config or FakeDataConfig()
    samples = int(config.duration_seconds * config.sample_rate)
    time = np.arange(samples) / config.sample_rate
    rng = np.random.default_rng(config.seed)

    press = np.zeros_like(time)
    press += _sin_segment(time, 2.0, 8.0, 0.5)  # gentle
    press += _sin_segment(time, 10.0, 15.0, 0.9)  # strong
    press += 0.1 * np.maximum(0.0, np.sin(2 * np.pi * time / 12.0))  # slow breathing baseline
    press *= 1.0 + rng.uniform(-0.05, 0.1)

    stretch = np.zeros_like(time)
    stretch += np.clip((time - 12.0) / 6.0, 0.0, 1.0)
    stretch -= np.clip((time - 18.0) / 6.0, 0.0, 1.0)
    stretch = np.abs(stretch)
    stretch += 0.15 * np.sin(2 * np.pi * time / 9.0 + 0.4)
    stretch *= 1.0 + rng.uniform(-0.08, 0.12)

    twist = 0.6 * np.sin(2 * np.pi * 0.25 * time)
    burst_mask = (time >= 20.0) & (time <= 26.0)
    burst_time = time[burst_mask] - 20.0
    if burst_mask.any():
        freq = 0.2 + burst_time
        twist[burst_mask] += 0.4 * np.sin(2 * np.pi * freq * burst_time)

    # Add small random variations.
    press += rng.normal(0.0, config.noise_level, size=press.shape)
    stretch += rng.normal(0.0, config.noise_level, size=stretch.shape)
    twist += rng.normal(0.0, config.noise_level * 2.0, size=twist.shape)

    press = np.clip(press, 0.0, 1.0)
    stretch = np.clip(stretch, 0.0, 1.0)
    twist = np.clip(twist, -1.0, 1.0)

    return {
        "time": time,
        "press": press,
        "stretch": stretch,
        "twist": twist,
    }


def save_dataset_csv(data: Dict[str, np.ndarray], path: Path) -> None:
    """Save to CSV for inspection."""
    array = np.column_stack([data["time"], data["press"], data["stretch"], data["twist"]])
    header = "time,press,stretch,twist"
    np.savetxt(path, array, delimiter=",", header=header, comments="")


if __name__ == "__main__":
    cfg = FakeDataConfig()
    fake = generate_fake_dataset(cfg)
    save_path = Path("fake_data_preview.csv")
    save_dataset_csv(fake, save_path)
    print(f"Wrote preview data to {save_path.resolve()}")
