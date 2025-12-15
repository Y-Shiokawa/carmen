"""Signal processing helpers used across the gesture mapping pipeline."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def moving_average(values: np.ndarray, window_size: int = 5) -> np.ndarray:
    """Apply a causal moving average filter."""
    if window_size <= 1:
        return values.copy()
    window = np.ones(window_size) / float(window_size)
    padded = np.pad(values, (window_size - 1, 0), mode="edge")
    return np.convolve(padded, window, mode="valid")


def first_difference(values: np.ndarray, scale: float = 1.0) -> np.ndarray:
    """Finite difference derivative with zero padding at the start."""
    diffs = np.diff(values, prepend=values[0])
    return diffs * scale


def clamp(values: np.ndarray, min_value: float = 0.0, max_value: float = 1.0) -> np.ndarray:
    """Clamp a numpy array."""
    return np.clip(values, min_value, max_value)


def normalize(values: np.ndarray, min_value: float = 0.0, max_value: float = 1.0) -> np.ndarray:
    """Normalize to the provided range."""
    v_min = values.min()
    v_max = values.max()
    if v_max - v_min < 1e-6:
        return np.full_like(values, min_value)
    scaled = (values - v_min) / (v_max - v_min)
    return scaled * (max_value - min_value) + min_value


@dataclass
class GateResult:
    is_pressed: np.ndarray
    release_events: np.ndarray


def hysteresis_gate(
    press: np.ndarray,
    on_threshold: float,
    off_threshold: float,
) -> GateResult:
    """Return press state with hysteresis and release event flags."""
    is_pressed = np.zeros_like(press, dtype=bool)
    release_events = np.zeros_like(press, dtype=bool)
    active = False
    for idx, value in enumerate(press):
        if not active and value >= on_threshold:
            active = True
        elif active and value <= off_threshold:
            active = False
            release_events[idx] = True
        is_pressed[idx] = active
    return GateResult(is_pressed=is_pressed, release_events=release_events)
