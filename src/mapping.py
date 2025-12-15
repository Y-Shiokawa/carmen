"""Analysis-mode rule-based mapping from gestures to OSC parameters.
Each gesture controls exactly one musical dimension.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

from utils import clamp, moving_average

print("### USING ANALYSIS mapping.py ###")


def _build_scale() -> np.ndarray:
    """C major scale over several octaves."""
    c_major = [0, 2, 4, 5, 7, 9, 11]  # C D E F G A B
    notes = []
    for octave in range(5, 7):  # C4..C6
        base = 12 * octave
        for interval in c_major:
            notes.append(base + interval)
    return np.array(notes, dtype=int)


SCALE_NOTES = _build_scale()


@dataclass
class MappingConfig:
    sample_rate: float = 50.0
    smooth_window: int = 20  # 軽い平滑化のみ（因果は保つ）


@dataclass
class MappingResult:
    time: np.ndarray
    press: np.ndarray
    stretch: np.ndarray
    twist: np.ndarray
    gain: np.ndarray
    pitch: np.ndarray
    cutoff: np.ndarray
    bend: np.ndarray
    reverb: np.ndarray

    def as_dict(self) -> Dict[str, np.ndarray]:
        return self.__dict__


def _map_stretch_to_pitch(stretch: np.ndarray) -> np.ndarray:
    """Map stretch [0..1] to discrete MIDI notes (scale-quantized)."""
    idx = np.rint(
        clamp(stretch, 0.0, 1.0) * (len(SCALE_NOTES) - 1)
    ).astype(int)
    return SCALE_NOTES[idx]


def map_gestures(
    data: Dict[str, np.ndarray],
    config: Optional[MappingConfig] = None,
) -> MappingResult:
    config = config or MappingConfig()

    time = data.get("time")
    if time is None:
        time = np.arange(len(data["press"])) / config.sample_rate

    # --- smoothing (analysis用なので最小限) ---
    press = moving_average(np.asarray(data["press"]), config.smooth_window)
    stretch = moving_average(np.asarray(data["stretch"]), config.smooth_window)
    twist = moving_average(np.asarray(data["twist"]), config.smooth_window)

    # --- independent mappings ---
    gain = clamp(press, 0.0, 1.0)

    pitch = _map_stretch_to_pitch(stretch)

    # cutoff = clamp(stretch, 0.0, 1.0)
    cutoff = clamp(0.3 + 0.3 * stretch, 0.0, 1.0)
    # cutoff = np.full_like(gain, 0.4)  # 常に一定


    bend = clamp(np.abs(twist), 0.0, 1.0)

    reverb = clamp(np.abs(twist), 0.0, 1.0)

    return MappingResult(
        time=time,
        press=press,
        stretch=stretch,
        twist=twist,
        gain=gain,
        pitch=pitch.astype(int),
        cutoff=cutoff,
        bend=bend,
        reverb=reverb,
    )
