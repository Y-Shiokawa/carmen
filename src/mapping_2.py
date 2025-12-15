"""Rule-based mapping from gestures to OSC parameters."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

from utils import clamp, first_difference, hysteresis_gate, moving_average


def _build_scale() -> np.ndarray:
    c_pent = [0, 2, 4, 7, 9]
    notes = []
    for octave in range(4, 7):  # C4..C6
        base = 12 * octave
        for interval in c_pent:
            notes.append(base + interval)
    return np.array(notes, dtype=int)


SCALE_NOTES = _build_scale()


@dataclass
class MappingConfig:
    sample_rate: float = 50.0
    smooth_window: int = 5
    press_on_threshold: float = 0.45
    press_off_threshold: float = 0.25
    gain_attack_scale: float = 0.7
    release_seconds: float = 0.8
    bend_scale: float = 0.3
    reverb_scale: float = 0.6
    enable_reverb: bool = True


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
    press_state: np.ndarray
    release_events: np.ndarray
    d_press: np.ndarray
    d_twist: np.ndarray

    def as_dict(self) -> Dict[str, np.ndarray]:
        return self.__dict__


def _map_stretch_to_pitch(stretch: np.ndarray) -> np.ndarray:
    idx = np.rint(clamp(stretch, 0.0, 1.0) * (len(SCALE_NOTES) - 1)).astype(int)
    return SCALE_NOTES[idx]


def map_gestures(
    data: Dict[str, np.ndarray],
    config: Optional[MappingConfig] = None,
) -> MappingResult:
    config = config or MappingConfig()
    time = data.get("time")
    if time is None:
        time = np.arange(len(data["press"])) / config.sample_rate

    press = moving_average(np.asarray(data["press"]), config.smooth_window)
    stretch = moving_average(np.asarray(data["stretch"]), config.smooth_window)
    twist = moving_average(np.asarray(data["twist"]), config.smooth_window)

    d_press = first_difference(press, scale=config.sample_rate)
    d_twist = first_difference(twist, scale=config.sample_rate)

    gate = hysteresis_gate(
        press,
        on_threshold=config.press_on_threshold,
        off_threshold=config.press_off_threshold,
    )

    base_gain = clamp(
        press + np.maximum(d_press, 0.0) * config.gain_attack_scale,
        0.0,
        1.0,
    )
    pitch_base = _map_stretch_to_pitch(stretch)
    cutoff = clamp(0.2 + 0.8 * stretch, 0.0, 1.0)
    bend = clamp(np.abs(d_twist) * config.bend_scale, 0.0, 1.0)
    if config.enable_reverb:
        reverb = clamp(np.abs(twist) * config.reverb_scale, 0.0, 1.0)
    else:
        reverb = np.zeros_like(press)

    release_samples = max(1, int(config.release_seconds * config.sample_rate))
    gain = np.zeros_like(base_gain)
    pitch = np.zeros_like(pitch_base)
    release_remaining = 0
    release_start_gain = 0.0
    held_pitch = pitch_base[0]

    for idx in range(len(press)):
        if gate.release_events[idx]:
            release_remaining = release_samples
            release_start_gain = gain[idx - 1] if idx > 0 else base_gain[idx]
            held_pitch = pitch[idx - 1] if idx > 0 else pitch_base[idx]

        if release_remaining > 0:
            gain[idx] = release_start_gain * (release_remaining / release_samples)
            pitch[idx] = held_pitch
            release_remaining -= 1
        else:
            gain[idx] = base_gain[idx]
            pitch[idx] = pitch_base[idx]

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
        press_state=gate.is_pressed,
        release_events=gate.release_events,
        d_press=d_press,
        d_twist=d_twist,
    )
