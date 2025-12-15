"""Plot pseudo gesture input against mapped audio parameters."""
from __future__ import annotations

import matplotlib.pyplot as plt

from fake_data import FakeDataConfig, generate_fake_dataset
from mapping import MappingConfig, map_gestures


def main() -> None:
    data_cfg = FakeDataConfig()
    mapping_cfg = MappingConfig(sample_rate=data_cfg.sample_rate)
    data = generate_fake_dataset(data_cfg)
    result = map_gestures(data, mapping_cfg)

    time = result.time
    fig, (ax_inputs, ax_outputs) = plt.subplots(2, 1, sharex=True, figsize=(12, 8))

    ax_inputs.plot(time, result.press, label="press", color="#ff7f0e")
    ax_inputs.plot(time, result.stretch, label="stretch", color="#1f77b4")
    ax_inputs.plot(time, result.twist * 0.5 + 0.5, label="twist (scaled)", color="#2ca02c")
    ax_inputs.set_ylabel("Normalized input")
    ax_inputs.set_title("Pseudo gesture input")
    ax_inputs.set_ylim(-0.1, 1.1)
    ax_inputs.legend(loc="upper right")

    ax_outputs.plot(time, result.gain, label="gain", color="#d62728")
    ax_outputs.plot(time, result.cutoff, label="cutoff", color="#9467bd")
    ax_outputs.plot(time, result.bend, label="bend", color="#8c564b")
    ax_outputs.plot(time, result.reverb, label="reverb", color="#17becf")
    ax_outputs.set_ylabel("0..1 range")
    ax_outputs.set_xlabel("Time [s]")
    ax_outputs.set_title("Mapped musical parameters")

    ax_pitch = ax_outputs.twinx()
    ax_pitch.step(time, result.pitch, label="pitch (MIDI)", color="#2ca02c", where="mid")
    ax_pitch.set_ylabel("MIDI note")

    # for axis in (ax_inputs, ax_outputs):
    #     for release_time in time[result.release_events]:
    #         axis.axvline(release_time, linestyle="--", color="gray", alpha=0.2)

    lines, labels = ax_outputs.get_legend_handles_labels()
    pitch_lines, pitch_labels = ax_pitch.get_legend_handles_labels()
    ax_outputs.legend(lines + pitch_lines, labels + pitch_labels, loc="upper right")
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
