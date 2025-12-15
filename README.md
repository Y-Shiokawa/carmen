## Overview

Flexible sensor gestures (press, stretch, twist, release) are translated into musical parameters (gain, pitch, cutoff, bend, reverb) via a deterministic rule set. Python generates pseudo sensor data, visualizes the mapping, and streams OSC messages to Pd (Pure Data) so you can monitor and hear the result even without hardware sensors.

## Repository Layout

```
carmen/
├── pd/
│   └── gesture_receiver.pd    # Pd Vanilla patch that receives OSC and makes sound
├── src/
│   ├── fake_data.py           # 30 s pseudo sensor generator (fs=50 Hz)
│   ├── main.py                # OSC streaming loop
│   ├── mapping.py             # Rule-based mappings + preprocessing
│   ├── utils.py               # Shared signal helpers
│   └── visualize.py           # Matplotlib plot of inputs vs outputs
├── pyproject.toml             # uv-installable dependencies (numpy/matplotlib/python-osc)
└── README.md
```

## Requirements

- Python **3.8.10** (exact version matters because we avoid 3.10+ syntax).
- [uv](https://github.com/astral-sh/uv) for virtualenv + dependency management.
- Pd Vanilla (tested with Pd 0.54). The patch only uses built-in objects (`netreceive`, `oscparse`, `route`, `mtof`, `rev1~`, etc.).

## Setup (uv)

1. Ensure the interpreter is available: `uv python install 3.8.10`.
2. Create & activate a virtualenv tied to that interpreter:
   ```bash
   uv venv --python 3.8.10 .venv
   source .venv/bin/activate  # Windows: .venv\Scripts\activate
   ```
3. Install this project (and its minimal dependencies) into the venv:
   ```bash
   uv pip install -e .
   ```
   The `pyproject.toml` lists the only required packages: `numpy`, `matplotlib`, and `python-osc`.

## Visualization-Only Workflow

1. Activate the virtualenv (`source .venv/bin/activate`).
2. Run the plotter with uv so all paths are resolved relative to the venv:
   ```bash
   uv run python src/visualize.py
   ```
3. A Matplotlib window appears showing:
   - Normalized pseudo inputs (`press`, `stretch`, `twist`).
   - Derived outputs (`gain`, `pitch`, `cutoff`, `bend`, `reverb`), including release markers.

Use this step to confirm the mapping logic before involving OSC or Pd.

## OSC Streaming + Pd Audio

1. Start Pd and open `pd/gesture_receiver.pd`.
2. Turn on DSP (`Media -> DSP On`). The GUI indicator in the upper right must be checked.
3. Confirm the `netreceive` object is listening on UDP `8000` (already set in the patch).
4. Back in the Python venv, start the OSC loop:
   ```bash
   uv run python src/main.py
   ```
   The script sends `/gain`, `/pitch`, `/cutoff`, `/bend`, and `/reverb` messages at 50 Hz to `127.0.0.1:8000`.
5. You should hear a sine-based synth whose loudness, filter cutoff, and vibrato respond to the generated gestures. Twist controls vibrato depth, stretch controls pitch (constrained to C pentatonic) & filter brightness, and press controls energy.

### Pd Patch Notes

- Message flow: `netreceive -u -b 8000 -> oscparse -> list trim -> route gain pitch cutoff bend reverb`.
- Pitch path: `/pitch` (MIDI) -> `mtof -> sig~ -> osc~` produces the base sine oscillator. `/bend` scales a low-frequency modulation to gently wobble the oscillator frequency.
- Filter: `/cutoff` ∈ [0,1] is mapped to 200–4000 Hz then fed to `lop~`.
- Amplitude: `/gain` ∈ [0,1] is smoothed with `line~` before multiplying the audio stream.
- Reverb: `/reverb` controls a send to the built-in `rev1~`. Set to zero if you want a dry signal.

## Gesture-to-Music Rules

- **Press → Energy/Release**
  - `press` magnitude drives `/gain` directly.
  - Positive `d_press` boosts gain for faster attacks.
  - Hysteresis thresholds (`press_on_threshold=0.45`, `press_off_threshold=0.25`) avoid chatter.
  - When `press` crosses below the off threshold, a release envelope kicks in: `/gain` decays smoothly and `/pitch` is held at the last value.
- **Stretch → Pitch & Cutoff**
  - `stretch` (0..1) is mapped onto a C pentatonic scale spanning C4–C6.
  - The same value brightens `/cutoff`, so larger stretches open the low-pass filter.
- **Twist → Bend & Reverb**
  - Absolute twist velocity (`|d_twist|`) feeds `/bend`, which Pd interprets as vibrato depth.
  - Absolute twist position sets `/reverb`. Set `MappingConfig.enable_reverb=False` if you prefer a dry default; the README already mentions reverb usage.
- **Release Event**
  - Detected whenever the press gate closes. Gain ramps to zero, the pitch stays latched, and reverb naturally trails in Pd.

## Fake Sensor Scenario

- Duration: 30 s at 50 Hz.
- Contains: gentle press, strong press, stretch ramp, twist oscillations, light noise, and slight per-user variation.
- Export a CSV preview (optional): `uv run python src/fake_data.py` writes `fake_data_preview.csv`.

## Common Issues & Checks

- **No sound**: Verify Pd DSP is on. The indicator in the upper right must be red/checked.
- **OSC port busy**: Ensure no other app (another Pd patch, TouchOSC, etc.) is using UDP 8000. Change the port both in `src/main.py` and `gesture_receiver.pd` if necessary.
- **Firewall blocks OSC**: Windows Defender may block Pd the first time; allow inbound UDP on 8000.
- **Pd console shows “bad message”**: Ensure `oscparse -> list trim -> route` chain is intact and that Python is sending floats/ints (as implemented).
- **Stale virtualenv**: Re-run `uv pip install -e .` after editing `pyproject.toml`.

## Future Extensions

- Swap the rule-based mapping with an ML model (RNN or transformer) that learns personalized gesture-to-sound behaviours.
- Replace the fake generator with live sensor input (e.g., via serial, BLE, or OSC) and reuse the same mapping pipeline.
- Extend Pd patch with richer synthesis (wavetable, granular), multi-band reverb, or additional modulation destinations.
