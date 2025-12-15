"""Send mapped gesture parameters over OSC to Pd."""
from __future__ import annotations

import time
from typing import Iterable, Tuple

from pythonosc.udp_client import SimpleUDPClient

from fake_data import FakeDataConfig, generate_fake_dataset
from mapping import MappingConfig, map_gestures

OSC_ADDRESS = "127.0.0.1"
OSC_PORT = 8000


def _osc_messages(result, index: int) -> Iterable[Tuple[str, float]]:
    yield "/gain", float(result.gain[index])
    yield "/pitch", int(result.pitch[index])
    yield "/cutoff", float(result.cutoff[index])
    yield "/bend", float(result.bend[index])
    yield "/reverb", float(result.reverb[index])


def main() -> None:
    data_cfg = FakeDataConfig()
    mapping_cfg = MappingConfig(sample_rate=data_cfg.sample_rate)
    data = generate_fake_dataset(data_cfg)
    result = map_gestures(data, mapping_cfg)

    client = SimpleUDPClient(OSC_ADDRESS, OSC_PORT)
    interval = 1.0 / mapping_cfg.sample_rate
    print(f"Streaming {len(result.time)} frames to {OSC_ADDRESS}:{OSC_PORT}")

    try:
        for idx in range(len(result.time)):

            if idx % 25 == 0:  # 0.5秒ごとに表示
                print(
                    "idx", idx,
                    "gain", result.gain[idx],
                    "pitch", result.pitch[idx],
                    "cutoff", result.cutoff[idx],
                )

            for address, value in _osc_messages(result, idx):
                client.send_message(address, value)

            time.sleep(interval)

    except KeyboardInterrupt:
        print("\nStopped streaming.")



if __name__ == "__main__":
    main()
