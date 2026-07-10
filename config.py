"""Runtime configuration for camera sources and ROI paths."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

# Global cloud switch. Set to False to keep events local-only.
send_to_cloud = True

# Preview overlay switch. Set to True to show extra source details on each camera preview.
display_debug = False

# Device MAC address used for cloud event payloads.
# Leave empty to auto-detect the current device MAC address at runtime.
mac_address = "1C:1B:B5:25:46:9E"

# Multi-camera config. Add more streamN / streamN_roi pairs as needed.
stream1 = "rtsp://admin:1234567890@192.168.1.7:10554/tcp/av0_0"
stream1_roi = "config/stream1_roi.json"

stream2 = "rtsp://admin:1234567890@192.168.1.8:10554/tcp/av0_0"
stream2_roi = "config/stream2_roi.json"

stream3 = "videos/lift_full.mp4"
stream3_roi = "config/stream3_roi.json"

stream4 = "videos/lift_sample.mp4"
stream4_roi = "config/stream4_roi.json"

#If you are giving a live demo of the project, use the stream1 and stream1_roi given below, 
#and convert the above stream3 and stream3_roi into command-line arguments.

#stream1="rtsp://admin:kre@54321@192.168.6.220:554/Streaming/Channels/101"
#stream1_roi="config/stream3_roi"



@dataclass(frozen=True)
class StreamConfig:
    camera_id: str
    source: str
    roi_path: str


_STREAM_PATTERN = re.compile(r"^(stream\d+)$")


def discover_stream_configs(namespace: dict[str, object] | None = None) -> list[StreamConfig]:
    """Return configured streams ordered by numeric suffix with legacy fallback."""
    values = globals() if namespace is None else namespace
    discovered: list[StreamConfig] = []

    stream_names = sorted(
        (name for name in values if _STREAM_PATTERN.match(name)),
        key=lambda name: int(name.replace("stream", "")),
    )

    for stream_name in stream_names:
        source = values.get(stream_name)
        roi_name = f"{stream_name}_roi"
        roi_path = values.get(roi_name)
        if not isinstance(source, str) or not source.strip():
            print(f"Warning: ignoring {stream_name}; source is empty or invalid.")
            continue
        if not isinstance(roi_path, str) or not roi_path.strip():
            print(f"Warning: ignoring {stream_name}; matching ROI path '{roi_name}' is missing.")
            continue
        discovered.append(
            StreamConfig(
                camera_id=stream_name,
                source=source.strip(),
                roi_path=roi_path.strip(),
            )
        )

    if discovered:
        return discovered

    legacy_source = values.get("stream")
    legacy_roi = values.get("roi")
    if isinstance(legacy_source, str) and legacy_source.strip() and isinstance(legacy_roi, str) and legacy_roi.strip():
        return [
            StreamConfig(
                camera_id="stream",
                source=legacy_source.strip(),
                roi_path=legacy_roi.strip(),
            )
        ]
    return []


def iter_stream_configs(namespace: dict[str, object] | None = None) -> Iterable[StreamConfig]:
    """Yield configured stream pairs."""
    yield from discover_stream_configs(namespace=namespace)
