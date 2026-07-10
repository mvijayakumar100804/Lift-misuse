"""Utility helpers for Goods Elevator Misuse Identification."""

from __future__ import annotations

import json
import logging
import uuid
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np


LOGGER_NAME = "goods_elevator_misuse"
DEFAULT_DISPLAY_WIDTH = 1280
DEFAULT_DISPLAY_HEIGHT = 720


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure and return the project logger."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    return logging.getLogger(LOGGER_NAME)


def parse_source(source: str) -> int | str:
    """Parse CLI source into webcam index or string path/RTSP URL."""
    if source.isdigit():
        return int(source)
    return source


def normalize_mac_address(value: str | None) -> str | None:
    """Return a normalized MAC address string, or None if invalid/empty."""
    if not isinstance(value, str):
        return None

    cleaned = "".join(ch for ch in value.strip() if ch.isalnum())
    if not cleaned:
        return None
    if len(cleaned) != 12:
        return None
    try:
        int(cleaned, 16)
    except ValueError:
        return None

    cleaned = cleaned.upper()
    return ":".join(cleaned[i : i + 2] for i in range(0, 12, 2))


def detect_device_mac_address() -> str:
    """Detect the current device MAC address and return it in colon-separated form."""
    node = uuid.getnode()
    if node <= 0:
        raise RuntimeError("Unable to detect a valid device MAC address.")
    raw = f"{node:012X}"
    return ":".join(raw[i : i + 2] for i in range(0, 12, 2))


def resolve_mac_address(configured_mac: str | None, logger: logging.Logger | None = None) -> str:
    """Use configured MAC when present, otherwise fall back to the current device MAC."""
    normalized = normalize_mac_address(configured_mac)
    if normalized is not None:
        if logger is not None:
            logger.info("Using MAC address from config.py: %s", normalized)
        return normalized

    detected = detect_device_mac_address()
    if logger is not None:
        if isinstance(configured_mac, str) and configured_mac.strip():
            logger.warning(
                "Configured MAC address '%s' is invalid; using detected device MAC %s instead.",
                configured_mac,
                detected,
            )
        else:
            logger.info("No MAC address configured in config.py; using detected device MAC %s.", detected)
    return detected


def load_roi_data(
    roi_path: str | Path,
) -> tuple[list[tuple[int, int]] | None, int | None, int | None]:
    """Load ROI points plus optional original frame dimensions."""
    path = Path(roi_path)
    if not path.exists():
        return None, None, None

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    points = data.get("points", [])
    if len(points) < 3:
        return None, None, None

    parsed = [(int(p[0]), int(p[1])) for p in points]
    frame_w = data.get("original_frame_width")
    frame_h = data.get("original_frame_height")
    try:
        frame_w = int(frame_w) if frame_w is not None else None
        frame_h = int(frame_h) if frame_h is not None else None
    except Exception:
        frame_w = None
        frame_h = None
    if frame_w is not None and frame_w <= 0:
        frame_w = None
    if frame_h is not None and frame_h <= 0:
        frame_h = None
    return parsed, frame_w, frame_h


def load_roi(roi_path: str | Path) -> list[tuple[int, int]] | None:
    """Load polygon ROI points from JSON file if available."""
    points, _, _ = load_roi_data(roi_path)
    return points


def save_roi(
    roi_path: str | Path,
    points: Iterable[tuple[int, int]],
    original_frame_width: int | None = None,
    original_frame_height: int | None = None,
) -> None:
    """Save polygon ROI points to JSON file."""
    path = Path(roi_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    serializable_points = [[int(x), int(y)] for x, y in points]
    payload: dict[str, object] = {"points": serializable_points}
    if original_frame_width is not None and original_frame_height is not None:
        payload["original_frame_width"] = int(original_frame_width)
        payload["original_frame_height"] = int(original_frame_height)

    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def draw_polygon(frame: np.ndarray, points: list[tuple[int, int]], color: tuple[int, int, int] = (0, 255, 255)) -> None:
    """Draw polygon and vertices on a frame in place."""
    if len(points) < 2:
        for p in points:
            cv2.circle(frame, p, 4, color, -1)
        return

    pts = np.array(points, dtype=np.int32)
    cv2.polylines(frame, [pts], isClosed=True, color=color, thickness=2)
    for p in points:
        cv2.circle(frame, p, 4, color, -1)


def scale_points(
    points: Iterable[tuple[int, int]],
    scale_x: float,
    scale_y: float,
    offset_x: float = 0.0,
    offset_y: float = 0.0,
    clip_width: int | None = None,
    clip_height: int | None = None,
) -> list[tuple[int, int]]:
    """Scale and offset points; optionally clip into image bounds."""
    out: list[tuple[int, int]] = []
    for x, y in points:
        sx = int(round((float(x) * float(scale_x)) + float(offset_x)))
        sy = int(round((float(y) * float(scale_y)) + float(offset_y)))
        if clip_width is not None:
            sx = min(max(sx, 0), max(0, clip_width - 1))
        if clip_height is not None:
            sy = min(max(sy, 0), max(0, clip_height - 1))
        out.append((sx, sy))
    return out


def resize_with_aspect_ratio(
    frame: np.ndarray,
    target_w: int,
    target_h: int,
    letterbox: bool = True,
    pad_color: tuple[int, int, int] = (0, 0, 0),
) -> tuple[np.ndarray, dict[str, float | int | bool]]:
    """Resize frame with optional letterbox padding and return mapping metadata."""
    src_h, src_w = frame.shape[:2]
    tgt_w = max(1, int(target_w))
    tgt_h = max(1, int(target_h))

    if not letterbox:
        out = cv2.resize(frame, (tgt_w, tgt_h), interpolation=cv2.INTER_LINEAR)
        mapping: dict[str, float | int | bool] = {
            "source_width": src_w,
            "source_height": src_h,
            "display_width": tgt_w,
            "display_height": tgt_h,
            "scale_x": float(tgt_w / max(1, src_w)),
            "scale_y": float(tgt_h / max(1, src_h)),
            "offset_x": 0,
            "offset_y": 0,
            "letterbox": False,
        }
        return out, mapping

    scale = min(float(tgt_w) / float(max(1, src_w)), float(tgt_h) / float(max(1, src_h)))
    new_w = max(1, int(round(src_w * scale)))
    new_h = max(1, int(round(src_h * scale)))
    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    out = np.full((tgt_h, tgt_w, frame.shape[2]), pad_color, dtype=frame.dtype)
    offset_x = (tgt_w - new_w) // 2
    offset_y = (tgt_h - new_h) // 2
    out[offset_y : offset_y + new_h, offset_x : offset_x + new_w] = resized

    mapping = {
        "source_width": src_w,
        "source_height": src_h,
        "display_width": tgt_w,
        "display_height": tgt_h,
        "scale_x": float(scale),
        "scale_y": float(scale),
        "offset_x": int(offset_x),
        "offset_y": int(offset_y),
        "letterbox": True,
    }
    return out, mapping


def map_display_points_to_original(
    points: Iterable[tuple[int, int]],
    mapping: dict[str, float | int | bool],
    original_width: int,
    original_height: int,
) -> list[tuple[int, int]]:
    """Map display-space points back to original frame coordinates."""
    scale_x = float(mapping["scale_x"])
    scale_y = float(mapping["scale_y"])
    offset_x = float(mapping["offset_x"])
    offset_y = float(mapping["offset_y"])
    out: list[tuple[int, int]] = []
    for x, y in points:
        ox = int(round((float(x) - offset_x) / max(scale_x, 1e-9)))
        oy = int(round((float(y) - offset_y) / max(scale_y, 1e-9)))
        ox = min(max(ox, 0), max(0, int(original_width) - 1))
        oy = min(max(oy, 0), max(0, int(original_height) - 1))
        out.append((ox, oy))
    return out


def resolve_roi_points_for_frame(
    roi_path: str | Path,
    frame_width: int,
    frame_height: int,
) -> list[tuple[int, int]] | None:
    """Load ROI and scale to current frame dimensions when metadata is present."""
    points, roi_w, roi_h = load_roi_data(roi_path)
    if points is None:
        return None
    if roi_w is None or roi_h is None or roi_w == frame_width and roi_h == frame_height:
        return points
    sx = float(frame_width) / float(max(1, roi_w))
    sy = float(frame_height) / float(max(1, roi_h))
    return scale_points(points, sx, sy, clip_width=frame_width, clip_height=frame_height)


def prepare_roi_crop(
    frame: np.ndarray,
    points: list[tuple[int, int]],
    roi_rect: tuple[int, int, int, int] | None = None,
    roi_mask: np.ndarray | None = None,
) -> tuple[np.ndarray | None, tuple[int, int, int, int] | None]:
    """Mask frame by polygon and return cropped ROI bounding rectangle.

    Returns:
        (roi_crop, (x, y, w, h)) or (None, None) if invalid.
    """
    if frame is None or len(points) < 3:
        return None, None

    h, w = frame.shape[:2]
    rect = roi_rect
    mask = roi_mask
    if rect is None or mask is None:
        rect, mask = build_roi_crop_cache(points, frame.shape)
    if rect is None or mask is None:
        return None, None

    x, y, bw, bh = rect
    x = max(0, int(x))
    y = max(0, int(y))
    x2 = min(w, x + max(1, int(bw)))
    y2 = min(h, y + max(1, int(bh)))
    if x2 <= x or y2 <= y:
        return None, None

    roi_view = frame[y:y2, x:x2]
    if roi_view.size == 0:
        return None, None

    if mask.shape != roi_view.shape[:2]:
        rect, mask = build_roi_crop_cache(points, frame.shape)
        if rect is None or mask is None:
            return None, None
        x, y, bw, bh = rect
        x = max(0, int(x))
        y = max(0, int(y))
        x2 = min(w, x + max(1, int(bw)))
        y2 = min(h, y + max(1, int(bh)))
        roi_view = frame[y:y2, x:x2]
        if roi_view.size == 0:
            return None, None
        if mask.shape != roi_view.shape[:2]:
            return None, None

    roi_crop = cv2.bitwise_and(roi_view, roi_view, mask=mask)
    if roi_crop.size == 0:
        return None, None

    return roi_crop, (x, y, roi_crop.shape[1], roi_crop.shape[0])


def build_roi_crop_cache(
    points: list[tuple[int, int]],
    frame_shape: tuple[int, ...],
) -> tuple[tuple[int, int, int, int] | None, np.ndarray | None]:
    """Build ROI rect+mask once for repeated low-latency crop extraction."""
    if len(points) < 3 or len(frame_shape) < 2:
        return None, None

    h = int(frame_shape[0])
    w = int(frame_shape[1])
    if h <= 0 or w <= 0:
        return None, None

    polygon = np.array(points, dtype=np.int32)
    if polygon.size == 0:
        return None, None
    polygon[:, 0] = np.clip(polygon[:, 0], 0, max(0, w - 1))
    polygon[:, 1] = np.clip(polygon[:, 1], 0, max(0, h - 1))

    x, y, bw, bh = cv2.boundingRect(polygon)
    if bw <= 0 or bh <= 0:
        return None, None

    local_polygon = polygon - np.array([[x, y]], dtype=np.int32)
    mask = np.zeros((bh, bw), dtype=np.uint8)
    cv2.fillPoly(mask, [local_polygon], 255)
    return (int(x), int(y), int(bw), int(bh)), mask
