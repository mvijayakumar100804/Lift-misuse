"""Command-line tool to draw/update polygon ROI from camera or video source."""

from __future__ import annotations

import argparse
from pathlib import Path

import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from qt_runtime import configure_qt_for_opencv

configure_qt_for_opencv()

from frame_reader import FrameReader
from roi_drawer import ROIDrawer
from utils import (
    DEFAULT_DISPLAY_HEIGHT,
    DEFAULT_DISPLAY_WIDTH,
    map_display_points_to_original,
    parse_source,
    resize_with_aspect_ratio,
    save_roi,
    setup_logging,
)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for ROI drawing command."""
    parser = argparse.ArgumentParser(description="Draw or update polygon ROI and save to JSON.")
    parser.add_argument("--source", type=str, default="0", help="Video source: webcam index, RTSP URL, or video file.")
    parser.add_argument("--roi-type", type=str, default="polygon", choices=["polygon"], help="ROI type.")
    parser.add_argument("--save", type=str, default="config/door_roi.json", help="Output ROI JSON path.")
    parser.add_argument("--display-width", type=int, default=DEFAULT_DISPLAY_WIDTH, help="ROI drawer display width.")
    parser.add_argument("--display-height", type=int, default=DEFAULT_DISPLAY_HEIGHT, help="ROI drawer display height.")
    return parser.parse_args()


def main() -> None:
    """Open source, draw polygon ROI, and save on confirm."""
    args = parse_args()
    logger = setup_logging()

    source = parse_source(args.source)
    source_str = str(args.source).strip().lower()
    source_is_live = isinstance(source, int) or source_str.startswith("rtsp://") or source_str.startswith("http://") or source_str.startswith("https://")
    reader = FrameReader(source=source, logger=logger, live=source_is_live, buffer_size=1, max_lag_ms=None)
    reader.start()
    frame = reader.wait_for_first_frame(timeout_sec=8.0)
    reader.stop()
    if frame is None:
        raise RuntimeError("Unable to read first frame for ROI drawing.")

    original_h, original_w = frame.shape[:2]
    display_frame, mapping = resize_with_aspect_ratio(
        frame,
        target_w=args.display_width,
        target_h=args.display_height,
        letterbox=True,
    )

    drawer = ROIDrawer(window_name="Draw ROI (polygon)")
    points_display = drawer.draw(display_frame)
    if not points_display:
        logger.info("ROI drawing cancelled. File not updated.")
        return

    points_original = map_display_points_to_original(
        points_display,
        mapping=mapping,
        original_width=original_w,
        original_height=original_h,
    )

    save_path = Path(args.save)
    save_roi(
        save_path,
        points_original,
        original_frame_width=original_w,
        original_frame_height=original_h,
    )
    logger.info("ROI saved to %s", save_path.as_posix())


if __name__ == "__main__":
    main()
