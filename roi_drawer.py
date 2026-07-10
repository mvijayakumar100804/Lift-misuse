"""Interactive ROI polygon drawer for the lift region."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from utils import draw_polygon


class ROIDrawer:
    """Handles mouse-driven polygon ROI drawing."""

    def __init__(self, window_name: str = "Draw Lift ROI") -> None:
        self.window_name = window_name
        self.points: list[tuple[int, int]] = []

    def _mouse_callback(self, event: int, x: int, y: int, flags: int, param: Any) -> None:
        del flags, param
        if event == cv2.EVENT_LBUTTONDOWN:
            self.points.append((x, y))
        elif event == cv2.EVENT_RBUTTONDOWN and self.points:
            self.points.pop()

    def draw(self, frame: np.ndarray) -> list[tuple[int, int]] | None:
        """Open interactive ROI drawer and return confirmed points or None."""
        if frame is None:
            return None

        cv2.namedWindow(self.window_name, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(self.window_name, self._mouse_callback)

        while True:
            canvas = frame.copy()
            draw_polygon(canvas, self.points)

            guide = "L-Click:add | R-Click:undo | c:confirm | r:reset | q:quit"
            cv2.putText(
                canvas,
                guide,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow(self.window_name, canvas)

            key = cv2.waitKey(20) & 0xFF
            if key == ord("c"):
                if len(self.points) >= 3:
                    cv2.destroyWindow(self.window_name)
                    return self.points.copy()
            elif key == ord("r"):
                self.points.clear()
            elif key == ord("q"):
                cv2.destroyWindow(self.window_name)
                return None


def select_roi_from_frame(frame: np.ndarray) -> list[tuple[int, int]] | None:
    """Convenience wrapper to select ROI points from a frame."""
    return ROIDrawer().draw(frame)

