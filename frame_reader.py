"""Unified frame reader for file and live sources."""

from __future__ import annotations

import logging
import time

import cv2
import numpy as np

from frame_grabber import FrameGrabber


class FrameReader:
    """Return original decoded frames from one shared acquisition API."""

    def __init__(
        self,
        source: int | str,
        logger: logging.Logger,
        live: bool,
        buffer_size: int = 1,
        max_lag_ms: float | None = None,
        backend: str = "auto",
    ) -> None:
        self.source = source
        self.logger = logger
        self.live = bool(live)
        self.buffer_size = max(1, int(buffer_size))
        self.max_lag_ms = max_lag_ms
        self.backend = str(backend).strip().lower()

        self._cap: cv2.VideoCapture | None = None
        self._grabber: FrameGrabber | None = None

    def start(self) -> None:
        if self.live:
            self._grabber = FrameGrabber(
                source=self.source,
                logger=self.logger,
                buffer_size=self.buffer_size,
                max_lag_ms=self.max_lag_ms,
                backend=self.backend,
            )
            self._grabber.start()
            return

        if self.backend == "ffmpeg" and hasattr(cv2, "CAP_FFMPEG"):
            self._cap = cv2.VideoCapture(self.source, cv2.CAP_FFMPEG)
        elif self.backend == "gstreamer" and hasattr(cv2, "CAP_GSTREAMER"):
            self._cap = cv2.VideoCapture(self.source, cv2.CAP_GSTREAMER)
        else:
            self._cap = cv2.VideoCapture(self.source)
        if not self._cap.isOpened():
            raise RuntimeError(f"Unable to open source: {self.source}")
        try:
            self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        backend = self._cap.getBackendName() if hasattr(self._cap, "getBackendName") else "unknown"
        fps = float(self._cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self.logger.info(
            "FrameReader opened source=%s backend=%s fps=%.2f buffer_size=%d",
            self.source,
            backend,
            fps,
            self.buffer_size,
        )

    def read(self) -> np.ndarray | None:
        if self.live:
            if self._grabber is None:
                return None
            return self._grabber.read()

        if self._cap is None:
            return None
        ok, frame = self._cap.read()
        if not ok or frame is None:
            return None
        return frame

    def wait_for_first_frame(self, timeout_sec: float = 5.0) -> np.ndarray | None:
        """Wait for first decoded frame; useful for live sources during startup."""
        deadline = time.perf_counter() + max(0.1, float(timeout_sec))
        while time.perf_counter() < deadline:
            frame = self.read()
            if frame is not None:
                return frame
            time.sleep(0.005)
        return None

    def get_fps(self) -> float:
        if self.live:
            if self._grabber is None:
                return 0.0
            return float(self._grabber.get_fps() or 0.0)
        if self._cap is None:
            return 0.0
        return float(self._cap.get(cv2.CAP_PROP_FPS) or 0.0)

    def grab(self) -> bool:
        """Grab-only call used by file playback drop-frames pacing."""
        if self.live or self._cap is None:
            return False
        return bool(self._cap.grab())

    def stop(self) -> None:
        if self._grabber is not None:
            self._grabber.stop()
            self._grabber = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def get_live_stats(self) -> dict[str, int]:
        if self._grabber is None:
            return {"queue_size": 0, "drops_overwrite": 0, "read_failures": 0}
        return self._grabber.get_stats()
