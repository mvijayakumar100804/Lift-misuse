"""Threaded latest-frame grabber for low-latency live sources."""

from __future__ import annotations

import logging
import os
import threading
import time

import cv2
import numpy as np


class FrameGrabber:
    """Continuously grab frames and keep only the most recent one."""

    _NO_FRAME_TIMEOUT_SEC = 5.0
    _FAST_RECONNECT_ATTEMPTS = 10
    _FAST_RECONNECT_DELAY_SEC = 0.5
    _STEADY_RECONNECT_DELAY_SEC = 1.0

    def __init__(
        self,
        source: int | str,
        logger: logging.Logger,
        buffer_size: int = 1,
        max_lag_ms: float | None = None,
        backend: str = "auto",
    ) -> None:
        self.source = source
        self.logger = logger
        self.buffer_size = max(1, int(buffer_size))
        self.max_lag_ms = max_lag_ms if (max_lag_ms is not None and max_lag_ms > 0) else None
        self.backend = str(backend).strip().lower()

        self.cap: cv2.VideoCapture | None = None
        self._capture_lock = threading.Lock()
        self._frame_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self._latest_frame: np.ndarray | None = None
        self._latest_ts: float = 0.0
        self._drops_overwrite: int = 0
        self._read_failures: int = 0
        self._connected: bool = False
        self._reconnect_attempts: int = 0
        self._disconnect_detected_at: float = 0.0
        self._reconnect_started_at: float = 0.0

    def start(self) -> None:
        """Open capture and start background grabbing thread."""
        self.cap = self._open_capture()
        if not self.cap.isOpened():
            raise RuntimeError(f"Unable to open source: {self.source}")

        self._connected = True
        self._latest_ts = time.perf_counter()
        self._log_capture_opened(initial=True)

        self._thread = threading.Thread(target=self._run, name="FrameGrabber", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stop thread and release capture."""
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        with self._capture_lock:
            if self.cap is not None:
                self.cap.release()
                self.cap = None

    def read(self) -> np.ndarray | None:
        """Return the latest frame (older frames are dropped)."""
        now = time.perf_counter()
        if self.max_lag_ms is not None:
            lag_s = self.max_lag_ms / 1000.0
            with self._frame_lock:
                latest_ts = self._latest_ts
            if latest_ts > 0 and (now - latest_ts) > lag_s:
                self._flush_capture()

        with self._frame_lock:
            return self._latest_frame

    def get_fps(self) -> float:
        """Get source FPS from capture when available."""
        with self._capture_lock:
            if self.cap is None:
                return 0.0
            return float(self.cap.get(cv2.CAP_PROP_FPS) or 0.0)

    def get_stats(self) -> dict[str, int]:
        with self._frame_lock:
            return {
                "queue_size": 1 if self._latest_frame is not None else 0,
                "drops_overwrite": int(self._drops_overwrite),
                "read_failures": int(self._read_failures),
                "connected": int(self._connected),
            }

    def _build_gstreamer_rtsp_pipeline(self, url: str) -> str:
        # Low-latency pipeline: newest frame only, no sink sync wait.
        return (
            f"rtspsrc location={url} latency=50 protocols=tcp ! "
            "rtph264depay ! h264parse ! avdec_h264 ! videoconvert ! "
            "appsink drop=true max-buffers=1 sync=false"
        )

    def _open_capture(self) -> cv2.VideoCapture:
        source_str = str(self.source).lower() if isinstance(self.source, str) else ""
        is_network = source_str.startswith("rtsp://") or source_str.startswith("http://") or source_str.startswith("https://")

        os.environ.setdefault("OPENCV_VIDEOIO_DEBUG", "0")
        os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
        os.environ.setdefault("OPENCV_FFMPEG_DEBUG", "0")
        os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "0")

        if is_network and "OPENCV_FFMPEG_CAPTURE_OPTIONS" not in os.environ:
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
                "rtsp_transport;tcp|"
                "fflags;discardcorrupt|"
                "max_delay;500000|"
                "stimeout;5000000"
            )

        cap: cv2.VideoCapture
        if is_network and self.backend == "gstreamer" and hasattr(cv2, "CAP_GSTREAMER"):
            pipeline = self._build_gstreamer_rtsp_pipeline(str(self.source))
            cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
            if not cap.isOpened() and hasattr(cv2, "CAP_FFMPEG"):
                cap = cv2.VideoCapture(self.source, cv2.CAP_FFMPEG)
        elif is_network and self.backend == "ffmpeg" and hasattr(cv2, "CAP_FFMPEG"):
            cap = cv2.VideoCapture(self.source, cv2.CAP_FFMPEG)
        elif is_network and self.backend == "auto":
            if hasattr(cv2, "CAP_GSTREAMER"):
                pipeline = self._build_gstreamer_rtsp_pipeline(str(self.source))
                cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
                if not cap.isOpened() and hasattr(cv2, "CAP_FFMPEG"):
                    cap = cv2.VideoCapture(self.source, cv2.CAP_FFMPEG)
                elif not cap.isOpened():
                    cap = cv2.VideoCapture(self.source)
            elif hasattr(cv2, "CAP_FFMPEG"):
                cap = cv2.VideoCapture(self.source, cv2.CAP_FFMPEG)
            else:
                cap = cv2.VideoCapture(self.source)
        else:
            cap = cv2.VideoCapture(self.source)

        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        return cap

    def _run(self) -> None:
        while not self._stop_event.is_set():
            with self._capture_lock:
                cap = self.cap
            if cap is None:
                if not self._attempt_reconnect():
                    return
                continue

            ok, frame = cap.read()

            if not ok or frame is None:
                with self._frame_lock:
                    self._read_failures += 1
                    last_frame_ts = self._latest_ts
                if last_frame_ts <= 0.0 or (time.perf_counter() - last_frame_ts) >= self._NO_FRAME_TIMEOUT_SEC:
                    self._mark_disconnected("Camera disconnected")
                    continue
                time.sleep(0.05)
                continue

            now = time.perf_counter()
            with self._frame_lock:
                if self._latest_frame is not None:
                    self._drops_overwrite += 1
                self._latest_frame = frame
                self._latest_ts = now
            if not self._connected:
                self._connected = True
                self._reconnect_attempts = 0
                recovered_at = time.perf_counter()
                reconnect_latency_ms = 0.0
                if self._disconnect_detected_at > 0.0:
                    reconnect_latency_ms = (recovered_at - self._disconnect_detected_at) * 1000.0
                self.logger.debug(
                    "Reconnect success timing source=%s reconnect_started_at=%.6f successful_reconnect_at=%.6f latency_ms=%.1f",
                    self.source,
                    self._reconnect_started_at,
                    recovered_at,
                    reconnect_latency_ms,
                )
                self.logger.info("Camera reconnected successfully")

    def _attempt_reconnect(self) -> bool:
        reconnect_start = time.perf_counter()
        if self._reconnect_started_at <= 0.0:
            self._reconnect_started_at = reconnect_start
        self.logger.debug(
            "Reconnect loop started source=%s disconnect_detected_at=%.6f reconnect_loop_start_at=%.6f",
            self.source,
            self._disconnect_detected_at,
            reconnect_start,
        )
        while not self._stop_event.is_set():
            self._reconnect_attempts += 1
            if self._reconnect_attempts == 1 or (self._reconnect_attempts % 5) == 0:
                self.logger.warning(
                    "Trying to reconnect... source=%s attempt=%d",
                    self.source,
                    self._reconnect_attempts,
                )
            cap, frame = self._open_capture_with_frame()
            if cap is None or frame is None:
                if cap is not None:
                    cap.release()
                delay_sec = self._get_reconnect_delay_sec()
                if self._stop_event.wait(delay_sec):
                    return False
                continue
            available_at = time.perf_counter()
            self.logger.debug(
                "Camera available timing source=%s available_at=%.6f attempt=%d",
                self.source,
                available_at,
                self._reconnect_attempts,
            )
            with self._capture_lock:
                if self._stop_event.is_set():
                    cap.release()
                    return False
                self.cap = cap
            with self._frame_lock:
                self._latest_frame = frame
                self._latest_ts = time.perf_counter()
            self._log_capture_opened(initial=False)
            return True
        return False

    def _mark_disconnected(self, message: str) -> None:
        if self._connected:
            self.logger.warning(message)
            self._disconnect_detected_at = time.perf_counter()
            self.logger.debug(
                "Disconnect detected timing source=%s disconnect_detected_at=%.6f",
                self.source,
                self._disconnect_detected_at,
            )
        self._connected = False
        with self._frame_lock:
            self._latest_frame = None
            self._latest_ts = 0.0
        with self._capture_lock:
            if self.cap is not None:
                self.cap.release()
                self.cap = None
        self._reconnect_started_at = 0.0

    def _log_capture_opened(self, initial: bool) -> None:
        with self._capture_lock:
            if self.cap is None:
                return
            backend = self.cap.getBackendName() if hasattr(self.cap, "getBackendName") else "unknown"
            fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if initial:
            self.logger.info(
                "FrameGrabber opened source=%s backend=%s fps=%.2f buffer_size=%d mode=latest-only",
                self.source,
                backend,
                fps,
                self.buffer_size,
            )
        else:
            self.logger.info(
                "FrameGrabber reopened source=%s backend=%s fps=%.2f buffer_size=%d mode=latest-only",
                self.source,
                backend,
                fps,
                self.buffer_size,
            )

    def _get_reconnect_delay_sec(self) -> float:
        if self._reconnect_attempts < self._FAST_RECONNECT_ATTEMPTS:
            return self._FAST_RECONNECT_DELAY_SEC
        return self._STEADY_RECONNECT_DELAY_SEC

    def _open_capture_with_frame(self) -> tuple[cv2.VideoCapture | None, np.ndarray | None]:
        cap = self._open_capture()
        if not cap.isOpened():
            return cap, None
        ok, frame = cap.read()
        if not ok or frame is None:
            return cap, None
        return cap, frame

    def _flush_capture(self, max_grabs: int = 30) -> None:
        dropped = 0
        last_frame: np.ndarray | None = None
        with self._capture_lock:
            if self.cap is None:
                return
            for _ in range(max_grabs):
                if not self.cap.grab():
                    break
                ok, frame = self.cap.retrieve()
                if not ok or frame is None:
                    break
                dropped += 1
                last_frame = frame
        if last_frame is not None:
            now = time.perf_counter()
            with self._frame_lock:
                if self._latest_frame is not None:
                    self._drops_overwrite += dropped
                self._latest_frame = last_frame
                self._latest_ts = now
