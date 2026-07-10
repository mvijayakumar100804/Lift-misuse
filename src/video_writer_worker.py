"""Asynchronous file I/O workers for images and video clips."""

from __future__ import annotations

import logging
import queue
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np


@dataclass
class ImageWriteJob:
    path: Path
    frame: np.ndarray
    on_done: Callable[[Path], None] | None = None


class AsyncImageWriter:
    """Background image writer to keep disk I/O off the main loop."""

    def __init__(self, logger: logging.Logger, queue_size: int = 32) -> None:
        self.logger = logger
        self._queue: queue.Queue[ImageWriteJob] = queue.Queue(maxsize=max(1, int(queue_size)))
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run, name="async-image-writer", daemon=True)
        self._dropped_jobs = 0

    def start(self) -> None:
        self._thread.start()

    def enqueue(self, job: ImageWriteJob) -> bool:
        try:
            self._queue.put_nowait(job)
            return True
        except queue.Full:
            self._dropped_jobs += 1
            self.logger.error("Image writer queue full; dropping %s", job.path.as_posix())
            return False

    def stats(self) -> dict[str, int]:
        return {"queue_size": int(self._queue.qsize()), "dropped_jobs": int(self._dropped_jobs)}

    def _run(self) -> None:
        while not self._stop_event.is_set() or not self._queue.empty():
            try:
                job = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                job.path.parent.mkdir(parents=True, exist_ok=True)
                ok = cv2.imwrite(job.path.as_posix(), job.frame)
                if not ok:
                    self.logger.error("Failed to write snapshot: %s", job.path.as_posix())
                elif job.on_done is not None:
                    job.on_done(job.path)
            except Exception as exc:
                self.logger.error("Snapshot write failed for %s: %s", job.path.as_posix(), exc)
            finally:
                self._queue.task_done()

    def shutdown(self, flush_timeout_sec: float = 5.0) -> None:
        self._stop_event.set()
        self._thread.join(timeout=max(0.5, float(flush_timeout_sec)))


@dataclass
class VideoFrameJob:
    frame: np.ndarray


class AsyncVideoWriter:
    """Background VideoWriter wrapper for non-blocking clip encoding."""

    def __init__(
        self,
        output_path: Path,
        fps: float,
        frame_size: tuple[int, int],
        logger: logging.Logger,
        queue_size: int = 128,
        fourcc: str = "mp4v",
    ) -> None:
        self.output_path = output_path
        self.logger = logger
        self._queue: queue.Queue[VideoFrameJob] = queue.Queue(maxsize=max(1, int(queue_size)))
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run, name="async-video-writer", daemon=True)
        self._writer = cv2.VideoWriter(
            output_path.as_posix(),
            cv2.VideoWriter_fourcc(*fourcc),
            float(max(1.0, fps)),
            (int(frame_size[0]), int(frame_size[1])),
        )
        self._dropped_frames = 0

    def start(self) -> None:
        self._thread.start()

    def enqueue(self, frame: np.ndarray) -> bool:
        try:
            self._queue.put_nowait(VideoFrameJob(frame=frame))
            return True
        except queue.Full:
            self._dropped_frames += 1
            return False

    def stats(self) -> dict[str, int]:
        return {"queue_size": int(self._queue.qsize()), "dropped_frames": int(self._dropped_frames)}

    def _run(self) -> None:
        while not self._stop_event.is_set() or not self._queue.empty():
            try:
                job = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                self._writer.write(job.frame)
            except Exception as exc:
                self.logger.error("Video write failed for %s: %s", self.output_path.as_posix(), exc)
            finally:
                self._queue.task_done()

    def shutdown(self, flush_timeout_sec: float = 8.0) -> None:
        self._stop_event.set()
        self._thread.join(timeout=max(0.5, float(flush_timeout_sec)))
        self._writer.release()
