"""Reusable per-camera processing worker."""

from __future__ import annotations

import base64
import json
import logging
import math
import queue
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import requests
from ultralytics import YOLO

from event_tracker import EventUpdate, MisuseEventTracker
from frame_reader import FrameReader
from utils import (
    DEFAULT_DISPLAY_HEIGHT,
    DEFAULT_DISPLAY_WIDTH,
    build_roi_crop_cache,
    draw_polygon,
    parse_source,
    prepare_roi_crop,
    resolve_roi_points_for_frame,
    resize_with_aspect_ratio,
    scale_points,
)
from video_writer_worker import AsyncImageWriter, ImageWriteJob


BASE_DIR = Path(__file__).resolve().parent
MISUSE_IMAGE_DIR = BASE_DIR / "misuse_person_images"
EVENT_INSERT_URL = "https://api.autosecnextgen.com/VideoGateWay/api/events/InsertEvent"
EVENT_DATA_URL = "https://api.autosecnextgen.com/VideoGateWay/api/events/InsertEventData"


@dataclass
class CameraWorkerConfig:
    camera_id: str
    source: str
    roi_path: str
    model: str = (BASE_DIR / "models" / "misuse_person.pt").as_posix()
    person_model: str = "yolov8n.pt"
    input_size: int = 224
    infer_size: int = 320
    backend: str = "auto"
    device: str = "cpu"
    track_timeout: float = 1.2
    infer_fps: float = 0.0
    live: bool = False
    buffer_size: int = 1
    max_lag_ms: float | None = None
    display_scale: float = 0.75
    display_width: int = DEFAULT_DISPLAY_WIDTH
    display_height: int = DEFAULT_DISPLAY_HEIGHT
    display_debug: bool = False
    mac_address: str = ""
    send_to_cloud: bool = True
    cloud_async_enabled: bool = True
    cloud_queue_size: int = 32
    cloud_max_retries: int = 3
    cloud_max_snapshot_bytes: int = 900000
    cloud_upload_max_dim: int = 1280


@dataclass
class TrackEventState:
    event_active: bool = False
    last_seen_time: float = 0.0


@dataclass
class CloudJob:
    local_event_id: int
    snapshot_path: Path | None
    snapshot_frame: np.ndarray | None
    event_time_iso: str


@dataclass
class InferenceSnapshot:
    roi_label: str = "unknown"
    roi_conf: float = 0.0
    boxes_xyxy: list[tuple[int, int, int, int]] = field(default_factory=list)
    box_ids: list[int] = field(default_factory=list)
    updated_monotonic: float = 0.0


class AsyncCloudSender:
    """Non-blocking cloud upload worker with bounded queue and retries."""

    def __init__(
        self,
        send_fn,
        logger: logging.Logger,
        queue_size: int = 32,
        max_retries: int = 3,
        send_enabled: bool = True,
        enabled: bool = True,
    ) -> None:
        self.send_fn = send_fn
        self.logger = logger
        self.send_enabled = bool(send_enabled)
        self.enabled = bool(enabled)
        self.max_retries = max(1, int(max_retries))
        self.queue: queue.Queue[CloudJob] = queue.Queue(maxsize=max(1, int(queue_size)))
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if not self.send_enabled or not self.enabled:
            return
        self._thread = threading.Thread(target=self._run, name=f"cloud-sender-{id(self)}", daemon=True)
        self._thread.start()

    def enqueue(self, job: CloudJob) -> bool:
        if not self.send_enabled:
            self.logger.info("Cloud sending disabled; skipping local event %s", job.local_event_id)
            return False
        if not self.enabled:
            try:
                self.send_fn(job)
                return True
            except Exception as exc:
                self.logger.error("Cloud sync upload failed for local event %s: %s", job.local_event_id, exc)
                return False
        try:
            self.queue.put_nowait(job)
            return True
        except Exception:
            self.logger.error("Cloud queue is full; dropping local event %s", job.local_event_id)
            return False

    def _run(self) -> None:
        while not self._stop_event.is_set() or not self.queue.empty():
            try:
                job = self.queue.get(timeout=0.2)
            except Exception:
                continue
            try:
                last_exc: Exception | None = None
                for attempt in range(1, self.max_retries + 1):
                    try:
                        self.send_fn(job)
                        last_exc = None
                        break
                    except requests.HTTPError as exc:
                        status_code = exc.response.status_code if exc.response is not None else None
                        if status_code is not None and 400 <= status_code < 500 and status_code != 429:
                            self.logger.error(
                                "Cloud send non-retryable HTTP %s for local event %s: %s",
                                status_code,
                                job.local_event_id,
                                exc,
                            )
                            last_exc = None
                            break
                        last_exc = exc
                        self.logger.warning(
                            "Cloud send attempt %d/%d failed for %s: %s",
                            attempt,
                            self.max_retries,
                            job.local_event_id,
                            exc,
                        )
                    except Exception as exc:
                        last_exc = exc
                        self.logger.warning(
                            "Cloud send attempt %d/%d failed for %s: %s",
                            attempt,
                            self.max_retries,
                            job.local_event_id,
                            exc,
                        )
                    if attempt < self.max_retries:
                        time.sleep(min(4.0, 2.0 ** (attempt - 1)))
                if last_exc is not None:
                    self.logger.error(
                        "Cloud send failed after %d attempts for local event %s",
                        self.max_retries,
                        job.local_event_id,
                    )
            finally:
                self.queue.task_done()

    def shutdown(self, flush_timeout_sec: float = 8.0) -> None:
        if not self.enabled:
            return
        self._stop_event.set()
        deadline = time.perf_counter() + max(0.1, float(flush_timeout_sec))
        while time.perf_counter() < deadline and self.queue.unfinished_tasks != 0:
            time.sleep(0.05)
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)

    def stats(self) -> dict[str, int]:
        return {
            "queue_size": int(self.queue.qsize()),
            "unfinished_tasks": int(self.queue.unfinished_tasks),
            "enabled": int(self.enabled),
        }


class DailyMisusePersonIdAssigner:
    def __init__(self, state_path: Path) -> None:
        self.state_path = state_path
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.current_day = datetime.now().date()
        self.next_id = 1
        self.track_to_misuse_id: dict[int, int] = {}
        self._load_state()

    def _write_state(self, date_str: str, last_id: int) -> None:
        with self.state_path.open("w", encoding="utf-8") as handle:
            json.dump({"date": date_str, "last_id": int(last_id)}, handle, indent=2)

    def _load_state(self) -> None:
        today_str = self.current_day.isoformat()
        if not self.state_path.exists():
            self._write_state(today_str, 0)
            return
        try:
            with self.state_path.open("r", encoding="utf-8") as handle:
                data = json.load(handle)
            if str(data.get("date", "")) == today_str:
                self.next_id = max(1, int(data.get("last_id", 0)) + 1)
                return
        except Exception:
            pass
        self.next_id = 1
        self._write_state(today_str, 0)

    def sync_day(self) -> None:
        if datetime.now().date() == self.current_day:
            return
        self.current_day = datetime.now().date()
        self.next_id = 1
        self.track_to_misuse_id.clear()
        self._write_state(self.current_day.isoformat(), 0)

    def get_assigned_id(self, track_id: int) -> int | None:
        return self.track_to_misuse_id.get(track_id)

    def assign_if_needed(self, track_id: int, is_misuse: bool) -> int | None:
        if not is_misuse:
            return self.track_to_misuse_id.get(track_id)
        if track_id not in self.track_to_misuse_id:
            assigned_id = self.next_id
            self.track_to_misuse_id[track_id] = assigned_id
            self.next_id += 1
            self._write_state(self.current_day.isoformat(), assigned_id)
        return self.track_to_misuse_id[track_id]

    def remove_track(self, track_id: int) -> None:
        self.track_to_misuse_id.pop(track_id, None)


class DailyEventCounter:
    def __init__(self, state_path: Path) -> None:
        self.state_path = state_path
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.today = datetime.now().strftime("%Y-%m-%d")
        self.next_id = 1
        self._load()

    def _load(self) -> None:
        if not self.state_path.exists():
            self._save()
            return
        try:
            with self.state_path.open("r", encoding="utf-8") as handle:
                data = json.load(handle)
            if str(data.get("date", "")) == self.today:
                self.next_id = max(1, int(data.get("next_id", 1)))
                return
        except Exception:
            pass
        self.next_id = 1
        self._save()

    def _save(self) -> None:
        with self.state_path.open("w", encoding="utf-8") as handle:
            json.dump({"date": self.today, "next_id": int(self.next_id)}, handle, indent=2)

    def allocate_event_id(self) -> int:
        current_date = datetime.now().strftime("%Y-%m-%d")
        if current_date != self.today:
            self.today = current_date
            self.next_id = 1
        event_id = self.next_id
        self.next_id += 1
        self._save()
        return event_id


class EventManager:
    def __init__(
        self,
        camera_id: str,
        event_counter: DailyEventCounter,
        image_dir: Path,
        mac: str,
        headers: dict[str, str],
        image_writer: AsyncImageWriter,
        logger: logging.Logger,
        send_to_cloud: bool = True,
        cloud_async_enabled: bool = True,
        cloud_queue_size: int = 32,
        cloud_max_retries: int = 3,
        cloud_max_snapshot_bytes: int = 900_000,
        cloud_upload_max_dim: int = 1280,
    ) -> None:
        self.camera_id = camera_id
        self.logger = logger
        self.event_counter = event_counter
        self.image_dir = image_dir
        self.mac = mac
        self.headers = headers
        self.image_writer = image_writer
        self.tracker = MisuseEventTracker(close_grace_sec=5.0)
        self.image_dir.mkdir(parents=True, exist_ok=True)
        self.event_id = 0
        self.event_start_dt: datetime | None = None
        self.event_end_candidate_dt: datetime | None = None
        self.first_person_crop: np.ndarray | None = None
        self.display_label = "no_misuse"
        self.cloud_max_snapshot_bytes = max(50_000, int(cloud_max_snapshot_bytes))
        self.cloud_upload_max_dim = max(320, int(cloud_upload_max_dim))
        self.cloud_sender = AsyncCloudSender(
            send_fn=self._send_to_cloud,
            logger=self.logger,
            queue_size=cloud_queue_size,
            max_retries=cloud_max_retries,
            send_enabled=send_to_cloud,
            enabled=cloud_async_enabled,
        )
        self.cloud_sender.start()

    def _start_event(self, now_dt: datetime) -> None:
        self.event_id = self.event_counter.allocate_event_id()
        self.event_start_dt = now_dt
        self.event_end_candidate_dt = None
        self.first_person_crop = None
        self.logger.info("[%s] event started id=%s", self.camera_id, self.event_id)
        print(
            f"[{self.camera_id}] Goods elevator misuse {self.event_id}, "
            f"Date :-{now_dt.strftime('%d/%m/%Y')}, Starting Time :-{now_dt.strftime('%H:%M:%S')}."
        )

    def update_first_person_crop(self, raw_frame: np.ndarray) -> None:
        if not self.tracker.event_active or self.event_id == 0 or self.first_person_crop is not None:
            return
        self.first_person_crop = raw_frame.copy()

    def _build_event_image_path(self) -> Path | None:
        if self.event_start_dt is None:
            return None
        start_date = self.event_start_dt.strftime("%d-%m-%Y")
        start_time_file = self.event_start_dt.strftime("%H-%M-%S")
        return self.image_dir / f"{self.camera_id}_misuse_{self.event_id}_{start_date}_{start_time_file}.jpg"

    def save_snapshot(self, frame: np.ndarray) -> tuple[bool, Path | None]:
        out_path = self._build_event_image_path()
        if out_path is None:
            return False, None
        job = ImageWriteJob(path=out_path, frame=frame.copy())
        return self.image_writer.enqueue(job), out_path

    def _send_to_cloud(self, job: CloudJob) -> None:
        cert_path = BASE_DIR / "certs" / "raspberry-pi-cert.pem"
        key_path = BASE_DIR / "certs" / "raspberry-pi-key.pem"
        serial_no = self.mac.replace(":", "").upper()
        now = datetime.now(timezone.utc)
        event_payload = {
            "serialNO": serial_no,    #Use the serial no. is "1C1BB525469E" 
            "eventTypeID": 10, 
            "deviceTypeID": 9,
            "notes": "Alarm event",
            "eventDateTime": now.replace(microsecond=0).isoformat(),
        }
        print(event_payload)
        self.logger.info("[%s] sending cloud event payload for local_event_id=%s", self.camera_id, job.local_event_id)
        event_resp = requests.post(
            EVENT_INSERT_URL,
            json=event_payload,
            headers=self.headers,
            cert=(cert_path.as_posix(), key_path.as_posix()),
            timeout=10,
            verify=False,
        )
        event_resp.raise_for_status()
        event_id = event_resp.text.strip()
        if not event_id:
            self.logger.warning("[%s] no eventId returned from cloud API", self.camera_id)
            return

        snapshot_bytes = self._prepare_snapshot_bytes(snapshot_path=job.snapshot_path, snapshot_frame=job.snapshot_frame)
        snapshot_payload = {
            "id": 0,
            "eventId": event_id,
            "snapshot": base64.b64encode(snapshot_bytes).decode("utf-8"),
            "videoClipURL": "string",
        }
        print(snapshot_payload)
        snapshot_resp = requests.post(
            EVENT_DATA_URL,
            json=snapshot_payload,
            headers=self.headers,
            cert=(cert_path.as_posix(), key_path.as_posix()),
            timeout=10,
            verify=False,
        )
        if snapshot_resp.status_code == 413:
            self.logger.error(
                "[%s] snapshot upload rejected with 413 for local_event_id=%s",
                self.camera_id,
                job.local_event_id,
            )
            return
        snapshot_resp.raise_for_status()
        self.logger.info("[%s] snapshot uploaded for local_event_id=%s", self.camera_id, job.local_event_id)

    def _prepare_snapshot_bytes(
        self,
        snapshot_path: Path | None = None,
        snapshot_frame: np.ndarray | None = None,
    ) -> bytes:
        image: np.ndarray | None = None
        if snapshot_frame is not None:
            image = snapshot_frame
        elif snapshot_path is not None and snapshot_path.exists():
            image = cv2.imread(snapshot_path.as_posix(), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("No snapshot source available for cloud upload.")

        base = image
        h, w = base.shape[:2]
        if max(h, w) > self.cloud_upload_max_dim:
            scale = float(self.cloud_upload_max_dim) / float(max(h, w))
            base = cv2.resize(
                base,
                (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                interpolation=cv2.INTER_AREA,
            )

        best: bytes | None = None
        for quality in (85, 78, 72, 66, 60, 55):
            ok, enc = cv2.imencode(".jpg", base, [cv2.IMWRITE_JPEG_QUALITY, quality])
            if not ok:
                continue
            best = enc.tobytes()
            if len(best) <= self.cloud_max_snapshot_bytes:
                return best
        if best is None:
            raise ValueError("Failed to encode snapshot.")
        return best

    def _enqueue_cloud_send(self, snapshot_path: Path | None, snapshot_frame: np.ndarray) -> bool:
        if self.event_start_dt is None:
            return False
        return self.cloud_sender.enqueue(
            CloudJob(
                local_event_id=self.event_id,
                snapshot_path=snapshot_path,
                snapshot_frame=snapshot_frame,
                event_time_iso=self.event_start_dt.replace(microsecond=0).isoformat(),
            )
        )

    def _close_event(self) -> None:
        if self.event_end_candidate_dt is None:
            return
        self.logger.info("[%s] event closed id=%s", self.camera_id, self.event_id)
        print(
            f"[{self.camera_id}] Goods elevator misuse {self.event_id}, "
            f"Date :-{self.event_end_candidate_dt.strftime('%d/%m/%Y')}, "
            f"Ending Time :-{self.event_end_candidate_dt.strftime('%H:%M:%S')}."
        )
        self.event_id = 0
        self.event_start_dt = None
        self.event_end_candidate_dt = None
        self.first_person_crop = None

    def process_frame(self, label: str, raw_frame: np.ndarray) -> EventUpdate:
        now_dt = datetime.now()
        update = self.tracker.update(label, time.monotonic())
        prev_state = self.display_label
        self.display_label = "misuse" if label == "misuse" else "no_misuse"

        if prev_state == "no_misuse" and label == "misuse" and update.event_started:
            self._start_event(now_dt)
            snapshot_frame = raw_frame.copy()
            self.first_person_crop = snapshot_frame.copy()
            snapshot_enqueued, snapshot_path = self.save_snapshot(snapshot_frame)
            cloud_enqueued = self._enqueue_cloud_send(snapshot_path=snapshot_path, snapshot_frame=snapshot_frame)
            self.logger.info(
                "[%s] snapshot queued=%s cloud queued=%s event_id=%s",
                self.camera_id,
                snapshot_enqueued,
                cloud_enqueued,
                self.event_id,
            )

        if update.no_misuse_started and self.event_id != 0:
            self.event_end_candidate_dt = now_dt
        elif update.no_misuse_cancelled:
            self.event_end_candidate_dt = None

        if self.tracker.event_active:
            self.update_first_person_crop(raw_frame)

        if update.event_closed:
            self._close_event()
            self.display_label = "no_misuse"

        return update

    def shutdown(self) -> None:
        self.cloud_sender.shutdown(flush_timeout_sec=8.0)

    def stats(self) -> dict[str, int]:
        cloud = self.cloud_sender.stats()
        return {
            "cloud_queue_size": int(cloud.get("queue_size", 0)),
            "cloud_unfinished_tasks": int(cloud.get("unfinished_tasks", 0)),
        }


class FilePlaybackClock:
    def __init__(self, enabled: bool, fps: float) -> None:
        self.enabled = bool(enabled)
        self.fps = normalize_source_fps(fps)
        self.start_time = time.perf_counter()
        self.frame_index = 0
        self.frame_interval = 1.0 / self.fps

    def sync_after_frame(self) -> int:
        if not self.enabled:
            return 0
        self.frame_index += 1
        expected_t = self.start_time + (self.frame_index * self.frame_interval)
        now = time.perf_counter()
        if now < expected_t:
            time.sleep(expected_t - now)
            return 0
        lag_sec = now - expected_t
        return max(0, int(lag_sec / self.frame_interval))

    def advance_skipped_frame(self) -> None:
        if self.enabled:
            self.frame_index += 1


def normalize_source_fps(fps: float, fallback: float = 25.0) -> float:
    value = float(fps or 0.0)
    if not math.isfinite(value) or value <= 0.0:
        return float(fallback)
    return value


def is_door_restrictive() -> bool:
    return True


def is_file_source(source_arg: str, parsed_source: int | str) -> bool:
    if isinstance(parsed_source, int):
        return False
    src = str(source_arg).strip()
    src_lower = src.lower()
    if src_lower.startswith("rtsp://") or src_lower.startswith("http://") or src_lower.startswith("https://"):
        return False
    return Path(src).exists() or Path(src).suffix.lower() in {
        ".mp4",
        ".avi",
        ".mov",
        ".mkv",
        ".m4v",
        ".webm",
        ".mpg",
        ".mpeg",
    }


def is_live_source(source_arg: str, parsed_source: int | str, force_live: bool) -> bool:
    if force_live:
        return True
    if isinstance(parsed_source, int):
        return True
    src = str(source_arg).strip().lower()
    return src.startswith("rtsp://") or src.startswith("http://") or src.startswith("https://")


def ensure_model_ready(model_path: Path) -> None:
    if not model_path.exists() or model_path.stat().st_size == 0:
        raise FileNotFoundError(f"Model file '{model_path.as_posix()}' is missing or empty.")


@dataclass
class CameraRuntimeState:
    status: str = "Starting"
    running: bool = False
    removed: bool = False
    last_error: str = ""
    frames_processed: int = 0
    last_frame_monotonic: float = 0.0


class CameraWorker:
    """Process one camera source independently and expose latest preview frame."""

    def __init__(self, cfg: CameraWorkerConfig) -> None:
        self.cfg = cfg
        self.logger = logging.getLogger(f"goods_elevator_misuse.{cfg.camera_id}")
        self.stop_event = threading.Event()
        self._roi_reload_event = threading.Event()
        self._thread = threading.Thread(target=self._run, name=f"camera-worker-{cfg.camera_id}", daemon=True)
        self._state_lock = threading.Lock()
        self._preview_lock = threading.Lock()
        self._raw_lock = threading.Lock()
        self._state = CameraRuntimeState()
        self._latest_preview: np.ndarray | None = None
        self._latest_raw: np.ndarray | None = None
        self._window_size = (
            max(320, int(round(cfg.display_width * max(0.1, float(cfg.display_scale))))),
            max(240, int(round(cfg.display_height * max(0.1, float(cfg.display_scale))))),
        )

    def start(self) -> None:
        self.logger.info("[%s] worker starting source=%s roi=%s", self.cfg.camera_id, self.cfg.source, self.cfg.roi_path)
        self._thread.start()

    def stop(self, removed: bool = False) -> None:
        if removed:
            self._set_state(status="Removed", removed=True)
        self.stop_event.set()
        if self._thread.is_alive():
            self._thread.join(timeout=3.0)
        self.logger.info("[%s] worker stopped", self.cfg.camera_id)

    def reload_roi(self) -> None:
        self.logger.info("[%s] ROI reload requested: %s", self.cfg.camera_id, self.cfg.roi_path)
        self._roi_reload_event.set()

    def get_status(self) -> CameraRuntimeState:
        with self._state_lock:
            return CameraRuntimeState(
                status=self._state.status,
                running=self._state.running,
                removed=self._state.removed,
                last_error=self._state.last_error,
                frames_processed=self._state.frames_processed,
                last_frame_monotonic=self._state.last_frame_monotonic,
            )

    def get_preview_frame(self) -> np.ndarray | None:
        with self._preview_lock:
            return None if self._latest_preview is None else self._latest_preview.copy()

    def get_raw_frame(self) -> np.ndarray | None:
        with self._raw_lock:
            return None if self._latest_raw is None else self._latest_raw.copy()

    def _set_state(self, **kwargs: object) -> None:
        with self._state_lock:
            for key, value in kwargs.items():
                setattr(self._state, key, value)

    def _update_frame_caches(self, raw_frame: np.ndarray, preview_frame: np.ndarray) -> None:
        with self._raw_lock:
            self._latest_raw = raw_frame.copy()
        with self._preview_lock:
            self._latest_preview = preview_frame.copy()
        with self._state_lock:
            self._state.frames_processed += 1
            self._state.last_frame_monotonic = time.monotonic()

    def _run(self) -> None:
        reader: FrameReader | None = None
        image_writer: AsyncImageWriter | None = None
        event_manager: EventManager | None = None
        try:
            ensure_model_ready(Path(self.cfg.model))
            cls_model = YOLO(self.cfg.model)
            person_model = YOLO(self.cfg.person_model)
            debug_display = bool(self.cfg.display_debug)

            source = parse_source(self.cfg.source)
            source_is_live = is_live_source(self.cfg.source, source, self.cfg.live)
            source_is_file = is_file_source(self.cfg.source, source) and not source_is_live
            pacing_fps = 25.0
            reader = None
            while not self.stop_event.is_set() and reader is None:
                try:
                    candidate = FrameReader(
                        source=source,
                        logger=self.logger,
                        live=source_is_live,
                        buffer_size=self.cfg.buffer_size,
                        max_lag_ms=self.cfg.max_lag_ms,
                        backend=self.cfg.backend,
                    )
                    candidate.start()
                    reader = candidate
                    pacing_fps = normalize_source_fps(candidate.get_fps())
                except Exception as exc:
                    self._set_state(status="Disconnected", last_error=str(exc), running=False)
                    self.logger.warning("[%s] open failed, retrying: %s", self.cfg.camera_id, exc)
                    if self.stop_event.wait(1.0):
                        return

            if reader is None:
                return

            source_type = "video_file" if source_is_file else "live_stream"
            pacing_log_value = f"{pacing_fps:.2f}" if source_is_file else "disabled"
            self.logger.info(
                "[%s] source_type=%s fps_used_for_pacing=%s",
                self.cfg.camera_id,
                source_type,
                pacing_log_value,
            )

            image_writer = AsyncImageWriter(logger=self.logger, queue_size=32)
            image_writer.start()
            state_dir = BASE_DIR / "config"
            event_manager = EventManager(
                camera_id=self.cfg.camera_id,
                event_counter=DailyEventCounter(state_dir / f"{self.cfg.camera_id}_misuse_event_state.json"),
                image_dir=MISUSE_IMAGE_DIR / self.cfg.camera_id,
                mac=self.cfg.mac_address,
                headers={"Content-Type": "application/json"},
                image_writer=image_writer,
                logger=self.logger,
                send_to_cloud=self.cfg.send_to_cloud,
                cloud_async_enabled=self.cfg.cloud_async_enabled,
                cloud_queue_size=self.cfg.cloud_queue_size,
                cloud_max_retries=self.cfg.cloud_max_retries,
                cloud_max_snapshot_bytes=self.cfg.cloud_max_snapshot_bytes,
                cloud_upload_max_dim=self.cfg.cloud_upload_max_dim,
            )
            misuse_id_assigner = DailyMisusePersonIdAssigner(state_dir / f"{self.cfg.camera_id}_misuse_id_state.json")
            file_clock = FilePlaybackClock(enabled=source_is_file, fps=pacing_fps)

            roi_points: list[tuple[int, int]] | None = None
            roi_polygon_np: np.ndarray | None = None
            roi_frame_size: tuple[int, int] | None = None
            roi_rect_cache: tuple[int, int, int, int] | None = None
            roi_mask_cache: np.ndarray | None = None
            event_states: dict[int, TrackEventState] = {}
            latest_inference = InferenceSnapshot()
            infer_period = 0.0 if float(self.cfg.infer_fps) <= 0.0 else 1.0 / max(0.5, float(self.cfg.infer_fps))
            last_infer_at = 0.0
            last_live_frame_ref: np.ndarray | None = None
            self._set_state(status="Running", running=True, last_error="")

            while not self.stop_event.is_set():
                misuse_id_assigner.sync_day()
                frame = reader.read()
                live_stats = reader.get_live_stats()
                connected = bool(live_stats.get("connected", 1))
                self._set_state(status="Running" if connected else "Reconnecting", running=True)
                if frame is None:
                    if source_is_live:
                        if not connected:
                            self._set_state(status="Reconnecting", running=True)
                        self.stop_event.wait(0.02)
                        continue
                    self._set_state(status="Stopped", running=False)
                    break
                if source_is_live and frame is last_live_frame_ref:
                    self.stop_event.wait(0.01)
                    continue
                last_live_frame_ref = frame

                if self._roi_reload_event.is_set():
                    roi_points = None
                    roi_polygon_np = None
                    roi_frame_size = None
                    roi_rect_cache = None
                    roi_mask_cache = None
                    self._roi_reload_event.clear()
                    self.logger.info("[%s] ROI cache cleared for reload", self.cfg.camera_id)

                frame_h, frame_w = frame.shape[:2]
                frame_size = (frame_w, frame_h)
                if roi_points is None or roi_frame_size != frame_size:
                    roi_points = resolve_roi_points_for_frame(self.cfg.roi_path, frame_w, frame_h)
                    roi_frame_size = frame_size
                    if roi_points:
                        roi_rect_cache, roi_mask_cache = build_roi_crop_cache(roi_points, frame.shape)
                        roi_polygon_np = np.array(roi_points, dtype=np.int32)
                        self.logger.info("[%s] ROI loaded from %s", self.cfg.camera_id, self.cfg.roi_path)
                    else:
                        roi_rect_cache, roi_mask_cache, roi_polygon_np = None, None, None
                        self._set_state(status="ROI Missing", running=True)

                roi_crop, roi_rect = prepare_roi_crop(
                    frame,
                    roi_points or [],
                    roi_rect=roi_rect_cache,
                    roi_mask=roi_mask_cache,
                )

                now_mono = time.perf_counter()
                should_infer = infer_period <= 0.0 or (now_mono - last_infer_at) >= infer_period
                if should_infer and roi_crop is not None and roi_rect is not None:
                    latest_inference = self._infer_once(
                        cls_model=cls_model,
                        person_model=person_model,
                        roi_crop=roi_crop,
                        roi_rect=roi_rect,
                    )
                    last_infer_at = now_mono

                roi_label = latest_inference.roi_label if roi_points else "no_misuse"
                roi_conf = latest_inference.roi_conf if roi_points else 0.0
                seen_ids: set[int] = set()
                track_draw_data: list[tuple[int, int, int, int, tuple[int, int, int], int | None]] = []
                now_ts = time.time()

                if latest_inference.box_ids and roi_points and roi_polygon_np is not None:
                    for box, track_id in zip(latest_inference.boxes_xyxy, latest_inference.box_ids):
                        x1, y1, x2, y2 = map(int, box)
                        cx = int((x1 + x2) / 2)
                        cy = int((y1 + y2) / 2)
                        inside_roi = cv2.pointPolygonTest(roi_polygon_np, (float(cx), float(cy)), False) >= 0
                        existing_misuse_id = misuse_id_assigner.get_assigned_id(track_id)
                        if (not inside_roi) and (existing_misuse_id is None):
                            continue

                        seen_ids.add(track_id)
                        state = event_states.get(track_id, TrackEventState())
                        state.last_seen_time = now_ts
                        event_condition = inside_roi and (roi_label == "misuse") and is_door_restrictive()
                        state.event_active = bool(event_condition)
                        misuse_person_id = misuse_id_assigner.assign_if_needed(track_id, event_condition)
                        event_states[track_id] = state
                        color = (0, 0, 255) if state.event_active else (255, 0, 0)
                        track_draw_data.append((x1, y1, x2, y2, color, misuse_person_id))

                event_manager.process_frame("misuse" if roi_label == "misuse" else "no_misuse", frame)
                stale_ids = [
                    tid
                    for tid, state in event_states.items()
                    if tid not in seen_ids and (now_ts - state.last_seen_time > self.cfg.track_timeout)
                ]
                for stale_id in stale_ids:
                    del event_states[stale_id]
                    misuse_id_assigner.remove_track(stale_id)

                preview = self._build_preview(
                    frame=frame,
                    roi_points=roi_points,
                    track_draw_data=track_draw_data,
                    roi_label=event_manager.display_label,
                    roi_conf=roi_conf,
                    debug_display=debug_display,
                )
                self._update_frame_caches(raw_frame=frame, preview_frame=preview)
                frames_to_skip = file_clock.sync_after_frame()
                while frames_to_skip > 0 and reader.grab():
                    file_clock.advance_skipped_frame()
                    frames_to_skip -= 1

        except Exception as exc:
            self.logger.exception("[%s] worker failed: %s", self.cfg.camera_id, exc)
            self._set_state(status="Disconnected", running=False, last_error=str(exc))
        finally:
            if event_manager is not None:
                event_manager.shutdown()
            if image_writer is not None:
                image_writer.shutdown(flush_timeout_sec=5.0)
            if reader is not None:
                reader.stop()
            if not self.get_status().removed:
                final_status = "Stopped" if self.stop_event.is_set() else self.get_status().status
                self._set_state(status=final_status, running=False)

    def _infer_once(
        self,
        cls_model: YOLO,
        person_model: YOLO,
        roi_crop: np.ndarray,
        roi_rect: tuple[int, int, int, int],
    ) -> InferenceSnapshot:
        roi_label = "unknown"
        roi_conf = 0.0
        resized = cv2.resize(roi_crop, (self.cfg.input_size, self.cfg.input_size), interpolation=cv2.INTER_LINEAR)
        cls_result = cls_model.predict(
            source=resized,
            imgsz=self.cfg.input_size,
            device=self.cfg.device,
            verbose=False,
        )[0]
        if cls_result.probs is not None:
            top1 = int(cls_result.probs.top1)
            roi_conf = float(cls_result.probs.top1conf)
            names = cls_result.names if isinstance(cls_result.names, dict) else cls_model.names
            roi_label = names[top1] if isinstance(names, dict) and top1 in names else str(top1)

        boxes_xyxy: list[tuple[int, int, int, int]] = []
        box_ids: list[int] = []
        rx, ry, _, _ = roi_rect
        track_result = person_model.track(
            source=roi_crop,
            persist=True,
            classes=[0],
            tracker="bytetrack.yaml",
            imgsz=self.cfg.infer_size,
            device=self.cfg.device,
            verbose=False,
        )[0]
        if track_result.boxes is not None and track_result.boxes.id is not None:
            boxes_np = track_result.boxes.xyxy.cpu().numpy().astype(int)
            ids_np = track_result.boxes.id.cpu().numpy().astype(int)
            boxes_xyxy = [
                (int(box[0] + rx), int(box[1] + ry), int(box[2] + rx), int(box[3] + ry))
                for box in boxes_np
            ]
            box_ids = [int(track_id) for track_id in ids_np.tolist()]

        return InferenceSnapshot(
            roi_label=roi_label,
            roi_conf=roi_conf,
            boxes_xyxy=boxes_xyxy,
            box_ids=box_ids,
            updated_monotonic=time.monotonic(),
        )

    def _build_preview(
        self,
        frame: np.ndarray,
        roi_points: list[tuple[int, int]] | None,
        track_draw_data: list[tuple[int, int, int, int, tuple[int, int, int], int | None]],
        roi_label: str,
        roi_conf: float,
        debug_display: bool,
    ) -> np.ndarray:
        display, display_mapping = resize_with_aspect_ratio(
            frame,
            target_w=self._window_size[0],
            target_h=self._window_size[1],
            letterbox=True,
        )
        if roi_points:
            roi_points_display = scale_points(
                roi_points,
                float(display_mapping["scale_x"]),
                float(display_mapping["scale_y"]),
                offset_x=float(display_mapping["offset_x"]),
                offset_y=float(display_mapping["offset_y"]),
                clip_width=int(display.shape[1]),
                clip_height=int(display.shape[0]),
            )
            draw_polygon(display, roi_points_display, color=(0, 255, 255))

        scale_x = float(display_mapping["scale_x"])
        scale_y = float(display_mapping["scale_y"])
        offset_x = float(display_mapping["offset_x"])
        offset_y = float(display_mapping["offset_y"])
        clip_w = int(display.shape[1])
        clip_h = int(display.shape[0])
        for x1, y1, x2, y2, color, misuse_person_id in track_draw_data:
            x1d = min(max(int(round((float(x1) * scale_x) + offset_x)), 0), max(0, clip_w - 1))
            y1d = min(max(int(round((float(y1) * scale_y) + offset_y)), 0), max(0, clip_h - 1))
            x2d = min(max(int(round((float(x2) * scale_x) + offset_x)), 0), max(0, clip_w - 1))
            y2d = min(max(int(round((float(y2) * scale_y) + offset_y)), 0), max(0, clip_h - 1))
            cv2.rectangle(display, (x1d, y1d), (x2d, y2d), color, 2)
            if misuse_person_id is not None:
                cv2.putText(
                    display,
                    f"Misuse Person id {misuse_person_id}",
                    (x1d, max(20, y1d - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    color,
                    2,
                    cv2.LINE_AA,
                )

        color_roi = (0, 0, 255) if roi_label == "misuse" else (0, 255, 0)
        cv2.putText(
            display,
            f"{self.cfg.camera_id} | ROI Label: {roi_label} | Conf: {roi_conf:.2f}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color_roi,
            2,
            cv2.LINE_AA,
        )
        if debug_display:
            cv2.putText(
                display,
                f"Source: {self.cfg.source}",
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 0),
                1,
                cv2.LINE_AA,
            )
        return display
