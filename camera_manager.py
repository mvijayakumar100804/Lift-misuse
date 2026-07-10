"""Camera manager for multi-stream runtime control."""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from typing import Iterable

import config
from camera_worker import CameraWorker, CameraWorkerConfig
from utils import resolve_mac_address


@dataclass(frozen=True)
class ManagedCamera:
    camera_id: str
    source: str
    roi_path: str


def build_worker_config(
    stream_cfg: config.StreamConfig,
    args: argparse.Namespace,
    resolved_mac_address: str,
) -> CameraWorkerConfig:
    infer_size = int(args.infer_size) if args.infer_size is not None else int(args.track_imgsz)
    return CameraWorkerConfig(
        camera_id=stream_cfg.camera_id,
        source=args.source if args.source is not None and stream_cfg.camera_id in {"stream", "stream1"} else stream_cfg.source,
        roi_path=args.roi if args.roi is not None and stream_cfg.camera_id in {"stream", "stream1"} else stream_cfg.roi_path,
        model=args.model,
        person_model=args.person_model,
        input_size=args.input_size,
        infer_size=infer_size,
        backend=args.backend,
        device=args.device,
        track_timeout=args.track_timeout,
        infer_fps=args.infer_fps,
        live=args.live,
        buffer_size=args.buffer_size,
        max_lag_ms=args.max_lag_ms,
        display_scale=args.display_scale,
        display_width=args.display_width,
        display_height=args.display_height,
        display_debug=bool(getattr(config, "display_debug", False)),
        mac_address=resolved_mac_address,
        send_to_cloud=getattr(config, "send_to_cloud", True),
        cloud_async_enabled=bool(args.cloud_async_enabled),
        cloud_queue_size=args.cloud_queue_size,
        cloud_max_retries=args.cloud_max_retries,
        cloud_max_snapshot_bytes=args.cloud_max_snapshot_bytes,
        cloud_upload_max_dim=args.cloud_upload_max_dim,
    )


class CameraManager:
    """Start, track, and stop camera workers independently."""

    def __init__(self, worker_configs: Iterable[CameraWorkerConfig], logger: logging.Logger) -> None:
        self.logger = logger
        self._workers: dict[str, CameraWorker] = {}
        self._configs: dict[str, CameraWorkerConfig] = {}
        for cfg in worker_configs:
            self._configs[cfg.camera_id] = cfg
            self._workers[cfg.camera_id] = CameraWorker(cfg)

    @property
    def camera_ids(self) -> list[str]:
        return list(self._workers.keys())

    def start_all(self) -> None:
        for camera_id, worker in self._workers.items():
            self.logger.info("Starting camera %s", camera_id)
            worker.start()

    def get_worker(self, camera_id: str) -> CameraWorker | None:
        return self._workers.get(camera_id)

    def iter_workers(self) -> list[tuple[str, CameraWorker]]:
        return list(self._workers.items())

    def list_rows(self) -> list[ManagedCamera]:
        rows: list[ManagedCamera] = []
        for camera_id, cfg in self._configs.items():
            if camera_id not in self._workers:
                continue
            rows.append(ManagedCamera(camera_id=camera_id, source=cfg.source, roi_path=cfg.roi_path))
        return rows

    def remove_camera(self, camera_id: str) -> bool:
        worker = self._workers.pop(camera_id, None)
        cfg = self._configs.pop(camera_id, None)
        if worker is None or cfg is None:
            return False
        self.logger.info("Removing camera %s", camera_id)
        worker.stop(removed=True)
        return True

    def stop_all(self) -> None:
        for camera_id, worker in list(self._workers.items()):
            self.logger.info("Stopping camera %s", camera_id)
            worker.stop()

    def status_snapshot(self) -> dict[str, str]:
        snapshot: dict[str, str] = {}
        for camera_id, worker in self._workers.items():
            state = worker.get_status()
            snapshot[camera_id] = state.status
        return snapshot


def discover_worker_configs(args: argparse.Namespace, logger: logging.Logger) -> list[CameraWorkerConfig]:
    discovered = config.discover_stream_configs()
    if not discovered:
        logger.warning("No valid camera streams found in config.py")
        return []
    resolved_mac_address = resolve_mac_address(getattr(config, "mac_address", ""), logger=logger)
    return [
        build_worker_config(
            stream_cfg=stream_cfg,
            args=args,
            resolved_mac_address=resolved_mac_address,
        )
        for stream_cfg in discovered
    ]
