"""Flask web UI for multi-camera Goods Elevator Misuse monitoring."""

from __future__ import annotations

import argparse
import socket
import logging
import signal
import threading
import time
from pathlib import Path

import cv2
from flask import Flask, Response, jsonify, render_template, request
from werkzeug.serving import BaseWSGIServer, make_server

from camera_manager import CameraManager, ManagedCamera, discover_worker_configs
from utils import (
    DEFAULT_DISPLAY_HEIGHT,
    DEFAULT_DISPLAY_WIDTH,
    load_roi_data,
    map_display_points_to_original,
    resize_with_aspect_ratio,
    resolve_roi_points_for_frame,
    save_roi,
    scale_points,
    setup_logging,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Multi-camera goods elevator misuse monitoring.")
    parser.add_argument("--source", type=str, default=None, help="Optional override for the first configured camera source.")
    parser.add_argument("--model", type=str, default=(Path(__file__).resolve().parent / "models" / "misuse_person.pt").as_posix())
    parser.add_argument("--person-model", type=str, default="yolov8n.pt")
    parser.add_argument("--roi", type=str, default=None, help="Optional override for the first configured camera ROI path.")
    parser.add_argument("--input-size", type=int, default=224)
    parser.add_argument("--track-imgsz", type=int, default=320)
    parser.add_argument("--infer-size", type=int, default=None)
    parser.add_argument("--backend", type=str, choices=["auto", "ffmpeg", "gstreamer"], default="auto")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--track-timeout", type=float, default=1.2)
    parser.add_argument("--infer-fps", type=float, default=0.0)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--buffer-size", type=int, default=1)
    parser.add_argument("--max-lag-ms", type=float, default=None)
    parser.add_argument("--display-scale", type=float, default=0.75)
    parser.add_argument("--display-width", type=int, default=DEFAULT_DISPLAY_WIDTH)
    parser.add_argument("--display-height", type=int, default=DEFAULT_DISPLAY_HEIGHT)
    parser.add_argument("--cloud-async-enabled", type=int, choices=[0, 1], default=1)
    parser.add_argument("--cloud-queue-size", type=int, default=32)
    parser.add_argument("--cloud-max-retries", type=int, default=3)
    parser.add_argument("--cloud-max-snapshot-bytes", type=int, default=900000)
    parser.add_argument("--cloud-upload-max-dim", type=int, default=1280)
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--debug", action="store_true", help="Enable Flask debug mode.")
    return parser.parse_args()


def build_camera_payload(row: ManagedCamera, manager: CameraManager) -> dict[str, object]:
    worker = manager.get_worker(row.camera_id)
    state = worker.get_status() if worker is not None else None
    return {
        "camera_id": row.camera_id,
        "source": row.source,
        "roi_path": row.roi_path,
        "status": state.status if state is not None else "Removed",
        "running": bool(state.running) if state is not None else False,
        "removed": bool(state.removed) if state is not None else True,
        "last_error": state.last_error if state is not None else "",
        "frames_processed": int(state.frames_processed) if state is not None else 0,
    }


def get_display_roi_points(
    roi_path: str,
    frame_width: int,
    frame_height: int,
    mapping: dict[str, float | int | bool],
) -> list[tuple[int, int]]:
    points = resolve_roi_points_for_frame(roi_path, frame_width, frame_height) or []
    if not points:
        return []
    return scale_points(
        points,
        scale_x=float(mapping["scale_x"]),
        scale_y=float(mapping["scale_y"]),
        offset_x=float(mapping["offset_x"]),
        offset_y=float(mapping["offset_y"]),
        clip_width=int(mapping["display_width"]),
        clip_height=int(mapping["display_height"]),
    )


def encode_frame(frame) -> bytes:
    ok, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
    if not ok:
        raise ValueError("Failed to encode frame.")
    return buffer.tobytes()


def create_app(manager: CameraManager, logger: logging.Logger) -> Flask:
    app = Flask(__name__)
    app.config["JSON_SORT_KEYS"] = False

    @app.get("/")
    def index() -> str:
        rows = [build_camera_payload(row=row, manager=manager) for row in manager.list_rows()]
        return render_template("dashboard.html", cameras=rows)

    @app.get("/api/cameras")
    def api_cameras() -> Response:
        rows = [build_camera_payload(row=row, manager=manager) for row in manager.list_rows()]
        return jsonify({"cameras": rows})

    @app.post("/api/cameras/<camera_id>/remove")
    def api_remove_camera(camera_id: str) -> Response:
        removed = manager.remove_camera(camera_id)
        status = 200 if removed else 404
        return jsonify({"ok": removed, "camera_id": camera_id}), status

    @app.get("/cameras/<camera_id>/stream")
    def camera_stream(camera_id: str) -> Response:
        def generate():
            while True:
                worker = manager.get_worker(camera_id)
                if worker is None:
                    break
                frame = worker.get_preview_frame()
                if frame is None:
                    time.sleep(0.1)
                    continue
                try:
                    payload = encode_frame(frame)
                except Exception as exc:
                    logger.warning("[%s] failed to encode preview frame: %s", camera_id, exc)
                    time.sleep(0.1)
                    continue
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + payload + b"\r\n"
                time.sleep(0.08)

        return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")

    @app.get("/api/cameras/<camera_id>/roi-editor")
    def api_roi_editor(camera_id: str) -> Response:
        worker = manager.get_worker(camera_id)
        if worker is None:
            return jsonify({"ok": False, "error": "Camera not found."}), 404

        frame = worker.get_raw_frame()
        if frame is None:
            return jsonify({"ok": False, "error": "No frame available yet. Wait for the camera to start."}), 409

        display_frame, mapping = resize_with_aspect_ratio(
            frame,
            target_w=DEFAULT_DISPLAY_WIDTH,
            target_h=DEFAULT_DISPLAY_HEIGHT,
            letterbox=True,
        )
        roi_points = get_display_roi_points(
            worker.cfg.roi_path,
            frame_width=frame.shape[1],
            frame_height=frame.shape[0],
            mapping=mapping,
        )
        return jsonify(
            {
                "ok": True,
                "camera_id": camera_id,
                "image_url": f"/api/cameras/{camera_id}/snapshot.jpg?ts={int(time.time() * 1000)}",
                "mapping": mapping,
                "points": roi_points,
                "roi_path": worker.cfg.roi_path,
                "original_frame_width": int(frame.shape[1]),
                "original_frame_height": int(frame.shape[0]),
                "display_width": int(display_frame.shape[1]),
                "display_height": int(display_frame.shape[0]),
            }
        )

    @app.get("/api/cameras/<camera_id>/snapshot.jpg")
    def api_camera_snapshot(camera_id: str) -> Response:
        worker = manager.get_worker(camera_id)
        if worker is None:
            return Response(status=404)

        frame = worker.get_raw_frame()
        if frame is None:
            return Response(status=409)

        display_frame, _ = resize_with_aspect_ratio(
            frame,
            target_w=DEFAULT_DISPLAY_WIDTH,
            target_h=DEFAULT_DISPLAY_HEIGHT,
            letterbox=True,
        )
        return Response(encode_frame(display_frame), mimetype="image/jpeg")

    @app.post("/api/cameras/<camera_id>/roi")
    def api_save_roi(camera_id: str) -> Response:
        worker = manager.get_worker(camera_id)
        if worker is None:
            return jsonify({"ok": False, "error": "Camera not found."}), 404

        payload = request.get_json(silent=True) or {}
        points = payload.get("points")
        mapping = payload.get("mapping")
        original_width = payload.get("original_frame_width")
        original_height = payload.get("original_frame_height")
        if not isinstance(points, list) or len(points) < 3:
            return jsonify({"ok": False, "error": "At least 3 ROI points are required."}), 400
        if not isinstance(mapping, dict):
            return jsonify({"ok": False, "error": "ROI mapping data is missing."}), 400
        try:
            original_width = int(original_width)
            original_height = int(original_height)
        except Exception:
            return jsonify({"ok": False, "error": "Original frame size is invalid."}), 400

        try:
            display_points = [(int(p[0]), int(p[1])) for p in points]
            points_original = map_display_points_to_original(
                display_points,
                mapping=mapping,
                original_width=original_width,
                original_height=original_height,
            )
            save_roi(
                worker.cfg.roi_path,
                points_original,
                original_frame_width=original_width,
                original_frame_height=original_height,
            )
            worker.reload_roi()
        except Exception as exc:
            logger.exception("[%s] failed to save ROI", camera_id)
            return jsonify({"ok": False, "error": str(exc)}), 500

        return jsonify({"ok": True, "camera_id": camera_id, "roi_path": worker.cfg.roi_path})

    @app.get("/api/cameras/<camera_id>/roi")
    def api_get_roi(camera_id: str) -> Response:
        worker = manager.get_worker(camera_id)
        if worker is None:
            return jsonify({"ok": False, "error": "Camera not found."}), 404

        points, original_width, original_height = load_roi_data(worker.cfg.roi_path)
        return jsonify(
            {
                "ok": True,
                "camera_id": camera_id,
                "roi_path": worker.cfg.roi_path,
                "points": points or [],
                "original_frame_width": original_width,
                "original_frame_height": original_height,
            }
        )

    return app


def configure_web_logging() -> None:
    logging.getLogger("werkzeug").setLevel(logging.ERROR)


def get_announced_urls(host: str, port: int) -> list[str]:
    normalized_host = str(host).strip()
    if normalized_host in {"0.0.0.0", "::", ""}:
        urls = [f"http://127.0.0.1:{port}", f"http://localhost:{port}"]
        try:
            local_ip = socket.gethostbyname(socket.gethostname())
        except Exception:
            local_ip = ""
        if local_ip and local_ip not in {"127.0.0.1", "0.0.0.0"}:
            urls.append(f"http://{local_ip}:{port}")
        return urls
    return [f"http://{normalized_host}:{port}"]


def install_signal_handlers(
    manager: CameraManager,
    logger: logging.Logger,
    server: BaseWSGIServer,
) -> threading.Event:
    shutdown_event = threading.Event()

    def _shutdown_components() -> None:
        logger.info("Stopping web server")
        server.shutdown()
        logger.info("Stopping camera workers")
        manager.stop_all()

    def _handle_signal(signum, frame) -> None:
        del frame
        if shutdown_event.is_set():
            return
        shutdown_event.set()
        logger.info("Signal %s received, shutting down web server and camera workers", signum)
        threading.Thread(target=_shutdown_components, name="shutdown-handler", daemon=True).start()

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)
    return shutdown_event


def main() -> None:
    args = parse_args()
    logger = setup_logging(logging.INFO)
    configure_web_logging()
    worker_configs = discover_worker_configs(args=args, logger=logger)
    if not worker_configs:
        raise RuntimeError("No valid camera streams were found in config.py")

    manager = CameraManager(worker_configs=worker_configs, logger=logger)
    app = create_app(manager=manager, logger=logger)
    server = make_server(args.host, args.port, app, threaded=True)
    shutdown_event = install_signal_handlers(manager=manager, logger=logger, server=server)

    manager.start_all()
    announced_urls = get_announced_urls(args.host, args.port)
    logger.info("Web app available at: %s", " | ".join(announced_urls))
    try:
        server.serve_forever()
    finally:
        server.server_close()
        if not shutdown_event.is_set():
            server.shutdown()
            manager.stop_all()


if __name__ == "__main__":
    main()
