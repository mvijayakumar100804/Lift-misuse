"""Qt/OpenCV runtime helpers for Linux desktop environments."""

from __future__ import annotations

import importlib.util
import os
import shutil
from pathlib import Path


def _ensure_cv2_qt_fonts_dir() -> None:
    """Create cv2/qt/fonts and copy one system font when available."""
    spec = importlib.util.find_spec("cv2")
    if spec is None or not spec.origin:
        return

    cv2_dir = Path(spec.origin).resolve().parent
    qt_fonts_dir = cv2_dir / "qt" / "fonts"
    qt_fonts_dir.mkdir(parents=True, exist_ok=True)
    if any(qt_fonts_dir.iterdir()):
        return

    source_candidates = (
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"),
    )
    for src in source_candidates:
        if src.is_file():
            shutil.copy2(src, qt_fonts_dir / src.name)
            return


def configure_qt_for_opencv() -> None:
    """Set Qt defaults and provision font path used by OpenCV HighGUI."""
    if os.name != "posix":
        return

    os.environ.setdefault("QT_QPA_PLATFORM", "xcb")
    for font_dir in (
        "/usr/share/fonts/truetype/dejavu",
        "/usr/share/fonts/truetype",
        "/usr/share/fonts",
    ):
        if Path(font_dir).is_dir():
            os.environ.setdefault("QT_QPA_FONTDIR", font_dir)
            break

    try:
        _ensure_cv2_qt_fonts_dir()
    except Exception:
        # Keep startup resilient even if cv2 package layout differs.
        pass
