"""Misuse event state tracker."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class EventUpdate:
    """Result of a state-machine update."""

    event_started: bool = False
    event_closed: bool = False
    no_misuse_started: bool = False
    no_misuse_cancelled: bool = False


class MisuseEventTracker:
    """Track misuse events with a no_misuse grace close window."""

    def __init__(self, close_grace_sec: float = 5.0) -> None:
        self.close_grace_sec = float(close_grace_sec)
        self.current_state = "no_misuse"
        self.event_active = False
        self.no_misuse_since: float | None = None

    def update(self, label: str, now_monotonic: float) -> EventUpdate:
        """Update tracker state for the latest ROI label."""
        if label not in {"misuse", "no_misuse"}:
            label = "no_misuse"

        prev_state = self.current_state
        out = EventUpdate()

        if prev_state == "no_misuse" and label == "misuse":
            if not self.event_active:
                self.event_active = True
                self.no_misuse_since = None
                out.event_started = True
            elif self.no_misuse_since is not None:
                out.no_misuse_cancelled = True
                self.no_misuse_since = None

        elif prev_state == "misuse" and label == "no_misuse":
            if self.event_active and self.no_misuse_since is None:
                self.no_misuse_since = now_monotonic
                out.no_misuse_started = True

        if label == "no_misuse" and self.event_active and self.no_misuse_since is not None:
            if (now_monotonic - self.no_misuse_since) >= self.close_grace_sec:
                self.event_active = False
                self.no_misuse_since = None
                out.event_closed = True

        if label == "misuse" and self.event_active and self.no_misuse_since is not None:
            out.no_misuse_cancelled = True
            self.no_misuse_since = None

        self.current_state = label
        return out
