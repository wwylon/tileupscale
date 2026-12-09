"""ProgressSink + CancellationToken wrappers (C-001)."""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any

from .tiling import JobCancelled

# Known progress event types (soft validate against schema.ProgressEvent).
_KNOWN_TYPES = frozenset(
    {
        "progress",
        "pass_complete",
        "tile",
        "done",
        "error",
        "paused",
        "resumed",
        "cancelled",
        "queued",
        "pre_filters",
        "loading_model",
        "filters",
        "writing",
    }
)


class CancellationToken:
    """Thin wrapper over ``threading.Event`` for cooperative cancel."""

    __slots__ = ("_event",)

    def __init__(self, event: threading.Event | None = None) -> None:
        self._event = event if event is not None else threading.Event()

    @property
    def event(self) -> threading.Event:
        return self._event

    def is_set(self) -> bool:
        return self._event.is_set()

    def set(self) -> None:
        self._event.set()

    def clear(self) -> None:
        self._event.clear()

    def raise_if_cancelled(self, message: str = "cancelled") -> None:
        if self._event.is_set():
            raise JobCancelled(message)


class PauseToken:
    """Wrapper: set means paused (matches existing UpscaleConfig.pause_event)."""

    __slots__ = ("_event",)

    def __init__(self, event: threading.Event | None = None) -> None:
        self._event = event if event is not None else threading.Event()

    @property
    def event(self) -> threading.Event:
        return self._event

    def is_paused(self) -> bool:
        return self._event.is_set()


class ProgressSink:
    """Emit progress dicts to an optional callback (CLI / SSE / no-op)."""

    __slots__ = ("_cb", "_strict")

    def __init__(
        self,
        callback: Callable[[dict[str, Any]], None] | None = None,
        *,
        strict: bool = False,
    ) -> None:
        self._cb = callback
        self._strict = strict

    def emit(self, event: dict[str, Any]) -> None:
        if not event:
            return
        et = event.get("type")
        if self._strict and et is not None and et not in _KNOWN_TYPES:
            raise ValueError(f"Unknown progress event type: {et!r}")
        if self._cb is not None:
            self._cb(event)

    def cancelled(self, *, pct: float = 0.0, message: str = "cancelled") -> None:
        self.emit({"type": "cancelled", "pct": pct, "message": message})


def emit_cancelled(
    on_progress: Callable[[dict[str, Any]], None] | None,
    *,
    pct: float = 0.0,
    message: str = "cancelled",
) -> None:
    """Shared cancelled progress emit for engine / ONNX paths."""
    ProgressSink(on_progress).cancelled(pct=pct, message=message)
