"""Progress event helpers (C-001)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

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
