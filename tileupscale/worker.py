"""One background thread that runs queued items one after another."""

from __future__ import annotations

import logging
import queue
import threading
from collections.abc import Callable
from typing import Any

log = logging.getLogger(__name__)


class SerialWorker:
    """Used by the web server and the MCP server, so only one job uses the GPU at a time.

    An exception in one item is logged and the next item runs. ``on_idle`` is called once
    after ``idle_s`` seconds without work.
    """

    def __init__(
        self,
        run: Callable[[Any], None],
        name: str,
        *,
        on_idle: Callable[[], None] | None = None,
        idle_s: float = 300.0,
    ) -> None:
        self.queue: queue.Queue[Any] = queue.Queue()
        self._run = run
        self._name = name
        self._on_idle = on_idle
        self._idle_s = idle_s
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None

    def alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def ensure(self) -> None:
        """Start the thread, or start a new one if it died."""
        with self._lock:
            if self.alive():
                return
            self._thread = threading.Thread(target=self._loop, name=self._name, daemon=True)
            self._thread.start()

    def put(self, item: Any) -> None:
        self.ensure()
        self.queue.put(item)

    def _loop(self) -> None:
        busy = False
        while True:
            try:
                item = self.queue.get(timeout=self._idle_s if busy else None)
            except queue.Empty:
                busy = False
                self._call(self._on_idle)
                continue
            busy = True
            try:
                self._call(self._run, item)
            finally:
                self.queue.task_done()

    @staticmethod
    def _call(fn: Callable[..., None] | None, *args: Any) -> None:
        if fn is None:
            return
        try:
            fn(*args)
        except Exception:  # noqa: BLE001 — one bad item must not stop the queue
            log.exception("background work failed")
