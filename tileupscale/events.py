"""Per-job event history that any number of readers can follow."""

from __future__ import annotations

import threading
from collections import deque
from typing import Any

# Old tile events fall off; the newest (including done / error) are always kept.
MAX_EVENTS = 500


class EventLog:
    """Append-only, bounded log. Readers keep their own position, so a late or
    reconnecting reader replays history instead of competing for a shared queue.
    """

    def __init__(self, maxlen: int = MAX_EVENTS) -> None:
        self._items: deque[tuple[int, dict[str, Any]]] = deque(maxlen=maxlen)
        self._seq = 0
        self._cond = threading.Condition()

    def put(self, event: dict[str, Any]) -> None:
        with self._cond:
            self._seq += 1
            self._items.append((self._seq, event))
            self._cond.notify_all()

    def clear(self) -> None:
        """Forget history (a resumed job must not replay its old ``cancelled``)."""
        with self._cond:
            self._items.clear()

    def after(self, seq: int, timeout: float) -> list[tuple[int, dict[str, Any]]]:
        """Events newer than ``seq``, waiting up to ``timeout`` seconds for one."""
        with self._cond:
            if self._seq <= seq:
                self._cond.wait_for(lambda: self._seq > seq, timeout)
            return [item for item in self._items if item[0] > seq]
