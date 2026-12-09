"""Job event log: every reader sees every event (F-035)."""

from __future__ import annotations

from tileupscale.events import EventLog


def test_two_readers_both_get_everything():
    log = EventLog()
    log.put({"type": "queued"})
    log.put({"type": "done"})
    for _ in range(2):
        assert [e["type"] for _, e in log.after(0, 0)] == ["queued", "done"]


def test_position_and_timeout():
    log = EventLog()
    log.put({"type": "a"})
    ((seq, _),) = log.after(0, 0)
    assert log.after(seq, 0.01) == []
    log.put({"type": "b"})
    assert [e["type"] for _, e in log.after(seq, 0)] == ["b"]


def test_bounded_keeps_newest():
    log = EventLog(maxlen=3)
    for i in range(10):
        log.put({"type": "tile", "i": i})
    log.put({"type": "done"})
    assert [e["type"] for _, e in log.after(0, 0)] == ["tile", "tile", "done"]


def test_clear_drops_old_terminal_event():
    log = EventLog()
    log.put({"type": "cancelled"})
    log.clear()
    assert log.after(0, 0) == []
    log.put({"type": "queued"})
    assert [e["type"] for _, e in log.after(0, 0)] == ["queued"]
