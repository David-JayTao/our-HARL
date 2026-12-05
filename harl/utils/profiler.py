"""Lightweight wall-clock profiler for HARL training runs.

Enabled only when the environment variable ``HARL_PROFILE_JSONL`` is set.
Each call appends one JSON object to that file. The profiler is pure
instrumentation: it never alters actions, rewards, updates, or seeds.

This module is part of the reproduction harness, not of upstream HARL.
"""
import json
import os
import time


class Profiler:
    """Append-only JSONL profiler."""

    def __init__(self, filename=None):
        self.path = filename or os.environ.get("HARL_PROFILE_JSONL")
        self.fh = None
        if self.path:
            parent = os.path.dirname(os.path.abspath(self.path))
            os.makedirs(parent, exist_ok=True)
            self.fh = open(self.path, "a", buffering=1, encoding="utf-8")
        self.start = time.time()

    @property
    def enabled(self):
        return self.fh is not None

    def record(self, event, **fields):
        """Write one record. No-op when profiling is disabled."""
        if self.fh is None:
            return
        now = time.time()
        rec = {
            "event": event,
            "wall_time": now,
            "epoch": now,
            "elapsed_s": now - self.start,
        }
        rec.update(fields)
        self.fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def close(self):
        if self.fh is not None:
            self.fh.close()
            self.fh = None
