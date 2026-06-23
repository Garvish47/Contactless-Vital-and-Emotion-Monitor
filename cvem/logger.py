"""Session logging — append timestamped metric rows and export as JSON.

Privacy: only derived metrics are stored. No raw video/audio frames are ever
written (NFR-02). Thread-safe so the HR worker can append while the dashboard
exports.
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import asdict

from cvem.contracts import SessionRecord


class SessionLogger:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._records: list[SessionRecord] = []
        self.session_start = time.time()

    def append(self, record: SessionRecord) -> None:
        with self._lock:
            self._records.append(record)

    def count(self) -> int:
        with self._lock:
            return len(self._records)

    def to_json(self) -> str:
        with self._lock:
            payload = {
                "session_start": self.session_start,
                "exported_at": time.time(),
                "record_count": len(self._records),
                "records": [asdict(r) for r in self._records],
            }
        return json.dumps(payload, indent=2)

    def save(self, path: str) -> str:
        with open(path, "w", encoding="utf-8") as f:
            f.write(self.to_json())
        return path
