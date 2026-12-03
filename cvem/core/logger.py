"""Session logging — append timestamped metric rows and export as JSON.

Privacy: only derived metrics are stored. No raw video/audio frames are ever
written (NFR-02). Thread-safe so the HR worker can append while the dashboard
exports.

**Clock boundary.** Everything upstream of this module timestamps with
`time.monotonic()` — it is immune to NTP steps and DST, which is what fusion
across modalities requires (fusion_contract.md §6). Monotonic values are
meaningless outside the process, so this module is the single place they are
converted to wall-clock epoch seconds for the exported file. Conversion happens
once at export, against an anchor captured at session start, so a long session
cannot accumulate drift between the two clocks.
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import asdict

from cvem.contracts import SessionRecord


def to_epoch(monotonic_ts: float, mono_anchor: float, epoch_anchor: float) -> float:
    """Convert a `time.monotonic()` reading to wall-clock epoch seconds."""
    return epoch_anchor + (monotonic_ts - mono_anchor)


class SessionLogger:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._records: list[SessionRecord] = []
        # Both clocks sampled together -> the offset between them is fixed for the session.
        self._mono_anchor = time.monotonic()
        self.session_start = time.time()

    def append(self, record: SessionRecord) -> None:
        """Append a record. `record.ts` is monotonic; conversion happens at export."""
        with self._lock:
            self._records.append(record)

    def count(self) -> int:
        with self._lock:
            return len(self._records)

    def to_json(self) -> str:
        with self._lock:
            rows = []
            for r in self._records:
                row = asdict(r)
                row["ts_monotonic"] = r.ts
                row["ts"] = to_epoch(r.ts, self._mono_anchor, self.session_start)
                rows.append(row)
            payload = {
                "session_start": self.session_start,
                "exported_at": time.time(),
                "record_count": len(rows),
                "records": rows,
            }
        return json.dumps(payload, indent=2)

    def save(self, path: str) -> str:
        with open(path, "w", encoding="utf-8") as f:
            f.write(self.to_json())
        return path
