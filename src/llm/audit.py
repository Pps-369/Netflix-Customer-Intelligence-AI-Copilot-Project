"""Append-only audit log for every copilot action (JSON lines)."""
from __future__ import annotations

import json
import threading
from datetime import datetime, timezone

import pandas as pd

from src import config

_lock = threading.Lock()


def log_event(capability: str, **fields) -> dict:
    entry = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "capability": capability, **fields}
    with _lock, open(config.AUDIT_LOG, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, default=str) + "\n")
    return entry


def read_log(limit: int = 200) -> pd.DataFrame:
    if not config.AUDIT_LOG.exists():
        return pd.DataFrame()
    lines = config.AUDIT_LOG.read_text(encoding="utf-8").splitlines()[-limit:]
    rows = []
    for ln in lines:
        try:
            rows.append(json.loads(ln))
        except json.JSONDecodeError:
            continue
    return pd.DataFrame(rows[::-1])
