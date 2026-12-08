"""Guard against invented numbers.

The PRD requires that the root-cause agent "never states a number that was
not actually returned by a query", and the report generator must separate
facts from interpretation. `ungrounded_numbers` lists every number in a piece
of text that cannot be traced back to the evidence; callers fall back to a
template when the list is not empty.
"""
from __future__ import annotations

import re
from collections.abc import Iterable

import numpy as np
import pandas as pd

_NUM = re.compile(r"(?<![A-Za-z0-9_])[-+]?\$?\d[\d,]*(?:\.\d+)?%?")
# small integers, years and list markers are allowed without evidence
ALWAYS_OK = {str(i) for i in range(0, 13)} | {str(y) for y in range(2015, 2031)} | {"30", "60", "90", "100"}


def _candidates(v: float) -> set[str]:
    out = set()
    for val in (v, v * 100):
        for d in (0, 1, 2, 3):
            r = round(val, d)
            out.add(f"{r:.{d}f}")
            out.add(f"{r:,.{d}f}")
    return out


def allowed_numbers(evidence: Iterable) -> set[str]:
    """Every textual form (rounded 0-3 dp, as % and as fraction) of every number in the evidence."""
    allowed: set[str] = set(ALWAYS_OK)

    def add(x):
        if isinstance(x, (bool, np.bool_)):
            return
        if isinstance(x, (int, float, np.integer, np.floating)) and not pd.isna(x):
            allowed.update(_candidates(float(x)))
        elif isinstance(x, str):
            for m in _NUM.finditer(x):
                allowed.add(_norm(m.group()))

    for item in evidence:
        if isinstance(item, pd.DataFrame):
            for col in item.columns:
                for x in item[col].tolist():
                    add(x)
        elif isinstance(item, dict):
            for x in item.values():
                if isinstance(x, (list, tuple)):
                    for y in x:
                        add(y)
                elif isinstance(x, dict):
                    allowed.update(allowed_numbers([x]))
                else:
                    add(x)
        elif isinstance(item, (list, tuple)):
            allowed.update(allowed_numbers(item))
        else:
            add(item)
    return allowed


def _norm(tok: str) -> str:
    return tok.replace("$", "").replace("%", "").lstrip("+").strip()


def ungrounded_numbers(text: str, evidence: Iterable) -> list[str]:
    allowed = allowed_numbers(evidence)
    allowed |= {a.replace(",", "") for a in allowed}
    bad = []
    for m in _NUM.finditer(text or ""):
        tok = _norm(m.group())
        if not tok or tok in ALWAYS_OK:
            continue
        plain = tok.replace(",", "")
        if tok in allowed or plain in allowed:
            continue
        # tolerate rounding to fewer decimals (e.g. 24.89 -> 24.9 / 25)
        try:
            v = float(plain)
            if any(abs(v - float(a.replace(",", ""))) <= 0.5 * 10 ** -_decimals(plain)
                   for a in allowed if _is_float(a)):
                continue
        except ValueError:
            pass
        bad.append(m.group())
    return bad


def _decimals(s: str) -> int:
    return len(s.split(".")[1]) if "." in s else 0


def _is_float(s: str) -> bool:
    try:
        float(s.replace(",", ""))
        return True
    except ValueError:
        return False
