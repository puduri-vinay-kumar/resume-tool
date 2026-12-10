"""Keep every exported cell inside what spreadsheets can hold.

Excel stores at most 32,767 characters per cell and Google Sheets 50,000. Longer cells are cut or spill into the
next rows when a CSV is opened, which makes the whole table look scattered. The GitHub evidence columns
(one entry per file) easily reach 100,000+ characters, so exports pass every cell through ``fit_cell``:

* a JSON list stays valid JSON: the strongest entries are kept first and a final entry says how many were left out
* any other long text is cut with a visible marker

Nothing is lost for good: the Streamlit app keeps the full values in memory and offers them as a JSON download.
"""

from __future__ import annotations

import json
from typing import Sequence

import pandas as pd

__all__ = ["MAX_CELL_CHARS", "fit_cell", "fit_frame"]

MAX_CELL_CHARS = 32_000          # below Excel's 32,767 so a CSV round-trips through Excel unharmed
_STRENGTH_RANK = {"strong": 0, "medium": 1, "weak": 2}


def _json_list(text: str) -> list | None:
    if not text.startswith("["):
        return None
    try:
        data = json.loads(text)
    except ValueError:
        return None
    return data if isinstance(data, list) else None


def fit_cell(value: object, limit: int = MAX_CELL_CHARS) -> str:
    """``value`` as text that fits ``limit`` characters (unchanged when it already does)."""
    text = "" if value is None else str(value)
    if len(text) <= limit:
        return text

    items = _json_list(text)
    if items is not None:
        if all(isinstance(item, dict) for item in items):
            # strongest evidence first; sorted() is stable, so equal entries keep their order
            items = sorted(items, key=lambda item: _STRENGTH_RANK.get(str(item.get("strength")), 3))
        kept: list = []
        used = 2                                                    # the brackets
        reserve = 120                                               # room for the closing marker entry
        for item in items:
            size = len(json.dumps(item, ensure_ascii=False)) + 2
            if used + size > limit - reserve:
                break
            kept.append(item)
            used += size
        omitted = len(items) - len(kept)
        kept.append({"truncated": f"{omitted} of {len(items)} entries left out to fit the spreadsheet cell limit"})
        return json.dumps(kept, ensure_ascii=False)

    marker = f" ... [truncated: {len(text):,} characters]"
    return text[: limit - len(marker)] + marker


def fit_frame(frame: pd.DataFrame, columns: Sequence[str] | None = None, limit: int = MAX_CELL_CHARS) -> pd.DataFrame:
    """A copy of ``frame[columns]`` in which no cell is longer than ``limit`` characters."""
    out = frame[list(columns)].copy() if columns is not None else frame.copy()
    for name in out.columns:
        column = out[name]
        # no dtype test: string columns are "object" or "str" depending on the pandas version
        if column.map(lambda v: isinstance(v, str) and len(v) > limit).any():
            out[name] = column.map(lambda v: fit_cell(v, limit) if isinstance(v, str) else v)
    return out
