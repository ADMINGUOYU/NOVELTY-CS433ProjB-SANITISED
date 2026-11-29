# file: dates.py
# Strict ISO date validation for chronological prior-art retrieval

# import for type hinting
from __future__ import annotations

# import libraries
from datetime import date, datetime


# [Function] date_string - validate and format ISO dates
def date_string(value: str) -> str:
    """
    Validate ISO dates or ISO timestamps and return the calendar date.
    """
    # Day precision is intentional: same-day public works are not prior art.
    text = str(value).strip()
    if len(text) == 10:
        parsed = date.fromisoformat(text)
    else:
        parsed = datetime.fromisoformat(text.replace('Z', '+00:00')).date()
    if parsed.isoformat() != text[:10]:
        raise ValueError(f'Expected an ISO year-month-day date, received {value!r}.')
    return parsed.isoformat()
