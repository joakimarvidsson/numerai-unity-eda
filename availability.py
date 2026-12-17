"""Snapshot-specific label publication dates supplied by the data owner."""

import json
import re
from datetime import date
from pathlib import Path


def _unique_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate key in availability calendar")
    return result


def _day(value: object) -> date:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
        raise ValueError("Calendar dates must use YYYY-MM-DD")
    return date.fromisoformat(value)


def load_calendar(path: Path, target: str, hashes: dict[str, str]) -> dict[date, date]:
    """Check declared provenance and snapshot identity. Users verify the dates externally."""
    record = json.loads(path.read_bytes(), object_pairs_hook=_unique_keys)
    if not isinstance(record, dict) or record.get("target") != target:
        raise ValueError("Calendar must match the selected target")
    if (
        set(hashes) != {"train", "validation"}
        or any(not re.fullmatch("[0-9a-f]{64}", digest) for digest in hashes.values())
        or record.get("sha256") != hashes
    ):
        raise ValueError("Calendar must match both snapshot SHA-256 hashes")
    source = record.get("source")
    if not isinstance(source, str) or not source.strip():
        raise ValueError("Calendar requires a nonempty source")
    entries = record.get("available_on")
    if not isinstance(entries, dict):
        raise ValueError("Expected available_on mapping observation dates to publication dates")
    calendar = {_day(day): _day(release) for day, release in entries.items()}
    if any(release < day for day, release in calendar.items()):
        raise ValueError("Publication cannot precede observation")
    # Even without exchange calendars, N future sessions cannot fit in fewer
    # than N calendar days. This is a necessary condition, never proof of release.
    suffix = re.search(r"_(4|20|60)$", target)
    minimum = int(suffix[1]) if suffix else 0
    if any((release - day).days < minimum for day, release in calendar.items()):
        raise ValueError("Publication predates the target horizon")
    return calendar


def eligibility(
    day: date, calendar: dict[date, date], cutoff: date, embargo: int, training: bool
) -> bool | None:
    """Return unknown when no publication date is documented for this observation."""
    if embargo < 0:
        raise ValueError("Embargo must be nonnegative")
    release = calendar.get(day)
    if release is None:
        return None
    elapsed = (cutoff - release).days
    return elapsed > embargo if training else elapsed >= embargo
