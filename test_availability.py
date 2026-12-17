import json
import unittest
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

from availability import eligibility, load_calendar

HASHES = {"train": "a" * 64, "validation": "b" * 64}
TARGET = "target_raw_return_20"
DAY = date(2024, 11, 29)
RELEASE = date(2024, 12, 30)


class Availability(unittest.TestCase):
    def setUp(self) -> None:
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "availability.json"
        self.record = {
            "target": TARGET,
            "sha256": HASHES,
            "source": "Release archive for test snapshot",
            "available_on": {str(DAY): str(RELEASE)},
        }

    def test_holiday_and_publication_delay(self) -> None:
        self.path.write_text(json.dumps(self.record))
        calendar = load_calendar(self.path, TARGET, HASHES)
        self.assertEqual(calendar, {DAY: RELEASE})
        # Twenty-eight calendar days elapsed on Dec 27. Publication was later.
        self.assertFalse(eligibility(DAY, calendar, date(2024, 12, 27), 0, False))
        self.assertFalse(eligibility(DAY, calendar, RELEASE, 0, True))
        self.assertTrue(eligibility(DAY, calendar, RELEASE, 0, False))
        self.assertTrue(eligibility(DAY, calendar, date(2024, 12, 31), 0, True))

    def test_embargo_and_missing_dates(self) -> None:
        calendar = {DAY: RELEASE}
        cutoff = date(2025, 1, 6)
        self.assertFalse(eligibility(DAY, calendar, cutoff, 7, True))
        self.assertTrue(eligibility(DAY, calendar, cutoff, 7, False))
        self.assertFalse(eligibility(DAY, calendar, cutoff, 8, False))
        self.assertIsNone(eligibility(date(2020, 1, 3), calendar, cutoff, 0, True))
        with self.assertRaises(ValueError):
            eligibility(DAY, calendar, cutoff, -1, True)

    def test_wrong_snapshot_or_target(self) -> None:
        self.path.write_text(json.dumps(self.record))
        for split in HASHES:
            with self.subTest(split=split), self.assertRaisesRegex(ValueError, "snapshot"):
                load_calendar(self.path, TARGET, {**HASHES, split: "c" * 64})
        with self.assertRaisesRegex(ValueError, "target"):
            load_calendar(self.path, "target_other", HASHES)

    def test_invalid_records(self) -> None:
        for change in [
            {"source": " "},
            {"sha256": {"train": HASHES["train"]}},
            {"available_on": []},
            {"available_on": {"20241129": str(RELEASE)}},
            {"available_on": {str(DAY): "2024-11-28"}},
            {"available_on": {str(DAY): None}},
        ]:
            self.path.write_text(json.dumps({**self.record, **change}))
            with self.subTest(change=change), self.assertRaises(ValueError):
                load_calendar(self.path, TARGET, HASHES)

    def test_duplicate_observation_is_ambiguous(self) -> None:
        text = json.dumps(self.record).replace(
            '"2024-11-29":', '"2024-11-29":"2024-12-27","2024-11-29":'
        )
        self.path.write_text(text)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            load_calendar(self.path, TARGET, HASHES)

    def test_implausible_release_for_forward_label(self) -> None:
        self.record["available_on"] = {str(DAY): "2024-12-05"}
        self.path.write_text(json.dumps(self.record))
        with self.assertRaisesRegex(ValueError, "horizon"):
            load_calendar(self.path, TARGET, HASHES)
