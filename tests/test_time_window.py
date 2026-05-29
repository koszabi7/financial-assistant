from __future__ import annotations

from datetime import date, datetime, timezone

import pytest

from market_digest.time_window import WeekWindow


def test_week_window_seven_inclusive_days() -> None:
    ref = datetime(2026, 5, 14, 15, 30, tzinfo=timezone.utc)
    w = WeekWindow.last_n_calendar_days(7, ref=ref)
    assert w.start_date == date(2026, 5, 8)
    assert w.end_date == date(2026, 5, 14)
    assert w.from_date_str == "2026-05-08"
    assert w.to_date_str == "2026-05-14"


def test_contains_unix_ts_boundaries() -> None:
    w = WeekWindow(start_date=date(2026, 5, 8), end_date=date(2026, 5, 14))
    assert w.contains_unix_ts(w.start_ts_inclusive)
    assert w.contains_unix_ts(w.end_ts_inclusive)
    assert not w.contains_unix_ts(w.start_ts_inclusive - 1)
    assert not w.contains_unix_ts(w.end_ts_inclusive + 1)


def test_ref_must_be_timezone_aware() -> None:
    naive = datetime(2026, 5, 14, 12, 0)
    with pytest.raises(ValueError, match="timezone-aware"):
        WeekWindow.last_n_calendar_days(7, ref=naive)
