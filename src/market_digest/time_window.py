from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from typing import Self


@dataclass(frozen=True)
class WeekWindow:
    """Seven inclusive UTC calendar days ending on ``end_date`` (Finnhub date alignment).

    Articles match when their UNIX ``datetime`` is in
    ``[start_of(start_date), end_of(end_date)]`` (both inclusive in seconds).
    """

    start_date: date
    end_date: date

    @classmethod
    def last_n_calendar_days(
        cls,
        n: int = 7,
        *,
        ref: datetime | None = None,
    ) -> Self:
        if n < 1:
            raise ValueError("n must be at least 1")
        ref = ref or datetime.now(timezone.utc)
        if ref.tzinfo is None:
            raise ValueError("ref must be timezone-aware")
        ref_utc = ref.astimezone(timezone.utc)
        end_date = ref_utc.date()
        start_date = end_date - timedelta(days=n - 1)
        return cls(start_date=start_date, end_date=end_date)

    @property
    def from_date_str(self) -> str:
        return self.start_date.isoformat()

    @property
    def to_date_str(self) -> str:
        return self.end_date.isoformat()

    @property
    def start_ts_inclusive(self) -> int:
        start = datetime.combine(self.start_date, time.min, tzinfo=timezone.utc)
        return int(start.timestamp())

    @property
    def end_ts_inclusive(self) -> int:
        end = datetime.combine(self.end_date, time(23, 59, 59), tzinfo=timezone.utc)
        return int(end.timestamp())

    def contains_unix_ts(self, ts: int) -> bool:
        return self.start_ts_inclusive <= ts <= self.end_ts_inclusive
