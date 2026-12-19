from dataclasses import dataclass
from datetime import date, timedelta
from enum import StrEnum


class Scale(StrEnum):
    DAY = "day"
    WEEK = "week"
    MONTH = "month"


HORIZONS = {Scale.DAY: 7, Scale.WEEK: 4, Scale.MONTH: 3}


@dataclass(frozen=True)
class Target:
    scale: Scale
    lead: int
    start: date
    end: date  # Exclusive UTC boundary.


def move_month(value: date, months: int) -> date:
    year, month = divmod(value.year * 12 + value.month - 1 + months, 12)
    return date(year, month + 1, 1)


def targets(origin: date, scale: Scale) -> tuple[Target, ...]:
    """Return fully forecastable UTC periods from the daily information cutoff."""
    count = HORIZONS[scale]
    if scale == Scale.MONTH:
        first = origin if origin.day == 1 else move_month(origin, 1)
        boundaries = [move_month(first, i) for i in range(count + 1)]
    else:
        step = 1 if scale == Scale.DAY else 7
        first = origin if scale == Scale.DAY else origin + timedelta(days=-origin.weekday() % 7)
        boundaries = [first + timedelta(days=step * i) for i in range(count + 1)]
    return tuple(
        Target(scale, i + 1, start, end)
        for i, (start, end) in enumerate(zip(boundaries, boundaries[1:]))
    )
