from datetime import date

from btc_monitor.calendar import Scale, targets


def test_daily_periods_use_utc_dates_and_include_leap_day():
    days = targets(date(2024, 2, 28), Scale.DAY)
    assert len(days) == 7
    assert days[0].start == date(2024, 2, 28)
    assert days[1].start == date(2024, 2, 29)
    assert days[-1].end == date(2024, 3, 6)


def test_weeks_begin_on_monday_and_skip_an_incomplete_week():
    assert targets(date(2026, 12, 14), Scale.WEEK)[0].start == date(2026, 12, 14)
    weeks = targets(date(2026, 12, 15), Scale.WEEK)
    assert len(weeks) == 4
    assert weeks[0].start == date(2026, 12, 21)
    assert weeks[-1].end == date(2027, 1, 18)


def test_months_skip_an_incomplete_month_and_cross_years():
    assert targets(date(2026, 12, 1), Scale.MONTH)[0].start == date(2026, 12, 1)
    months = targets(date(2026, 12, 31), Scale.MONTH)
    assert [period.start.month for period in months] == [1, 2, 3]
    assert months[-1].end == date(2027, 4, 1)
