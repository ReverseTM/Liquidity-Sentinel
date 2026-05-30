"""Date and calendar utilities."""
import pandas as pd
import numpy as np
from config import TAX_WEEK_WINDOW_DAYS


# Key Russian tax payment dates (month, day) — ЕНП, НДС, налог на прибыль, акцизы
TAX_MONTHLY_DEADLINES = [
    (1, 28), (2, 28), (3, 28), (4, 28), (5, 28), (6, 28),
    (7, 28), (8, 28), (9, 28), (10, 28), (11, 28), (12, 28),
]
# Additional quarterly deadlines (VAT quarters)
TAX_QUARTERLY_EXTRA = [
    (1, 25), (4, 25), (7, 25), (10, 25),
]


def build_tax_calendar(start: str, end: str) -> pd.DatetimeIndex:
    """Generate all key tax payment dates between start and end."""
    dates = []
    for year in range(pd.Timestamp(start).year, pd.Timestamp(end).year + 1):
        for month, day in TAX_MONTHLY_DEADLINES:
            try:
                dates.append(pd.Timestamp(year, month, day))
            except ValueError:
                pass
        for month, day in TAX_QUARTERLY_EXTRA:
            try:
                dates.append(pd.Timestamp(year, month, day))
            except ValueError:
                pass
    return pd.DatetimeIndex(sorted(set(dates)))


def is_tax_week(date_index: pd.DatetimeIndex, window: int = TAX_WEEK_WINDOW_DAYS) -> pd.Series:
    """Return 1 if date is within `window` days of a tax payment date."""
    tax_dates = build_tax_calendar(str(date_index.min().date()), str(date_index.max().date()))
    result = pd.Series(0, index=date_index)
    for td in tax_dates:
        mask = (date_index >= td - pd.Timedelta(days=window)) & \
               (date_index <= td + pd.Timedelta(days=window))
        result[mask] = 1
    return result


def is_end_of_month(date_index: pd.DatetimeIndex, days: int = 3) -> pd.Series:
    """Return 1 for the last `days` trading days of each calendar month."""
    result = pd.Series(0, index=date_index)
    for date in date_index:
        month_end = date + pd.offsets.MonthEnd(0)
        if (month_end - date).days <= days:
            result[date] = 1
    return result


def is_end_of_quarter(date_index: pd.DatetimeIndex, days: int = 5) -> pd.Series:
    """Return 1 for the last `days` calendar days of each quarter."""
    result = pd.Series(0, index=date_index)
    quarter_ends = pd.to_datetime(
        [f"{y}-{m}-{d}" for y in range(date_index.min().year, date_index.max().year + 1)
         for m, d in [(3, 31), (6, 30), (9, 30), (12, 31)]]
    )
    for qe in quarter_ends:
        mask = (date_index >= qe - pd.Timedelta(days=days)) & (date_index <= qe)
        result[mask] = 1
    return result


def make_bdate_range(start: str, end: str) -> pd.DatetimeIndex:
    """Business day date range."""
    return pd.bdate_range(start=start, end=end)
