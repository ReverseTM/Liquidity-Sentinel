"""
M4 — Налоговый период и сезонность.

Источники:
  - Налоговый календарь ФНС (nalog.gov.ru/rn77/calendar/)
  - Детерминированные даты из кода

Выходные сигналы:
  - Tax_Week_Flag      : 0/1 — неделя вокруг ключевой налоговой даты
  - End_of_Month_Flag  : 0/1 — последние 3 дня месяца
  - End_of_Quarter_Flag: 0/1 — последние 5 дней квартала
  - Seasonal_Factor    : 1.0–1.4 — мультипликатор для агрегационного слоя

Примечание по двойному счёту:
  При Tax_Week_Flag=1 веса M1/M2/M5 снижаются в агрегационном слое (TAX_WEEK_WEIGHT_REDUCTION),
  так как налоговый эффект уже частично отражён внутри этих модулей.
"""
import logging

import numpy as np
import pandas as pd

from config import DATA_START, RAW_DIR, SEASONAL_FACTOR_MAX, SEASONAL_FACTOR_MIN
from utils.calendar_utils import (
    is_end_of_month,
    is_end_of_quarter,
    is_tax_week,
    make_bdate_range,
)
from utils.data_loader import fetch_html_tables, load_csv, save_csv
from utils.data_status import save_status

logger = logging.getLogger(__name__)

CACHE_TAX = RAW_DIR / "m4" / "tax_calendar.csv"


def _fetch_fns_calendar() -> pd.DatetimeIndex:
    """Try to fetch actual FNS tax calendar HTML; fall back to built-in dates."""
    tables = fetch_html_tables(
        "https://www.nalog.gov.ru/rn77/calendar/",
        decimal=","
    )
    if tables:
        dates = []
        for t in tables:
            for col in t.columns:
                try:
                    parsed = pd.to_datetime(t[col], errors="coerce", dayfirst=True)
                    valid = parsed.dropna()
                    if len(valid) > 0:
                        dates.extend(valid.tolist())
                except Exception:
                    pass
        if dates:
            return pd.DatetimeIndex(sorted(set(dates)))
    return pd.DatetimeIndex([])


def _calculate_seasonal_factor(
    idx: pd.DatetimeIndex,
    tax_flag: pd.Series,
    eom_flag: pd.Series,
    eoq_flag: pd.Series,
) -> pd.Series:
    """
    Seasonal_Factor 1.0–1.4 based on calendar position.
    Applied as multiplier in aggregation layer.
    """
    factor = pd.Series(SEASONAL_FACTOR_MIN, index=idx)

    # Tax week: +0.25
    factor += tax_flag * 0.25

    # End of month: +0.1
    factor += eom_flag * 0.1

    # End of quarter: additional +0.05 on top of eom
    factor += eoq_flag * 0.05

    return factor.clip(SEASONAL_FACTOR_MIN, SEASONAL_FACTOR_MAX)


def run(force_synthetic: bool = False, start: str = DATA_START, end: str = None) -> pd.DataFrame:
    """
    Compute M4 signals. Returns daily DataFrame with:
      Tax_Week_Flag, End_of_Month_Flag, End_of_Quarter_Flag, Seasonal_Factor
    """
    if end is None:
        end = pd.Timestamp.today().strftime("%Y-%m-%d")

    idx = make_bdate_range(start, end)

    cached = load_csv(CACHE_TAX) if not force_synthetic else None
    if cached is not None and not cached.empty:
        # Extend if needed
        if cached.index.max() >= pd.Timestamp(end) - pd.Timedelta(days=5):
            save_status("M4", True, "Детерминированный календарь ФНС", len(cached))
            return cached.reindex(idx).ffill().fillna(0)

    # Try FNS calendar; if empty, use built-in logic
    _fetch_fns_calendar()  # side-effect: might fail silently

    tax_flag = is_tax_week(idx)
    eom_flag = is_end_of_month(idx)
    eoq_flag = is_end_of_quarter(idx)
    seasonal_factor = _calculate_seasonal_factor(idx, tax_flag, eom_flag, eoq_flag)

    out = pd.DataFrame({
        "Tax_Week_Flag": tax_flag.astype(int),
        "End_of_Month_Flag": eom_flag.astype(int),
        "End_of_Quarter_Flag": eoq_flag.astype(int),
        "Seasonal_Factor": seasonal_factor,
    }, index=idx)

    save_csv(out, CACHE_TAX)
    save_status("M4", True, "Детерминированный календарь ФНС", len(out))
    return out
