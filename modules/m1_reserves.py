"""
M1 — Усреднение обязательных резервов.

Источники:
  - CBR RReserves Excel (корсчета, обязательные резервы)
  - RUONIA (cbr.ru/hd_base/ruonia/)

Выходные сигналы:
  - MAD_score_spread   : нормализованный спред (факт − норматив)
  - MAD_score_RUONIA   : нормализованная ставка RUONIA
  - Flag_EndOfPeriod   : 0/1 последние 5 дней периода усреднения
"""
import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd

from config import (
    CBR_RESERVES_URL, CBR_RUONIA_URL, DATA_START, END_OF_PERIOD_DAYS,
    RANDOM_SEED, RAW_DIR
)
from utils.data_loader import fetch_excel, fetch_html_tables, load_csv, save_csv
from utils.data_status import save_status
from utils.mad_normalizer import clip_mad, mad_normalize

logger = logging.getLogger(__name__)

CACHE_RESERVES = RAW_DIR / "m1" / "reserves.csv"
CACHE_RUONIA = RAW_DIR / "m1" / "ruonia.csv"


# ── Real data fetchers ────────────────────────────────────────────────────────

def _fetch_reserves() -> pd.DataFrame:
    """Download CBR reserves Excel and parse into tidy DataFrame."""
    df = fetch_excel(CBR_RESERVES_URL, cache_path=RAW_DIR / "m1" / "reserves_raw.xlsx",
                     header=3)
    if df is None:
        return pd.DataFrame()
    try:
        # CBR reserves file: col 0 = дата, col 1 = корсчета (факт), col 2 = ОР усреднение, col 3 = ОР учётные
        df = df.iloc[:, :4].copy()
        df.columns = ["date", "actual_balances", "required_averaging", "required_accounting"]
        df["date"] = pd.to_datetime(df["date"], errors="coerce", dayfirst=True)
        df = df.dropna(subset=["date"]).set_index("date").sort_index()
        for col in ["actual_balances", "required_averaging", "required_accounting"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.dropna()
        return df
    except Exception as e:
        logger.warning("Reserves parse error: %s", e)
        return pd.DataFrame()


def _fetch_ruonia() -> pd.DataFrame:
    """Fetch RUONIA from CBR HTML table."""
    tables = fetch_html_tables(CBR_RUONIA_URL, decimal=",", thousands=" ")
    if not tables:
        return pd.DataFrame()
    try:
        df = tables[0].copy()
        # Typically: дата, ставка RUONIA, ...
        df.columns = [str(c).strip() for c in df.columns]
        date_col = df.columns[0]
        rate_col = df.columns[1]
        df = df[[date_col, rate_col]].copy()
        df.columns = ["date", "ruonia"]
        df["date"] = pd.to_datetime(df["date"], errors="coerce", dayfirst=True)
        df["ruonia"] = pd.to_numeric(df["ruonia"], errors="coerce")
        df = df.dropna().set_index("date").sort_index()
        return df
    except Exception as e:
        logger.warning("RUONIA parse error: %s", e)
        return pd.DataFrame()


# ── Synthetic data generator ──────────────────────────────────────────────────

def _generate_synthetic(start: str = DATA_START, end: str = None) -> tuple:
    """Generate realistic synthetic reserves & RUONIA data with stress episodes."""
    rng = np.random.default_rng(RANDOM_SEED)
    if end is None:
        end = pd.Timestamp.today().strftime("%Y-%m-%d")

    # Monthly business dates for reserves
    dates_m = pd.bdate_range(start=start, end=end, freq="BMS")  # beginning of month
    n_m = len(dates_m)

    # Base parameters
    base_actual = 4500.0   # млрд руб
    base_required = 3800.0

    # Generate spread with autocorrelation
    spread = np.zeros(n_m)
    spread[0] = base_actual - base_required
    for i in range(1, n_m):
        spread[i] = 0.85 * spread[i - 1] + rng.normal(0, 150)

    # Inject stress episodes
    stress_map = {
        ("2014-11-01", "2015-02-28"): (800, 400),
        ("2022-02-21", "2022-04-30"): (1200, 500),
        ("2023-07-15", "2023-10-15"): (600, 300),
    }
    for (s, e_), (peak, noise) in stress_map.items():
        s_ts, e_ts = pd.Timestamp(s), pd.Timestamp(e_)
        mask = (dates_m >= s_ts) & (dates_m <= e_ts)
        spread[mask] += peak + rng.normal(0, noise, mask.sum())

    actual = base_actual + spread
    required = np.full(n_m, base_required) + rng.normal(0, 50, n_m)

    reserves_df = pd.DataFrame({
        "actual_balances": actual,
        "required_averaging": required,
        "required_accounting": required * 0.1,
    }, index=dates_m)

    # Daily RUONIA
    dates_d = pd.bdate_range(start=start, end=end)
    n_d = len(dates_d)
    ruonia = np.zeros(n_d)
    ruonia[0] = 7.5  # base rate
    for i in range(1, n_d):
        ruonia[i] = 0.998 * ruonia[i - 1] + rng.normal(0, 0.05)
        ruonia[i] = max(0.5, ruonia[i])

    for (s, e_), (peak, _) in stress_map.items():
        s_ts, e_ts = pd.Timestamp(s), pd.Timestamp(e_)
        mask = (dates_d >= s_ts) & (dates_d <= e_ts)
        ruonia[mask] += peak / 150.0

    ruonia = np.clip(ruonia, 4.0, 22.0)
    ruonia_df = pd.DataFrame({"ruonia": ruonia}, index=dates_d)

    return reserves_df, ruonia_df


# ── Module public API ─────────────────────────────────────────────────────────

def run(force_synthetic: bool = False) -> pd.DataFrame:
    """
    Compute M1 signals. Returns daily DataFrame with:
      MAD_score_spread, MAD_score_RUONIA, Flag_EndOfPeriod
    """
    # --- load reserves ---
    if force_synthetic:
        # Demo mode: skip HTTP entirely
        logger.info("M1: demo mode — generating synthetic data")
        reserves, ruonia = _generate_synthetic()
        save_status("M1", False, "Синтетические данные (demo-режим)")
    else:
        reserves = load_csv(CACHE_RESERVES)
        if reserves is None or reserves.empty:
            reserves = _fetch_reserves()
            if reserves.empty:
                logger.info("M1: using synthetic reserves")
                reserves, ruonia = _generate_synthetic()
                save_csv(reserves, CACHE_RESERVES)
                save_csv(ruonia, CACHE_RUONIA)
                save_status("M1", False, "Синтетические данные")
            else:
                save_csv(reserves, CACHE_RESERVES)
                save_status("M1", True, "ЦБ РФ (резервы + RUONIA)", len(reserves))
                _loaded = load_csv(CACHE_RUONIA)
                ruonia = _loaded if _loaded is not None else pd.DataFrame()
        else:
            _loaded = load_csv(CACHE_RUONIA)
            ruonia = _loaded if _loaded is not None else pd.DataFrame()

        # --- load RUONIA ---
        if ruonia is None or ruonia.empty:
            ruonia = _fetch_ruonia()
            if ruonia.empty:
                logger.info("M1: using synthetic RUONIA")
                _, ruonia = _generate_synthetic()
            save_csv(ruonia, CACHE_RUONIA)

    # --- daily index via forward-fill ---
    end = max(reserves.index.max(), ruonia.index.max())
    idx = pd.bdate_range(start=reserves.index.min(), end=end)
    reserves_d = reserves.reindex(idx).ffill()
    ruonia_d = ruonia.reindex(idx).ffill()

    # spread
    reserves_d["spread"] = reserves_d["actual_balances"] - reserves_d["required_averaging"]

    # MAD scores
    reserves_d["MAD_score_spread"] = clip_mad(mad_normalize(reserves_d["spread"]))
    ruonia_d["MAD_score_RUONIA"] = clip_mad(mad_normalize(ruonia_d["ruonia"]))

    # Flag_EndOfPeriod: last 5 business days of each calendar month (proxy for averaging period end)
    reserves_d["Flag_EndOfPeriod"] = 0
    for period_end in reserves_d.index.to_period("M").unique():
        month_days = reserves_d[reserves_d.index.to_period("M") == period_end].index
        if len(month_days) >= END_OF_PERIOD_DAYS:
            reserves_d.loc[month_days[-END_OF_PERIOD_DAYS:], "Flag_EndOfPeriod"] = 1

    out = pd.DataFrame(index=idx)
    out["MAD_score_spread"] = reserves_d["MAD_score_spread"]
    out["MAD_score_RUONIA"] = ruonia_d["MAD_score_RUONIA"]
    out["Flag_EndOfPeriod"] = reserves_d["Flag_EndOfPeriod"].fillna(0).astype(int)
    out["spread_raw"] = reserves_d["spread"]
    out["ruonia_raw"] = ruonia_d["ruonia"]
    out["actual_balances"] = reserves_d["actual_balances"]
    out["required_averaging"] = reserves_d["required_averaging"]

    out = out.ffill().fillna(0)
    # Determine real vs synthetic: real Excel creates reserves_raw.xlsx
    is_real = (RAW_DIR / "m1" / "reserves_raw.xlsx").exists() and not force_synthetic
    save_status("M1", is_real,
                "ЦБ РФ (резервы + RUONIA)" if is_real else "Синтетические данные",
                len(reserves))
    return out
