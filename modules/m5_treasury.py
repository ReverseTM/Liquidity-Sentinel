"""
M5 — Средства федерального казначейства.

Источники:
  - ЦБ РФ, раздел «Привлечённые средства» (cbr.ru/statistics/bank_sector/sors/)
  - Росказна: размещения ЕКС на банковских депозитах
  - Ground truth: «Ликвидность банковского сектора» ЦБ РФ

Выходные сигналы:
  - MAD_score_CBR      : нормализованный приток/отток ЕКС (ЦБ РФ)
  - MAD_score_Roskazna : нормализованный объём размещений Росказны
  - Flag_Budget_Drain  : резкий отток > 300 млрд/нед
"""
import logging

import numpy as np
import pandas as pd

from config import (
    BUDGET_DRAIN_BLN, CBR_TREASURY_SORS_URL, DATA_START, RANDOM_SEED, RAW_DIR,
)
from utils.data_loader import fetch_excel, fetch_html_tables, load_csv, save_csv
from utils.data_status import save_status
from utils.mad_normalizer import clip_mad, mad_normalize

logger = logging.getLogger(__name__)

CACHE_CBR = RAW_DIR / "m5" / "treasury_cbr.csv"
CACHE_ROSKAZNA = RAW_DIR / "m5" / "treasury_roskazna.csv"


CBR_BLIQUIDITY_HIST = (
    "https://www.cbr.ru/hd_base/bliquidity/"
    "?UniDbQuery.Posted=True&UniDbQuery.From=01.01.2014&UniDbQuery.To={to_date}"
)


def _fetch_cbr_treasury() -> pd.DataFrame:
    """
    Fetch structural liquidity balance from CBR 'Ликвидность банковского сектора'.
    Table columns (by position):
      0  = Дата
      1  = Дефицит(+)/профицит(-) ликвидности, млрд руб.
      13 = Средства банков на корсчетах в Банке России
    Positive deficit = banks need to borrow = stress signal.
    """
    from datetime import date
    to_date = date.today().strftime("%d.%m.%Y")
    url = CBR_BLIQUIDITY_HIST.format(to_date=to_date)
    tables = fetch_html_tables(url, decimal=",", thousands=" ")
    if not tables:
        return pd.DataFrame()
    try:
        t = tables[0].copy()
        # Flatten MultiIndex columns → use positional access
        t.columns = range(len(t.columns))
        # col 0 = date, col 1 = structural deficit/surplus, col 13 = korscheta balance
        df = t[[0, 1, 13]].copy()
        df.columns = ["date", "liquidity_deficit", "korscheta"]
        df["date"] = pd.to_datetime(df["date"], errors="coerce", dayfirst=True)
        for col in ["liquidity_deficit", "korscheta"]:
            df[col] = (
                df[col].astype(str)
                .str.replace(r"\s", "", regex=True)
                .str.replace(",", ".")
            )
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.dropna(subset=["date", "liquidity_deficit"]).set_index("date").sort_index()
        # Rename for compatibility: use deficit as eks_balance proxy (inverted sign for intuition)
        df["eks_balance"] = -df["liquidity_deficit"]  # positive = surplus = more liquidity
        logger.info("M5: fetched %d real bliquidity records from CBR", len(df))
        return df
    except Exception as e:
        logger.warning("M5 bliquidity parse error: %s", e)
        return pd.DataFrame()


def _generate_synthetic(start: str = DATA_START, end: str = None) -> tuple:
    """Generate realistic synthetic treasury data."""
    rng = np.random.default_rng(RANDOM_SEED + 5)
    if end is None:
        end = pd.Timestamp.today().strftime("%Y-%m-%d")

    idx = pd.bdate_range(start=start, end=end)
    n = len(idx)

    # ЕКС balance: mean-reverting around 9 трлн руб
    eks = np.zeros(n)
    eks[0] = 9000.0
    for i in range(1, n):
        # Mean reversion + tax seasonality
        month = idx[i].month
        # Tax months (Jan, Apr, Jul, Oct) have outflows at month end
        seasonal_drift = -200 if month in [1, 4, 7, 10] and idx[i].day > 20 else 0
        eks[i] = 0.98 * eks[i - 1] + seasonal_drift + rng.normal(0, 300)
        eks[i] = max(2000, min(20000, eks[i]))

    # Stress: massive outflows during crises
    stress_outflows = {
        ("2014-11-01", "2015-01-31"): -800,
        ("2022-02-21", "2022-05-31"): -1500,
        ("2023-08-01", "2023-10-31"): -600,
    }
    for (s, e_), drift in stress_outflows.items():
        s_ts, e_ts = pd.Timestamp(s), pd.Timestamp(e_)
        mask = (idx >= s_ts) & (idx <= e_ts)
        idx_arr = np.where(mask)[0]
        for i in idx_arr:
            eks[i] = max(2000, eks[i] + drift + rng.normal(0, 200))

    eks = np.clip(eks, 2000, 20000)

    cbr_df = pd.DataFrame({"eks_balance": eks}, index=idx)

    roskazna_volume = eks * rng.uniform(0.08, 0.15, n)
    roskazna_df = pd.DataFrame({"deposit_volume": roskazna_volume}, index=idx)

    return cbr_df, roskazna_df


def run(force_synthetic: bool = False) -> pd.DataFrame:
    """
    Compute M5 signals. Returns daily DataFrame with:
      MAD_score_CBR, MAD_score_Roskazna, Flag_Budget_Drain
    """
    if force_synthetic:
        logger.info("M5: demo mode — generating synthetic data")
        cbr, roskazna = _generate_synthetic()
        save_status("M5", False, "Синтетические данные (demo-режим)")
    else:
        cbr = load_csv(CACHE_CBR)
        roskazna = load_csv(CACHE_ROSKAZNA)

        # Invalidate cache if it contains synthetic data (no liquidity_deficit column)
        if cbr is not None and not cbr.empty and "liquidity_deficit" not in cbr.columns:
            logger.info("M5: cache contains synthetic data, re-fetching real data")
            cbr = pd.DataFrame()

        if cbr is None or cbr.empty:
            cbr = _fetch_cbr_treasury()
            if cbr.empty:
                logger.info("M5: using synthetic data")
                cbr, roskazna = _generate_synthetic()
                save_csv(cbr, CACHE_CBR)
                save_csv(roskazna, CACHE_ROSKAZNA)
                save_status("M5", False, "Синтетические данные")
            else:
                save_csv(cbr, CACHE_CBR)
                save_status("M5", True, "ЦБ РФ (структурный баланс ликвидности)", len(cbr))

        if roskazna is None or roskazna.empty:
            _, roskazna = _generate_synthetic()
            save_csv(roskazna, CACHE_ROSKAZNA)

    end = max(cbr.index.max(), roskazna.index.max())
    idx = pd.bdate_range(start=min(cbr.index.min(), roskazna.index.min()), end=end)

    cbr_d = cbr.reindex(idx).ffill()
    ros_d = roskazna.reindex(idx).ffill()

    # Weekly delta (5 business days)
    cbr_d["delta_weekly"] = cbr_d["eks_balance"].diff(5)
    cbr_d["delta_monthly"] = cbr_d["eks_balance"].diff(21)

    out = pd.DataFrame(index=idx)
    out["MAD_score_CBR"] = clip_mad(mad_normalize(cbr_d["delta_weekly"].fillna(0)))
    out["MAD_score_Roskazna"] = clip_mad(mad_normalize(ros_d["deposit_volume"].fillna(0)))

    # Flag_Budget_Drain: weekly outflow > BUDGET_DRAIN_BLN
    out["Flag_Budget_Drain"] = (cbr_d["delta_weekly"].fillna(0) < -BUDGET_DRAIN_BLN).astype(int)
    out["eks_balance"] = cbr_d["eks_balance"]
    out["delta_weekly"] = cbr_d["delta_weekly"]
    out["roskazna_deposits"] = ros_d.get("deposit_volume", 0)

    out = out.ffill().fillna(0)
    # Real data has liquidity_deficit column (from CBR bliquidity); synthetic doesn't
    is_real = "liquidity_deficit" in cbr.columns and not force_synthetic
    save_status("M5", is_real,
                "ЦБ РФ (структурный баланс ликвидности)" if is_real else "Синтетические данные",
                len(cbr))
    return out
