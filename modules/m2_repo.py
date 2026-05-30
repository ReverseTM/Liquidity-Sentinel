"""
M2 — Аукционы репо ЦБ.

Источники:
  - CBR repo auctions (cbr.ru/hd_base/repo/)
  - Key rate history (cbr.ru/hd_base/keyrate/)

Выходные сигналы:
  - MAD_score_cover      : нормализованный cover ratio (7-дн аукционы)
  - MAD_score_rate_spread: нормализованный спред ставки к ключевой
  - Flag_Demand          : cover ratio > 2.0
"""
import logging

import numpy as np
import pandas as pd

from config import (
    CBR_KEYRATE_URL, CBR_REPO_URL, DATA_START, RANDOM_SEED, RAW_DIR,
    REPO_COVER_DEMAND_THRESHOLD,
)
from utils.data_loader import fetch_html_tables, load_csv, save_csv
from utils.data_status import save_status
from utils.mad_normalizer import clip_mad, mad_normalize

logger = logging.getLogger(__name__)

CACHE_REPO = RAW_DIR / "m2" / "repo.csv"
CACHE_KEYRATE = RAW_DIR / "m2" / "keyrate.csv"


def _fetch_repo_auctions() -> pd.DataFrame:
    """
    Fetch CBR repo auction history using UniDB date-range API.
    Fetches data year-by-year to work around the 100-row pagination limit.
    Real columns: Тип аукциона, Срок дни, Дата, Общий объем, Средневзвешенная ставка.
    Note: demand volume not available historically — uses placement volume + rate spread.
    """
    from datetime import date
    all_frames = []
    start_year = 2014
    today = date.today()

    for year in range(start_year, today.year + 1):
        year_from = f"01.01.{year}"
        year_to = f"31.12.{year}" if year < today.year else today.strftime("%d.%m.%Y")
        url = (f"{CBR_REPO_URL}?UniDbQuery.Posted=True"
               f"&UniDbQuery.From={year_from}&UniDbQuery.To={year_to}")
        tables = fetch_html_tables(url, decimal=",", thousands=" ")
        if not tables:
            continue
        try:
            df = tables[0].copy()
            df.columns = [str(c).strip() for c in df.columns]
            col_map = {}
            for col in df.columns:
                cl = col.lower()
                if "дата" in cl:
                    col_map[col] = "date"
                elif "срок" in cl:
                    col_map[col] = "tenor"
                elif "объем" in cl or "объём" in cl:
                    col_map[col] = "placement"
                elif "средневзвешенная" in cl or "ставка" in cl:
                    col_map[col] = "wm_rate"
            df = df.rename(columns=col_map)
            if "date" not in df.columns or "placement" not in df.columns:
                logger.warning("M2: unexpected columns for year %d: %s", year, list(df.columns))
                continue
            df["date"] = pd.to_datetime(df["date"], errors="coerce", dayfirst=True)
            df["placement"] = pd.to_numeric(
                df["placement"].astype(str).str.replace(r"\s", "", regex=True).str.replace(",", "."),
                errors="coerce"
            )
            if "wm_rate" in df.columns:
                df["wm_rate"] = pd.to_numeric(
                    df["wm_rate"].astype(str).str.replace(r"\s", "", regex=True).str.replace(",", "."),
                    errors="coerce"
                ) / 10000  # CBR stores as integer × 10000 (e.g. 145132 = 14.5132%)
            if "tenor" in df.columns:
                df["tenor"] = pd.to_numeric(df["tenor"], errors="coerce")
            df = df.dropna(subset=["date", "placement"])
            all_frames.append(df)
        except Exception as e:
            logger.warning("M2 repo parse error for year %d: %s", year, e)

    if not all_frames:
        return pd.DataFrame()

    result = pd.concat(all_frames, ignore_index=True)
    result = result.set_index("date").sort_index()
    result = result[~result.index.duplicated(keep="last")]
    logger.info("M2: fetched %d real auction records from CBR", len(result))
    return result


def _fetch_keyrate() -> pd.DataFrame:
    """Parse CBR key rate history from HTML."""
    tables = fetch_html_tables(CBR_KEYRATE_URL, decimal=",")
    if not tables:
        return pd.DataFrame()
    try:
        df = tables[0].copy()
        df.columns = [str(c).strip() for c in df.columns]
        df = df.iloc[:, :2].copy()
        df.columns = ["date", "key_rate"]
        df["date"] = pd.to_datetime(df["date"], errors="coerce", dayfirst=True)
        df["key_rate"] = pd.to_numeric(df["key_rate"], errors="coerce")
        df = df.dropna().set_index("date").sort_index()
        return df
    except Exception as e:
        logger.warning("M2 keyrate parse error: %s", e)
        return pd.DataFrame()


def _generate_synthetic(start: str = DATA_START, end: str = None) -> tuple:
    """Generate realistic synthetic repo auction + key rate data."""
    rng = np.random.default_rng(RANDOM_SEED + 2)
    if end is None:
        end = pd.Timestamp.today().strftime("%Y-%m-%d")

    dates_d = pd.bdate_range(start=start, end=end)
    n = len(dates_d)

    # Key rate: step function with known changes
    key_rate = np.zeros(n)
    key_rate_schedule = [
        ("2014-01-01", 5.5), ("2014-03-03", 7.0), ("2014-04-25", 7.5),
        ("2014-07-25", 8.0), ("2014-11-05", 9.5), ("2014-11-12", 10.5),
        ("2014-12-12", 10.5), ("2014-12-16", 17.0),
        ("2015-02-02", 15.0), ("2015-03-16", 14.0), ("2015-04-30", 12.5),
        ("2015-06-15", 11.5), ("2015-07-31", 11.0), ("2015-10-30", 11.0),
        ("2015-12-11", 11.0), ("2016-06-10", 10.5), ("2016-09-16", 10.0),
        ("2016-10-28", 10.0), ("2016-12-16", 10.0), ("2017-03-27", 9.75),
        ("2017-04-28", 9.25), ("2017-06-19", 9.0), ("2017-09-18", 8.5),
        ("2017-10-30", 8.25), ("2017-12-18", 7.75), ("2018-02-09", 7.5),
        ("2018-03-23", 7.25), ("2018-09-14", 7.5), ("2018-12-14", 7.75),
        ("2019-06-14", 7.5), ("2019-07-26", 7.25), ("2019-09-06", 7.0),
        ("2019-10-25", 6.5), ("2019-12-13", 6.25), ("2020-02-07", 6.0),
        ("2020-04-24", 5.5), ("2020-06-19", 4.5), ("2020-07-24", 4.25),
        ("2021-03-19", 4.5), ("2021-04-23", 5.0), ("2021-06-11", 5.5),
        ("2021-07-23", 6.5), ("2021-09-10", 6.75), ("2021-10-22", 7.5),
        ("2021-12-17", 8.5), ("2022-02-11", 9.5), ("2022-02-28", 20.0),
        ("2022-04-08", 17.0), ("2022-04-29", 14.0), ("2022-05-27", 11.0),
        ("2022-06-10", 9.5), ("2022-07-22", 8.0), ("2022-09-16", 7.5),
        ("2022-10-28", 7.5), ("2022-12-16", 7.5), ("2023-02-10", 7.5),
        ("2023-03-17", 7.5), ("2023-04-28", 7.5), ("2023-05-26", 7.5),
        ("2023-07-21", 8.5), ("2023-08-15", 12.0), ("2023-09-15", 13.0),
        ("2023-10-27", 15.0), ("2023-12-15", 16.0), ("2024-02-16", 16.0),
        ("2024-12-20", 21.0),
    ]
    for date_str, rate in key_rate_schedule:
        ts = pd.Timestamp(date_str)
        mask = dates_d >= ts
        key_rate[mask] = rate

    # Repo auctions: only on weekdays, assume ~3/week
    auction_mask = rng.random(n) < 0.6
    demand = np.zeros(n)
    placement = np.zeros(n)
    cutoff = np.zeros(n)

    base_vol = 500.0  # млрд руб
    base_cover = 1.2

    for i in range(n):
        if not auction_mask[i]:
            demand[i] = np.nan
            placement[i] = np.nan
            cutoff[i] = np.nan
            continue
        cover = base_cover + rng.normal(0, 0.2)
        cover = max(0.5, cover)
        placement[i] = base_vol + rng.normal(0, 200)
        demand[i] = placement[i] * cover
        cutoff[i] = key_rate[i] + rng.normal(0.1, 0.05)

    # Stress episodes
    stress_map = {
        ("2014-11-01", "2015-02-28"): (2.5, 1.5),
        ("2022-02-21", "2022-04-30"): (3.5, 2.0),
        ("2023-07-15", "2023-10-15"): (2.2, 0.8),
    }
    for (s, e_), (cover_spike, rate_spike) in stress_map.items():
        s_ts, e_ts = pd.Timestamp(s), pd.Timestamp(e_)
        mask = (dates_d >= s_ts) & (dates_d <= e_ts) & auction_mask
        for i in np.where(mask)[0]:
            cover = cover_spike + rng.normal(0, 0.3)
            placement[i] = base_vol + rng.normal(0, 150)
            demand[i] = placement[i] * max(0.5, cover)
            cutoff[i] = key_rate[i] + rate_spike + rng.normal(0, 0.1)

    repo_df = pd.DataFrame({
        "tenor": 7,
        "demand": demand,
        "placement": placement,
        "cutoff_rate": cutoff,
    }, index=dates_d)

    keyrate_df = pd.DataFrame({"key_rate": key_rate}, index=dates_d)
    return repo_df, keyrate_df


def run(force_synthetic: bool = False) -> pd.DataFrame:
    """
    Compute M2 signals. Returns daily DataFrame with:
      MAD_score_cover, MAD_score_rate_spread, Flag_Demand
    """
    if force_synthetic:
        logger.info("M2: demo mode — generating synthetic data")
        repo, keyrate = _generate_synthetic()
        save_status("M2", False, "Синтетические данные (demo-режим)")
    else:
        repo = load_csv(CACHE_REPO)
        keyrate = load_csv(CACHE_KEYRATE)

        # Invalidate cache if it contains synthetic data (has 'demand' column, not 'wm_rate')
        if repo is not None and not repo.empty and "wm_rate" not in repo.columns:
            logger.info("M2: cache contains synthetic data, re-fetching real data")
            repo = pd.DataFrame()

        if repo is None or repo.empty:
            repo = _fetch_repo_auctions()
            if repo.empty:
                logger.info("M2: using synthetic data")
                repo, keyrate = _generate_synthetic()
                save_status("M2", False, "Синтетические данные")
            else:
                save_status("M2", True, "ЦБ РФ (репо-аукционы)", len(repo))
            save_csv(repo, CACHE_REPO)

        if keyrate is None or keyrate.empty:
            keyrate = _fetch_keyrate()
            if keyrate.empty:
                _, keyrate = _generate_synthetic()
            save_csv(keyrate, CACHE_KEYRATE)

    # Align to daily index
    end = max(repo.index.max(), keyrate.index.max())
    idx = pd.bdate_range(start=min(repo.index.min(), keyrate.index.min()), end=end)

    repo_d = repo.reindex(idx)
    kr_d = keyrate.reindex(idx).ffill()

    # Filter 7-day auctions if tenor column available
    if "tenor" in repo_d.columns:
        seven_mask = repo_d["tenor"] == 7
        repo_7 = repo_d.where(seven_mask).copy()
    else:
        repo_7 = repo_d.copy()

    # Cover ratio: use demand/placement if available, else volume-deviation proxy
    if "demand" in repo_7.columns:
        valid = repo_7["placement"].notna() & (repo_7["placement"] > 0)
        repo_7["cover_ratio"] = np.where(valid, repo_7["demand"] / repo_7["placement"], np.nan)
    else:
        # Proxy: placement volume z-score (high volume ≈ high demand)
        vol = repo_7["placement"].ffill()
        med = vol.rolling(252, min_periods=63).median()
        repo_7["cover_ratio"] = (vol / med.replace(0, np.nan)).clip(0.5, 4.0)

    # Rate spread: wm_rate vs key_rate (both in % annual)
    rate_col = "wm_rate" if "wm_rate" in repo_7.columns else "cutoff_rate"
    if rate_col in repo_7.columns:
        repo_7["rate_spread"] = repo_7[rate_col] - kr_d["key_rate"]
    else:
        repo_7["rate_spread"] = 0.0

    # Forward-fill (auction data is sparse)
    repo_7["cover_ratio"] = repo_7["cover_ratio"].ffill()
    repo_7["rate_spread"] = repo_7["rate_spread"].ffill()

    out = pd.DataFrame(index=idx)
    out["MAD_score_cover"] = clip_mad(mad_normalize(repo_7["cover_ratio"].fillna(1.2)))
    out["MAD_score_rate_spread"] = clip_mad(mad_normalize(repo_7["rate_spread"].fillna(0)))
    out["Flag_Demand"] = (repo_7["cover_ratio"].fillna(0) > REPO_COVER_DEMAND_THRESHOLD).astype(int)
    out["cover_ratio_raw"] = repo_7["cover_ratio"]
    out["rate_spread_raw"] = repo_7["rate_spread"]
    out["key_rate"] = kr_d["key_rate"]

    out = out.ffill().fillna(0)
    # Real data has wm_rate column; synthetic has demand/cutoff_rate
    is_real = "wm_rate" in repo.columns and not force_synthetic
    save_status("M2", is_real,
                "ЦБ РФ (репо-аукционы)" if is_real else "Синтетические данные",
                len(repo))
    return out
