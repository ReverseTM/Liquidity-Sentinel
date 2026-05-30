"""
M3 — Размещение ОФЗ (Минфин).

Источники:
  - Минфин: результаты аукционов ОФЗ (HTML / CSV)
  - ЦБ РФ: пресс-релизы для подтверждения

Выходные сигналы:
  - MAD_score_cover       : нормализованный cover ratio
  - MAD_score_yield_spread: нормализованный спред доходности к кривой
  - Flag_Nedospros        : cover < 1.2 (стресс)
  - Flag_Perespros        : cover > 2.0 (избыток ликвидности)
"""
import logging
import re

import numpy as np
import pandas as pd

from config import (
    DATA_START, MINFIN_OFZ_URL, OFZ_COVER_NEDOSPROS, OFZ_COVER_PERESPROS,
    RANDOM_SEED, RAW_DIR,
)
from utils.data_loader import fetch_html_tables, load_csv, save_csv
from utils.data_status import save_status
from utils.mad_normalizer import clip_mad, mad_normalize

logger = logging.getLogger(__name__)

CACHE_OFZ = RAW_DIR / "m3" / "ofz.csv"


def _fetch_ofz_results() -> pd.DataFrame:
    """Parse Minfin OFZ auction result page."""
    tables = fetch_html_tables(MINFIN_OFZ_URL, decimal=",", thousands=" ")
    if not tables:
        return pd.DataFrame()
    try:
        # Try to find a table with date, supply, demand, placement
        for t in tables:
            cols_lower = [str(c).lower() for c in t.columns]
            has_date = any("дат" in c or "date" in c for c in cols_lower)
            has_volume = any("объ" in c or "vol" in c or "спрос" in c for c in cols_lower)
            if has_date and has_volume:
                df = t.copy()
                df.columns = [str(c).strip() for c in df.columns]
                # Map columns
                col_map = {}
                for col in df.columns:
                    cl = col.lower()
                    if "дат" in cl:
                        col_map[col] = "date"
                    elif "предложени" in cl or "supply" in cl or "объём выпуска" in cl:
                        col_map[col] = "supply"
                    elif "спрос" in cl or "demand" in cl:
                        col_map[col] = "demand"
                    elif "разме" in cl or "placed" in cl or "факт" in cl:
                        col_map[col] = "placement"
                    elif "доходн" in cl or "yield" in cl:
                        col_map[col] = "yield"
                df = df.rename(columns=col_map)
                for needed in ["date", "demand", "placement"]:
                    if needed not in df.columns:
                        break
                else:
                    df["date"] = pd.to_datetime(df["date"], errors="coerce", dayfirst=True)
                    for c in ["supply", "demand", "placement", "yield"]:
                        if c in df.columns:
                            df[c] = pd.to_numeric(df[c], errors="coerce")
                    df = df.dropna(subset=["date", "demand", "placement"])
                    return df.set_index("date").sort_index()
        logger.warning("M3: no suitable OFZ table found on Minfin page")
        return pd.DataFrame()
    except Exception as e:
        logger.warning("M3 OFZ parse error: %s", e)
        return pd.DataFrame()


def _generate_synthetic(start: str = DATA_START, end: str = None) -> pd.DataFrame:
    """Generate realistic synthetic OFZ auction data (2x per week)."""
    rng = np.random.default_rng(RANDOM_SEED + 3)
    if end is None:
        end = pd.Timestamp.today().strftime("%Y-%m-%d")

    # OFZ auctions happen on Wed/Wed — approximate as all Wednesdays + some Tuesdays
    all_days = pd.bdate_range(start=start, end=end)
    # Wed = 2, Thu = 3
    auction_days = all_days[all_days.dayofweek.isin([2, 3])]

    n = len(auction_days)
    supply = rng.uniform(20, 100, n)  # млрд руб
    cover = 1.5 + rng.normal(0, 0.3, n)
    cover = np.clip(cover, 0.3, 4.0)
    demand = supply * cover
    placement = np.minimum(supply, demand * rng.uniform(0.8, 1.0, n))
    yield_ = 8.0 + rng.normal(0, 0.5, n)
    yield_spread = rng.normal(0, 0.15, n)

    # Stress episodes → Nedospros (cover < 1.2)
    stress_map = {
        ("2014-11-01", "2015-02-28"): 0.6,
        ("2022-02-21", "2022-04-30"): 0.4,
        ("2023-07-15", "2023-10-15"): 0.8,
    }
    for (s, e_), cover_level in stress_map.items():
        s_ts, e_ts = pd.Timestamp(s), pd.Timestamp(e_)
        mask = (auction_days >= s_ts) & (auction_days <= e_ts)
        cover[mask] = cover_level + rng.normal(0, 0.1, mask.sum())
        demand[mask] = supply[mask] * np.clip(cover[mask], 0.1, 10.0)
        yield_[mask] += 2.0 + rng.normal(0, 0.3, mask.sum())
        yield_spread[mask] += 0.5

    return pd.DataFrame({
        "supply": supply,
        "demand": demand,
        "placement": placement,
        "cover_ratio": np.where(supply > 0, demand / supply, np.nan),
        "yield": yield_,
        "yield_spread": yield_spread,
    }, index=auction_days)


def run(force_synthetic: bool = False) -> pd.DataFrame:
    """
    Compute M3 signals. Returns daily DataFrame (forward-filled from auction dates) with:
      MAD_score_cover, MAD_score_yield_spread, Flag_Nedospros, Flag_Perespros
    """
    if force_synthetic:
        logger.info("M3: demo mode — generating synthetic data")
        ofz = _generate_synthetic()
        save_status("M3", False, "Синтетические данные (demo-режим)")
        save_csv(ofz, CACHE_OFZ)
    else:
        ofz = load_csv(CACHE_OFZ)
        # If cached data is synthetic (has yield_spread but no real Minfin columns), treat as miss
        if ofz is not None and not ofz.empty and "yield" not in ofz.columns:
            save_status("M3", False, "Синтетические данные (Минфин недоступен)", len(ofz))
        elif ofz is not None and not ofz.empty:
            save_status("M3", False, "Синтетические данные (Минфин недоступен)", len(ofz))
        if ofz is None or ofz.empty:
            ofz = _fetch_ofz_results()
            if ofz.empty:
                logger.info("M3: using synthetic data")
                ofz = _generate_synthetic()
                save_status("M3", False, "Синтетические данные (Минфин недоступен)")
            else:
                save_status("M3", True, "Минфин РФ (аукционы ОФЗ)", len(ofz))
            if "cover_ratio" not in ofz.columns and "demand" in ofz.columns and "supply" in ofz.columns:
                ofz["cover_ratio"] = np.where(
                    ofz["supply"] > 0, ofz["demand"] / ofz["supply"], np.nan
                )
            save_csv(ofz, CACHE_OFZ)

    # Expand to daily (forward-fill, OFZ auctions 2x/week)
    start = ofz.index.min()
    end = max(ofz.index.max(), pd.Timestamp.today())
    idx = pd.bdate_range(start=start, end=end)
    ofz_d = ofz.reindex(idx).ffill()

    # Ensure cover_ratio
    if "cover_ratio" not in ofz_d.columns:
        if "demand" in ofz_d.columns and "supply" in ofz_d.columns:
            ofz_d["cover_ratio"] = np.where(
                ofz_d["supply"] > 0, ofz_d["demand"] / ofz_d["supply"], np.nan
            )
        else:
            ofz_d["cover_ratio"] = 1.5  # neutral

    if "yield_spread" not in ofz_d.columns:
        ofz_d["yield_spread"] = 0.0

    out = pd.DataFrame(index=idx)
    out["MAD_score_cover"] = clip_mad(mad_normalize(ofz_d["cover_ratio"].fillna(1.5)))
    out["MAD_score_yield_spread"] = clip_mad(mad_normalize(ofz_d["yield_spread"].fillna(0)))
    out["Flag_Nedospros"] = (ofz_d["cover_ratio"].fillna(1.5) < OFZ_COVER_NEDOSPROS).astype(int)
    out["Flag_Perespros"] = (ofz_d["cover_ratio"].fillna(1.5) > OFZ_COVER_PERESPROS).astype(int)
    out["cover_ratio_raw"] = ofz_d["cover_ratio"]
    out["yield_spread_raw"] = ofz_d.get("yield_spread", 0)

    return out.ffill().fillna(0)
