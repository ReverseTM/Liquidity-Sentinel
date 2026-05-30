"""
LSI pipeline: merge all module signals → train/predict → save results.
"""
import logging

import pandas as pd

from aggregation.model import FEATURE_COLS, predict_lsi, train
from config import DATA_START, PROCESSED_DIR
from modules import m1_reserves, m2_repo, m3_ofz, m4_tax, m5_treasury
from utils.data_loader import load_csv, save_csv

logger = logging.getLogger(__name__)

SIGNALS_PATH = PROCESSED_DIR / "signals.csv"
LSI_PATH = PROCESSED_DIR / "lsi.csv"


def merge_signals(
    m1: pd.DataFrame,
    m2: pd.DataFrame,
    m3: pd.DataFrame,
    m4: pd.DataFrame,
    m5: pd.DataFrame,
) -> pd.DataFrame:
    """Align all module outputs to a common daily business-day index."""
    # Find common date range
    all_starts = [df.index.min() for df in [m1, m2, m3, m4, m5] if not df.empty]
    all_ends = [df.index.max() for df in [m1, m2, m3, m4, m5] if not df.empty]
    if not all_starts:
        raise ValueError("All modules returned empty DataFrames")

    start = max(all_starts)
    end = min(all_ends)
    idx = pd.bdate_range(start=start, end=end)

    merged = pd.DataFrame(index=idx)

    # M1
    m1_cols = {
        "MAD_score_spread": "MAD_score_spread",
        "MAD_score_RUONIA": "MAD_score_RUONIA",
        "Flag_EndOfPeriod": "Flag_EndOfPeriod",
    }
    for src, dst in m1_cols.items():
        if src in m1.columns:
            merged[dst] = m1.reindex(idx)[src].ffill()

    # M2
    m2_cols = {
        "MAD_score_cover": "MAD_score_cover_repo",
        "MAD_score_rate_spread": "MAD_score_rate_spread",
        "Flag_Demand": "Flag_Demand",
    }
    for src, dst in m2_cols.items():
        if src in m2.columns:
            merged[dst] = m2.reindex(idx)[src].ffill()

    # M3
    m3_cols = {
        "MAD_score_cover": "MAD_score_cover_ofz",
        "MAD_score_yield_spread": "MAD_score_yield_spread",
        "Flag_Nedospros": "Flag_Nedospros",
        "Flag_Perespros": "Flag_Perespros",
    }
    for src, dst in m3_cols.items():
        if src in m3.columns:
            merged[dst] = m3.reindex(idx)[src].ffill()

    # M4
    m4_cols = ["Tax_Week_Flag", "End_of_Month_Flag", "End_of_Quarter_Flag", "Seasonal_Factor"]
    for col in m4_cols:
        if col in m4.columns:
            merged[col] = m4.reindex(idx)[col].ffill()

    # M5
    m5_cols = {
        "MAD_score_CBR": "MAD_score_CBR",
        "MAD_score_Roskazna": "MAD_score_Roskazna",
        "Flag_Budget_Drain": "Flag_Budget_Drain",
    }
    for src, dst in m5_cols.items():
        if src in m5.columns:
            merged[dst] = m5.reindex(idx)[src].ffill()

    # Raw values for dashboard charts
    for raw_col in ["spread_raw", "ruonia_raw", "actual_balances", "required_averaging"]:
        if raw_col in m1.columns:
            merged[raw_col] = m1.reindex(idx)[raw_col].ffill()
    for raw_col in ["cover_ratio_raw", "rate_spread_raw", "key_rate"]:
        if raw_col in m2.columns:
            merged[raw_col] = m2.reindex(idx)[raw_col].ffill()
    for raw_col in ["cover_ratio_raw", "yield_spread_raw"]:
        if raw_col in m3.columns:
            merged[raw_col + "_ofz"] = m3.reindex(idx)[raw_col].ffill()
    for raw_col in ["eks_balance", "delta_weekly", "roskazna_deposits"]:
        if raw_col in m5.columns:
            merged[raw_col] = m5.reindex(idx)[raw_col].ffill()

    # Ensure all feature cols present
    for col in FEATURE_COLS:
        if col not in merged.columns:
            merged[col] = 0.0
            logger.warning("Missing column %s — filled with 0", col)

    return merged.fillna(0)


def run_pipeline(force_synthetic: bool = False, retrain: bool = True) -> pd.DataFrame:
    """
    Full LSI pipeline:
      1. Run all 5 modules
      2. Merge signals
      3. Train XGBoost (if retrain)
      4. Predict LSI
      5. Save results
    """
    logger.info("Running M1...")
    m1 = m1_reserves.run(force_synthetic=force_synthetic)
    logger.info("Running M2...")
    m2 = m2_repo.run(force_synthetic=force_synthetic)
    logger.info("Running M3...")
    m3 = m3_ofz.run(force_synthetic=force_synthetic)
    logger.info("Running M4...")
    m4 = m4_tax.run(force_synthetic=force_synthetic)
    logger.info("Running M5...")
    m5 = m5_treasury.run(force_synthetic=force_synthetic)

    logger.info("Merging signals...")
    signals = merge_signals(m1, m2, m3, m4, m5)
    save_csv(signals, SIGNALS_PATH)

    if retrain:
        logger.info("Training XGBoost model%s...", " [demo mode]" if force_synthetic else "")
        model = train(signals, demo_mode=force_synthetic)
    else:
        model = None

    logger.info("Predicting LSI...")
    lsi_df = predict_lsi(signals, model)
    lsi_full = signals.join(lsi_df, how="left")
    save_csv(lsi_full, LSI_PATH)

    logger.info("LSI computed: %d rows, latest LSI=%.1f (%s)",
                len(lsi_df),
                lsi_df["LSI"].iloc[-1] if not lsi_df.empty else 0,
                lsi_df["status"].iloc[-1] if not lsi_df.empty else "N/A")

    return lsi_full


def load_lsi() -> pd.DataFrame:
    """Load precomputed LSI from disk."""
    df = load_csv(LSI_PATH)
    if df is None or df.empty:
        return pd.DataFrame()
    return df


def get_latest_snapshot(lsi_df: pd.DataFrame) -> dict:
    """Return the latest row as a dict for dashboard display."""
    if lsi_df.empty:
        return {}
    row = lsi_df.iloc[-1]
    return row.to_dict()
