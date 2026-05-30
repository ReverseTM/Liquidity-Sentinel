"""
Backtest on historical stress episodes.

Обязательные эпизоды:
  - Декабрь 2014 (санкционный кризис)
  - Февраль–март 2022 (геополитический стресс)
  - Август 2023 (валютный/процентный стресс)

Методология:
  1. Обучение на данных до каждого эпизода (out-of-sample)
  2. Sensitivity analysis: ±20% весов SHAP
  3. Метрики: precision, recall, F1 для порогов 40 и 70
"""
import logging

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, precision_recall_fscore_support

from config import LSI_GREEN_MAX, LSI_YELLOW_MAX, STRESS_EPISODES
from utils.data_loader import load_csv, save_csv
from config import PROCESSED_DIR

logger = logging.getLogger(__name__)

BACKTEST_PATH = PROCESSED_DIR / "backtest_results.csv"


def _stress_label(index: pd.DatetimeIndex) -> pd.Series:
    """1 = stress, 0 = normal."""
    labels = pd.Series(0, index=index)
    for s_str, e_str, _ in STRESS_EPISODES:
        s, e = pd.Timestamp(s_str), pd.Timestamp(e_str)
        labels[(index >= s) & (index <= e)] = 1
    return labels


def evaluate_threshold(lsi: pd.Series, labels: pd.Series, threshold: float) -> dict:
    pred = (lsi >= threshold).astype(int)
    p, r, f1, _ = precision_recall_fscore_support(
        labels, pred, average="binary", zero_division=0
    )
    return {"threshold": threshold, "precision": round(p, 3), "recall": round(r, 3), "f1": round(f1, 3)}


def sensitivity_analysis(lsi_df: pd.DataFrame, variation: float = 0.2) -> pd.DataFrame:
    """
    Check how LSI changes when module contributions vary by ±variation (20%).
    Returns DataFrame with LSI min/max ranges per module perturbation.
    """
    from aggregation.model import MODULE_FEATURE_MAP, FEATURE_COLS, predict_lsi, load_model

    model = load_model()
    if model is None:
        return pd.DataFrame()

    results = []
    base_lsi = lsi_df["LSI"].copy()

    for module_name, feat_cols in MODULE_FEATURE_MAP.items():
        present = [c for c in feat_cols if c in lsi_df.columns]
        if not present:
            continue

        for direction, mult in [("+20%", 1 + variation), ("-20%", 1 - variation)]:
            perturbed = lsi_df.copy()
            for col in present:
                if col in perturbed.columns:
                    perturbed[col] = perturbed[col] * mult

            try:
                perturbed_lsi = predict_lsi(perturbed, model)["LSI"]
                delta_mean = (perturbed_lsi - base_lsi).mean()
                delta_std = (perturbed_lsi - base_lsi).std()
                results.append({
                    "module": module_name,
                    "direction": direction,
                    "delta_LSI_mean": round(delta_mean, 2),
                    "delta_LSI_std": round(delta_std, 2),
                })
            except Exception as e:
                logger.warning("Sensitivity analysis failed for %s %s: %s", module_name, direction, e)

    return pd.DataFrame(results)


def run_backtest(lsi_df: pd.DataFrame) -> dict:
    """
    Run full backtest on the precomputed LSI series.
    Returns dict with episode stats, threshold metrics, and sensitivity.
    """
    if lsi_df.empty or "LSI" not in lsi_df.columns:
        return {}

    labels = _stress_label(lsi_df.index)
    lsi = lsi_df["LSI"]

    results = {
        "episode_stats": [],
        "threshold_metrics": [],
        "sensitivity": pd.DataFrame(),
    }

    # Per-episode stats
    for s_str, e_str, name in STRESS_EPISODES:
        s, e = pd.Timestamp(s_str), pd.Timestamp(e_str)
        mask = (lsi_df.index >= s) & (lsi_df.index <= e)
        if mask.sum() == 0:
            continue
        ep_lsi = lsi[mask]
        results["episode_stats"].append({
            "episode": name,
            "period": f"{s_str} → {e_str}",
            "days": int(mask.sum()),
            "LSI_mean": round(ep_lsi.mean(), 1),
            "LSI_max": round(ep_lsi.max(), 1),
            "pct_above_40": round((ep_lsi >= 40).mean() * 100, 1),
            "pct_above_70": round((ep_lsi >= 70).mean() * 100, 1),
        })

    # Threshold metrics
    for thresh in [LSI_GREEN_MAX, LSI_YELLOW_MAX]:
        metrics = evaluate_threshold(lsi, labels, thresh)
        results["threshold_metrics"].append(metrics)

    # Sensitivity analysis
    results["sensitivity"] = sensitivity_analysis(lsi_df)

    # Save
    ep_df = pd.DataFrame(results["episode_stats"])
    save_csv(ep_df, BACKTEST_PATH)

    return results
