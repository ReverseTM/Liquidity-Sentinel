"""
XGBoost model with SHAP interpretation for LSI aggregation.

Выбор XGBoost обоснован:
  1. Нативная обработка смешанных данных (float MAD-scores + binary flags)
  2. SHAP values дают точную интерпретацию вклада каждого модуля
  3. Обрабатывает нелинейные взаимодействия (M4×M2 в налоговые периоды)
  4. Устойчив к пропускам данных (разная частота обновления модулей)
"""
import logging
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from sklearn.preprocessing import MinMaxScaler
from xgboost import XGBClassifier

from config import PROCESSED_DIR, RANDOM_SEED, STRESS_EPISODES, TAX_WEEK_WEIGHT_REDUCTION

logger = logging.getLogger(__name__)

MODEL_PATH = PROCESSED_DIR / "xgb_model.pkl"
SCALER_PATH = PROCESSED_DIR / "scaler.pkl"

FEATURE_COLS = [
    # M1
    "MAD_score_spread", "MAD_score_RUONIA", "Flag_EndOfPeriod",
    # M2
    "MAD_score_cover_repo", "MAD_score_rate_spread", "Flag_Demand",
    # M3
    "MAD_score_cover_ofz", "MAD_score_yield_spread", "Flag_Nedospros", "Flag_Perespros",
    # M4
    "Tax_Week_Flag", "End_of_Month_Flag", "End_of_Quarter_Flag", "Seasonal_Factor",
    # M5
    "MAD_score_CBR", "MAD_score_Roskazna", "Flag_Budget_Drain",
]

MODULE_FEATURE_MAP = {
    "M1 (Резервы)":        ["MAD_score_spread", "MAD_score_RUONIA", "Flag_EndOfPeriod"],
    "M2 (Репо ЦБ)":        ["MAD_score_cover_repo", "MAD_score_rate_spread", "Flag_Demand"],
    "M3 (ОФЗ)":            ["MAD_score_cover_ofz", "MAD_score_yield_spread", "Flag_Nedospros", "Flag_Perespros"],
    "M4 (Налоги)":         ["Tax_Week_Flag", "End_of_Month_Flag", "End_of_Quarter_Flag", "Seasonal_Factor"],
    "M5 (Казначейство)":   ["MAD_score_CBR", "MAD_score_Roskazna", "Flag_Budget_Drain"],
}


def _create_stress_labels(index: pd.DatetimeIndex) -> np.ndarray:
    """Binary labels: 1 = stress, 0 = normal."""
    labels = np.zeros(len(index))
    for start_str, end_str, _ in STRESS_EPISODES:
        s = pd.Timestamp(start_str)
        e = pd.Timestamp(end_str)
        labels[(index >= s) & (index <= e)] = 1
    return labels


def train(features_df: pd.DataFrame, demo_mode: bool = False) -> XGBClassifier:
    """Train XGBoost on historical data with stress episode labels."""
    df = features_df[FEATURE_COLS].fillna(0).copy()

    # Apply tax-week weight reduction to M1/M2/M5 features
    tax_mask = df["Tax_Week_Flag"] == 1
    for col in ["MAD_score_spread", "MAD_score_RUONIA",
                "MAD_score_cover_repo", "MAD_score_rate_spread",
                "MAD_score_CBR", "MAD_score_Roskazna"]:
        df.loc[tax_mask, col] *= TAX_WEEK_WEIGHT_REDUCTION

    y = _create_stress_labels(df.index)

    n_stress = int(y.sum())
    n_normal = int((y == 0).sum())
    scale_pos = max(1.0, n_normal / max(n_stress, 1))

    model = XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos,
        random_state=RANDOM_SEED,
        eval_metric="logloss",
        use_label_encoder=False,
        verbosity=0,
    )
    model.fit(df.values, y)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)

    logger.info("XGBoost trained: %d samples, %d stress days", len(y), n_stress)
    return model


def load_model() -> XGBClassifier:
    if MODEL_PATH.exists():
        with open(MODEL_PATH, "rb") as f:
            return pickle.load(f)
    return None


def predict_lsi(features_df: pd.DataFrame, model: XGBClassifier = None) -> pd.DataFrame:
    """
    Predict LSI (0–100) and SHAP-based module contributions.

    Returns DataFrame with columns:
      LSI, status, M1_contrib, M2_contrib, M3_contrib, M4_contrib, M5_contrib
    """
    if model is None:
        model = load_model()
        if model is None:
            raise RuntimeError("Model not trained. Run pipeline --init first.")

    df = features_df[FEATURE_COLS].fillna(0).copy()

    # Apply tax-week weight reduction
    tax_mask = df["Tax_Week_Flag"] == 1
    for col in ["MAD_score_spread", "MAD_score_RUONIA",
                "MAD_score_cover_repo", "MAD_score_rate_spread",
                "MAD_score_CBR", "MAD_score_Roskazna"]:
        df.loc[tax_mask, col] *= TAX_WEEK_WEIGHT_REDUCTION

    # Raw stress probability 0–1
    raw_proba = model.predict_proba(df.values)[:, 1]

    # Apply Seasonal_Factor from M4 as multiplier, clamp to [0, 100]
    seasonal = features_df["Seasonal_Factor"].fillna(1.0).values
    lsi = np.clip(raw_proba * seasonal * 100, 0, 100)

    # SHAP values for interpretability
    explainer = shap.TreeExplainer(model)
    shap_vals = explainer.shap_values(df.values)
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[1]  # class 1 (stress)

    shap_df = pd.DataFrame(shap_vals, columns=FEATURE_COLS, index=df.index)

    # Aggregate SHAP by module
    results = pd.DataFrame({"LSI": lsi}, index=df.index)
    total_abs_shap = shap_df.abs().sum(axis=1).replace(0, 1)

    for module_name, feat_cols in MODULE_FEATURE_MAP.items():
        present = [c for c in feat_cols if c in shap_df.columns]
        module_shap = shap_df[present].abs().sum(axis=1)
        short = module_name.split("(")[0].strip()  # "M1", "M2", ...
        results[f"{short}_contrib_pct"] = (module_shap / total_abs_shap * 100).round(1)
        results[f"{short}_shap_sum"] = shap_df[present].sum(axis=1).round(3)

    # Status
    results["status"] = pd.cut(
        results["LSI"],
        bins=[-1, 40, 70, 101],
        labels=["ЗЕЛЁНЫЙ", "ЖЁЛТЫЙ", "КРАСНЫЙ"],
    ).astype(str)

    return results
