"""MAD (Median Absolute Deviation) normalization — core signal utility."""
import numpy as np
import pandas as pd
from config import MAD_WINDOW_YEARS, MAD_MIN_WINDOW_DAYS


def mad_normalize(series: pd.Series, window_years: int = MAD_WINDOW_YEARS) -> pd.Series:
    """
    Compute rolling MAD z-score: (x - median) / (MAD * 1.4826).
    Window = window_years * 252 trading days, min periods = MAD_MIN_WINDOW_DAYS.
    """
    window = window_years * 252
    min_periods = min(MAD_MIN_WINDOW_DAYS, len(series))

    def _mad_score(arr: np.ndarray) -> float:
        if len(arr) < 2:
            return 0.0
        med = np.median(arr)
        mad = np.median(np.abs(arr - med))
        if mad < 1e-10:
            return 0.0
        return float((arr[-1] - med) / (mad * 1.4826))

    return series.rolling(window=window, min_periods=min_periods).apply(
        _mad_score, raw=True
    )


def clip_mad(series: pd.Series, clip: float = 5.0) -> pd.Series:
    """Clip extreme MAD scores to [-clip, clip] for stability."""
    return series.clip(-clip, clip)


def normalize_to_0_100(series: pd.Series, clip: float = 4.0) -> pd.Series:
    """Map MAD score → [0, 100] via sigmoid-like transform."""
    clipped = series.clip(-clip, clip)
    return (clipped + clip) / (2 * clip) * 100
