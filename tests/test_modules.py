"""Unit tests for all 5 modules."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np
import pytest

from utils.mad_normalizer import mad_normalize, clip_mad


class TestMADNormalizer:
    def test_zero_mad(self):
        s = pd.Series([5.0] * 300)
        result = mad_normalize(s)
        assert result.dropna().abs().max() < 1e-6

    def test_positive_spike(self):
        # Build a series with clear spike: 100 baseline values then spike
        # Use window=1 year (252) so spike is clearly detectable
        rng = np.random.default_rng(42)
        base = rng.normal(0, 1, 260)
        base[-1] = 50.0  # extreme spike
        s = pd.Series(base)
        result = mad_normalize(s, window_years=1)
        assert result.iloc[-1] > 3.0

    def test_output_length(self):
        s = pd.Series(np.random.randn(500))
        result = mad_normalize(s)
        assert len(result) == len(s)

    def test_clip(self):
        s = pd.Series(np.random.randn(500) * 10)
        result = clip_mad(mad_normalize(s), clip=5.0)
        assert result.dropna().abs().max() <= 5.0 + 1e-9


class TestM1Reserves:
    def test_run_synthetic(self):
        from modules.m1_reserves import run
        df = run(force_synthetic=True)
        assert not df.empty
        assert "MAD_score_spread" in df.columns
        assert "MAD_score_RUONIA" in df.columns
        assert "Flag_EndOfPeriod" in df.columns

    def test_flag_values(self):
        from modules.m1_reserves import run
        df = run(force_synthetic=True)
        assert df["Flag_EndOfPeriod"].isin([0, 1]).all()

    def test_mad_finite(self):
        from modules.m1_reserves import run
        df = run(force_synthetic=True)
        assert df["MAD_score_spread"].dropna().apply(np.isfinite).all()


class TestM2Repo:
    def test_run_synthetic(self):
        from modules.m2_repo import run
        df = run(force_synthetic=True)
        assert not df.empty
        assert "MAD_score_cover" in df.columns
        assert "Flag_Demand" in df.columns

    def test_flag_demand_condition(self):
        from modules.m2_repo import run
        df = run(force_synthetic=True)
        # Flag_Demand should be 1 when cover_ratio_raw > 2.0
        if "cover_ratio_raw" in df.columns:
            high_cover = df["cover_ratio_raw"] > 2.0
            # Should mostly agree (some forward-fill discrepancy allowed)
            agree = (df["Flag_Demand"] == high_cover.astype(int)).mean()
            assert agree > 0.85


class TestM3OFZ:
    def test_run_synthetic(self):
        from modules.m3_ofz import run
        df = run(force_synthetic=True)
        assert not df.empty
        assert "Flag_Nedospros" in df.columns
        assert "Flag_Perespros" in df.columns

    def test_flags_exclusive(self):
        from modules.m3_ofz import run
        df = run(force_synthetic=True)
        # Can't have both flags at the same time
        both = (df["Flag_Nedospros"] == 1) & (df["Flag_Perespros"] == 1)
        assert not both.any()


class TestM4Tax:
    def test_run_returns_flags(self):
        from modules.m4_tax import run
        df = run(force_synthetic=True, start="2024-01-01", end="2024-12-31")
        assert not df.empty
        assert "Tax_Week_Flag" in df.columns
        assert "Seasonal_Factor" in df.columns

    def test_seasonal_factor_range(self):
        from modules.m4_tax import run
        df = run(force_synthetic=True, start="2024-01-01", end="2024-12-31")
        assert (df["Seasonal_Factor"] >= 1.0).all()
        assert (df["Seasonal_Factor"] <= 1.4).all()

    def test_tax_week_flag_binary(self):
        from modules.m4_tax import run
        df = run(force_synthetic=True, start="2024-01-01", end="2024-12-31")
        assert df["Tax_Week_Flag"].isin([0, 1]).all()


class TestM5Treasury:
    def test_run_synthetic(self):
        from modules.m5_treasury import run
        df = run(force_synthetic=True)
        assert not df.empty
        assert "MAD_score_CBR" in df.columns
        assert "Flag_Budget_Drain" in df.columns

    def test_drain_flag_condition(self):
        from modules.m5_treasury import run
        df = run(force_synthetic=True)
        if "delta_weekly" in df.columns:
            drain_expected = df["delta_weekly"] < -300
            agree = (df["Flag_Budget_Drain"] == drain_expected.astype(int)).mean()
            assert agree > 0.90


class TestCalendarUtils:
    def test_tax_dates_generated(self):
        from utils.calendar_utils import build_tax_calendar
        dates = build_tax_calendar("2024-01-01", "2024-12-31")
        assert len(dates) > 0

    def test_is_tax_week(self):
        from utils.calendar_utils import is_tax_week, make_bdate_range
        idx = make_bdate_range("2024-01-01", "2024-12-31")
        flags = is_tax_week(idx)
        assert flags.isin([0, 1]).all()
        assert flags.sum() > 0  # some tax weeks should be flagged

    def test_end_of_quarter(self):
        from utils.calendar_utils import is_end_of_quarter
        import pandas as pd
        idx = pd.bdate_range("2024-01-01", "2024-12-31")
        flags = is_end_of_quarter(idx)
        # March 31 area should be flagged
        march_end = flags[idx.month == 3]
        assert march_end.sum() > 0
