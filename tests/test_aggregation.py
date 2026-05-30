"""Integration tests for LSI pipeline."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import pytest


class TestLSIPipeline:
    @pytest.fixture(scope="class")
    def lsi_df(self):
        from aggregation.lsi import run_pipeline
        return run_pipeline(force_synthetic=True, retrain=True)

    def test_pipeline_runs(self, lsi_df):
        assert not lsi_df.empty

    def test_lsi_range(self, lsi_df):
        assert (lsi_df["LSI"] >= 0).all()
        assert (lsi_df["LSI"] <= 100).all()

    def test_status_values(self, lsi_df):
        assert lsi_df["status"].isin(["ЗЕЛЁНЫЙ", "ЖЁЛТЫЙ", "КРАСНЫЙ"]).all()

    def test_module_contributions_sum(self, lsi_df):
        contrib_cols = [c for c in lsi_df.columns if c.endswith("_contrib_pct")]
        if contrib_cols:
            # Contributions should approximately sum to 100%
            total = lsi_df[contrib_cols].sum(axis=1)
            assert (total.dropna() > 50).all()

    def test_stress_episodes_detected(self, lsi_df):
        from config import STRESS_EPISODES
        for s_str, e_str, name in STRESS_EPISODES:
            s, e = pd.Timestamp(s_str), pd.Timestamp(e_str)
            mask = (lsi_df.index >= s) & (lsi_df.index <= e)
            if mask.sum() > 10:
                ep_lsi = lsi_df.loc[mask, "LSI"]
                # At least 30% of stress days should have LSI > 40
                pct_above = (ep_lsi > 40).mean()
                assert pct_above > 0.30, f"Episode '{name}': only {pct_above:.0%} days above 40"

    def test_feature_columns_present(self, lsi_df):
        from aggregation.model import FEATURE_COLS
        for col in FEATURE_COLS:
            assert col in lsi_df.columns, f"Missing feature column: {col}"


class TestBacktest:
    @pytest.fixture(scope="class")
    def backtest_results(self):
        from aggregation.lsi import run_pipeline
        from aggregation.backtest import run_backtest
        lsi_df = run_pipeline(force_synthetic=True, retrain=True)
        return run_backtest(lsi_df)

    def test_episode_stats_present(self, backtest_results):
        assert "episode_stats" in backtest_results
        assert len(backtest_results["episode_stats"]) > 0

    def test_threshold_metrics_present(self, backtest_results):
        assert "threshold_metrics" in backtest_results
        assert len(backtest_results["threshold_metrics"]) == 2

    def test_sensitivity_runs(self, backtest_results):
        # Should not raise; may return empty if model not loaded
        assert "sensitivity" in backtest_results


class TestMergeSignals:
    def test_merge_all_modules(self):
        from modules import m1_reserves, m2_repo, m3_ofz, m4_tax, m5_treasury
        from aggregation.lsi import merge_signals

        m1 = m1_reserves.run(force_synthetic=True)
        m2 = m2_repo.run(force_synthetic=True)
        m3 = m3_ofz.run(force_synthetic=True)
        m4 = m4_tax.run(force_synthetic=True)
        m5 = m5_treasury.run(force_synthetic=True)

        merged = merge_signals(m1, m2, m3, m4, m5)
        assert not merged.empty
        assert merged.index.is_monotonic_increasing
        assert not merged.index.duplicated().any()

    def test_no_nan_in_features(self):
        from modules import m1_reserves, m2_repo, m3_ofz, m4_tax, m5_treasury
        from aggregation.lsi import merge_signals
        from aggregation.model import FEATURE_COLS

        m1 = m1_reserves.run(force_synthetic=True)
        m2 = m2_repo.run(force_synthetic=True)
        m3 = m3_ofz.run(force_synthetic=True)
        m4 = m4_tax.run(force_synthetic=True)
        m5 = m5_treasury.run(force_synthetic=True)

        merged = merge_signals(m1, m2, m3, m4, m5)
        for col in FEATURE_COLS:
            nan_count = merged[col].isna().sum()
            assert nan_count == 0, f"Column {col} has {nan_count} NaN values"
