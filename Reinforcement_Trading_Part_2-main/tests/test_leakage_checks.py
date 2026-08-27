import numpy as np
import pandas as pd
import pytest

import features
from features import add_stationary_features
from leakage_checks import assert_feature_stability_when_future_appended


@pytest.fixture
def feature_cols(ohlcv):
    _, cols = add_stationary_features(ohlcv)
    return cols


class TestAssertFeatureStabilityWhenFutureAppended:
    def test_causal_features_pass(self, ohlcv, feature_cols):
        assert assert_feature_stability_when_future_appended(ohlcv, feature_cols, cut_index=400)

    def test_passes_for_several_cut_points(self, ohlcv, feature_cols):
        for cut in (300, 350, 500):
            assert assert_feature_stability_when_future_appended(ohlcv, feature_cols, cut_index=cut)

    def test_respects_custom_indicator_periods(self, ohlcv, feature_cols):
        assert assert_feature_stability_when_future_appended(
            ohlcv, feature_cols, cut_index=400, atr_period=7, rsi_period=21
        )

    def test_detects_look_ahead_feature(self, ohlcv, feature_cols, monkeypatch):
        original = features.add_stationary_features

        def leaky(df, **kwargs):
            out, cols = original(df, **kwargs)
            # Centred rolling mean peeks at future bars.
            out["leaky"] = out["Close"].rolling(11, center=True, min_periods=1).mean()
            return out, cols + ["leaky"]

        monkeypatch.setattr("leakage_checks.add_stationary_features", leaky)
        with pytest.raises(AssertionError, match="Potential leakage"):
            assert_feature_stability_when_future_appended(
                ohlcv, feature_cols + ["leaky"], cut_index=400
            )

    def test_tolerance_can_accept_tiny_differences(self, ohlcv, feature_cols, monkeypatch):
        original = features.add_stationary_features

        def jittered(df, **kwargs):
            out, cols = original(df, **kwargs)
            out["jitter"] = np.linspace(0.0, 1e-8, len(out))
            return out, cols + ["jitter"]

        monkeypatch.setattr("leakage_checks.add_stationary_features", jittered)
        cols = feature_cols + ["jitter"]
        with pytest.raises(AssertionError):
            assert_feature_stability_when_future_appended(ohlcv, cols, cut_index=400)
        assert assert_feature_stability_when_future_appended(
            ohlcv, cols, cut_index=400, atol=1.0
        )

    def test_all_nan_overlap_treated_as_stable(self, ohlcv):
        # A tiny past slice leaves the indicator columns entirely NaN, so the
        # max diff is non-finite and the check reports stability rather than
        # a spurious leak.
        assert assert_feature_stability_when_future_appended(
            ohlcv, ["close_ema20_atr", "ret1_atr"], cut_index=5
        )

    def test_does_not_mutate_input(self, ohlcv, feature_cols):
        before = ohlcv.copy()
        assert_feature_stability_when_future_appended(ohlcv, feature_cols, cut_index=400)
        pd.testing.assert_frame_equal(ohlcv, before)
