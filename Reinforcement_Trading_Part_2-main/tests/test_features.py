import numpy as np
import pandas as pd
import pytest

from features import (
    add_stationary_features,
    add_time_features,
    atr,
    prepare_feature_frame,
    rsi,
    true_range,
)


class TestTrueRange:
    def test_first_bar_is_high_low(self):
        df = pd.DataFrame({"High": [10.0, 11.0], "Low": [8.0, 9.5], "Close": [9.0, 10.0]})
        assert true_range(df).iloc[0] == pytest.approx(2.0)

    def test_uses_max_of_three_candidates(self):
        # Gap down: |Low - prev_close| dominates the intrabar range.
        df = pd.DataFrame({"High": [10.0, 6.0], "Low": [8.0, 5.0], "Close": [9.0, 5.5]})
        assert true_range(df).iloc[1] == pytest.approx(4.0)

    def test_never_negative(self, ohlcv):
        assert (true_range(ohlcv).dropna() >= 0).all()


class TestATR:
    def test_nan_before_min_periods(self, ohlcv):
        out = atr(ohlcv, n=14)
        assert out.iloc[:13].isna().all()
        assert np.isfinite(out.iloc[13])

    def test_constant_range_converges_to_that_range(self):
        n = 100
        df = pd.DataFrame({
            "High": np.full(n, 11.0),
            "Low": np.full(n, 9.0),
            "Close": np.full(n, 10.0),
        })
        assert atr(df, n=14).iloc[-1] == pytest.approx(2.0, abs=1e-6)

    def test_is_causal(self, ohlcv):
        cut = 300
        full = atr(ohlcv, n=14).iloc[:cut]
        partial = atr(ohlcv.iloc[:cut], n=14)
        pd.testing.assert_series_equal(full, partial)


class TestRSI:
    def test_strong_uptrend_reads_above_neutral(self):
        rng = np.random.default_rng(1)
        close = pd.Series(np.cumsum(rng.normal(0.6, 1.0, 500)) + 100.0)
        out = rsi(close, n=14).iloc[14:]
        assert out.median() > 60.0
        assert (out > 50.0).mean() > 0.8

    def test_monotonic_fall_is_zero(self):
        close = pd.Series(np.arange(100, 0, -1, dtype=float))
        assert rsi(close, n=14).iloc[-1] == pytest.approx(0.0)

    def test_zero_average_loss_falls_back_to_neutral(self):
        # avg_loss == 0 makes rs undefined, so the implementation's fillna(50)
        # reports neutral instead of the textbook 100.
        close = pd.Series(np.arange(1, 101, dtype=float))
        assert rsi(close, n=14).iloc[-1] == pytest.approx(50.0)

    def test_warmup_filled_with_neutral_50(self):
        close = pd.Series(np.arange(1, 40, dtype=float))
        assert (rsi(close, n=14).iloc[:14] == 50.0).all()

    def test_bounded_between_0_and_100(self, ohlcv):
        out = rsi(ohlcv["Close"], n=14)
        assert out.between(0.0, 100.0).all()


class TestAddTimeFeatures:
    def test_cyclical_encodings_are_unit_circle(self, ohlcv):
        out = add_time_features(ohlcv)
        assert np.allclose(out["tod_sin"] ** 2 + out["tod_cos"] ** 2, 1.0)
        assert np.allclose(out["dow_sin"] ** 2 + out["dow_cos"] ** 2, 1.0)

    def test_midnight_encoding(self):
        idx = pd.DatetimeIndex(["2021-01-04 00:00:00"], tz="UTC")
        out = add_time_features(pd.DataFrame({"Close": [1.0]}, index=idx))
        assert out["tod_sin"].iloc[0] == pytest.approx(0.0)
        assert out["tod_cos"].iloc[0] == pytest.approx(1.0)

    @pytest.mark.parametrize(
        "hour_utc, expected",
        [
            (3, {"session_asia": 1, "session_london": 0, "session_newyork": 0,
                 "session_london_ny_overlap": 0}),
            (9, {"session_asia": 0, "session_london": 1, "session_newyork": 0,
                 "session_london_ny_overlap": 0}),
            (14, {"session_asia": 0, "session_london": 1, "session_newyork": 1,
                  "session_london_ny_overlap": 1}),
            (20, {"session_asia": 0, "session_london": 0, "session_newyork": 1,
                  "session_london_ny_overlap": 0}),
            (23, {"session_asia": 0, "session_london": 0, "session_newyork": 0,
                  "session_london_ny_overlap": 0}),
        ],
    )
    def test_session_flags(self, hour_utc, expected):
        idx = pd.DatetimeIndex([f"2021-01-04 {hour_utc:02d}:00:00"], tz="UTC")
        out = add_time_features(pd.DataFrame({"Close": [1.0]}, index=idx))
        for col, want in expected.items():
            assert out[col].iloc[0] == want, col

    def test_sessions_derived_from_utc_not_local(self):
        # 09:00 Tokyo == 00:00 UTC, i.e. the Asia session, not London.
        idx = pd.DatetimeIndex(["2021-01-04 09:00:00"], tz="Asia/Tokyo")
        out = add_time_features(pd.DataFrame({"Close": [1.0]}, index=idx))
        assert out["session_asia"].iloc[0] == 1
        assert out["session_london"].iloc[0] == 0

    def test_naive_index_is_treated_as_utc(self):
        idx = pd.DatetimeIndex(["2021-01-04 03:00:00"])
        out = add_time_features(pd.DataFrame({"Close": [1.0]}, index=idx))
        assert out["session_asia"].iloc[0] == 1

    def test_does_not_mutate_input(self, ohlcv):
        before = ohlcv.columns.tolist()
        add_time_features(ohlcv)
        assert ohlcv.columns.tolist() == before


class TestAddStationaryFeatures:
    def test_returns_expected_feature_columns(self, ohlcv):
        out, cols = add_stationary_features(ohlcv)
        assert len(cols) == 25
        assert len(set(cols)) == len(cols)
        assert set(cols).issubset(out.columns)

    def test_dropped_collinear_features_absent(self, ohlcv):
        _, cols = add_stationary_features(ohlcv)
        for dropped in ("ema50_slope5_atr", "rsi_centered", "roc5_atr", "body_atr"):
            assert dropped not in cols

    def test_original_columns_preserved(self, ohlcv):
        out, _ = add_stationary_features(ohlcv)
        for col in ("Open", "High", "Low", "Close", "Volume"):
            pd.testing.assert_series_equal(out[col], ohlcv[col])

    def test_no_infinities_in_feature_columns(self, ohlcv):
        out, cols = add_stationary_features(ohlcv)
        assert not np.isinf(out[cols].to_numpy(dtype=float)).any()

    def test_bollinger_bands_ordered(self, ohlcv):
        out, _ = add_stationary_features(ohlcv)
        sub = out[["bb_lower", "bb_mid", "bb_upper", "bb_width"]].dropna()
        assert (sub["bb_lower"] <= sub["bb_mid"]).all()
        assert (sub["bb_mid"] <= sub["bb_upper"]).all()
        assert (sub["bb_width"] >= 0).all()

    def test_macd_hist_is_macd_minus_signal(self, ohlcv):
        out, _ = add_stationary_features(ohlcv)
        expected = (out["macd"] - out["macd_signal"]).dropna()
        pd.testing.assert_series_equal(out["macd_hist"].dropna(), expected, check_names=False)

    def test_wick_ratios_within_unit_interval(self, ohlcv):
        out, _ = add_stationary_features(ohlcv)
        for col in ("upper_wick_ratio", "lower_wick_ratio"):
            vals = out[col].dropna()
            assert vals.between(0.0, 1.0).all(), col

    def test_features_are_causal(self, ohlcv):
        cut = 400
        full, cols = add_stationary_features(ohlcv)
        partial, _ = add_stationary_features(ohlcv.iloc[:cut])
        common = partial.index.intersection(full.index)
        pd.testing.assert_frame_equal(
            partial.loc[common, cols], full.loc[common, cols]
        )

    def test_zero_atr_does_not_produce_inf(self):
        n = 80
        idx = pd.date_range("2021-01-01", periods=n, freq="1h", tz="UTC")
        flat = pd.DataFrame(
            {"Open": 100.0, "High": 100.0, "Low": 100.0, "Close": 100.0, "Volume": 1.0},
            index=idx,
        )
        out, cols = add_stationary_features(flat)
        assert not np.isinf(out[cols].to_numpy(dtype=float)).any()

    def test_respects_custom_periods(self, ohlcv):
        out_short, _ = add_stationary_features(ohlcv, atr_period=5, rsi_period=5)
        out_long, _ = add_stationary_features(ohlcv, atr_period=30, rsi_period=30)
        assert not out_short["atr"].equals(out_long["atr"])
        assert np.isfinite(out_short["atr"].iloc[5])
        assert not np.isfinite(out_long["atr"].iloc[5])


class TestPrepareFeatureFrame:
    def test_drops_warmup_and_nans(self, ohlcv):
        feat, cols = prepare_feature_frame(ohlcv, warmup_bars=250)
        assert len(feat) <= len(ohlcv) - 250
        assert not feat[cols + ["atr", "ema20", "ema50", "ema200"]].isna().any().any()

    def test_index_is_subset_of_input(self, ohlcv):
        feat, _ = prepare_feature_frame(ohlcv, warmup_bars=250)
        assert feat.index.isin(ohlcv.index).all()
        assert feat.index.is_monotonic_increasing

    def test_short_frame_yields_empty_result(self):
        idx = pd.date_range("2021-01-01", periods=50, freq="1h", tz="UTC")
        small = pd.DataFrame(
            {"Open": 1.0, "High": 1.5, "Low": 0.5, "Close": 1.0, "Volume": 1.0}, index=idx
        )
        feat, cols = prepare_feature_frame(small, warmup_bars=250)
        assert feat.empty
        assert cols
