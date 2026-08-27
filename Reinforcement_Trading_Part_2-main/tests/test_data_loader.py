from itertools import pairwise

import numpy as np
import pandas as pd
import pytest
from conftest import make_ohlcv

from data_loader import (
    OHLCV,
    _standardize_columns,
    describe_data,
    load_mt_ohlcv_csv,
    make_sliding_folds,
    make_walk_forward_folds,
    resample_ohlcv,
    split_train_val_test,
)


class TestStandardizeColumns:
    def test_renames_case_and_whitespace_variants(self):
        df = pd.DataFrame(columns=["open ", "HIGH", "Low", " close", "volume"])
        assert _standardize_columns(df).columns.tolist() == OHLCV

    def test_leaves_unknown_columns_alone(self):
        df = pd.DataFrame(columns=["Time (EET)", "open", "spread"])
        assert _standardize_columns(df).columns.tolist() == ["Time (EET)", "Open", "spread"]

    def test_does_not_mutate_input(self):
        df = pd.DataFrame(columns=["open"])
        _standardize_columns(df)
        assert df.columns.tolist() == ["open"]


class TestLoadMtOhlcvCsv:
    def test_loads_ohlcv_sorted_and_tz_aware(self, mt_csv):
        df = load_mt_ohlcv_csv(mt_csv)
        assert df.columns.tolist() == OHLCV
        assert df.index.tz is not None
        assert df.index.is_monotonic_increasing
        assert len(df) == 200

    def test_shifts_index_to_bar_close(self, mt_csv):
        opens = load_mt_ohlcv_csv(mt_csv, timestamp_is_bar_open=False, bar_duration="1h")
        closes = load_mt_ohlcv_csv(mt_csv, timestamp_is_bar_open=True, bar_duration="1h")
        assert (closes.index - opens.index == pd.Timedelta("1h")).all()

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_mt_ohlcv_csv(tmp_path / "nope.csv")

    def test_missing_time_column_raises(self, tmp_path):
        path = tmp_path / "no_time.csv"
        pd.DataFrame({c: [1.0] for c in OHLCV}).to_csv(path, index=False)
        with pytest.raises(ValueError, match="time column"):
            load_mt_ohlcv_csv(path)

    def test_missing_ohlcv_column_raises(self, tmp_path):
        path = tmp_path / "no_volume.csv"
        pd.DataFrame({
            "Time (EET)": ["2020.01.01 00:00:00"],
            "Open": [1.0], "High": [1.0], "Low": [1.0], "Close": [1.0],
        }).to_csv(path, index=False)
        with pytest.raises(ValueError, match="Missing OHLCV columns"):
            load_mt_ohlcv_csv(path)

    def test_falls_back_to_any_time_prefixed_column(self, tmp_path):
        path = tmp_path / "timestamp.csv"
        pd.DataFrame({
            "Timestamp": ["2020.01.01 00:00:00", "2020.01.01 01:00:00"],
            "Open": [1.0, 1.0], "High": [2.0, 2.0], "Low": [0.5, 0.5],
            "Close": [1.5, 1.5], "Volume": [10.0, 10.0],
        }).to_csv(path, index=False)
        assert len(load_mt_ohlcv_csv(path, time_col="Time (EET)")) == 2

    def test_non_positive_bar_duration_raises(self, mt_csv):
        with pytest.raises(ValueError, match="bar_duration must be positive"):
            load_mt_ohlcv_csv(mt_csv, timestamp_is_bar_open=True, bar_duration="0min")

    def test_drops_rows_with_unparseable_timestamps(self, tmp_path):
        path = tmp_path / "bad_ts.csv"
        pd.DataFrame({
            "Time (EET)": ["2020.01.01 00:00:00", "not-a-date", "2020.01.01 02:00:00"],
            "Open": [1.0] * 3, "High": [2.0] * 3, "Low": [0.5] * 3,
            "Close": [1.5] * 3, "Volume": [1.0] * 3,
        }).to_csv(path, index=False)
        assert len(load_mt_ohlcv_csv(path, timestamp_is_bar_open=False)) == 2

    def test_drops_inconsistent_bars(self, tmp_path):
        path = tmp_path / "bad_bar.csv"
        pd.DataFrame({
            "Time (EET)": ["2020.01.01 00:00:00", "2020.01.01 01:00:00"],
            "Open": [1.0, 1.0],
            "High": [2.0, 0.9],   # second bar's High is below Open -> impossible
            "Low": [0.5, 0.5],
            "Close": [1.5, 0.8],
            "Volume": [1.0, 1.0],
        }).to_csv(path, index=False)
        df = load_mt_ohlcv_csv(path, timestamp_is_bar_open=False)
        assert len(df) == 1

    def test_deduplicates_timestamps_keeping_last(self, tmp_path):
        path = tmp_path / "dupes.csv"
        pd.DataFrame({
            "Time (EET)": ["2020.01.01 00:00:00", "2020.01.01 00:00:00"],
            "Open": [1.0, 1.0], "High": [2.0, 2.0], "Low": [0.5, 0.5],
            "Close": [1.5, 1.9], "Volume": [1.0, 1.0],
        }).to_csv(path, index=False)
        df = load_mt_ohlcv_csv(path, timestamp_is_bar_open=False)
        assert len(df) == 1
        assert df["Close"].iloc[0] == pytest.approx(1.9)

    def test_fills_missing_volume_with_zero(self, tmp_path):
        path = tmp_path / "no_vol_value.csv"
        pd.DataFrame({
            "Time (EET)": ["2020.01.01 00:00:00"],
            "Open": [1.0], "High": [2.0], "Low": [0.5], "Close": [1.5], "Volume": [""],
        }).to_csv(path, index=False)
        df = load_mt_ohlcv_csv(path, timestamp_is_bar_open=False)
        assert df["Volume"].iloc[0] == 0.0

    def test_ambiguous_dst_timestamp_falls_back(self, tmp_path):
        # 03:xx local on the Helsinki DST-end date occurs twice; "infer" cannot
        # resolve a lone ambiguous stamp, so the loader retries with ambiguous=True.
        path = tmp_path / "dst.csv"
        pd.DataFrame({
            "Time (EET)": ["2020.10.25 03:00:00", "2020.10.25 05:00:00"],
            "Open": [1.0, 1.0], "High": [2.0, 2.0], "Low": [0.5, 0.5],
            "Close": [1.5, 1.5], "Volume": [1.0, 1.0],
        }).to_csv(path, index=False)
        df = load_mt_ohlcv_csv(path, timestamp_is_bar_open=False)
        assert len(df) == 2
        assert df.index.tz is not None

    def test_date_filters(self, mt_csv):
        full = load_mt_ohlcv_csv(mt_csv)
        cut = full.index[100]
        after = load_mt_ohlcv_csv(mt_csv, start_date=str(cut.tz_localize(None)))
        before = load_mt_ohlcv_csv(mt_csv, end_date=str(cut.tz_localize(None)))
        assert after.index.min() >= cut
        assert before.index.max() <= cut
        assert len(after) + len(before) == len(full) + 1

    def test_max_days_for_demo_keeps_tail(self, mt_csv):
        full = load_mt_ohlcv_csv(mt_csv)
        demo = load_mt_ohlcv_csv(mt_csv, max_days_for_demo=2)
        assert demo.index.max() == full.index.max()
        assert demo.index.min() >= full.index.max() - pd.Timedelta(days=2)
        assert len(demo) < len(full)


class TestResampleOhlcv:
    def test_aggregation_rules(self):
        df = make_ohlcv(n=9, freq="1h", tz="UTC", seed=3)
        out = resample_ohlcv(df, rule="4h")
        # Buckets are right-closed and right-labelled: the 04:00 row covers
        # bars 01:00–04:00.
        block = df.iloc[1:5]
        row = out.loc[df.index[4]]
        assert row["Open"] == pytest.approx(block["Open"].iloc[0])
        assert row["High"] == pytest.approx(block["High"].max())
        assert row["Low"] == pytest.approx(block["Low"].min())
        assert row["Close"] == pytest.approx(block["Close"].iloc[-1])
        assert row["Volume"] == pytest.approx(block["Volume"].sum())

    def test_preserves_timezone_and_reduces_rows(self):
        df = make_ohlcv(n=240, freq="1h", tz="Europe/Helsinki")
        out = resample_ohlcv(df, rule="1D")
        assert str(out.index.tz) == str(df.index.tz)
        assert len(out) < len(df)

    def test_empty_buckets_dropped(self):
        df = make_ohlcv(n=4, freq="1h", tz="UTC")
        gapped = pd.concat([df, make_ohlcv(n=4, freq="1h", start="2020-02-01", tz="UTC")])
        out = resample_ohlcv(gapped, rule="1D")
        # A month-long gap would leave ~30 all-NaN daily buckets if kept.
        assert len(out) <= 4
        assert not out.isna().any().any()


class TestDescribeData:
    def test_empty_input(self):
        out = describe_data(pd.DataFrame())
        assert out.empty
        assert out.columns.tolist() == ["value"]

    def test_reports_shape_and_range(self, ohlcv):
        out = describe_data(ohlcv)["value"]
        assert out["rows"] == len(ohlcv)
        assert out["duplicated_timestamps"] == 0
        assert out["missing_ohlc_rows"] == 0
        assert out["median_spacing"] == str(pd.Timedelta("1h"))
        assert out["min_close"] == pytest.approx(ohlcv["Close"].min())
        assert out["max_close"] == pytest.approx(ohlcv["Close"].max())

    def test_counts_missing_and_duplicates(self, ohlcv):
        df = ohlcv.copy()
        df.iloc[5, df.columns.get_loc("Close")] = np.nan
        df = pd.concat([df, df.iloc[[0]]])
        out = describe_data(df)["value"]
        assert out["missing_ohlc_rows"] == 1
        assert out["duplicated_timestamps"] == 1

    def test_single_row_spacing_is_na(self, ohlcv):
        assert describe_data(ohlcv.iloc[:1])["value"]["median_spacing"] == "NA"


class TestSplitTrainValTest:
    def test_fractions_without_embargo(self, ohlcv):
        train, val, test = split_train_val_test(ohlcv, 0.6, 0.2, embargo_bars=0)
        assert (len(train), len(val), len(test)) == (360, 120, 120)
        assert len(train) + len(val) + len(test) == len(ohlcv)

    def test_embargo_creates_gaps_and_preserves_order(self, ohlcv):
        train, val, test = split_train_val_test(ohlcv, 0.6, 0.2, embargo_bars=20)
        assert len(train) == 360 - 20
        assert train.index.max() < val.index.min() < test.index.min()
        assert (val.index.min() - train.index.max()) > pd.Timedelta("20h")

    def test_segments_are_disjoint(self, ohlcv):
        train, val, test = split_train_val_test(ohlcv, 0.6, 0.2, embargo_bars=20)
        assert not train.index.intersection(val.index).size
        assert not val.index.intersection(test.index).size

    def test_oversized_embargo_yields_empty_middle(self, ohlcv):
        train, val, test = split_train_val_test(ohlcv, 0.6, 0.2, embargo_bars=1000)
        assert train.empty
        assert val.empty
        assert test.empty


class TestMakeWalkForwardFolds:
    def test_fold_count_and_chronology(self, ohlcv):
        folds, _ = make_walk_forward_folds(ohlcv, n_folds=3, test_frac=0.15, embargo_bars=10)
        assert len(folds) == 3
        for train, val in folds:
            assert not train.empty and not val.empty
            assert train.index.max() < val.index.min()
        for (_, v0), (_, v1) in pairwise(folds):
            assert v0.index.min() < v1.index.min()

    def test_sealed_test_never_overlaps_folds(self, ohlcv):
        folds, test = make_walk_forward_folds(ohlcv, n_folds=3, test_frac=0.15, embargo_bars=10)
        assert not test.empty
        for train, val in folds:
            assert val.index.max() < test.index.min()
            assert not train.index.intersection(test.index).size

    def test_anchored_train_windows_expand(self, ohlcv):
        anchored, _ = make_walk_forward_folds(ohlcv, n_folds=3, embargo_bars=10, anchored=True)
        sizes = [len(train) for train, _ in anchored]
        assert sizes == sorted(sizes)
        assert sizes[0] < sizes[-1]
        assert all(train.index.min() == anchored[0][0].index.min() for train, _ in anchored)

    def test_rolling_train_windows_are_fixed_size_and_move(self, ohlcv):
        rolling, _ = make_walk_forward_folds(ohlcv, n_folds=3, embargo_bars=10, anchored=False)
        sizes = {len(train) for train, _ in rolling}
        assert len(sizes) == 1
        starts = [train.index.min() for train, _ in rolling]
        assert starts == sorted(starts) and starts[0] < starts[-1]

    def test_last_fold_absorbs_remainder(self):
        df = make_ohlcv(n=1000, tz="UTC")
        folds, _ = make_walk_forward_folds(df, n_folds=3, test_frac=0.1, embargo_bars=10)
        dev_end = int(len(df) * 0.9)
        assert folds[-1][1].index.max() == df.index[dev_end - 1]

    def test_shared_sealed_holdout_matches_single_split(self, ohlcv):
        _, _, test_single = split_train_val_test(ohlcv, 0.8, 0.1, embargo_bars=10)
        _, test_wf = make_walk_forward_folds(ohlcv, n_folds=3, test_frac=0.1, embargo_bars=10)
        pd.testing.assert_frame_equal(test_single, test_wf)

    def test_invalid_n_folds_raises(self, ohlcv):
        with pytest.raises(ValueError, match="n_folds must be >= 1"):
            make_walk_forward_folds(ohlcv, n_folds=0)

    def test_block_too_small_for_embargo_raises(self, ohlcv):
        with pytest.raises(ValueError, match="too small for an embargo"):
            make_walk_forward_folds(ohlcv, n_folds=5, embargo_bars=200)


class TestMakeSlidingFolds:
    @pytest.fixture
    def long_df(self):
        return make_ohlcv(n=24 * 365 * 8, tz="UTC")  # ~8 years of hourly bars

    def test_empty_input_returns_no_folds(self):
        assert make_sliding_folds(pd.DataFrame()) == []

    def test_windows_are_ordered_and_disjoint(self, long_df):
        folds = make_sliding_folds(long_df, train_years=3, val_months=6, test_months=6,
                                   step_months=6, embargo_bars=10)
        assert folds
        for train, val, test in folds:
            assert train.index.max() < val.index.min() < test.index.min()
            assert not train.index.intersection(val.index).size
            assert not val.index.intersection(test.index).size

    def test_calendar_window_lengths(self, long_df):
        folds = make_sliding_folds(long_df, train_years=3, val_months=6, test_months=6,
                                   step_months=6, embargo_bars=0)
        train, val, test = folds[0]
        assert (val.index.max() - train.index.min()) >= pd.Timedelta(days=365 * 3)
        for window, months in ((val, 6), (test, 6)):
            span = window.index.max() - window.index.min()
            assert pd.Timedelta(days=30 * months - 35) < span < pd.Timedelta(days=30 * months + 35)

    def test_steps_forward_by_step_months(self, long_df):
        folds = make_sliding_folds(long_df, train_years=3, val_months=6, test_months=6,
                                   step_months=6, embargo_bars=0)
        starts = [train.index.min() for train, _, _ in folds]
        gap = starts[1] - starts[0]
        assert pd.Timedelta(days=150) < gap < pd.Timedelta(days=200)

    def test_contiguous_test_windows_when_step_equals_test(self, long_df):
        folds = make_sliding_folds(long_df, train_years=3, val_months=6, test_months=6,
                                   step_months=6, embargo_bars=0)
        for (_, _, t0), (_, _, t1) in pairwise(folds):
            assert t1.index.min() > t0.index.max()
            assert (t1.index.min() - t0.index.max()) < pd.Timedelta("2h")

    def test_larger_step_yields_fewer_folds(self, long_df):
        few = make_sliding_folds(long_df, train_years=3, step_months=12, embargo_bars=0)
        many = make_sliding_folds(long_df, train_years=3, step_months=6, embargo_bars=0)
        assert 0 < len(few) < len(many)

    def test_no_folds_when_data_shorter_than_window(self):
        df = make_ohlcv(n=24 * 200, tz="UTC")
        assert make_sliding_folds(df, train_years=5, embargo_bars=0) == []

    def test_stops_when_next_train_window_would_overrun(self, long_df):
        folds = make_sliding_folds(long_df, train_years=3, val_months=6, test_months=6,
                                   step_months=60, embargo_bars=0)
        assert len(folds) == 1

    def test_embargo_purges_start_of_val_and_test(self, long_df):
        no_emb = make_sliding_folds(long_df, train_years=3, embargo_bars=0)
        emb = make_sliding_folds(long_df, train_years=3, embargo_bars=50)
        assert len(no_emb) == len(emb)
        assert emb[0][1].index.min() > no_emb[0][1].index.min()
        assert emb[0][2].index.min() > no_emb[0][2].index.min()
        assert len(emb[0][0]) < len(no_emb[0][0])
