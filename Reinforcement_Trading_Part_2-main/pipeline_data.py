"""CFG-driven data pipeline shared by every entry point.

``data_loader`` and ``features`` stay parameter-driven and CFG-free.  This module
binds them to CFG once so run_pipeline / train_ppo / view_results /
training_diagnostics / final_holdout_eval all see byte-identical bars, features
and splits.
"""
from __future__ import annotations

import pandas as pd

from config import CFG
from data_loader import (
    load_mt_ohlcv_csv,
    make_walk_forward_folds,
    resample_ohlcv,
    split_train_val_test,
)
from features import prepare_feature_frame


def slice_m1_for_decision_window(m1_df: pd.DataFrame,
                                 decision_df: pd.DataFrame) -> pd.DataFrame:
    """Execution bars strictly inside the decision frame's time span."""
    if decision_df.empty:
        return m1_df.iloc[0:0].copy()
    start = decision_df.index.min()
    end = decision_df.index.max()
    return m1_df.loc[(m1_df.index > start) & (m1_df.index <= end)].copy()


def load_decision_frames() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    """Load M1, resample to the decision timeframe, build the causal features.

    Returns (m1, decision, feat, feature_cols); ``decision`` is the raw
    resampled OHLCV frame that leakage checks and session plots need.
    """
    m1 = load_mt_ohlcv_csv(
        CFG.csv_path,
        time_col=CFG.time_col,
        source_tz=CFG.source_tz,
        timestamp_is_bar_open=CFG.timestamp_is_bar_open,
        bar_duration=CFG.pandas_execution_tf,
        start_date=CFG.start_date,
        end_date=CFG.end_date,
        max_days_for_demo=CFG.max_days_for_demo,
    )
    decision = resample_ohlcv(m1, CFG.pandas_tf)
    feat, feature_cols = prepare_feature_frame(
        decision,
        warmup_bars=CFG.warmup_bars,
        atr_period=CFG.atr_period,
        rsi_period=CFG.rsi_period,
    )
    return m1, decision, feat, feature_cols


def load_decision_features() -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """load_decision_frames() without the intermediate resampled frame."""
    m1, _decision, feat, feature_cols = load_decision_frames()
    return m1, feat, feature_cols


def split_from_cfg(feat: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Chronological train/val/test split using the CFG fractions and embargo."""
    return split_train_val_test(
        feat,
        train_frac=CFG.train_frac,
        val_frac=CFG.val_frac,
        embargo_bars=CFG.split_embargo_bars,
    )


def walk_forward_from_cfg(feat: pd.DataFrame):
    """Walk-forward folds using the CFG settings; test segment stays sealed."""
    return make_walk_forward_folds(
        feat,
        n_folds=CFG.n_walk_forward_folds,
        test_frac=CFG.test_frac,
        embargo_bars=CFG.split_embargo_bars,
        anchored=CFG.walk_forward_anchored,
    )


def load_datasets():
    """Single chronological train/val/test split (legacy mode)."""
    m1, feat, feature_cols = load_decision_features()
    train_feat, val_feat, test_feat = split_from_cfg(feat)
    return m1, feature_cols, train_feat, val_feat, test_feat


def load_folds():
    """Walk-forward variant of load_datasets().

    Returns (m1, feature_cols, folds, test_feat) where ``folds`` is a list of
    ``(train_df, val_df)`` tuples whose validation windows roll forward in time,
    and ``test_feat`` is the sealed final-test segment (identical to the
    single-split test because CFG.test_frac == 1 - train_frac - val_frac).
    """
    m1, feat, feature_cols = load_decision_features()
    folds, test_feat = walk_forward_from_cfg(feat)
    return m1, feature_cols, folds, test_feat
