"""Shared FX data loading for the GP strategies.

gp_strategy_progress.py (Backtesting.py) and gp_strategy_progress_vectorbt.py
loaded the same CSVs with the same datetime detection, OHLC standardisation,
resampling and train/val/test slicing.  One implementation keeps both engines
trading identical bars.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import pandas as pd

# FX symbols and the canonical GP input order (16 names).
PAIRS = ["EURUSD", "GBPUSD", "AUDUSD", "USDJPY"]
ARG_NAMES = [f"{p}_{f}" for p in PAIRS for f in ("Open", "High", "Low", "Close")]

# Training / validation / test periods (UTC).
TRAIN_START = "2022-07-05 00:00:00"
TRAIN_END = "2024-01-01 23:55:00"
VAL_START = "2024-01-02 00:00:00"
VAL_END = "2024-07-04 23:55:00"
TEST_START = "2024-07-05 00:00:00"
TEST_END = "2025-07-05 23:55:00"

CSV_NAME_TEMPLATE = "{pair}_Candlestick_5_M_BID_05.07.2022-05.07.2025.csv"

_DATETIME_COLUMNS = {"date", "datetime", "time", "timestamp", "gmttime"}
_OHLC_PREFIXES = ("open", "high", "low", "close")


def detect_datetime_column(df: pd.DataFrame) -> str:
    """Name of the first column that *looks* like a datetime column."""
    for col in df.columns:
        if col.lower().replace(" ", "") in _DATETIME_COLUMNS:
            return col
    raise ValueError(
        "No datetime column found. Expected one of Date / Datetime / Gmt time …"
    )


def load_pair_csv(
    symbol: str, path: Path, freq: str = "5min", verbose: bool = True
) -> pd.DataFrame:
    """Load one pair's CSV, keep only OHLC, resample to *freq*.

    Columns are renamed to ``<SYMBOL>_<FIELD>`` so merging pairs is unambiguous.
    Volume is dropped so every pair contributes exactly four columns.
    """
    if verbose:
        print(f"📈 Loading {symbol} data from {path.name}...")
    df = pd.read_csv(path)

    date_col = detect_datetime_column(df)
    df[date_col] = pd.to_datetime(df[date_col], dayfirst=True, utc=True, errors="coerce")
    df = df.dropna(subset=[date_col]).set_index(date_col)

    col_map = {
        col: prefix.capitalize()
        for col in df.columns
        for prefix in _OHLC_PREFIXES
        if col.lower().startswith(prefix)
    }
    df = df[list(col_map)].rename(columns=col_map)

    df = df.resample(freq, label="right", closed="right").agg({
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
    }).ffill()

    df.columns = [f"{symbol}_{c}" for c in df.columns]
    if verbose:
        print(f"{symbol}: {len(df)} bars loaded and resampled with columns: "
              f"{sorted(df.columns)}")
    return df


def load_all_pairs(
    data_dir: Path,
    pairs: List[str] = PAIRS,
    freq: str = "5min",
    verbose: bool = True,
) -> pd.DataFrame:
    """Every pair merged into one wide frame indexed by timestamp."""
    if verbose:
        print(f" Loading {len(pairs)} currency pairs from {data_dir}...")
    dfs = []
    for i, pair in enumerate(pairs):
        csv_path = Path(data_dir) / CSV_NAME_TEMPLATE.format(pair=pair)
        if not csv_path.exists():
            raise FileNotFoundError(csv_path)
        dfs.append(load_pair_csv(pair, csv_path, freq=freq, verbose=verbose))
        if verbose:
            print(f"Progress: {i+1}/{len(pairs)} pairs loaded "
                  f"({(i+1)/len(pairs)*100:.1f}%)")

    if verbose:
        print(" Merging all pairs into unified dataset...")
    combined = pd.concat(dfs, axis=1).dropna()
    if verbose:
        print(f" Dataset merged: {len(combined)} synchronized bars across all pairs")
    return combined


def split_dataset(
    df: pd.DataFrame, verbose: bool = True
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(train, validation, test) slices according to the period constants."""
    if verbose:
        print(" Splitting dataset into train/validation/test periods...")
    train = df.loc[TRAIN_START:TRAIN_END].copy()
    val = df.loc[VAL_START:VAL_END].copy()
    test = df.loc[TEST_START:TEST_END].copy()
    if verbose:
        print(f" Training set: {len(train)} bars ({TRAIN_START} to {TRAIN_END})")
        print(f" Validation set: {len(val)} bars ({VAL_START} to {VAL_END})")
        print(f" Test set: {len(test)} bars ({TEST_START} to {TEST_END})")
    return train, val, test
