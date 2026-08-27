import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def make_ohlcv(n: int = 600, start: str = "2020-01-01 00:00:00", freq: str = "1h",
               tz: str = "Europe/Helsinki", seed: int = 0) -> pd.DataFrame:
    """Deterministic synthetic OHLCV frame indexed by tz-aware bar close time."""
    rng = np.random.default_rng(seed)
    index = pd.date_range(start=start, periods=n, freq=freq, tz=tz, name="Time")
    close = 1800.0 + np.cumsum(rng.normal(0.0, 1.0, size=n))
    open_ = np.concatenate([[close[0]], close[:-1]])
    spread = np.abs(rng.normal(0.0, 0.8, size=n)) + 0.1
    high = np.maximum(open_, close) + spread
    low = np.minimum(open_, close) - spread
    return pd.DataFrame(
        {
            "Open": open_,
            "High": high,
            "Low": low,
            "Close": close,
            "Volume": rng.integers(100, 1000, size=n).astype(float),
        },
        index=index,
    )


@pytest.fixture
def ohlcv() -> pd.DataFrame:
    return make_ohlcv()


@pytest.fixture
def mt_csv(tmp_path: Path) -> Path:
    """MT4/MT5-style CSV: bars timestamped at open, 'Time (EET)' column."""
    df = make_ohlcv(n=200, tz=None)
    out = df.copy()
    out.insert(0, "Time (EET)", df.index.strftime("%Y.%m.%d %H:%M:%S"))
    path = tmp_path / "XAUUSD_1H.csv"
    out.to_csv(path, index=False)
    return path
