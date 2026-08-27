import numpy as np
import pandas as pd
import pytest

from evaluate import drawdown, full_report, summarize_equity, summarize_trades


def equity_frame(values, freq="1h"):
    idx = pd.date_range("2021-01-01", periods=len(values), freq=freq, tz="UTC")
    return pd.DataFrame({"equity": np.asarray(values, dtype=float)}, index=idx)


def trade_frame(pnl, r_mult=None, bars=None):
    n = len(pnl)
    return pd.DataFrame({
        "pnl": np.asarray(pnl, dtype=float),
        "r_mult": np.asarray(r_mult if r_mult is not None else pnl, dtype=float),
        "bars_in_trade": np.asarray(bars if bars is not None else [10] * n, dtype=float),
    })


class TestDrawdown:
    def test_zero_on_monotonic_growth(self):
        dd = drawdown(pd.Series([100.0, 110.0, 120.0]))
        assert (dd == 0.0).all()

    def test_measures_decline_from_running_peak(self):
        dd = drawdown(pd.Series([100.0, 200.0, 150.0, 220.0]))
        assert dd.iloc[2] == pytest.approx(-0.25)
        assert dd.iloc[3] == pytest.approx(0.0)

    def test_never_positive(self):
        rng = np.random.default_rng(0)
        eq = pd.Series(10_000 + np.cumsum(rng.normal(0, 5, 500)))
        assert (drawdown(eq) <= 1e-12).all()


class TestSummarizeEquity:
    def test_empty_frame_returns_empty_dict(self):
        assert summarize_equity(pd.DataFrame()) == {}

    def test_total_return_relative_to_initial_equity(self):
        out = summarize_equity(equity_frame([10_000, 10_500, 11_000]), initial_equity=10_000)
        assert out["final_equity"] == pytest.approx(11_000.0)
        assert out["total_return_pct"] == pytest.approx(10.0)
        assert out["n_equity_points"] == 3

    def test_max_drawdown_reported_as_negative_percentage(self):
        out = summarize_equity(equity_frame([10_000, 12_000, 9_000, 11_000]))
        assert out["max_drawdown_pct"] == pytest.approx(-25.0)

    def test_flat_equity_has_no_sharpe(self):
        out = summarize_equity(equity_frame([10_000] * 10))
        assert out["total_return_pct"] == pytest.approx(0.0)
        assert np.isnan(out["sharpe_like"])
        assert np.isnan(out["sortino_ratio"])
        assert np.isnan(out["calmar_ratio"])

    def test_sharpe_matches_manual_formula(self):
        eq = equity_frame([10_000, 10_100, 10_050, 10_300, 10_250, 10_400])
        ppy = 6_003
        out = summarize_equity(eq, periods_per_year=ppy)
        returns = eq["equity"].pct_change().dropna()
        expected = returns.mean() / returns.std() * np.sqrt(ppy)
        assert out["sharpe_like"] == pytest.approx(expected)

    def test_sortino_only_penalises_downside(self):
        eq = equity_frame([10_000, 10_100, 10_050, 10_300, 10_250, 10_400])
        out = summarize_equity(eq)
        assert out["sortino_ratio"] > out["sharpe_like"]

    def test_sortino_nan_with_fewer_than_two_losing_bars(self):
        out = summarize_equity(equity_frame([10_000, 10_100, 10_050, 10_300]))
        assert np.isnan(out["sortino_ratio"])

    def test_calmar_is_annualised_return_over_abs_drawdown(self):
        out = summarize_equity(equity_frame([10_000, 12_000, 9_000, 11_000]),
                               periods_per_year=4)
        expected = (out["annualized_return_pct"] / 100) / abs(out["max_drawdown_pct"] / 100)
        assert out["calmar_ratio"] == pytest.approx(expected)

    def test_annualised_return_scales_with_horizon(self):
        eq = equity_frame([10_000, 10_500])
        short = summarize_equity(eq, periods_per_year=100)
        long = summarize_equity(eq, periods_per_year=10)
        assert short["annualized_return_pct"] > long["annualized_return_pct"]

    def test_infinite_bar_returns_are_ignored(self):
        # A zero equity point makes the next pct_change infinite.
        out = summarize_equity(equity_frame([10_000, 0.0, 5_000, 6_000]))
        assert np.isfinite(out["sharpe_like"])
        assert out["max_drawdown_pct"] == pytest.approx(-100.0)


class TestSummarizeTrades:
    def test_none_and_empty_report_zero_trades(self):
        for trades in (None, pd.DataFrame()):
            out = summarize_trades(trades)
            assert out["n_trades"] == 0
            assert np.isnan(out["win_rate_pct"])
            assert np.isnan(out["profit_factor"])

    def test_win_rate_and_profit_factor(self):
        out = summarize_trades(trade_frame([100.0, -50.0, 200.0, -50.0]))
        assert out["n_trades"] == 4
        assert out["win_rate_pct"] == pytest.approx(50.0)
        assert out["profit_factor"] == pytest.approx(300.0 / 100.0)

    def test_profit_factor_infinite_without_losses(self):
        out = summarize_trades(trade_frame([10.0, 20.0]))
        assert out["profit_factor"] == np.inf
        assert out["win_rate_pct"] == pytest.approx(100.0)

    def test_profit_factor_zero_without_wins(self):
        out = summarize_trades(trade_frame([-10.0, -20.0]))
        assert out["profit_factor"] == pytest.approx(0.0)
        assert out["win_rate_pct"] == pytest.approx(0.0)

    def test_break_even_trades_excluded_from_both_sides(self):
        out = summarize_trades(trade_frame([0.0, 0.0, 100.0, -100.0]))
        assert out["profit_factor"] == pytest.approx(1.0)
        assert out["win_rate_pct"] == pytest.approx(25.0)

    def test_r_and_duration_statistics(self):
        out = summarize_trades(trade_frame([1.0, -1.0, 3.0], r_mult=[1.0, -1.0, 3.0],
                                           bars=[10, 20, 60]))
        assert out["avg_r"] == pytest.approx(1.0)
        assert out["median_r"] == pytest.approx(1.0)
        assert out["avg_bars_in_trade"] == pytest.approx(30.0)


class TestFullReport:
    def test_merges_equity_and_trade_metrics(self):
        report = full_report(equity_frame([10_000, 10_500, 11_000]),
                             trade_frame([100.0, -50.0]))
        assert report.columns.tolist() == ["value"]
        for key in ("total_return_pct", "max_drawdown_pct", "n_trades", "profit_factor"):
            assert key in report.index
        assert report.loc["n_trades", "value"] == 2

    def test_empty_equity_still_reports_trade_metrics(self):
        report = full_report(pd.DataFrame(), trade_frame([100.0]))
        assert "total_return_pct" not in report.index
        assert report.loc["n_trades", "value"] == 1

    def test_values_round_trip_to_dict(self):
        report = full_report(equity_frame([10_000, 11_000]), trade_frame([100.0]))
        metrics = report["value"].to_dict()
        assert metrics["total_return_pct"] == pytest.approx(10.0)
