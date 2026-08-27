from dataclasses import FrozenInstanceError, dataclass

import numpy as np
import pandas as pd
import pytest

from baselines import (
    TrendHoldPolicyParams,
    _selection_score,
    ema_atr_trend_policy,
    evaluate_policy,
    make_trend_hold_policy,
    random_policy,
    run_policy,
    trend_hold_policy,
)


@dataclass
class FakePosition:
    direction: int = 0


class FakeActionSpace:
    def __init__(self, sample_value):
        self._sample_value = sample_value
        self.n_samples = 0

    def sample(self):
        self.n_samples += 1
        return self._sample_value


class FakeEnv:
    """Minimal stand-in for env_bracket.BracketTradingEnv.

    Steps through `decision_df` one row per call and books a fixed PnL for every
    non-flat action so equity/trade logs are deterministic.
    """

    def __init__(self, decision_df: pd.DataFrame, pnl_per_trade: float = 10.0,
                 initial_equity: float = 10_000.0):
        self.decision_df = decision_df
        self.pnl_per_trade = pnl_per_trade
        self.initial_equity = initial_equity
        self.action_space = FakeActionSpace(np.array([0, 0, 0], dtype=int))
        self.position = FakePosition()
        self.actions: list[np.ndarray] = []
        self.i = 0
        self._equity = [initial_equity]
        self._trades: list[dict] = []

    def reset(self):
        self.i = 0
        self.position = FakePosition()
        self.actions = []
        self._equity = [self.initial_equity]
        self._trades = []
        return np.zeros(3, dtype=float), {}

    def step(self, action):
        self.actions.append(np.asarray(action))
        direction = {0: 0, 1: 1, 2: -1}[int(action[0])]
        if direction != 0:
            pnl = self.pnl_per_trade * direction
            self._equity.append(self._equity[-1] + pnl)
            self._trades.append({"pnl": pnl, "r_mult": pnl / abs(self.pnl_per_trade),
                                 "bars_in_trade": 1})
        else:
            self._equity.append(self._equity[-1])
        self.position = FakePosition(direction)
        self.i += 1
        terminated = self.i >= len(self.decision_df) - 1
        return np.zeros(3, dtype=float), 0.0, terminated, False, {}

    def equity_curve(self):
        idx = self.decision_df.index[: len(self._equity)]
        return pd.DataFrame({"equity": self._equity[: len(idx)]}, index=idx)

    def trade_log(self):
        return pd.DataFrame(self._trades)


def decision_frame(rows) -> pd.DataFrame:
    idx = pd.date_range("2021-01-01", periods=len(rows), freq="1h", tz="UTC")
    return pd.DataFrame(rows, index=idx)


UP = {"ema20": 2.0, "ema50": 1.0, "close_ema20_atr": 1.0}
DOWN = {"ema20": 1.0, "ema50": 2.0, "close_ema20_atr": -1.0}
FLAT = {"ema20": 1.0, "ema50": 1.0, "close_ema20_atr": 0.0}


class TestRandomPolicy:
    def test_delegates_to_action_space_sample(self):
        env = FakeEnv(decision_frame([FLAT, FLAT]))
        action = random_policy(env)
        assert env.action_space.n_samples == 1
        assert list(action) == [0, 0, 0]


class TestEmaAtrTrendPolicy:
    @pytest.mark.parametrize("row, expected_direction", [
        (UP, 1), (DOWN, 2), (FLAT, 0),
    ])
    def test_direction_from_trend(self, row, expected_direction):
        env = FakeEnv(decision_frame([row]))
        assert ema_atr_trend_policy(env)[0] == expected_direction

    def test_threshold_suppresses_weak_signals(self):
        weak = {"ema20": 2.0, "ema50": 1.0, "close_ema20_atr": 0.05}
        env = FakeEnv(decision_frame([weak]))
        assert ema_atr_trend_policy(env, threshold_atr=0.10)[0] == 0
        assert ema_atr_trend_policy(env, threshold_atr=0.01)[0] == 1

    def test_bracket_indices_passed_through(self):
        env = FakeEnv(decision_frame([UP]))
        action = ema_atr_trend_policy(env, sl_idx=2, tp_idx=3)
        assert list(action) == [1, 2, 3]
        assert action.dtype == int

    def test_reads_the_current_bar(self):
        env = FakeEnv(decision_frame([FLAT, UP]))
        env.i = 1
        assert ema_atr_trend_policy(env)[0] == 1


class TestTrendHoldPolicy:
    @pytest.mark.parametrize("row, expected_direction", [(UP, 1), (DOWN, 2)])
    def test_enters_on_signal(self, row, expected_direction):
        env = FakeEnv(decision_frame([row]))
        assert trend_hold_policy(env)[0] == expected_direction

    @pytest.mark.parametrize("held, expected_direction", [(1, 1), (-1, 2)])
    def test_holds_open_position_without_signal(self, held, expected_direction):
        env = FakeEnv(decision_frame([FLAT]))
        env.position = FakePosition(held)
        assert trend_hold_policy(env)[0] == expected_direction

    def test_flat_without_signal_or_position(self):
        env = FakeEnv(decision_frame([FLAT]))
        assert trend_hold_policy(env)[0] == 0

    def test_signal_flips_an_opposing_position(self):
        env = FakeEnv(decision_frame([DOWN]))
        env.position = FakePosition(1)
        assert trend_hold_policy(env)[0] == 2

    def test_holds_where_ema_atr_policy_would_go_flat(self):
        env = FakeEnv(decision_frame([FLAT]))
        env.position = FakePosition(1)
        assert ema_atr_trend_policy(env)[0] == 0
        assert trend_hold_policy(env)[0] == 1


class TestMakeTrendHoldPolicy:
    def test_binds_params(self):
        params = TrendHoldPolicyParams(threshold_atr=5.0, sl_idx=1, tp_idx=2)
        env = FakeEnv(decision_frame([UP]))
        action = make_trend_hold_policy(params)(env)
        assert list(action) == [0, 1, 2]  # threshold too high to trigger a long

    def test_defaults_match_dataclass(self):
        params = TrendHoldPolicyParams()
        env = FakeEnv(decision_frame([UP]))
        bound = make_trend_hold_policy(params)(env)
        direct = trend_hold_policy(env)
        assert list(bound) == list(direct)

    def test_params_are_frozen(self):
        with pytest.raises(FrozenInstanceError):
            TrendHoldPolicyParams().threshold_atr = 1.0


class TestRunPolicy:
    def test_runs_until_termination(self):
        env = FakeEnv(decision_frame([FLAT] * 10))
        equity, trades = run_policy(env, lambda e: np.array([0, 0, 0]))
        assert len(env.actions) == 9
        assert len(equity) == 10
        assert trades.empty

    def test_max_steps_truncates(self):
        env = FakeEnv(decision_frame([FLAT] * 50))
        run_policy(env, lambda e: np.array([0, 0, 0]), max_steps=3)
        assert len(env.actions) == 3

    def test_trades_are_logged(self):
        env = FakeEnv(decision_frame([UP] * 6))
        equity, trades = run_policy(env, make_trend_hold_policy(TrendHoldPolicyParams(0.5)))
        assert len(trades) == 5
        assert equity["equity"].iloc[-1] > equity["equity"].iloc[0]


class TestEvaluatePolicy:
    def test_returns_equity_trades_and_report(self):
        env = FakeEnv(decision_frame([UP] * 8))
        equity, trades, report = evaluate_policy(
            env, make_trend_hold_policy(TrendHoldPolicyParams(0.5)), periods_per_year=6_003
        )
        assert not equity.empty and not trades.empty
        metrics = report["value"].to_dict()
        assert metrics["n_trades"] == len(trades)
        assert metrics["total_return_pct"] > 0

    def test_losing_policy_reports_negative_return(self):
        env = FakeEnv(decision_frame([DOWN] * 8), pnl_per_trade=10.0)
        _, _, report = evaluate_policy(env, make_trend_hold_policy(TrendHoldPolicyParams(0.5)))
        assert report["value"].to_dict()["total_return_pct"] < 0


class TestSelectionScore:
    def test_combines_return_profit_factor_and_drawdown(self):
        score = _selection_score({"total_return_pct": 10.0, "max_drawdown_pct": -20.0,
                                  "profit_factor": 1.5})
        assert score == pytest.approx(10.0 + 100.0 * 0.5 + 0.25 * -20.0)

    def test_drawdown_penalises(self):
        base = {"total_return_pct": 10.0, "profit_factor": 1.2}
        shallow = _selection_score({**base, "max_drawdown_pct": -5.0})
        deep = _selection_score({**base, "max_drawdown_pct": -50.0})
        assert shallow > deep

    def test_missing_metrics_use_penalised_defaults(self):
        assert _selection_score({}) < -1e8

    def test_nan_return_is_heavily_penalised(self):
        score = _selection_score({"total_return_pct": np.nan, "max_drawdown_pct": -1.0,
                                  "profit_factor": 2.0})
        assert score < -1e8

    def test_infinite_profit_factor_treated_as_zero(self):
        finite = _selection_score({"total_return_pct": 5.0, "max_drawdown_pct": -1.0,
                                   "profit_factor": 1.0})
        infinite = _selection_score({"total_return_pct": 5.0, "max_drawdown_pct": -1.0,
                                     "profit_factor": np.inf})
        assert infinite == pytest.approx(finite - 100.0)

    def test_higher_return_scores_higher(self):
        base = {"max_drawdown_pct": -10.0, "profit_factor": 1.1}
        assert _selection_score({**base, "total_return_pct": 25.0}) > \
            _selection_score({**base, "total_return_pct": 5.0})


class TestOptimizeTrendHoldPolicy:
    def test_searches_full_grid_and_picks_best(self, capsys):
        from baselines import optimize_trend_hold_policy

        thresholds = (0.5, 5.0)
        sl_grid = (1,)
        tp_grid = (2, 3)

        def factory():
            return FakeEnv(decision_frame([UP] * 8))

        best, search_df = optimize_trend_hold_policy(
            factory, thresholds, sl_grid, tp_grid, periods_per_year=6_003
        )
        assert len(search_df) == len(thresholds) * len(sl_grid) * len(tp_grid)
        # Only the low threshold ever trades, so it must win.
        assert best.threshold_atr == pytest.approx(0.5)
        assert search_df["selection_score"].is_monotonic_decreasing
        assert {"train_total_return_pct", "val_total_return_pct"} <= set(search_df.columns)

    def test_separate_val_factory_is_used(self):
        from baselines import optimize_trend_hold_policy

        calls = {"train": 0, "val": 0}

        def train_factory():
            calls["train"] += 1
            return FakeEnv(decision_frame([UP] * 6))

        def val_factory():
            calls["val"] += 1
            return FakeEnv(decision_frame([DOWN] * 6))

        optimize_trend_hold_policy(train_factory, (0.5,), (1,), (2,),
                                   val_env_factory=val_factory)
        assert calls == {"train": 1, "val": 1}

    def test_weights_shift_the_winner(self):
        from baselines import optimize_trend_hold_policy

        def train_factory():
            return FakeEnv(decision_frame([UP] * 8))

        def val_factory():
            return FakeEnv(decision_frame([DOWN] * 8))

        _, val_heavy = optimize_trend_hold_policy(
            train_factory, (0.5, 5.0), (1,), (2,), val_env_factory=val_factory,
            train_weight=0.0, val_weight=1.0,
        )
        # With val-only weighting the trading combo is punished by losses there.
        best_row = val_heavy.iloc[0]
        assert best_row["threshold_atr"] == pytest.approx(5.0)
