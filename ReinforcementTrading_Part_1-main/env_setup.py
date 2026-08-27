"""Shared environment construction and rollout helpers.

train_agent.py and test_agent.py both build ForexTradingEnv instances with the
same long keyword list and step an episode to completion with the same
Gym/Gymnasium step-tuple handling.  Both live here so the two scripts cannot
drift apart on execution costs or episode bookkeeping.
"""
from __future__ import annotations

import pandas as pd
from stable_baselines3.common.vec_env import DummyVecEnv

from trading_env import ForexTradingEnv

DEFAULT_WINDOW = 30
DEFAULT_SL_OPTIONS = [5, 10, 15, 25, 30, 60, 90, 120]
DEFAULT_TP_OPTIONS = [5, 10, 15, 25, 30, 60, 90, 120]


def chronological_split(
    df: pd.DataFrame, train_frac: float = 0.8
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split bars in time order into (train, test) without shuffling."""
    split_idx = int(len(df) * train_frac)
    return df.iloc[:split_idx].copy(), df.iloc[split_idx:].copy()


def make_env(
    df: pd.DataFrame,
    feature_cols: list[str],
    *,
    window_size: int = DEFAULT_WINDOW,
    sl_options: list[int] | None = None,
    tp_options: list[int] | None = None,
    spread_pips: float = 1.0,
    commission_pips: float = 0.0,
    max_slippage_pips: float = 0.2,
    random_start: bool = False,
    min_episode_steps: int | None = None,
    episode_max_steps: int | None = None,
    hold_reward_weight: float = 0.0,
    open_penalty_pips: float = 0.0,
    time_penalty_pips: float = 0.0,
    unrealized_delta_weight: float = 0.0,
) -> ForexTradingEnv:
    """ForexTradingEnv with the execution costs shared by train and test."""
    kwargs = dict(
        df=df,
        window_size=window_size,
        sl_options=sl_options if sl_options is not None else DEFAULT_SL_OPTIONS,
        tp_options=tp_options if tp_options is not None else DEFAULT_TP_OPTIONS,
        spread_pips=spread_pips,
        commission_pips=commission_pips,
        max_slippage_pips=max_slippage_pips,
        random_start=random_start,
        episode_max_steps=episode_max_steps,
        feature_columns=feature_cols,
        hold_reward_weight=hold_reward_weight,
        open_penalty_pips=open_penalty_pips,
        time_penalty_pips=time_penalty_pips,
        unrealized_delta_weight=unrealized_delta_weight,
    )
    if min_episode_steps is not None:
        kwargs["min_episode_steps"] = min_episode_steps
    return ForexTradingEnv(**kwargs)


def make_vec_env(df: pd.DataFrame, feature_cols: list[str], **kwargs) -> DummyVecEnv:
    """Single-env DummyVecEnv around make_env()."""
    return DummyVecEnv([lambda: make_env(df, feature_cols, **kwargs)])


def _unpack_step(step_out):
    """(obs, infos, done) for both the 4-tuple and 5-tuple step APIs."""
    if len(step_out) == 4:
        obs, _rewards, dones, infos = step_out
        done = bool(dones[0])
    else:
        obs, _rewards, terminated, truncated, infos = step_out
        done = bool(terminated[0] or truncated[0])
    info = infos[0] if isinstance(infos, (list, tuple)) else infos
    return obs, info, done


def run_episode(model, vec_env, deterministic: bool = True):
    """Step one episode to completion.

    Returns (equity_curve, closed_trades).  Equity is read from the step info
    so the final bar reflects the state before DummyVecEnv's auto-reset.
    """
    obs = vec_env.reset()
    equity_curve: list[float] = []
    closed_trades: list[dict] = []

    while True:
        action, _ = model.predict(obs, deterministic=deterministic)
        obs, info, done = _unpack_step(vec_env.step(action))

        if isinstance(info, dict) and "equity_usd" in info:
            equity_curve.append(info["equity_usd"])
        else:
            equity_curve.append(vec_env.get_attr("equity_usd")[0])

        trade_info = vec_env.get_attr("last_trade_info")[0]
        if isinstance(trade_info, dict) and trade_info.get("event") == "CLOSE":
            closed_trades.append(trade_info)

        if done:
            break

    return equity_curve, closed_trades
