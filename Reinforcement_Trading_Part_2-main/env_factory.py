"""Single place where BracketTradingEnv is wired to CFG.

Every script builds the environment with the same costs, risk and reward
settings; constructing it in more than one module invites the two copies to
drift apart, which would silently invalidate any train/eval comparison.
"""
from __future__ import annotations

import gymnasium as gym
import pandas as pd
from stable_baselines3.common.monitor import Monitor

from config import CFG
from env_bracket import BracketTradingEnv


def make_bracket_env(decision_df, m1_df, feature_cols,
                     randomize_start: bool = False,
                     episode_steps: int | None = None) -> BracketTradingEnv:
    """Raw (unwrapped) environment configured from CFG."""
    return BracketTradingEnv(
        decision_df,
        m1_df,
        feature_cols,
        sl_atr_multipliers=CFG.sl_atr_multipliers,
        tp_r_multipliers=CFG.tp_r_multipliers,
        initial_equity=CFG.initial_equity,
        risk_fraction=CFG.risk_fraction,
        spread_price=CFG.spread_price,
        slippage_price=CFG.slippage_price,
        commission_per_trade=CFG.commission_per_trade,
        holding_penalty=CFG.holding_penalty,
        reward_mtm_weight=CFG.reward_mtm_weight,
        randomize_start=randomize_start,
        max_episode_steps=episode_steps,
    )


def build_env(decision_df, m1_df, feature_cols, randomize_start: bool = False,
              episode_steps: int | None = None) -> Monitor:
    """Monitor-wrapped environment, as SB3 expects for training and eval."""
    return Monitor(make_bracket_env(decision_df, m1_df, feature_cols,
                                    randomize_start=randomize_start,
                                    episode_steps=episode_steps))


class CaptureDoneWrapper(gym.Wrapper):
    """Saves equity_curve and trade_log the instant the episode ends.

    DummyVecEnv calls env.reset() automatically when step() returns done=True,
    which wipes BracketTradingEnv.trades before we can read it.  This wrapper
    sits between DummyVecEnv and Monitor, intercepts the done signal inside
    step(), and stashes the results before the auto-reset fires.
    """

    def __init__(self, env):
        super().__init__(env)
        self.saved_equity: pd.DataFrame | None = None
        self.saved_trades: pd.DataFrame | None = None

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        if terminated or truncated:
            # Dig down to BracketTradingEnv to capture data before reset.
            inner = self.env
            while hasattr(inner, "env"):
                inner = inner.env
            self.saved_equity = inner.equity_curve()
            self.saved_trades = inner.trade_log()
        return obs, reward, terminated, truncated, info


def make_capture_env_fn(decision_df, m1_df, feature_cols):
    """Factory for a deterministic, full-length eval env that keeps its results.

    The wrapper must sit OUTSIDE Monitor so DummyVecEnv's auto-reset fires on
    the wrapper and not on the raw env.  Resulting stack:
    DummyVecEnv → CaptureDoneWrapper → Monitor → BracketTradingEnv.
    """
    def _env_fn() -> CaptureDoneWrapper:
        return CaptureDoneWrapper(
            build_env(decision_df, m1_df, feature_cols,
                      randomize_start=False, episode_steps=None)
        )
    return _env_fn
