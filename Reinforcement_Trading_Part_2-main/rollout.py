"""Deterministic model rollouts over a decision split.

train_ppo, training_diagnostics and final_holdout_eval all need the same
sequence: build a capture-wrapped env, load the frozen VecNormalize statistics,
step to episode end, then read the equity curve and trade log the wrapper
stashed.  Keeping one implementation guarantees they evaluate identically.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from config import CFG
from env_factory import make_capture_env_fn
from evaluate import full_report
from pipeline_data import slice_m1_for_decision_window


def frozen_venv(decision_df, m1_df, feature_cols,
                vecnorm_path: str | Path | None) -> DummyVecEnv | VecNormalize:
    """Eval vec-env with normalisation loaded from disk and frozen, so a
    rollout can never update the statistics the model was trained with."""
    raw = DummyVecEnv([make_capture_env_fn(decision_df, m1_df, feature_cols)])
    if vecnorm_path is None or not Path(vecnorm_path).exists():
        return raw
    venv = VecNormalize.load(str(vecnorm_path), raw)
    venv.training = False
    venv.norm_reward = False
    return venv


def captured_results(venv) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(equity, trades) stashed by CaptureDoneWrapper before the auto-reset."""
    capture = venv.venv.envs[0] if hasattr(venv, "venv") else venv.envs[0]
    equity = capture.saved_equity
    trades = capture.saved_trades
    return (equity if equity is not None else pd.DataFrame(),
            trades if trades is not None else pd.DataFrame())


def run_episode(model, venv) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Step one deterministic episode to completion and return its results."""
    obs = venv.reset()
    done = [False]
    while not done[0]:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, done, _ = venv.step(action)
    return captured_results(venv)


def rollout_on_split(model, vecnorm_path, m1, feature_cols,
                     decision_df) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Deterministic rollout of a model over one decision split.

    ``model`` may be a loaded SB3 model or a path to a saved .zip, in which case
    it is loaded against the normalised eval env.
    """
    m1_sl = slice_m1_for_decision_window(m1, decision_df)
    venv = frozen_venv(decision_df, m1_sl, feature_cols, vecnorm_path)
    if isinstance(model, (str, Path)):
        model = PPO.load(str(model), env=venv)
    return run_episode(model, venv)


def report_frame(equity: pd.DataFrame, trades: pd.DataFrame) -> pd.DataFrame:
    """full_report() for a rollout, using the CFG equity/annualisation basis."""
    return full_report(equity, trades,
                       initial_equity=CFG.initial_equity,
                       periods_per_year=CFG.periods_per_year)


def report_on_split(model, vecnorm_path, m1, feature_cols,
                    decision_df) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """rollout_on_split() plus the full_report() metrics for the rollout."""
    equity, trades = rollout_on_split(model, vecnorm_path, m1, feature_cols, decision_df)
    return equity, trades, report_frame(equity, trades)["value"].to_dict()


def metrics_on_split(model, vecnorm_path, m1, feature_cols, decision_df) -> dict:
    """full_report() metrics as a plain dict for one deterministic rollout."""
    _equity, _trades, metrics = report_on_split(model, vecnorm_path, m1,
                                                feature_cols, decision_df)
    return metrics
