from __future__ import annotations

from pathlib import Path

import pandas as pd

from baselines import TrendHoldPolicyParams, evaluate_policy, make_trend_hold_policy
from config import CFG
from env_factory import make_bracket_env
from evaluate import scenario_rows
from model_artifacts import load_run_info, resolve_project_path, resolve_sb3_model_path
from pipeline_data import load_datasets, slice_m1_for_decision_window
from rollout import report_frame, rollout_on_split


def _load_selected_policy(path: str | Path = "outputs/selected_policy.csv") -> TrendHoldPolicyParams | None:
    policy_path = Path(path)
    if not policy_path.exists():
        return None
    sp = pd.read_csv(policy_path, index_col=0)
    return TrendHoldPolicyParams(
        threshold_atr=float(sp.loc["threshold_atr", "value"]),
        sl_idx=int(sp.loc["sl_idx", "value"]),
        tp_idx=int(sp.loc["tp_idx", "value"]),
    )


def _run_rl_holdout(
    decision_df: pd.DataFrame,
    m1_df: pd.DataFrame,
    feature_cols: list[str],
    model_path: Path,
    vecnorm_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    equity, trades = rollout_on_split(
        model_path, vecnorm_path, m1_df, feature_cols, decision_df
    )
    return equity, trades, report_frame(equity, trades)


def main(out_dir: str = "outputs/final_holdout") -> None:
    print("Revealing the sealed test split and writing holdout-only artifacts.")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    _, run_info = load_run_info("models")
    model_path = resolve_sb3_model_path(run_info["model_path"], ".")
    vecnorm_path = resolve_project_path(run_info["vecnorm_path"], ".")
    best_model_path = Path("models/best_model/best_model.zip")
    if best_model_path.exists():
        print(f"Using best validation checkpoint: {best_model_path}")
        model_path = best_model_path
        # Pair the best checkpoint with the normalisation it was selected under,
        # when train_walk_forward saved a snapshot alongside it.
        if "best_model_vecnorm_path" in run_info:
            vecnorm_path = resolve_project_path(run_info["best_model_vecnorm_path"], ".")
        elif Path("models/best_model/best_model_vecnorm.pkl").exists():
            vecnorm_path = Path("models/best_model/best_model_vecnorm.pkl")
    else:
        print(f"Using final checkpoint from run_info.json: {model_path}")

    m1, feature_cols, _train_feat, _val_feat, test_feat = load_datasets()
    test_m1 = slice_m1_for_decision_window(m1, test_feat)

    rl_eq, rl_trades, rl_report = _run_rl_holdout(
        test_feat,
        test_m1,
        feature_cols,
        model_path=model_path,
        vecnorm_path=vecnorm_path,
    )
    rl_eq.to_csv(out_path / "rl_test_equity_curve.csv")
    rl_trades.to_csv(out_path / "rl_test_trade_log.csv", index=False)

    report_rows = scenario_rows("rl_test", rl_report)

    selected_policy = _load_selected_policy()
    if selected_policy is not None:
        baseline_eq, baseline_trades, baseline_report = evaluate_policy(
            make_bracket_env(test_feat, test_m1, feature_cols),
            make_trend_hold_policy(selected_policy),
            initial_equity=CFG.initial_equity,
            periods_per_year=CFG.periods_per_year,
        )
        baseline_eq.to_csv(out_path / "baseline_test_equity_curve.csv")
        baseline_trades.to_csv(out_path / "baseline_test_trade_log.csv", index=False)
        report_rows.extend(scenario_rows("baseline_test", baseline_report))

    report_df = pd.DataFrame(report_rows)
    report_df.to_csv(out_path / "holdout_report.csv", index=False)

    print(report_df.pivot(index="metric", columns="scenario", values="value"))
    print(f"Saved holdout artifacts to: {out_path.resolve()}")


if __name__ == "__main__":
    main()
