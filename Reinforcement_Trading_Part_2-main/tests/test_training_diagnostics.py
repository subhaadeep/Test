import numpy as np
import pandas as pd
import pytest

from training_diagnostics import (
    _feature_collinearity_flags,
    _feature_quality,
    _learning_curve_df,
    _load_eval_logs,
    _print_learning_curve,
    _print_overfitting,
    _print_walk_forward_summary,
)


def eval_logs(n_evals=4, n_episodes=3, seed=0):
    rng = np.random.default_rng(seed)
    return {
        "timesteps": np.arange(1, n_evals + 1) * 1000,
        "results": rng.normal(0.0, 1.0, size=(n_evals, n_episodes)),
        "ep_lengths": rng.integers(100, 200, size=(n_evals, n_episodes)).astype(float),
    }


class TestLoadEvalLogs:
    def test_returns_none_when_missing(self, tmp_path):
        assert _load_eval_logs(tmp_path) is None

    def test_reads_npz_arrays(self, tmp_path):
        logs = eval_logs()
        np.savez(tmp_path / "evaluations.npz", **logs)
        loaded = _load_eval_logs(tmp_path)
        assert set(loaded) == {"timesteps", "results", "ep_lengths"}
        np.testing.assert_allclose(loaded["results"], logs["results"])


class TestLearningCurveDf:
    def test_aggregates_episodes_per_evaluation(self):
        logs = eval_logs(n_evals=4, n_episodes=3)
        curve = _learning_curve_df(logs)
        assert curve.columns.tolist() == [
            "timesteps", "mean_ep_reward", "std_ep_reward", "mean_ep_length"
        ]
        assert len(curve) == 4
        np.testing.assert_allclose(curve["mean_ep_reward"], logs["results"].mean(axis=1))
        np.testing.assert_allclose(curve["std_ep_reward"], logs["results"].std(axis=1))

    def test_accepts_one_dimensional_episode_lengths(self):
        logs = eval_logs(n_evals=3)
        logs["ep_lengths"] = np.array([100.0, 110.0, 120.0])
        curve = _learning_curve_df(logs)
        np.testing.assert_allclose(curve["mean_ep_length"], logs["ep_lengths"])

    def test_single_episode_has_zero_dispersion(self):
        logs = eval_logs(n_evals=2, n_episodes=1)
        assert (_learning_curve_df(logs)["std_ep_reward"] == 0).all()


class TestPrintLearningCurve:
    def test_empty_curve(self, capsys):
        _print_learning_curve(pd.DataFrame(columns=["mean_ep_reward", "std_ep_reward"]))
        assert "(empty)" in capsys.readouterr().out

    def test_reports_learning_when_reward_improves(self, capsys):
        curve = pd.DataFrame({
            "timesteps": [1000, 2000, 3000, 4000],
            "mean_ep_reward": [0.1, 0.2, 0.5, 0.6],
            "std_ep_reward": [0.01] * 4,
            "mean_ep_length": [100.0] * 4,
        })
        _print_learning_curve(curve)
        out = capsys.readouterr().out
        assert "Is learning          : YES" in out
        assert "✓ learning" in out

    def test_reports_no_improvement_when_reward_declines(self, capsys):
        curve = pd.DataFrame({
            "timesteps": [1000, 2000, 3000, 4000],
            "mean_ep_reward": [0.6, 0.5, 0.2, 0.1],
            "std_ep_reward": [0.01] * 4,
            "mean_ep_length": [100.0] * 4,
        })
        _print_learning_curve(curve)
        out = capsys.readouterr().out
        assert "Is learning          : NO" in out
        assert "✗ no improvement detected" in out


class TestPrintOverfitting:
    @staticmethod
    def _results(val_return=8.0, val_pf=1.4, val_sharpe=1.0):
        return {
            "train": {"total_return_pct": 10.0, "profit_factor": 1.5, "sharpe_like": 1.2},
            "val": {"total_return_pct": val_return, "profit_factor": val_pf,
                    "sharpe_like": val_sharpe},
            "test": {"total_return_pct": 9.0, "profit_factor": 1.4, "sharpe_like": 1.1},
        }

    def test_no_flags_when_splits_agree(self, capsys):
        _print_overfitting(self._results())
        assert "No severe overfitting flags triggered" in capsys.readouterr().out

    def test_flags_large_validation_return_gap(self, capsys):
        _print_overfitting(self._results(val_return=1.0))
        assert "Val total_return" in capsys.readouterr().out

    def test_flags_profit_factor_collapse(self, capsys):
        _print_overfitting(self._results(val_pf=0.8))
        assert "val PF" in capsys.readouterr().out

    def test_flags_sharpe_gap(self, capsys):
        _print_overfitting(self._results(val_sharpe=0.1))
        assert "Val Sharpe" in capsys.readouterr().out

    def test_missing_metrics_render_as_nan(self, capsys):
        _print_overfitting({"train": {}, "val": {}, "test": {}})
        out = capsys.readouterr().out
        assert "total_return_pct" in out
        assert "NaN" in out


class TestPrintWalkForwardSummary:
    def test_missing_summary_prints_instructions(self, tmp_path, capsys):
        _print_walk_forward_summary(tmp_path)
        assert "No walk_forward_summary.csv found" in capsys.readouterr().out

    def test_reports_per_fold_and_aggregate(self, tmp_path, capsys):
        pd.DataFrame({
            "fold": [1, 2, 3],
            "val_return_pct": [5.0, -2.0, 7.0],
            "val_profit_factor": [1.2, 0.9, 1.5],
        }).to_csv(tmp_path / "walk_forward_summary.csv", index=False)
        _print_walk_forward_summary(tmp_path)
        out = capsys.readouterr().out
        assert "Per-fold out-of-sample validation results" in out
        assert "Folds with positive OOS return : 2/3" in out
        assert "Folds with OOS profit factor>1 : 2/3" in out
        assert "Aggregate across folds" in out

    def test_skips_aggregate_without_known_metric_columns(self, tmp_path, capsys):
        pd.DataFrame({"fold": [1, 2]}).to_csv(
            tmp_path / "walk_forward_summary.csv", index=False
        )
        _print_walk_forward_summary(tmp_path)
        out = capsys.readouterr().out
        assert "Aggregate across folds" not in out
        assert "Per-fold out-of-sample validation results" in out


class TestFeatureQuality:
    @pytest.fixture
    def feat(self):
        rng = np.random.default_rng(0)
        n = 400
        idx = pd.date_range("2021-01-01", periods=n, freq="1h", tz="UTC")
        close = 1800 + np.cumsum(rng.normal(0, 1, n))
        return pd.DataFrame(
            {
                "Close": close,
                "noise": rng.normal(0, 1, n),
                "leading": np.concatenate([np.diff(close), [0.0]]),  # knows next return
                "short": np.concatenate([rng.normal(0, 1, 40), np.full(n - 40, np.nan)]),
            },
            index=idx,
        )

    def test_reports_row_per_eligible_feature(self, feat):
        out = _feature_quality(feat, ["noise", "leading", "short"])
        assert out.index.tolist() == ["noise", "leading"]  # 'short' has < 50 points
        assert out.index.name == "feature"

    def test_expected_columns(self, feat):
        out = _feature_quality(feat, ["noise"])
        assert out.columns.tolist() == [
            "mean", "std", "skew", "excess_kurt", "cv",
            "spearman_r_1bar", "spearman_p_1bar", "signal_p05",
        ]

    def test_detects_predictive_feature(self, feat):
        out = _feature_quality(feat, ["noise", "leading"])
        assert bool(out.loc["leading", "signal_p05"])
        assert abs(out.loc["leading", "spearman_r_1bar"]) > 0.5

    def test_pure_noise_is_not_flagged_as_signal(self, feat):
        out = _feature_quality(feat, ["noise"])
        assert not bool(out.loc["noise", "signal_p05"])

    def test_moments_match_pandas(self, feat):
        out = _feature_quality(feat, ["noise"])
        assert out.loc["noise", "mean"] == pytest.approx(feat["noise"].mean(), abs=1e-5)
        assert out.loc["noise", "std"] == pytest.approx(feat["noise"].std(), abs=1e-5)


class TestFeatureCollinearityFlags:
    @pytest.fixture
    def feat(self):
        rng = np.random.default_rng(1)
        n = 300
        a = rng.normal(0, 1, n)
        return pd.DataFrame({
            "a": a,
            "a_copy": a * 2.0 + 0.5,          # perfectly correlated
            "b": rng.normal(0, 1, n),          # independent
        })

    def test_flags_collinear_pair(self, feat):
        flags = _feature_collinearity_flags(feat, ["a", "a_copy", "b"])
        assert len(flags) == 1
        assert "a" in flags[0] and "a_copy" in flags[0]

    def test_clean_features_report_no_pairs(self, feat):
        flags = _feature_collinearity_flags(feat, ["a", "b"])
        assert len(flags) == 1
        assert "No collinear pairs found" in flags[0]

    def test_threshold_controls_sensitivity(self, feat):
        assert "No collinear pairs" in _feature_collinearity_flags(
            feat, ["a", "b"], threshold=0.99
        )[0]
        loose = _feature_collinearity_flags(feat, ["a", "b"], threshold=0.0)
        assert "No collinear pairs" not in loose[0]

    def test_single_feature_has_no_pairs(self, feat):
        assert "No collinear pairs found" in _feature_collinearity_flags(feat, ["a"])[0]
