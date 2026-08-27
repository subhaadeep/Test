import dataclasses

import pytest

from config import _BARS_PER_YEAR, _TF_TO_PANDAS, CFG, ProjectConfig


class TestTimeframeResolution:
    @pytest.mark.parametrize(
        "given, expected",
        [
            ("M1", "1min"), ("1m", "1min"), ("1min", "1min"),
            ("M5", "5min"), ("5m", "5min"),
            ("M15", "15min"), ("M30", "30min"),
            ("H1", "1h"), ("1h", "1h"), ("1H", "1h"),
            ("H4", "4h"), ("4h", "4h"),
            ("D1", "1D"), ("1d", "1D"), ("1D", "1D"),
        ],
    )
    def test_decision_timeframe_notations(self, given, expected):
        assert ProjectConfig(decision_timeframe=given).pandas_tf == expected

    def test_execution_timeframe_uses_same_table(self):
        cfg = ProjectConfig(execution_timeframe="M5")
        assert cfg.pandas_execution_tf == "5min"

    @pytest.mark.parametrize("field", ["decision_timeframe", "execution_timeframe"])
    def test_unknown_timeframe_raises(self, field):
        cfg = ProjectConfig(**{field: "H7"})
        prop = "pandas_tf" if field == "decision_timeframe" else "pandas_execution_tf"
        with pytest.raises(ValueError, match="H7"):
            getattr(cfg, prop)

    def test_error_lists_recognised_values(self):
        cfg = ProjectConfig(decision_timeframe="weekly")
        with pytest.raises(ValueError, match="Recognised values"):
            _ = cfg.pandas_tf

    def test_every_mapped_value_is_a_canonical_rule(self):
        canonical = set(_TF_TO_PANDAS.values())
        assert canonical <= set(_TF_TO_PANDAS.keys())
        for rule in canonical:
            assert _TF_TO_PANDAS[rule] == rule


class TestPeriodsPerYear:
    @pytest.mark.parametrize("tf, expected", [
        ("M1", 360_180), ("M5", 72_036), ("M15", 24_012),
        ("M30", 12_006), ("H1", 6_003), ("H4", 1_501), ("D1", 261),
    ])
    def test_lookup_per_timeframe(self, tf, expected):
        assert ProjectConfig(decision_timeframe=tf).periods_per_year == expected

    def test_decreases_as_timeframe_grows(self):
        order = ["M1", "M5", "M15", "M30", "H1", "H4", "D1"]
        values = [ProjectConfig(decision_timeframe=tf).periods_per_year for tf in order]
        assert values == sorted(values, reverse=True)

    def test_every_canonical_rule_has_a_bar_count(self):
        assert set(_TF_TO_PANDAS.values()) == set(_BARS_PER_YEAR)


class TestDefaults:
    def test_split_fractions_sum_to_one(self):
        cfg = ProjectConfig()
        assert cfg.train_frac + cfg.val_frac + cfg.test_frac == pytest.approx(1.0)

    def test_test_frac_matches_single_split_remainder(self):
        cfg = ProjectConfig()
        assert cfg.test_frac == pytest.approx(1.0 - cfg.train_frac - cfg.val_frac)

    def test_deployment_gate_is_satisfiable(self):
        cfg = ProjectConfig()
        assert 1 <= cfg.min_consistent_folds <= cfg.n_walk_forward_folds
        assert cfg.gate_worst_fold_min_pf <= cfg.gate_min_profit_factor

    def test_bracket_grids_index_into_multiplier_tuples(self):
        cfg = ProjectConfig()
        assert all(0 <= i < len(cfg.sl_atr_multipliers) for i in cfg.baseline_sl_idx_grid)
        assert all(0 <= i < len(cfg.tp_r_multipliers) for i in cfg.baseline_tp_idx_grid)

    def test_multipliers_are_positive_and_increasing(self):
        cfg = ProjectConfig()
        for tup in (cfg.sl_atr_multipliers, cfg.tp_r_multipliers):
            assert all(m > 0 for m in tup)
            assert list(tup) == sorted(tup)

    def test_cost_and_risk_parameters_are_sane(self):
        cfg = ProjectConfig()
        assert cfg.initial_equity > 0
        assert 0 < cfg.risk_fraction < 1
        assert cfg.spread_price >= 0 and cfg.slippage_price >= 0
        assert cfg.commission_per_trade >= 0
        assert cfg.warmup_bars >= cfg.atr_period

    def test_ppo_hyperparameters_in_valid_ranges(self):
        cfg = ProjectConfig()
        assert cfg.ppo_learning_rate > 0
        assert cfg.ppo_lr_schedule in {"linear", "constant"}
        assert cfg.ppo_ent_coef >= 0
        assert cfg.ppo_n_epochs >= 1
        assert 0 < cfg.ppo_clip_range < 1
        assert cfg.ppo_target_kl is None or cfg.ppo_target_kl > 0
        assert cfg.ppo_weight_decay >= 0
        assert all(units > 0 for units in cfg.ppo_net_arch)

    def test_sliding_windows_are_positive(self):
        cfg = ProjectConfig()
        assert cfg.sliding_train_years > 0
        assert cfg.sliding_val_months > 0
        assert cfg.sliding_test_months > 0
        assert cfg.sliding_step_months > 0

    def test_module_singleton_matches_defaults(self):
        assert dataclasses.asdict(CFG) == dataclasses.asdict(ProjectConfig())

    def test_overrides_do_not_leak_into_singleton(self):
        ProjectConfig(train_frac=0.5)
        assert CFG.train_frac == ProjectConfig().train_frac
