import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from stable_baselines3 import PPO

from env_setup import chronological_split, make_vec_env, run_episode
from indicators import load_and_preprocess_data


def main():
    # Choose the dataset you want to evaluate on
    file_path = "data/EURUSD_15 Mins_Ask_2020.12.06_2025.12.12.csv"
    df, feature_cols = load_and_preprocess_data(file_path)

    # If you want a true OOS test here, split and use only the test slice:
    _train_df, test_df = chronological_split(df, train_frac=0.8)

    # Must match training params
    SL_OPTS = [10, 15, 25]
    TP_OPTS = [10, 15, 25]
    WIN = 30

    vec_test_env = make_vec_env(
        test_df,
        feature_cols,
        window_size=WIN,
        sl_options=SL_OPTS,
        tp_options=TP_OPTS,
        hold_reward_weight=0.005,
        open_penalty_pips=0.5,      # half a pip per open
        time_penalty_pips=0.02,     # 0.02 pips per bar in trade
    )

    # Load best model
    model = PPO.load("model_eurusd_best", env=vec_test_env)

    equity_curve, closed_trades = run_episode(model, vec_test_env, deterministic=True)

    # Save trades
    if closed_trades:
        trades_df = pd.DataFrame(closed_trades)
        out_csv = "trade_history_output.csv"
        trades_df.to_csv(out_csv, index=False)
        print(f"Closed trade history saved to {out_csv}")
    else:
        print("No closed trades recorded.")

    # Plot equity
    plt.figure(figsize=(10, 6))
    plt.plot(equity_curve, label="Equity (Test)")
    plt.title("Equity Curve - Evaluation")
    plt.xlabel("Steps")
    plt.ylabel("Equity ($)")
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
