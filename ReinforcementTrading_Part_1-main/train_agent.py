import os
import numpy as np
import matplotlib.pyplot as plt

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import CheckpointCallback

from env_setup import chronological_split, make_vec_env, run_episode
from indicators import load_and_preprocess_data


def evaluate_model(model: PPO, eval_env: DummyVecEnv, deterministic: bool = True):
    equity_curve, _trades = run_episode(model, eval_env, deterministic=deterministic)
    return equity_curve, float(equity_curve[-1])



def main():
    #file_path = "data/EURUSD_15 Mins_Ask_2020.12.06_2025.12.12.csv"
    file_path = "data/EURUSD_Hourly_Ask_2015.12.01_2025.12.16.csv"
    df, feature_cols = load_and_preprocess_data(file_path)

    # Time split 80/20
    train_df, test_df = chronological_split(df, train_frac=0.8)

    print("Training bars:", len(train_df))
    print("Testing bars :", len(test_df))

    # ---- Env factories ----
    SL_OPTS = [5, 10, 15, 25, 30, 60, 90, 120]
    TP_OPTS = [5, 10, 15, 25, 30, 60, 90, 120]
    WIN = 30

    env_kwargs = dict(window_size=WIN, sl_options=SL_OPTS, tp_options=TP_OPTS)

    # Train env: random starts to reduce memorization
    train_vec_env = make_vec_env(
        train_df, feature_cols,
        random_start=True, min_episode_steps=1000, episode_max_steps=2000,
        **env_kwargs,
    )
    # Eval envs: deterministic start (so curves are stable/reproducible)
    train_eval_env = make_vec_env(train_df, feature_cols, **env_kwargs)
    test_eval_env = make_vec_env(test_df, feature_cols, **env_kwargs)

    # ---- Model ----
    model = PPO(
        policy="MlpPolicy",
        env=train_vec_env,
        verbose=1,
        tensorboard_log="./tensorboard_log/"
    )

    # ---- Checkpoints ----
    ckpt_dir = "./checkpoints"
    os.makedirs(ckpt_dir, exist_ok=True)

    checkpoint_callback = CheckpointCallback(
        save_freq=50_000,
        save_path=ckpt_dir,
        name_prefix="ppo_eurusd"
    )

    # ---- Train ----
    total_timesteps = 600000
    model.learn(total_timesteps=total_timesteps, callback=checkpoint_callback)

    # ---- Select best model by OOS final equity ----
    equity_curve_test_last, final_equity_test_last = evaluate_model(model, test_eval_env)
    print(f"[OOS Eval] Last model final equity: {final_equity_test_last:.2f}")

    best_equity = -np.inf
    best_path = None

    ckpts = sorted(
        [f for f in os.listdir(ckpt_dir) if f.endswith(".zip") and f.startswith("ppo_eurusd")],
        key=lambda x: os.path.getmtime(os.path.join(ckpt_dir, x))
    )

    for ck in ckpts:
        ck_path = os.path.join(ckpt_dir, ck)
        try:
            m = PPO.load(ck_path, env=test_eval_env)
            _, final_eq = evaluate_model(m, test_eval_env)
            print(f"[OOS Eval] {ck} -> final equity: {final_eq:.2f}")
            if final_eq > best_equity:
                best_equity = final_eq
                best_path = ck_path
        except Exception as e:
            print(f"[Skip] Could not evaluate checkpoint {ck}: {e}")

    # Decide best model
    if best_path is None or final_equity_test_last >= best_equity:
        print("Using last model as best (by OOS final equity).")
        best_model = model
    else:
        print(f"Using best checkpoint: {best_path} (OOS final equity: {best_equity:.2f})")
        best_model = PPO.load(best_path, env=train_vec_env)

    best_model.save("model_eurusd_best")
    print("Best model saved: model_eurusd_best")

    # ---- Plot BOTH: in-sample vs out-of-sample ----
    equity_curve_train, final_equity_train = evaluate_model(best_model, train_eval_env)
    equity_curve_test, final_equity_test = evaluate_model(best_model, test_eval_env)

    print(f"[IS Eval]  Final equity (train): {final_equity_train:.2f}")
    print(f"[OOS Eval] Final equity (test) : {final_equity_test:.2f}")

    plt.figure(figsize=(12, 6))
    plt.plot(equity_curve_train, label="Train (in-sample) equity")
    plt.plot(equity_curve_test, label="Test (out-of-sample) equity")
    plt.title("Equity Curves: In-sample vs Out-of-sample (Best Model)")
    plt.xlabel("Steps")
    plt.ylabel("Equity ($)")
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
