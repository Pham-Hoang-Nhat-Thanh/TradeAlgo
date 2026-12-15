import argparse
import os
import time

import numpy as np
import torch as th
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from checkpoint_metadata import save_checkpoint_metadata
from data import CONTEXT, bars_per_day, get_dataset, synthetic_bars
from env import Normalizer, TradingEnv, make_features
from train_contractive import ContractivePPO
from train_expanding import GRUExtractor


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=("expanding", "contractive"), required=True)
    parser.add_argument("--fold", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--save_dir", default="checkpoints_v2")
    parser.add_argument("--train_days", type=int, default=750)
    parser.add_argument("--test_days", type=int, default=250)
    parser.add_argument("--timesteps", type=int, default=200_000)
    parser.add_argument("--minutes", type=int, default=15)
    parser.add_argument("--window", type=int, default=32)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--torch_threads", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--contractive_coef", type=float, default=0.01)
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()
    if args.fold < 0 or args.seed < 0 or args.torch_threads < 1:
        parser.error("fold and seed must be nonnegative and torch_threads must be positive")

    th.set_num_threads(args.torch_threads)
    th.set_num_interop_threads(1)

    if args.synthetic:
        df, context = synthetic_bars(minutes=args.minutes), None
    else:
        df, context = get_dataset("SPY", list(CONTEXT), args.minutes, "2016-01-01", "2026-09-30")
    features = make_features(df, context).dropna()
    df = df.loc[features.index]
    days = np.array(sorted(set(df.index.date)))
    train_end = args.train_days + args.fold * args.test_days
    if train_end > len(days):
        parser.error(f"fold {args.fold} requires {train_end} training days, but data has {len(days)}")
    train_mask = np.isin(np.asarray(df.index.date), days[:train_end])
    normalizer = Normalizer().fit(features[train_mask])
    train_features = normalizer(features[train_mask])
    bars_per_day_count = bars_per_day(args.minutes)

    checkpoint_dir = args.save_dir
    os.makedirs(checkpoint_dir, exist_ok=True)
    if args.variant == "expanding":
        checkpoint = os.path.join(checkpoint_dir, f"SPY_expanding_fold{args.fold}_seed{args.seed}")
        model_class = PPO
    else:
        checkpoint = os.path.join(checkpoint_dir, f"SPY_contractive_fold{args.fold}_seed{args.seed}")
        model_class = ContractivePPO
    if os.path.isfile(checkpoint + ".zip"):
        raise FileExistsError(f"Refusing to overwrite completed checkpoint: {checkpoint}.zip")

    env_kwargs = dict(
        fee_bps=0.5,
        slippage_bps=1.0,
        allow_short=True,
        flatten_eod=True,
        window=args.window,
        churn_bps=2.0,
        churn_window=4,
        flip_bps=2.0,
        exposure_bps=0.05,
        dd_coef=0.0,
    )

    def make_env():
        return TradingEnv(
            df[train_mask],
            train_features,
            episode_len=bars_per_day_count * 20,
            seed=args.seed * 1000,
            **env_kwargs,
        )

    policy_kwargs = dict(
        net_arch=[128, 128],
        features_extractor_class=GRUExtractor,
        features_extractor_kwargs=dict(
            window=args.window,
            n_feat=train_features.shape[1],
            n_state=TradingEnv.N_STATE,
            hidden=64,
        ),
    )
    env = DummyVecEnv([make_env])
    model_kwargs = dict(
        policy="MlpPolicy",
        env=env,
        seed=args.seed,
        verbose=0,
        device=args.device,
        n_steps=2048,
        batch_size=args.batch_size,
        learning_rate=3e-4,
        gamma=0.99,
        ent_coef=0.01,
        policy_kwargs=policy_kwargs,
    )
    if args.variant == "contractive":
        model_kwargs.update(
            contractive_coef=args.contractive_coef,
            n_market_feats=args.window * train_features.shape[1],
        )

    model = model_class(**model_kwargs)
    started = time.perf_counter()
    try:
        model.learn(args.timesteps)
    finally:
        env.close()
    train_seconds = time.perf_counter() - started
    save_checkpoint_metadata(checkpoint, args.device, args.torch_threads)
    model.save(checkpoint)

    if args.fold == 6 and args.seed == 0:
        model.save(os.path.join(checkpoint_dir, f"SPY_{args.variant}_latest_model"))
        normalizer.save(os.path.join(checkpoint_dir, f"SPY_{args.variant}_latest_norm.npz"))

    print(
        f"TRAINED variant={args.variant} fold={args.fold} seed={args.seed} "
        f"steps={model.num_timesteps} device={args.device} torch_threads={args.torch_threads} "
        f"cpu_affinity={len(os.sched_getaffinity(0))} train_seconds={train_seconds:.2f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
