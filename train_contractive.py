"""Walk-forward PPO training with Contractive Loss regularization.

Based on IEEE document 11226077 ("Contractive Loss in Deep Reinforcement Learning"),
this module penalizes the sensitivity of the feature extractor's latent representations
with respect to input market features using Hutchinson's stochastic trace estimator:

    L_contract = E_{v ~ N(0, I)} [ || \nabla_{s_market} (v^T h(s)) ||^2 ]
    L_total    = L_PPO + contractive_coef * L_contract

By regularizing the Frobenius norm of the Jacobian of the GRU embedding w.r.t market noise,
the policy learns representations that are locally invariant to minor price jitter and microstructure
fluctuations, producing stabler swing trades and mitigating overfitting in financial time series.
"""
import json
import os
import time
import argparse
import numpy as np
import pandas as pd
import torch as th
import torch.nn as nn
import torch.nn.functional as F
from gymnasium import spaces

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.utils import explained_variance

from checkpoint_metadata import load_checkpoint_metadata, save_checkpoint_metadata
from data import get_dataset, synthetic_bars, bars_per_day, CONTEXT
from env import TradingEnv, make_features, Normalizer
from evaluation import build_test_window, evaluate_policy


class GRUExtractor(BaseFeaturesExtractor):
    """Reads the last `window` bars of market features with a GRU; the agent-state numbers are appended."""
    def __init__(self, observation_space, window, n_feat, n_state, hidden=64):
        super().__init__(observation_space, features_dim=hidden + n_state)
        self.window, self.n_feat = window, n_feat
        self.gru = nn.GRU(n_feat, hidden, batch_first=True)

    def forward(self, obs):
        k = self.window * self.n_feat
        _, h = self.gru(obs[:, :k].reshape(-1, self.window, self.n_feat))
        return th.cat([h[-1], obs[:, k:]], dim=1)


class ContractivePPO(PPO):
    """PPO extended with Contractive Loss on market feature representations."""
    def __init__(self, *args, contractive_coef: float = 0.01, n_market_feats: int = 800, **kwargs):
        super().__init__(*args, **kwargs)
        self.contractive_coef = contractive_coef
        self.n_market_feats = n_market_feats

    def train(self) -> None:
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        clip_range = self.clip_range(self._current_progress_remaining)
        if self.clip_range_vf is not None:
            clip_range_vf = self.clip_range_vf(self._current_progress_remaining)

        entropy_losses, pg_losses, value_losses, contractive_losses = [], [], [], []
        clip_fractions = []

        for epoch in range(self.n_epochs):
            for rollout_data in self.rollout_buffer.get(self.batch_size):
                actions = rollout_data.actions
                if isinstance(self.action_space, spaces.Discrete):
                    actions = rollout_data.actions.long().flatten()

                obs = rollout_data.observations
                if self.contractive_coef > 0:
                    k = min(self.n_market_feats, obs.shape[1])
                    obs_m = obs[:, :k].clone().detach().requires_grad_(True)
                    obs_s = obs[:, k:].clone().detach()
                    obs_input = th.cat([obs_m, obs_s], dim=1) if obs_s.shape[1] > 0 else obs_m

                    # Forward pass through feature extractor
                    features = self.policy.extract_features(obs_input)

                    # Hutchinson's stochastic trace estimator for ||J||_F^2
                    v = th.randn_like(features)
                    vjp = th.autograd.grad(
                        outputs=features,
                        inputs=obs_m,
                        grad_outputs=v,
                        create_graph=True,
                        retain_graph=True,
                        only_inputs=True
                    )[0]
                    c_loss = vjp.pow(2).sum(dim=-1).mean()
                else:
                    obs_input = obs
                    c_loss = th.tensor(0.0, device=self.device)

                values, log_prob, entropy = self.policy.evaluate_actions(obs_input, actions)
                values = values.flatten()

                advantages = rollout_data.advantages
                if self.normalize_advantage and len(advantages) > 1:
                    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

                ratio = th.exp(log_prob - rollout_data.old_log_prob)
                policy_loss_1 = advantages * ratio
                policy_loss_2 = advantages * th.clamp(ratio, 1 - clip_range, 1 + clip_range)
                policy_loss = -th.min(policy_loss_1, policy_loss_2).mean()

                pg_losses.append(policy_loss.item())
                clip_fraction = th.mean((th.abs(ratio - 1) > clip_range).float()).item()
                clip_fractions.append(clip_fraction)

                if self.clip_range_vf is None:
                    values_pred = values
                else:
                    values_pred = rollout_data.old_values + th.clamp(
                        values - rollout_data.old_values, -clip_range_vf, clip_range_vf
                    )
                value_loss = F.mse_loss(rollout_data.returns, values_pred)
                value_losses.append(value_loss.item())

                if entropy is None:
                    entropy_loss = -th.mean(-log_prob)
                else:
                    entropy_loss = -th.mean(entropy)
                entropy_losses.append(entropy_loss.item())

                loss = policy_loss + self.ent_coef * entropy_loss + self.vf_coef * value_loss + self.contractive_coef * c_loss
                contractive_losses.append(c_loss.item())

                self.policy.optimizer.zero_grad()
                loss.backward()
                th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.policy.optimizer.step()

            self._n_updates += 1

        if contractive_losses:
            self.logger.record("train/contractive_loss", np.mean(contractive_losses))


def main():
    p = argparse.ArgumentParser(description="Expanding window walk-forward PPO with Contractive Loss")
    p.add_argument("--symbol", default="SPY")
    p.add_argument("--context", default=",".join(CONTEXT), help="comma list, or '' for none")
    p.add_argument("--start", default="2016-01-01")
    p.add_argument("--end", default="2026-09-30")
    p.add_argument("--minutes", type=int, default=15)
    p.add_argument("--train_days", type=int, default=750, help="initial training window size in days")
    p.add_argument("--test_days", type=int, default=250, help="test window size per fold in days")
    p.add_argument("--timesteps", type=int, default=200_000)
    p.add_argument("--contractive_coef", type=float, default=0.01,
                   help="weight lambda for contractive Frobenius norm loss (0 to disable)")
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--fee_bps", type=float, default=0.5)
    p.add_argument("--slip_bps", type=float, default=1.0)
    p.add_argument("--churn_bps", type=float, default=2.0)
    p.add_argument("--churn_window", type=int, default=4)
    p.add_argument("--flip_bps", type=float, default=2.0)
    p.add_argument("--exposure_bps", type=float, default=0.05)
    p.add_argument("--hold_overnight", action="store_true")
    p.add_argument("--dd_coef", type=float, default=0.0)
    p.add_argument("--window", type=int, default=32)
    p.add_argument("--device", default="cpu")
    p.add_argument("--torch_threads", type=int, default=10, help="maximum PyTorch intra-op CPU threads")
    p.add_argument("--resume_checkpoint_device", default="cpu", help="device used by legacy checkpoints without metadata")
    p.add_argument("--resume_checkpoint_threads", type=int, default=48, help="PyTorch threads used by legacy checkpoints without metadata")
    p.add_argument("--n_envs", type=int, default=1)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--long_only", action="store_true")
    p.add_argument("--save_dir", default="checkpoints", help="directory to save checkpoints")
    p.add_argument("--output", default="results/contractive_results.csv", help="output CSV")
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--resume", action="store_true", help="reuse completed fold/seed checkpoints in save_dir")
    a = p.parse_args()
    if a.seeds < 1:
        p.error("--seeds must be at least 1")
    if a.resume and not a.save_dir:
        p.error("--resume requires --save_dir")
    if a.torch_threads < 1 or a.resume_checkpoint_threads < 1:
        p.error("thread counts must be at least 1")
    th.set_num_threads(a.torch_threads)
    th.set_num_interop_threads(1)

    if a.synthetic:
        df, ctx = synthetic_bars(days=1200, minutes=a.minutes), None
    else:
        ctx_list = [c for c in a.context.split(",") if c]
        df, ctx = get_dataset(a.symbol, ctx_list, a.minutes, a.start, a.end)
    feats = make_features(df, ctx).dropna()
    df = df.loc[feats.index]
    bpd = bars_per_day(a.minutes)
    bars_per_year = 252 * bpd
    n_market_feats = a.window * feats.shape[1]
    print(f"{len(df):,} bars | {len(set(df.index.date))} days | {feats.shape[1]} features | {n_market_feats} market window dims")
    print(f"Contractive Loss Coefficient (lambda): {a.contractive_coef}")

    days = np.array(sorted(set(df.index.date)))
    date_arr = np.asarray(df.index.date)
    ekw = dict(fee_bps=a.fee_bps, slippage_bps=a.slip_bps, allow_short=not a.long_only,
               flatten_eod=not a.hold_overnight, window=a.window)
    pen = dict(churn_bps=a.churn_bps, churn_window=a.churn_window, flip_bps=a.flip_bps,
               exposure_bps=a.exposure_bps, dd_coef=a.dd_coef)

    folds = []
    for test_start in range(a.train_days, len(days) - a.test_days + 1, a.test_days):
        test_end = test_start + a.test_days
        tr_d = days[0:test_start]
        te_d = days[test_start:test_end]
        folds.append((tr_d, te_d))

    if not folds:
        print("No expanding folds could be formed. Check train_days/test_days vs total days.")
        return

    print(f"\nExpanding Window Configuration with Contractive Loss ({a.contractive_coef}):")
    for f_idx, (tr_d, te_d) in enumerate(folds):
        print(f"  Fold {f_idx}: Train {len(tr_d)} days ({tr_d[0]}..{tr_d[-1]}) -> Test {len(te_d)} days ({te_d[0]}..{te_d[-1]})")
    print()

    rows = []
    for fold_idx, (tr_d, te_d) in enumerate(folds):
        tr, te = np.isin(date_arr, tr_d), np.isin(date_arr, te_d)

        norm = Normalizer().fit(feats[tr])
        ftr = norm(feats[tr])
        if a.save_dir:
            os.makedirs(a.save_dir, exist_ok=True)
            norm.save(os.path.join(a.save_dir, f"{a.symbol}_contractive_fold{fold_idx}_norm.npz"))

        df_te, fte, eval_start, eval_end = build_test_window(df, feats, te, a.window)
        eval_kwargs = {**ekw, "eval_start": eval_start, "eval_end": eval_end}
        pk = dict(net_arch=[128, 128])
        if a.window > 1:
            pk.update(features_extractor_class=GRUExtractor,
                      features_extractor_kwargs=dict(window=a.window, n_feat=ftr.shape[1],
                                                     n_state=TradingEnv.N_STATE, hidden=64))
        te_env = TradingEnv(df_te, fte, **eval_kwargs)
        long_idx = len(te_env.positions) - 1
        always_stats, always_turn, always_exposure = evaluate_policy(
            TradingEnv(df_te, fte, **eval_kwargs),
            lambda _: long_idx,
            bars_per_year,
        )
        buy_hold_kwargs = {**eval_kwargs, "flatten_eod": False}
        buy_hold_stats, buy_hold_turn, buy_hold_exposure = evaluate_policy(
            TradingEnv(df_te, fte, **buy_hold_kwargs),
            lambda _: long_idx,
            bars_per_year,
        )
        row = {"fold": fold_idx, "train_days": len(tr_d), "test": f"{te_d[0]}..{te_d[-1]}",
               "test_days": len(te_d), "test_steps": eval_end - eval_start,
               "BH_sharpe": buy_hold_stats["sharpe"],
               "BH_ret_%": buy_hold_stats["ret_%"],
               "BH_maxDD_%": buy_hold_stats["maxDD_%"],
               "BH_turn/day": buy_hold_turn / len(te_d),
               "AlwaysLong_sharpe": always_stats["sharpe"],
               "AlwaysLong_ret_%": always_stats["ret_%"],
               "AlwaysLong_maxDD_%": always_stats["maxDD_%"],
               "AlwaysLong_turn/day": always_turn / len(te_d),
               "AlwaysLong_avg|pos|": always_exposure,
               "BH_avg|pos|": buy_hold_exposure,
               "config_json": json.dumps({
                   **{k: v for k, v in vars(a).items() if k != "resume"},
                   "fold_train_days": len(tr_d),
                   "actual_timesteps": a.timesteps,
                   "n_market_feats": n_market_feats,
                   "learning_rate": 3e-4,
                   "gamma": 0.99,
                   "entropy_coef": 0.01,
                   "n_steps": max(64, 2048 // a.n_envs) if a.n_envs > 1 else 2048,
                   "n_epochs": 10,
                   "clip_range": 0.2,
                   "vf_coef": 0.5,
                   "max_grad_norm": 0.5,
                   "net_arch": [128, 128],
                   "gru_hidden": 64,
                   "dataset_rows": len(df),
                   "feature_count": feats.shape[1],
                   "data_first_timestamp": str(df.index[0]),
                   "data_last_timestamp": str(df.index[-1]),
                   "seed_values": list(range(a.seeds)),
                   "bars_per_year": bars_per_year,
                   "evaluation_protocol": "causal-close-state-explicit-test-window-v2",
               }, sort_keys=True)}

        sh, rt, mdd, tp, ex, actual_steps = [], [], [], [], [], []
        seed_training_devices, seed_torch_threads, seed_train_seconds = [], [], []
        for seed in range(a.seeds):
            seed_started = time.perf_counter()
            checkpoint = os.path.join(
                a.save_dir, f"{a.symbol}_contractive_fold{fold_idx}_seed{seed}"
            ) if a.save_dir else None
            if a.resume and checkpoint and os.path.isfile(checkpoint + ".zip"):
                model = ContractivePPO.load(checkpoint, device=a.device)
                actual_steps.append(model.num_timesteps)
                metadata = load_checkpoint_metadata(
                    checkpoint, a.resume_checkpoint_device, a.resume_checkpoint_threads
                )
                training_device = metadata["training_device"]
                training_threads = metadata["torch_threads"]
                train_seconds = None
            else:
                def make_train_env(rank):
                    def _init():
                        return TradingEnv(df[tr], ftr, episode_len=bpd * 20, seed=seed * 1000 + rank, **ekw, **pen)
                    return _init

                if a.n_envs > 1:
                    venv = SubprocVecEnv([make_train_env(i) for i in range(a.n_envs)])
                    n_steps = max(64, 2048 // a.n_envs)
                else:
                    venv = DummyVecEnv([make_train_env(0)])
                    n_steps = 2048

                model = ContractivePPO(
                    "MlpPolicy",
                    venv,
                    seed=seed,
                    verbose=0,
                    device=a.device,
                    n_steps=n_steps,
                    batch_size=a.batch_size,
                    learning_rate=3e-4,
                    gamma=0.99,
                    ent_coef=0.01,
                    contractive_coef=a.contractive_coef,
                    n_market_feats=n_market_feats,
                    policy_kwargs=pk
                )
                model.learn(a.timesteps)
                actual_steps.append(model.num_timesteps)
                venv.close()
                training_device = a.device
                training_threads = a.torch_threads
                train_seconds = time.perf_counter() - seed_started

                if checkpoint:
                    save_checkpoint_metadata(checkpoint, training_device, training_threads)
                    model.save(checkpoint)
                    if fold_idx == len(folds) - 1 and seed == 0:
                        model.save(os.path.join(a.save_dir, f"{a.symbol}_contractive_latest_model"))
                        norm.save(os.path.join(a.save_dir, f"{a.symbol}_contractive_latest_norm.npz"))

            seed_training_devices.append(training_device)
            seed_torch_threads.append(training_threads)
            seed_train_seconds.append(train_seconds)
            m, turn, expo = evaluate_policy(
                TradingEnv(df_te, fte, **eval_kwargs),
                lambda o: int(model.predict(o, deterministic=True)[0]),
                bars_per_year,
            )
            sh.append(m["sharpe"]); rt.append(m["ret_%"]); mdd.append(m["maxDD_%"])
            tp.append(turn / len(te_d)); ex.append(expo)
            print(
                f"fold={fold_idx} seed={seed} device={training_device} "
                f"torch_threads={training_threads} train_seconds={train_seconds}",
                flush=True,
            )

        row.update({"PPO_sharpe_mean": np.mean(sh), "PPO_sharpe_std": np.std(sh),
                    "PPO_ret_%_mean": np.mean(rt),
                    "PPO_ret_%_std": np.std(rt),
                    "PPO_maxDD_%_mean": np.mean(mdd),
                    "PPO_maxDD_%_std": np.std(mdd),
                    "PPO_turn/day": np.mean(tp), "PPO_avg|pos|": np.mean(ex),
                    "PPO_actual_timesteps_mean": np.mean(actual_steps),
                    "PPO_actual_timesteps_std": np.std(actual_steps),
                    "PPO_seed_count": a.seeds,
                    "PPO_seed_training_devices": json.dumps(seed_training_devices),
                    "PPO_seed_torch_threads": json.dumps(seed_torch_threads),
                    "PPO_seed_train_seconds": json.dumps(seed_train_seconds)})
        rows.append(row)
        print(pd.DataFrame([{k: v for k, v in row.items() if k != "config_json"}])
              .to_string(index=False, header=len(rows) == 1))

    res = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(os.path.abspath(a.output)), exist_ok=True)
    res.to_csv(a.output, index=False)
    print(f"\nSaved results to {a.output}")
    numeric = res.select_dtypes(include=np.number)
    print(f"\nMean across all {len(res)} folds (Folds 0–{len(res)-1}):\n",
          numeric.mean().round(3).to_string())


if __name__ == "__main__":
    main()

