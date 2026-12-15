"""Shared, boundary-aware evaluation helpers for the PPO trainers."""

import numpy as np


def build_test_window(df, feats, test_mask, window):
    """Include observation history and execution prices while evaluating only test decisions."""
    if len(df) != len(feats) or len(test_mask) != len(df):
        raise ValueError("data, features, and test mask must have equal lengths")
    if window < 1:
        raise ValueError("window must be at least one bar")
    test_indices = np.flatnonzero(test_mask)
    if test_indices.size == 0:
        raise ValueError("test split is empty")
    if test_indices[0] < window - 1:
        raise ValueError("test split begins before a complete observation window is available")
    if not np.array_equal(test_indices, np.arange(test_indices[0], test_indices[-1] + 1)):
        raise ValueError("test rows must form one contiguous interval")

    start = max(int(test_indices[0]) - (window - 1), 0)
    stop = int(test_indices[-1]) + 3
    if stop > len(df):
        raise ValueError("two future bars are required to evaluate the final test decision")

    eval_start = int(test_indices[0]) - start
    eval_end = int(test_indices[-1]) - start + 1
    return df.iloc[start:stop], feats.iloc[start:stop], eval_start, eval_end


def metrics(rets, bars_per_year):
    rets = np.asarray(rets, dtype=float)
    if rets.size == 0:
        raise ValueError("cannot calculate metrics for an empty return series")
    if not np.isfinite(rets).all():
        raise ValueError("return series contains non-finite values")

    equity = np.concatenate(([1.0], np.cumprod(1.0 + rets)))
    sharpe = rets.mean() / (rets.std() + 1e-12) * np.sqrt(bars_per_year)
    max_drawdown = (equity / np.maximum.accumulate(equity) - 1.0).min()
    return {
        "ret_%": (equity[-1] - 1.0) * 100.0,
        "sharpe": sharpe,
        "maxDD_%": max_drawdown * 100.0,
    }


def run(env, policy):
    obs, _ = env.reset()
    rets, turnover, exposure = [], 0.0, []
    done = False
    while not done:
        obs, _, done, _, info = env.step(policy(obs))
        rets.append(info["net_ret"])
        turnover += info["turnover"]
        exposure.append(abs(info["pos"]))
    if not rets:
        raise RuntimeError("evaluation produced no actions")
    return np.asarray(rets), turnover, float(np.mean(exposure))


def evaluate_policy(env, policy, bars_per_year):
    rets, turnover, avg_exposure = run(env, policy)
    return metrics(rets, bars_per_year), turnover, avg_exposure
