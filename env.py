"""Single-asset trading environment (Gymnasium).

Timing (no look-ahead):
  - Agent observes features of bar t (known at the close of bar t) + its own state.
  - Chosen position is executed at the OPEN of bar t+1 and held until the OPEN of bar t+2.
    (If bar t+1 is the last bar of a session and overnight holding is on, that includes the overnight gap.)
  - Reward = position * (open[t+2]/open[t+1] - 1) - |position change| * (fee + slippage), x100.
  - flatten_eod=True forces flat during each session's last bar (no overnight risk).

Observation = the last `window` bars of market features (oldest first, flattened) + agent state:
  pos, unrealized P&L of the open position, bars held, current drawdown, max drawdown this episode.

Training-only reward shaping (subtracted from the REWARD, never from info["net_ret"], so reported P&L is real):
  churn_bps   : extra cost when the agent changes position again within `churn_window` bars of its last change
  flip_bps    : extra cost when it reverses straight through zero (long<->short)
  exposure_bps: cost per bar for holding any position
  dd_coef     : reward -= dd_coef * (increase in drawdown depth this bar)
Forced end-of-day flattening is not penalised, and the churn counter resets each session.
"""
import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces


def make_features(df: pd.DataFrame, ctx: pd.DataFrame = None) -> pd.DataFrame:
    """Causal features only (each row uses data up to and including that bar).
    ctx: optional context-asset features on the same index (from data.get_dataset)."""
    c = np.log(df["close"])
    r = c.diff()
    lv = np.log1p(df["volume"])
    f = pd.DataFrame(index=df.index)

    # 1. Multi-horizon returns (baseline)
    for k in (1, 4, 16, 64):
        f[f"ret_{k}"] = c.diff(k)

    # 2. Volatility & volume (baseline)
    f["vol_16"] = r.rolling(16).std()
    f["vol_64"] = r.rolling(64).std()
    f["vol_z"] = (lv - lv.rolling(64).mean()) / (lv.rolling(64).std() + 1e-8)
    f["range"] = (df["high"] - df["low"]) / df["close"]

    # 4. Intraday time of day (baseline)
    mins = df.index.hour * 60 + df.index.minute - 570          # minutes since 09:30 NY
    f["tod_sin"] = np.sin(2 * np.pi * mins / 390)
    f["tod_cos"] = np.cos(2 * np.pi * mins / 390)

    # 5. Overnight / session context (baseline)
    day = pd.Series(df.index.date, index=df.index)
    first = day != day.shift(1)
    f["gap"] = np.where(first, np.log(df["open"] / df["close"].shift(1)), 0.0)       # overnight gap, on day's 1st bar
    f["since_open"] = np.log(df["close"] / df["open"].groupby(day).transform("first"))
    day_close = np.log(df["close"].groupby(day).last())
    f["prev_day_ret"] = day.map(day_close.diff().shift(1)).to_numpy()                # previous session close-to-close
    return f if ctx is None else pd.concat([f, ctx], axis=1)


class Normalizer:
    """Fit on TRAIN features only, apply everywhere."""
    def fit(self, feats: pd.DataFrame):
        self.mu, self.sd = feats.mean(), feats.std() + 1e-8
        return self

    def __call__(self, feats: pd.DataFrame) -> pd.DataFrame:
        return ((feats - self.mu) / self.sd).clip(-5, 5)

    def save(self, path: str):
        np.savez(path, mu=self.mu.values, sd=self.sd.values, columns=self.mu.index.values)

    @classmethod
    def load(cls, path: str):
        obj = cls()
        data = np.load(path, allow_pickle=True)
        cols = data["columns"]
        obj.mu = pd.Series(data["mu"], index=cols)
        obj.sd = pd.Series(data["sd"], index=cols)
        return obj


class TradingEnv(gym.Env):
    N_STATE = 5

    def __init__(self, df, feats, episode_len=None, fee_bps=0.5, slippage_bps=1.0,
                 allow_short=True, flatten_eod=True, seed=0,
                 churn_bps=0.0, churn_window=4, flip_bps=0.0, exposure_bps=0.0, dd_coef=0.0, window=1,
                 eval_start=None, eval_end=None):
        assert len(df) == len(feats)
        self.open = df["open"].to_numpy(float)
        self.close_prices = df["close"].to_numpy(float)
        self.X = feats.to_numpy(np.float32)
        dates = np.asarray(df.index.date)
        self.last_bar = np.r_[dates[1:] != dates[:-1], True]
        self.bpd = int(np.median(np.unique(dates, return_counts=True)[1]))
        self.T, self.F = self.X.shape
        self.window = window
        self.cost = (fee_bps + slippage_bps) / 1e4
        self.positions = np.array([-1.0, 0.0, 1.0] if allow_short else [0.0, 1.0])
        self.flatten_eod = flatten_eod
        self.churn_pen, self.churn_window = churn_bps / 1e4, churn_window
        self.flip_pen, self.exposure_pen, self.dd_coef = flip_bps / 1e4, exposure_bps / 1e4, dd_coef
        self.episode_len = episode_len
        self.rng = np.random.default_rng(seed)
        if (eval_start is None) != (eval_end is None):
            raise ValueError("eval_start and eval_end must be supplied together")
        self.eval_start = eval_start
        self.eval_end = eval_end
        if self.eval_start is not None:
            if self.eval_end is None:
                raise ValueError("eval_end is required when eval_start is set")
            if self.eval_start < window - 1:
                raise ValueError("eval_start must include a complete observation window")
            if self.eval_end <= self.eval_start or self.eval_end > self.T - 2:
                raise ValueError("eval_end must be exclusive and leave two future bars for execution")
        self.action_space = spaces.Discrete(len(self.positions))
        self.observation_space = spaces.Box(-10, 10, (window * self.F + self.N_STATE,), np.float32)

    def _obs(self):
        mark = self.close_prices[self.t]
        unreal = 0.0 if self.entry_px is None else self.pos * (mark / self.entry_px - 1.0)
        state = [self.pos,
                 np.clip(unreal * 50.0, -5, 5),                         # ~ +/-10% maps to +/-5
                 min(self.bars_in_pos / (self.bpd * 5.0), 1.0),        # held for up to 5 sessions -> 1
                 np.clip(self.dd * 20.0, -5, 0),                        # -5% drawdown -> -1
                 np.clip(self.maxdd * 20.0, -5, 0)]
        return np.r_[self.X[self.t - self.window + 1:self.t + 1].ravel(), state].astype(np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        t0 = self.window - 1                              # first bar with a full window behind it
        last_end = self.T - 2                             # exclusive; permits action at T-3 using open[T-1]
        if self.eval_start is not None:
            if self.eval_end is None:
                raise RuntimeError("evaluation bounds were not initialized")
            self.t, self.end = self.eval_start, self.eval_end
        elif self.episode_len:
            max_start = max(t0, last_end - self.episode_len)
            self.t = int(self.rng.integers(t0, max_start + 1))
            self.end = min(self.t + self.episode_len, last_end)
        else:
            self.t, self.end = t0, last_end
        self.pos, self.equity, self.peak = 0.0, 1.0, 1.0
        self.dd = self.maxdd = 0.0
        self.entry_px, self.bars_in_pos = None, 0
        self.since_change = 10**6
        return self._obs(), {}

    def step(self, action):
        t = self.t
        target = float(self.positions[int(action)])
        forced = False
        if self.flatten_eod and self.last_bar[t + 1]:
            forced, target = target != 0.0, 0.0
        gross = target * (self.open[t + 2] / self.open[t + 1] - 1.0)
        cost = abs(target - self.pos) * self.cost
        net = gross - cost
        self.equity *= 1.0 + net
        turnover = abs(target - self.pos)

        # reward shaping (training only)
        self.since_change += 1
        pen = self.exposure_pen * abs(target)
        if target != self.pos and not forced:
            if self.since_change <= self.churn_window:
                pen += self.churn_pen
            if target * self.pos < 0:
                pen += self.flip_pen
            self.since_change = 0
        if self.flatten_eod and self.last_bar[t + 1]:
            self.since_change = 10**6                      # new session starts with a clean churn counter

        # agent state: entry price, holding time, drawdown
        if target != self.pos:
            self.entry_px = self.open[t + 1] if target != 0 else None
            self.bars_in_pos = 0
        elif target != 0:
            self.bars_in_pos += 1
        self.peak = max(self.peak, self.equity)
        new_dd = self.equity / self.peak - 1.0
        pen += self.dd_coef * max(0.0, self.dd - new_dd)
        self.dd, self.maxdd = new_dd, min(self.maxdd, new_dd)

        self.pos = target
        self.t += 1
        terminated = self.t >= self.end
        return self._obs(), (net - pen) * 100.0, terminated, False, {
            "net_ret": net, "equity": self.equity, "turnover": turnover, "pos": target, "penalty": pen}
