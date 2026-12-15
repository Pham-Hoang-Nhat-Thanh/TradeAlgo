"""Data layer for the RL trader.

PULL  : TradeAlgo.ipynb's Alpaca method - 1-minute SIP bars, fully adjusted, fetched one year at a
        time with retries, cached as parquet (atomic writes, .empty markers), 2016 -> SNAPSHOT_END.
CLEAN : TradeAlgo.ipynb's hourly_v3 logic (NYSE calendar, half-days dropped, buckets counted from the
        real open, last bar closes on the 16:00 closing-auction print) generalised to any bar size.
SHAPE : what the RL env needs - NY-time bar-start index, complete sessions only, trade asset + causal
        context features (TLT/HYG/UUP/GLD/USO/VIXY) aligned to the trade asset's bars.

Env vars: ALPACA_KEY / ALPACA_SECRET   (APCA_API_KEY_ID / APCA_API_SECRET_KEY also accepted)
CLI     : python data.py --minutes 15     # downloads + validates the whole needed universe
"""
import os, time, argparse
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd

NY = "America/New_York"
SNAPSHOT_END = "2026-09-30"          # frozen end date used in the notebook
FIRST_YEAR = 2016

# Universe from the notebook. PRETRAIN tickers only fed the JEPA corpus, so RL doesn't need them.
SEEN     = ["SPY", "QQQ", "DIA", "EWG", "EWJ", "EWH", "EWA"]
HELD_OUT = ["IWM", "EWU", "EWY"]
CONTEXT  = ["TLT", "HYG", "UUP", "GLD", "USO", "VIXY"]
NEEDED   = SEEN + HELD_OUT + CONTEXT


def _keys():
    k = os.environ.get("ALPACA_KEY") or os.environ.get("APCA_API_KEY_ID")
    s = os.environ.get("ALPACA_SECRET") or os.environ.get("APCA_API_SECRET_KEY")
    if not (k and s) and os.path.exists("alpaca.env.gpg"):
        try:
            from live_trader import decrypt_gpg_in_memory
            gpg_vars = decrypt_gpg_in_memory("alpaca.env.gpg")
            k = k or gpg_vars.get("ALPACA_KEY") or gpg_vars.get("APCA_API_KEY_ID")
            s = s or gpg_vars.get("ALPACA_SECRET") or gpg_vars.get("APCA_API_SECRET_KEY")
        except Exception:
            pass
    return k, s


# ================================================================ PULL (notebook cell 2)
def fetch_minute_year(sym, year, raw_dir="data/raw", end=SNAPSHOT_END):
    """One year of 1-minute bars (UTC index). Cached; returns the parquet path or None if empty."""
    path = Path(raw_dir) / f"{sym}_{year}.parquet"
    empty = Path(str(path) + ".empty")
    if path.exists():
        return path
    if empty.exists():
        return None
    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame
    from alpaca.data.enums import DataFeed, Adjustment

    client = StockHistoricalDataClient(*_keys())
    end_dt = pd.Timestamp(end, tz="UTC").replace(hour=23, minute=59).to_pydatetime()
    start = datetime(year, 1, 1, tzinfo=timezone.utc)
    stop = min(datetime(year, 12, 31, 23, 59, tzinfo=timezone.utc), end_dt)
    for attempt in range(5):
        try:
            req = StockBarsRequest(symbol_or_symbols=sym, timeframe=TimeFrame.Minute, start=start,
                                   end=stop, feed=DataFeed.SIP, adjustment=Adjustment.ALL)
            df = client.get_stock_bars(req).df
            break
        except Exception as e:
            print(f"  retry {sym} {year}: {e}")
            time.sleep(10 * (attempt + 1))
    else:
        raise RuntimeError(f"failed to fetch {sym} {year}")
    Path(raw_dir).mkdir(parents=True, exist_ok=True)
    if df.empty:
        empty.touch()
        return None
    df = df.reset_index(level=0, drop=True)           # drop symbol level, keep UTC timestamps
    df.to_parquet(str(path) + ".tmp")
    os.replace(str(path) + ".tmp", path)              # atomic: no half-written files
    return path


def load_minutes(sym, start, end, raw_dir="data/raw"):
    y0, y1 = max(pd.Timestamp(start).year, FIRST_YEAR), pd.Timestamp(end).year
    paths = [p for p in (fetch_minute_year(sym, y, raw_dir, SNAPSHOT_END) for y in range(y0, y1 + 1)) if p]
    if not paths:
        raise ValueError(f"no data for {sym}")
    return pd.concat([pd.read_parquet(p) for p in paths])


# ================================================================ CLEAN (notebook cells 8 + 11, generalised)
def nyse_schedule(start="2016-01-01", end=SNAPSHOT_END):
    import pandas_market_calendars as mcal
    sched = mcal.get_calendar("NYSE").schedule(start_date=start, end_date=end)
    sched.index = pd.to_datetime(sched.index).normalize()
    sched.index.name = "date"
    sched["half_day"] = (sched["market_close"] - sched["market_open"]) < pd.Timedelta(hours=6)
    return sched[["market_open", "market_close", "half_day"]]


def bars_per_day(minutes):
    return -(-390 // minutes)                          # 60 -> 7 (last bar is the 30-min 15:30 bar)


def build_bars(m, sched, minutes):
    """Minute bars (UTC index) -> `minutes`-bars. With minutes=60 this reproduces the notebook's hourly_v3.
    Buckets count from the real NYSE open; half-days dropped; the final bar's close is the 16:00
    closing-auction print when present (fallback: last 15:59 minute)."""
    nb = bars_per_day(minutes)
    m = m[~m.index.duplicated(keep="first")].sort_index().copy()
    m["date"] = pd.to_datetime(m.index.tz_convert(NY).date)
    m = m.join(sched, on="date", how="inner")
    m = m[(m.index >= m["market_open"]) & (m.index <= m["market_close"]) & ~m["half_day"]].copy()
    is_cm = m.index == m["market_close"]
    cm = m[is_cm].set_index("date")[["open", "volume", "trade_count"]]
    cm.columns = ["auc_open", "cm_vol", "cm_tc"]
    reg = m[~is_cm].copy()
    reg["bucket"] = ((reg.index.to_series() - reg["market_open"]).dt.total_seconds() // (60 * minutes)).astype(int)
    reg["pv"] = reg["vwap"] * reg["volume"]
    h = reg.groupby(["date", "bucket"]).agg(
        open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"),
        volume=("volume", "sum"), trade_count=("trade_count", "sum"), pv=("pv", "sum"),
        n_min=("open", "size")).reset_index()
    h["vwap"] = h["pv"] / h["volume"].replace(0, np.nan)
    h = h.drop(columns="pv").merge(cm, left_on="date", right_index=True, how="left")
    last = h["bucket"] == nb - 1
    has = last & h["auc_open"].notna()
    h["close_src"] = np.where(~last, "regular", np.where(has, "auc_open", "fallback_1559"))
    h.loc[has, "close"] = h.loc[has, "auc_open"]
    h.loc[has, "high"] = h.loc[has, ["high", "auc_open"]].max(axis=1)
    h.loc[has, "low"] = h.loc[has, ["low", "auc_open"]].min(axis=1)
    h.loc[last, "volume"] = h.loc[last, "volume"] + h.loc[last, "cm_vol"].fillna(0)
    h.loc[last, "trade_count"] = h.loc[last, "trade_count"] + h.loc[last, "cm_tc"].fillna(0)
    return h.drop(columns=["auc_open", "cm_vol", "cm_tc"])


# ================================================================ SHAPE for the RL env
def _index(h, sched, minutes):
    h = h.join(sched["market_open"], on="date")
    h.index = (h["market_open"] + pd.to_timedelta(h["bucket"] * minutes, unit="min")).dt.tz_convert(NY)
    h.index.name = "ts"
    return h.drop(columns="market_open")


def validate(h, sym, nb):
    bad = ((h.high < h[["open", "close", "low"]].max(axis=1)) | (h.low > h[["open", "close", "high"]].min(axis=1))).sum()
    nonpos = (h[["open", "high", "low", "close"]] <= 0).any(axis=1).sum()
    dup = h.index.duplicated().sum()
    full = (h.groupby("date")["bucket"].count() == nb).mean() * 100
    print(f"  {sym}: {len(h):,} bars | {h.date.nunique()} days | complete days {full:.1f}% | "
          f"dup {dup} | nonpos {nonpos} | ohlc_bad {bad}")
    assert dup == 0 and nonpos == 0, f"{sym}: corrupt bars"


def get_bars(sym, minutes=15, start="2016-01-01", end=SNAPSHOT_END, raw_dir="data/raw", sched=None, check=True):
    sched = nyse_schedule("2016-01-01", SNAPSHOT_END) if sched is None else sched
    h = build_bars(load_minutes(sym, start, end, raw_dir), sched, minutes)
    h = _index(h, sched, minutes)
    if check:
        validate(h, sym, bars_per_day(minutes))
    return h.loc[start:end]


def context_features(aligned_close, minutes):
    """Causal features for one context asset from its close ALIGNED to the trade asset's bars
    (last known price carried forward, so a missing bar gives a 0 return, not a repeated one)."""
    c = np.log(aligned_close)
    return pd.DataFrame({"r1": c.diff(1), "rday": c.diff(bars_per_day(minutes))})


def get_dataset(symbol, context=CONTEXT, minutes=15, start="2016-01-01", end=SNAPSHOT_END, raw_dir="data/raw"):
    """Returns (df, ctx): df = OHLCV of the trade asset (complete sessions only, NY bar-start index);
    ctx = context features on the SAME index (computed from last-known context prices,
    so nothing from the future leaks in). ctx is None when context is empty."""
    nb = bars_per_day(minutes)
    sched = nyse_schedule("2016-01-01", SNAPSHOT_END)
    h = get_bars(symbol, minutes, start, end, raw_dir, sched)
    h = h[h.groupby("date")["bucket"].transform("count") == nb]       # RL env needs complete sessions
    cols = ["open", "high", "low", "close", "volume"]
    if "vwap" in h.columns:
        cols.append("vwap")
    df = h[cols]
    if not context:
        return df, None
    parts = []
    for c in context:
        cb = get_bars(c, minutes, start, end, raw_dir, sched)
        aligned = cb["close"].reindex(df.index, method="ffill", limit=nb)   # last KNOWN price, never future
        parts.append(context_features(aligned, minutes).add_prefix(f"{c}_"))
    return df, pd.concat(parts, axis=1)


def synthetic_bars(days=1200, minutes=15, seed=0):
    """Random-walk bars for offline pipeline checks only."""
    rng = np.random.default_rng(seed)
    per_day = bars_per_day(minutes)
    idx = []
    for d in pd.bdate_range("2021-01-04", periods=days, tz=NY):
        idx += [d + pd.Timedelta(hours=9, minutes=30 + minutes * i) for i in range(per_day)]
    idx = pd.DatetimeIndex(idx)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.002, len(idx))))
    open_ = np.r_[close[0], close[:-1]]
    hi = np.maximum(open_, close) * (1 + abs(rng.normal(0, 0.0007, len(idx))))
    lo = np.minimum(open_, close) * (1 - abs(rng.normal(0, 0.0007, len(idx))))
    vol = rng.integers(10_000, 100_000, len(idx)).astype(float)
    vwap = (open_ + hi + lo + close) / 4.0
    return pd.DataFrame({"open": open_, "high": hi, "low": lo, "close": close, "volume": vol, "vwap": vwap}, index=idx)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=int, default=15)
    ap.add_argument("--symbols", default=",".join(NEEDED))
    a = ap.parse_args()
    t0 = time.time()
    sch = nyse_schedule("2016-01-01", SNAPSHOT_END)
    for s in a.symbols.split(","):
        get_bars(s, a.minutes, raw_dir="data/raw", sched=sch)
        print(f"    ({(time.time() - t0) / 60:.1f} min)")