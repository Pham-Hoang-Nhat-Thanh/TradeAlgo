"""Live Paper Trading Daemon for Alpaca.

Executes the trained PPO policy on live 15-minute bars during NYSE market hours.

Workflow every 15 minutes (09:45, 10:00, 10:15 ... 16:00 ET):
  1. Synchronizes to bar close (+3s buffer for aggregator print).
  2. Pulls recent 15-minute bars for the trade asset (SPY) and 6 macro context assets
     (TLT, HYG, UUP, GLD, USO, VIXY) via Alpaca REST API.
  3. Computes the 25 causal market features and normalizes them with SPY_latest_norm.npz.
  4. Queries Alpaca account & position state to build the 5 agent-state features.
  5. Evaluates PPO policy (SPY_latest_model.zip) -> discrete action: 0 (flat) or 1 (long).
  6. Submits Market Order via Alpaca Paper Trading API if position changes.
  7. Persists trade history to `trades.csv` and state to `checkpoints/live_state.json`.

Usage:
  # Dry run (fetches data, runs inference, prints decision without submitting orders):
  python live_trader.py --dry-run --once

  # Continuous live paper trading:
  python live_trader.py --allocation 0.95
"""
import os
import sys
import time
import json
import logging
import argparse
import subprocess
import getpass
from datetime import datetime, timezone, timedelta, time as dtime
from pathlib import Path

import numpy as np
import pandas as pd
import torch as th
from stable_baselines3 import PPO

from env import make_features, Normalizer
from data import CONTEXT, bars_per_day, context_features
from train import GRUExtractor

NY_TZ = "America/New_York"

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("live_trader.log", mode="a")
    ]
)
logger = logging.getLogger("LiveTrader")


def decrypt_gpg_in_memory(gpg_file="alpaca.env.gpg", passphrase=None):
    """Decrypts a .gpg file strictly in RAM without writing plaintext to disk."""
    if not os.path.exists(gpg_file):
        return {}

    try:
        if passphrase is not None:
            cmd = ["gpg", "--quiet", "--batch", "--yes", "--passphrase-fd", "0", "--decrypt", gpg_file]
            res = subprocess.run(cmd, input=passphrase, capture_output=True, text=True)
        else:
            # First attempt: let gpg use gpg-agent / active pinentry
            cmd = ["gpg", "--quiet", "--decrypt", gpg_file]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0 and sys.stdin.isatty():
                pwd = getpass.getpass(f"Enter passphrase for {gpg_file}: ")
                cmd = ["gpg", "--quiet", "--batch", "--yes", "--passphrase-fd", "0", "--decrypt", gpg_file]
                res = subprocess.run(cmd, input=pwd, capture_output=True, text=True)

        if res.returncode == 0 and res.stdout:
            env_vars = {}
            for line in res.stdout.splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                env_vars[k.strip()] = v.strip().strip("'\"")
            return env_vars
        elif res.stderr:
            logger.debug(f"GPG decryption stderr: {res.stderr.strip()}")
    except Exception as e:
        logger.warning(f"GPG in-memory decryption error: {e}")
    return {}


def load_credentials(api_key=None, api_secret=None, gpg_file="alpaca.env.gpg",
                     gpg_passphrase=None, env_file="alpaca.env"):
    """Loads Alpaca API credentials securely in memory.
    
    Priority:
      1. Explicit arguments (--api_key, --api_secret)
      2. Environment variables (ALPACA_KEY, ALPACA_SECRET)
      3. Secure in-memory GPG decryption of gpg_file (never touches disk)
      4. Plaintext env_file (fallback if present)
    """
    key = api_key or os.environ.get("ALPACA_KEY") or os.environ.get("APCA_API_KEY_ID")
    secret = api_secret or os.environ.get("ALPACA_SECRET") or os.environ.get("APCA_API_SECRET_KEY")

    if not (key and secret):
        # 1. Attempt secure in-memory GPG decryption
        gpg_vars = decrypt_gpg_in_memory(gpg_file=gpg_file, passphrase=gpg_passphrase)
        key = key or gpg_vars.get("ALPACA_KEY") or gpg_vars.get("APCA_API_KEY_ID")
        secret = secret or gpg_vars.get("ALPACA_SECRET") or gpg_vars.get("APCA_API_SECRET_KEY")

    if not (key and secret) and os.path.exists(env_file):
        with open(env_file, "r") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k, v = k.strip(), v.strip().strip("'\"")
                if k in ("ALPACA_KEY", "APCA_API_KEY_ID"):
                    key = key or v
                elif k in ("ALPACA_SECRET", "APCA_API_SECRET_KEY"):
                    secret = secret or v

    if not key or not secret:
        raise ValueError(
            "Alpaca API credentials not found! Set ALPACA_KEY & ALPACA_SECRET env vars, "
            f"provide --api_key & --api_secret, or ensure '{gpg_file}' can be decrypted."
        )
    return key, secret


def get_alpaca_clients(api_key, api_secret, paper=True):
    from alpaca.trading.client import TradingClient
    from alpaca.data.historical import StockHistoricalDataClient

    trading_client = TradingClient(api_key, api_secret, paper=paper)
    data_client = StockHistoricalDataClient(api_key, api_secret)
    return trading_client, data_client


def fetch_recent_bars(data_client, symbol: str, context_symbols: list[str],
                      days: int = 12, minutes: int = 15, feed: str = "sip"):
    """Fetches recent 15-minute bars for trade asset and context assets via Alpaca REST API."""
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
    from alpaca.data.enums import DataFeed, Adjustment

    end_dt = datetime.now(timezone.utc)
    start_dt = end_dt - timedelta(days=days)
    all_symbols = [symbol] + context_symbols

    data_feed = DataFeed.SIP if feed.lower() == "sip" else DataFeed.IEX
    req = StockBarsRequest(
        symbol_or_symbols=all_symbols,
        timeframe=TimeFrame(minutes, TimeFrameUnit.Minute),
        start=start_dt,
        end=end_dt,
        feed=data_feed,
        adjustment=Adjustment.ALL
    )

    try:
        raw_df = data_client.get_stock_bars(req).df
    except Exception as e:
        if "sip" in str(e).lower() or "403" in str(e) or "subscription" in str(e).lower():
            logger.warning("SIP feed subscription error. Falling back to IEX feed...")
            req.feed = DataFeed.IEX
            raw_df = data_client.get_stock_bars(req).df
        else:
            raise

    if raw_df.empty:
        raise RuntimeError("No bar data returned from Alpaca API.")

    # Extract trade asset DataFrame
    if isinstance(raw_df.index, pd.MultiIndex):
        df_trade = raw_df.xs(symbol, level=0).copy()
    else:
        df_trade = raw_df.copy()

    df_trade.index = pd.to_datetime(df_trade.index).tz_convert(NY_TZ)
    df_trade = df_trade[~df_trade.index.duplicated(keep="last")].sort_index()

    # Regular trading hours (09:30 to 15:45 start times) and weekdays
    times = df_trade.index.time
    rth_mask = (times >= dtime(9, 30)) & (times <= dtime(15, 45))
    weekday_mask = df_trade.index.dayofweek < 5
    df_trade = df_trade[rth_mask & weekday_mask]

    # Extract context assets aligned to trade asset
    ctx_parts = []
    nb = bars_per_day(minutes)
    for c in context_symbols:
        if isinstance(raw_df.index, pd.MultiIndex) and c in raw_df.index.levels[0]:
            df_c = raw_df.xs(c, level=0).copy()
            df_c.index = pd.to_datetime(df_c.index).tz_convert(NY_TZ)
            df_c = df_c[~df_c.index.duplicated(keep="last")].sort_index()
            aligned_close = df_c["close"].reindex(df_trade.index, method="ffill", limit=nb)
            ctx_parts.append(context_features(aligned_close, minutes).add_prefix(f"{c}_"))
        else:
            logger.warning(f"Context asset {c} missing from feed. Zero-filling...")
            zero_df = pd.DataFrame({"r1": 0.0, "rday": 0.0}, index=df_trade.index).add_prefix(f"{c}_")
            ctx_parts.append(zero_df)

    ctx = pd.concat(ctx_parts, axis=1) if ctx_parts else None
    return df_trade, ctx


def load_state(state_file="checkpoints/live_state.json", initial_equity=100_000.0):
    """Loads agent running state (bars in position, peak equity, max drawdown, position peak price)."""
    if os.path.exists(state_file):
        try:
            with open(state_file, "r") as f:
                return json.load(f)
        except Exception as e:
            logger.warning(f"Failed to read state file ({e}). Starting fresh.")
    return {
        "bars_in_pos": 0,
        "peak_equity": initial_equity,
        "maxdd": 0.0,
        "last_action": 0,
        "last_ts": None,
        "pos_peak_px": None
    }


def save_state(state, state_file="checkpoints/live_state.json"):
    os.makedirs(os.path.dirname(state_file), exist_ok=True)
    with open(state_file, "w") as f:
        json.dump(state, f, indent=2)


def append_trade_log(record, log_file="trades.csv"):
    df_row = pd.DataFrame([record])
    header = not os.path.exists(log_file)
    df_row.to_csv(log_file, mode="a", header=header, index=False)


def run_decision_step(trading_client, data_client, model, norm, a):
    """Executes a single observation, inference, and execution step."""
    logger.info("=" * 60)
    logger.info(f"Running 15m decision step for {a.symbol}...")

    # 1. Fetch live market bars
    df_trade, ctx = fetch_recent_bars(data_client, a.symbol, CONTEXT,
                                      days=a.history_days, minutes=a.minutes, feed=a.feed)
    feats = make_features(df_trade, ctx).dropna()
    df_trade = df_trade.loc[feats.index]

    if len(feats) < a.window:
        logger.error(f"Insufficient valid feature bars ({len(feats)} < {a.window}). Check data feed.")
        return

    latest_bar_time = df_trade.index[-1]
    latest_close = float(df_trade["close"].iloc[-1])
    logger.info(f"Latest Bar Time: {latest_bar_time} ET | Close: ${latest_close:.2f} | Valid bars: {len(feats)}")

    # 2. Normalize market features
    norm_feats = norm(feats)
    market_obs = norm_feats.iloc[-a.window:].to_numpy().astype(np.float32).flatten()

    # 3. Fetch Alpaca Account & Position State
    account = trading_client.get_account()
    current_equity = float(account.equity)
    buying_power = float(account.buying_power)

    try:
        pos_obj = trading_client.get_open_position(a.symbol)
        current_shares = float(pos_obj.qty)
        current_pos = 1.0 if current_shares > 0 else 0.0
        entry_px = float(pos_obj.avg_entry_price)
    except Exception:
        current_shares = 0.0
        current_pos = 0.0
        entry_px = None

    # Load persistent agent metrics
    state = load_state(a.state_file, initial_equity=current_equity)
    state["peak_equity"] = max(state.get("peak_equity", current_equity), current_equity)
    current_dd = (current_equity / state["peak_equity"]) - 1.0
    state["maxdd"] = min(state.get("maxdd", 0.0), current_dd)

    # Track position peak price (for trailing stop)
    if current_pos > 0.0:
        state["pos_peak_px"] = max(state.get("pos_peak_px") or latest_close, latest_close)
    else:
        state["pos_peak_px"] = None

    # Agent internal observation (5 dims)
    unreal_scaled = 0.0
    if current_pos != 0.0 and entry_px is not None and entry_px > 0:
        unreal_scaled = float(current_pos * (latest_close / entry_px - 1.0)) * 50.0

    bpd = bars_per_day(a.minutes)
    hold_scaled = min(state["bars_in_pos"] / (bpd * 5.0), 1.0)
    dd_scaled = np.clip(current_dd * 20.0, -5.0, 0.0)
    maxdd_scaled = np.clip(state["maxdd"] * 20.0, -5.0, 0.0)

    agent_state_obs = np.array([
        current_pos,
        np.clip(unreal_scaled, -5.0, 5.0),
        hold_scaled,
        dd_scaled,
        maxdd_scaled
    ], dtype=np.float32)

    full_obs = np.r_[market_obs, agent_state_obs]

    # 4. Model Inference
    action, _ = model.predict(full_obs, deterministic=True)
    action = int(action)
    target_pos = 1.0 if action == 1 else 0.0  # long_only mode: 0 = flat, 1 = long

    logger.info(f"Account Equity: ${current_equity:,.2f} | Buying Power: ${buying_power:,.2f}")
    logger.info(f"Current Position: {current_pos:.0f} ({current_shares:.0f} shares) | Drawdown: {current_dd*100:.2f}% (Max: {state['maxdd']*100:.2f}%)")
    logger.info(f"Policy Action Output: {action} -> Model Target Position: {target_pos:.0f} ({'LONG' if target_pos == 1 else 'FLAT'})")

    # 4b. Programmatic Risk Guard (Stop-Loss / Trailing Stop / Take Profit)
    exit_reason = None
    if current_pos > 0.0 and entry_px is not None and entry_px > 0:
        pos_ret_pct = (latest_close / entry_px - 1.0) * 100.0
        peak_px = state.get("pos_peak_px") or latest_close
        pullback_pct = (latest_close / peak_px - 1.0) * 100.0
        peak_gain_pct = (peak_px / entry_px - 1.0) * 100.0

        logger.info(f"Position P&L: {pos_ret_pct:+.2f}% | Entry: ${entry_px:.2f} | Peak: ${peak_px:.2f} (+{peak_gain_pct:.2f}%) | Current: ${latest_close:.2f}")

        # 1. Hard Stop-Loss
        if a.stop_loss_pct is not None and a.stop_loss_pct > 0 and pos_ret_pct <= -a.stop_loss_pct:
            exit_reason = f"STOP_LOSS ({pos_ret_pct:+.2f}% <= -{a.stop_loss_pct:.2f}%)"
            logger.warning(f"🚨 RISK GUARD TRIGGERED: {exit_reason}! Overriding model signal to EXIT FLAT.")
            target_pos = 0.0

        # 2. Trailing Stop (locks in gains once position moved into profit)
        elif a.trailing_stop_pct is not None and a.trailing_stop_pct > 0 and peak_gain_pct >= a.trailing_arm_pct:
            if pullback_pct <= -a.trailing_stop_pct:
                exit_reason = f"TRAILING_STOP (Peak +{peak_gain_pct:.2f}%, Pullback {pullback_pct:.2f}% <= -{a.trailing_stop_pct:.2f}%)"
                logger.warning(f"🚨 RISK GUARD TRIGGERED: {exit_reason}! Overriding model signal to EXIT FLAT.")
                target_pos = 0.0

        # 3. Take Profit
        elif a.take_profit_pct is not None and a.take_profit_pct > 0 and pos_ret_pct >= a.take_profit_pct:
            exit_reason = f"TAKE_PROFIT ({pos_ret_pct:+.2f}% >= +{a.take_profit_pct:.2f}%)"
            logger.info(f"🎯 TAKE PROFIT TRIGGERED: {exit_reason}! Overriding model signal to EXIT FLAT.")
            target_pos = 0.0

    # 5. Order Execution
    order_id, order_status = None, "NO_TRADE"
    if target_pos != current_pos:
        from alpaca.trading.requests import MarketOrderRequest
        from alpaca.trading.enums import OrderSide, TimeInForce

        if target_pos == 1.0 and current_pos == 0.0:
            # Enter Long
            target_cash = min(current_equity, buying_power) * a.allocation
            if a.max_dollars is not None:
                target_cash = min(target_cash, a.max_dollars)
            shares_to_buy = int(target_cash // latest_close)
            logger.info(f"Signal: BUY {shares_to_buy} shares of {a.symbol} (~${target_cash:,.2f})")

            if not a.dry_run and shares_to_buy > 0:
                try:
                    req = MarketOrderRequest(
                        symbol=a.symbol,
                        qty=shares_to_buy,
                        side=OrderSide.BUY,
                        time_in_force=TimeInForce.DAY
                    )
                    order = trading_client.submit_order(req)
                    order_id = str(order.id)
                    order_status = str(order.status)
                    logger.info(f"Order Submitted: ID {order_id} | Status: {order_status}")
                    state["bars_in_pos"] = 1
                    state["pos_peak_px"] = latest_close
                except Exception as e:
                    logger.error(f"Failed to submit BUY order: {e}")
                    order_status = f"ERROR: {e}"
            else:
                order_status = "DRY_RUN_BUY"
                state["bars_in_pos"] = 1
                state["pos_peak_px"] = latest_close

        elif target_pos == 0.0 and current_pos == 1.0:
            # Exit to Flat
            close_msg = f"Signal: SELL / CLOSE {current_shares} shares of {a.symbol}"
            if exit_reason:
                close_msg += f" [Reason: {exit_reason}]"
            logger.info(close_msg)

            if not a.dry_run:
                try:
                    res = trading_client.close_position(a.symbol)
                    order_id = str(res.id)
                    order_status = f"CLOSED_{exit_reason}" if exit_reason else "CLOSED"
                    logger.info(f"Position Closed: ID {order_id} | Reason: {order_status}")
                    state["bars_in_pos"] = 0
                    state["pos_peak_px"] = None
                except Exception as e:
                    logger.error(f"Failed to close position: {e}")
                    order_status = f"ERROR: {e}"
            else:
                order_status = f"DRY_RUN_CLOSE_{exit_reason}" if exit_reason else "DRY_RUN_CLOSE"
                state["bars_in_pos"] = 0
                state["pos_peak_px"] = None
    else:
        logger.info(f"Position matches target ({'HOLD LONG' if target_pos == 1 else 'STAY FLAT'}). No trade required.")
        if target_pos == 1.0:
            state["bars_in_pos"] += 1
        else:
            state["bars_in_pos"] = 0
            state["pos_peak_px"] = None

    state["last_action"] = action
    state["last_ts"] = str(latest_bar_time)
    save_state(state, a.state_file)

    # 6. Log Trade / Step Record
    append_trade_log({
        "timestamp": str(datetime.now(timezone.utc)),
        "bar_time_ny": str(latest_bar_time),
        "symbol": a.symbol,
        "action": action,
        "target_pos": target_pos,
        "current_pos": current_pos,
        "shares": current_shares,
        "price": latest_close,
        "equity": current_equity,
        "order_id": order_id,
        "status": order_status
    }, a.log_file)


def sleep_until_next_bar(minutes=15, buffer_seconds=4):
    """Calculates sleep duration until the next 15-minute bar close with a safety buffer."""
    now = datetime.now(timezone.utc)
    current_minute = now.minute
    next_minute = ((current_minute // minutes) + 1) * minutes

    if next_minute >= 60:
        target = now.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
    else:
        target = now.replace(minute=next_minute, second=0, microsecond=0)

    target_with_buffer = target + timedelta(seconds=buffer_seconds)
    sleep_secs = max(1.0, (target_with_buffer - now).total_seconds())
    return sleep_secs, target


def main():
    p = argparse.ArgumentParser(description="Alpaca Live Paper Trading Daemon")
    p.add_argument("--symbol", default="SPY")
    p.add_argument("--minutes", type=int, default=15)
    p.add_argument("--model_path", default="checkpoints/SPY_latest_model.zip")
    p.add_argument("--norm_path", default="checkpoints/SPY_latest_norm.npz")
    p.add_argument("--state_file", default="checkpoints/live_state.json")
    p.add_argument("--log_file", default="trades.csv")
    p.add_argument("--window", type=int, default=32)
    p.add_argument("--allocation", type=float, default=0.95, help="fraction of equity/buying power to allocate")
    p.add_argument("--max_dollars", type=float, default=None, help="maximum dollar amount to invest in a single position")
    p.add_argument("--stop_loss_pct", type=float, default=1.0,
                   help="hard stop-loss percentage from entry price (e.g. 1.0 for -1.0%%, 0 to disable)")
    p.add_argument("--trailing_stop_pct", type=float, default=1.0,
                   help="trailing stop percentage from position peak price (e.g. 1.0 for -1.0%%, 0 to disable)")
    p.add_argument("--trailing_arm_pct", type=float, default=0.5,
                   help="minimum gain percentage required before trailing stop arms (default: 0.5%%)")
    p.add_argument("--take_profit_pct", type=float, default=None,
                   help="hard take-profit percentage from entry price (e.g. 2.5 for +2.5%%, default: None)")
    p.add_argument("--feed", default="iex", help="iex or sip (default: iex)")
    p.add_argument("--history_days", type=int, default=12)
    p.add_argument("--api_key", default=None)
    p.add_argument("--api_secret", default=None)
    p.add_argument("--gpg_file", default="alpaca.env.gpg", help="path to encrypted credentials file")
    p.add_argument("--gpg_passphrase", default=None, help="passphrase for gpg_file (optional, prompts if needed)")
    p.add_argument("--env_file", default="alpaca.env")
    p.add_argument("--dry-run", action="store_true", help="run pipeline without executing orders")
    p.add_argument("--once", action="store_true", help="run a single decision step and exit")
    p.add_argument("--paper", action="store_true", default=True, help="use paper trading endpoint")
    a = p.parse_args()

    logger.info("Initializing Live Paper Trading Daemon...")
    logger.info(f"Model: {a.model_path} | Normalizer: {a.norm_path}")

    # Check that model and normalizer exist
    if not os.path.exists(a.model_path):
        logger.error(f"Model file not found: {a.model_path}. Run training first.")
        sys.exit(1)
    if not os.path.exists(a.norm_path):
        logger.error(f"Normalizer file not found: {a.norm_path}. Run training first.")
        sys.exit(1)

    # Load Normalizer & Model
    norm = Normalizer.load(a.norm_path)
    model = PPO.load(a.model_path, device="cpu")
    logger.info("Model and Normalizer loaded successfully.")

    # Load Alpaca API credentials & clients
    try:
        api_key, api_secret = load_credentials(
            api_key=a.api_key,
            api_secret=a.api_secret,
            gpg_file=a.gpg_file,
            gpg_passphrase=a.gpg_passphrase,
            env_file=a.env_file
        )
        trading_client, data_client = get_alpaca_clients(api_key, api_secret, paper=a.paper)
        clock = trading_client.get_clock()
        logger.info(f"Connected to Alpaca Paper API. Market open: {clock.is_open}")
    except Exception as e:
        logger.error(f"Alpaca API connection failed: {e}")
        sys.exit(1)

    if a.once:
        run_decision_step(trading_client, data_client, model, norm, a)
        logger.info("Single step completed (--once). Exiting.")
        return

    # Continuous trading loop
    logger.info("Entering 15-minute continuous execution loop...")
    while True:
        try:
            clock = trading_client.get_clock()
            if not clock.is_open:
                next_open = clock.next_open.astimezone(timezone.utc)
                now = datetime.now(timezone.utc)
                sleep_secs = max(10.0, (next_open - now).total_seconds())
                logger.info(f"Market is CLOSED. Next open at {clock.next_open} ET (sleeping {sleep_secs/60:.1f} mins)...")
                time.sleep(min(sleep_secs, 300))  # check clock at least every 5 mins
                continue

            # Market is open: sync to next 15-minute bar close
            sleep_secs, next_bar = sleep_until_next_bar(a.minutes, buffer_seconds=4)
            logger.info(f"Waiting for bar close at {next_bar.strftime('%H:%M:%S UTC')} (sleeping {sleep_secs:.1f}s)...")
            time.sleep(sleep_secs)

            # Execute decision step
            run_decision_step(trading_client, data_client, model, norm, a)

        except KeyboardInterrupt:
            logger.info("Daemon stopped by user. Exiting cleanly.")
            break
        except Exception as e:
            logger.error(f"Unexpected error in execution loop: {e}", exc_info=True)
            time.sleep(15)  # brief pause before retry


if __name__ == "__main__":
    main()

