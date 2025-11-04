#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Upbit Live Trader Pro (Single Coin)
- Uses your back_tester.py signal (generate_long_signal) and ATR/EMA-long filter
- ATR-based stop-loss / take-profit and min-hold-period in bars
- Candle close only (no lookahead)
- Features:
  * Trade log CSV
  * Telegram notification
  * Retry logic for API calls
  * Order mismatch recovery
"""

import os
import time
import json
import csv
import traceback
import functools
import requests
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from typing import Optional

import numpy as np
import pandas as pd
import pyupbit
from dotenv import load_dotenv

from back_tester import generate_long_signal, calculate_atr, calculate_ema

# --------------- CONFIG ---------------
CONFIG = {
    "MARKET": "KRW-WAVES",
    "BASE_CCY": "KRW",
    "COIN": "WAVES",
    "TIMEFRAME": "minute240",
    "HISTORY_COUNT": 400,
    "DRY_RUN": True,
    "FEE": 0.0005,
    "SLIPPAGE": 0.0,
    "USE_NEXT_BAR_FILL": True,
    "SLEEP_SEC": 5,
    "STATE_FILE": "upbit_live_state.json",

    "score_threshold": 5,
    "min_hold_period": 4,
    "position_size": 0.4,
    "stop_loss_atr_mult": 2.0,
    "take_profit_atr_mult": 4.0,
    "ema_long_span": 50,

    "MIN_KRW_BAL": 20000,
    "MIN_ORDER_KRW": 5000,
    "MAX_RETRY": 3
}

# --------------- STATE ---------------
@dataclass
class PositionState:
    position: int = 0
    entry_price: Optional[float] = None
    entry_time: Optional[str] = None
    entry_index_ts: Optional[int] = None
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    bars_held: int = 0
    last_candle_ts: Optional[int] = None
    cumulative_pnl_pct: float = 0.0   # 누적 손익률(%) 합산
    cumulative_pnl_krw: float = 0.0   # 누적 손익(KRW)
    last_balance: float = 0.0         # 마지막 잔고 스냅샷

    def save(self, path: str):
        with open(path, "w") as f:
            json.dump(asdict(self), f, ensure_ascii=False, indent=2)

    @staticmethod
    def load(path: str):
        if os.path.exists(path):
            with open(path, "r") as f:
                d = json.load(f)
            return PositionState(**d)
        return PositionState()

# --------------- HELPERS ---------------
def now_kst() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")

# --- Retry wrapper ---
def retry(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        delay = 1
        for i in range(CONFIG["MAX_RETRY"]):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                print(f"[{now_kst()}] Retry {i+1}/{CONFIG['MAX_RETRY']} failed: {e}")
                time.sleep(delay)
                delay *= 2
        raise RuntimeError(f"All retries failed for {func.__name__}")
    return wrapper

# --- Telegram notify ---
def notify(msg: str):
    token = os.getenv("TELEGRAM_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        return
    try:
        requests.post(f"https://api.telegram.org/bot{token}/sendMessage", data={"chat_id": chat_id, "text": msg}, timeout=5)
    except Exception as e:
        print(f"Telegram notify failed: {e}")

# --- Trade log CSV ---
def log_trade_csv(market: str, action: str, price: float, qty: float,
                  pnl: float = None, cum_pct: float = None,
                  cum_krw: float = None, balance: float = None):
    os.makedirs("logs", exist_ok=True)
    path = os.path.join("logs", f"trades_{market.replace('-', '_')}.csv")
    file_exists = os.path.isfile(path)
    with open(path, "a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow([
                "timestamp","market","action","price","qty",
                "pnl","cum_pnl_pct","cum_pnl_krw","balance"
            ])
        writer.writerow([
            now_kst(), market, action, f"{price:.2f}", f"{qty:.6f}",
            "" if pnl is None else f"{pnl:.2f}",
            "" if cum_pct is None else f"{cum_pct:.2f}",
            "" if cum_krw is None else f"{cum_krw:.2f}",
            "" if balance is None else f"{balance:.2f}"
        ])

# --- OHLCV fetch ---
@retry
def fetch_ohlcv(market: str, timeframe: str, count: int) -> pd.DataFrame:
    df = pyupbit.get_ohlcv(market, interval=timeframe, count=count)
    if df is None or df.empty:
        raise RuntimeError("Failed to fetch OHLCV from Upbit.")
    df = df.copy()
    df.index = pd.to_datetime(df.index).tz_localize(None)
    return df

def latest_candle_ts(df: pd.DataFrame) -> int:
    return int(pd.Timestamp(df.index[-1]).value // 10**6)

def compute_signal_df(df: pd.DataFrame, params: dict) -> pd.DataFrame:
    df = df.copy()
    df["EMA_long_filter"] = calculate_ema(df, params["ema_long_span"])
    df["ATR"] = calculate_atr(df)
    sig = generate_long_signal(df, score_threshold=params["score_threshold"])
    for col in ["EMA_long_filter","ATR"]:
        if col not in sig.columns:
            sig[col] = df[col]
    return sig

def is_bull_filter_ok(row) -> bool:
    return row["close"] >= row["EMA_long_filter"]

@retry
def krw_balance(upbit) -> float:
    return float(upbit.get_balance("KRW") or 0.0)

@retry
def coin_balance(upbit, coin: str) -> float:
    return float(upbit.get_balance(coin) or 0.0)

@retry
def get_current_price_safe(market: str) -> float:
    px = pyupbit.get_current_price(market)
    if px is None:
        raise RuntimeError("current price None")
    return float(px)
@retry
def place_buy_market(upbit, market: str, krw_amount: float, dry_run=True):
    if dry_run:
        print(f"[DRY] BUY {market} KRW {krw_amount:.0f}")
        return {"uuid": "dry-buy", "price": None}
    return upbit.buy_market_order(market, krw_amount)

@retry
def place_sell_market(upbit, market: str, volume: float, dry_run=True):
    if dry_run:
        print(f"[DRY] SELL {market} VOL {volume}")
        return {"uuid": "dry-sell", "price": None}
    return upbit.sell_market_order(market, volume)

# --- Order fill ensure ---
def ensure_order_filled(upbit, uuid: str, market: str, is_buy=True):
    """Check fill state; on timeout cancel only. No automatic re-orders.
    Honors CONFIG["DRY_RUN"]. Returns True if filled (or DRY), else False.
    """
    if CONFIG.get("DRY_RUN", True):
        return True
    try:
        t0 = time.time()
        while time.time() - t0 < 15:
            od = upbit.get_order(uuid)
            if od and od.get("state") == "done":
                return True
            if od and od.get("state") == "wait":
                time.sleep(1.5)
            else:
                break
        try:
            upbit.cancel_order(uuid)
        except Exception as e:
            print(f"Cancel failed: {e}")
        notify(f"[{market}] Order {uuid} not filled in time — canceled.")
    except Exception as e:
        print(f"ensure_order_filled error: {e}")
    return False

def main():
    load_dotenv()
    access = os.getenv("UPBIT_ACCESS")
    secret = os.getenv("UPBIT_SECRET")
    if not access or not secret:
        raise RuntimeError("Please set UPBIT_ACCESS and UPBIT_SECRET in environment or .env file.")
    upbit = pyupbit.Upbit(access, secret)

    st = PositionState.load(CONFIG["STATE_FILE"])
    print(f"[{now_kst()}] Live trader started. DRY_RUN={CONFIG['DRY_RUN']}")

    while True:
        try:
            df = fetch_ohlcv(CONFIG["MARKET"], CONFIG["TIMEFRAME"], CONFIG["HISTORY_COUNT"])
            last_ts = latest_candle_ts(df)
            if st.last_candle_ts == last_ts:
                time.sleep(CONFIG["SLEEP_SEC"])
                continue

            sig = compute_signal_df(df, CONFIG)
            row = sig.iloc[-1]
            atr_val = row["ATR"]
            close_price = float(row["close"])

            if st.position == 0:
                if is_bull_filter_ok(row) and int(row.get("signal", 0)) == 1:
                    krw = krw_balance(upbit)
                    if krw >= CONFIG["MIN_KRW_BAL"]:
                        buy_krw = max(CONFIG["MIN_ORDER_KRW"], krw * CONFIG["position_size"])
                        entry_price = close_price
                        if pd.isna(atr_val) or atr_val == 0:
                            print("ATR not ready; skip entry.")
                        else:
                            sl = entry_price - CONFIG["stop_loss_atr_mult"] * atr_val
                            tp = entry_price + CONFIG["take_profit_atr_mult"] * atr_val
                            if buy_krw >= CONFIG["MIN_ORDER_KRW"]:
                                order = place_buy_market(upbit, CONFIG["MARKET"], buy_krw, CONFIG["DRY_RUN"])
                                uuid = order.get("uuid")
                                if uuid:
                                    ensure_order_filled(upbit, uuid, CONFIG["MARKET"], True)
                                st.position = 1
                                st.entry_price = entry_price
                                st.entry_time = df.index[-1].isoformat()
                                st.entry_index_ts = last_ts
                                st.stop_loss = sl
                                st.take_profit = tp
                                st.bars_held = 0
                                qty = coin_balance(upbit, CONFIG["COIN"])
                                log_trade_csv(CONFIG["MARKET"], "BUY", entry_price, qty)
                                notify(f"[{CONFIG['MARKET']}] ENTER LONG @ {entry_price:.2f}, SL={sl:.2f}, TP={tp:.2f}")
            else:
                st.bars_held += 1
                try:
                    cur_price = get_current_price_safe(CONFIG["MARKET"])
                except Exception:
                    cur_price = close_price
                exit_reason = None
                if not is_bull_filter_ok(row):
                    exit_reason = "EMA filter"
                elif st.stop_loss and cur_price <= st.stop_loss:
                    exit_reason = "STOP"
                elif st.take_profit and cur_price >= st.take_profit:
                    exit_reason = "TAKE"
                elif st.bars_held >= CONFIG["min_hold_period"] and int(row.get("signal",0)) != 1:
                    exit_reason = "Signal off"

                if exit_reason:
                    qty = coin_balance(upbit, CONFIG["COIN"])
                    if qty > 0:
                        order = place_sell_market(upbit, CONFIG["MARKET"], qty, CONFIG["DRY_RUN"])
                        uuid = order.get("uuid")
                        if uuid:
                            ensure_order_filled(upbit, uuid, CONFIG["MARKET"], False)

                        # 손익 계산
                        fee = CONFIG["FEE"]; slip = CONFIG["SLIPPAGE"]
                        effective_entry = st.entry_price * (1 + slip) * (1 + fee)
                        effective_exit  = cur_price * (1 - slip) * (1 - fee)
                        pnl = (effective_exit / effective_entry - 1.0) * 100
                        pnl_krw = (effective_exit - effective_entry) * qty

                        # 누적 손익 업데이트
                        st.cumulative_pnl_pct = getattr(st, "cumulative_pnl_pct", 0.0) + pnl
                        st.cumulative_pnl_krw = getattr(st, "cumulative_pnl_krw", 0.0) + pnl_krw

                        # 현재 추정 잔고
                        balance = krw_balance(upbit) + coin_balance(upbit, CONFIG["COIN"]) * cur_price
                        st.last_balance = balance

                        # 로그 기록 & 알림
                        log_trade_csv(CONFIG["MARKET"], "SELL", cur_price, qty,
                                    pnl, st.cumulative_pnl_pct, st.cumulative_pnl_krw, balance)
                        notify(f"[{CONFIG['MARKET']}] EXIT {exit_reason} @ {cur_price:.2f} "
                            f"| PnL={pnl:.2f}% | Cum={st.cumulative_pnl_pct:.2f}% | Bal={balance:.0f} KRW")
                    preserved = {
                        "cumulative_pnl_pct": st.cumulative_pnl_pct,
                        "cumulative_pnl_krw": st.cumulative_pnl_krw,
                        "last_balance": st.last_balance,
                        "last_candle_ts": st.last_candle_ts,
                    }
                    st = PositionState()
                    st.cumulative_pnl_pct = preserved["cumulative_pnl_pct"]
                    st.cumulative_pnl_krw = preserved["cumulative_pnl_krw"]
                    st.last_balance = preserved["last_balance"]
                    st.last_candle_ts = preserved["last_candle_ts"]

            st.last_candle_ts = last_ts
            st.save(CONFIG["STATE_FILE"])
            time.sleep(CONFIG["SLEEP_SEC"])

        except KeyboardInterrupt:
            print("Interrupted by user. Exiting.")
            break
        except Exception as e:
            print(f"[{now_kst()}] ERROR: {e}")
            traceback.print_exc()
            notify(f"[{CONFIG['MARKET']}] ERROR: {e}")
            time.sleep(3)

if __name__ == "__main__":
    main()
