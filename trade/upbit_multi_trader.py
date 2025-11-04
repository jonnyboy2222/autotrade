#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Upbit Multi-Coin Live Trader — SAFE Edition (with per-coin params)
- 단일 버전과 로직 동일, 멀티코인 병렬 실행만 추가
- 주요 안전 개선 사항:
  1) ensure_order_filled: 재주문 제거 (미체결 시 취소 + 알림만)
  2) DRY_RUN 분기 명확화 (모의체결)
  3) 수수료(FEE)/슬리피지(SLIPPAGE) 반영한 PnL 계산
  4) 청산 후 상태 리셋 시 누적 손익·잔고 보존
  5) 가격·주문 조회에 @retry 적용, 텔레그램 timeout
  6) 코인별 state/log 파일 분리 (혼선 방지)
  7) 4시간봉 기준 폴링 최적화
  8) 코인별 전략 파라미터 적용 (백테스트/그리드서치 결과 반영)

NOTICE: 실계좌 전 소액으로 검증하세요. 업비트 API Rate Limit 유의.
"""

import os
import time
import json
import csv
import functools
import traceback
from dataclasses import dataclass, asdict
from typing import Optional, List
from datetime import datetime

import pytz
import pandas as pd
import numpy as np
import pyupbit
import requests
from dotenv import load_dotenv

# 사용자 전략 함수 (단일 버전과 동일 경로를 가정)
from back_tester import generate_long_signal, calculate_atr, calculate_ema

# ===================== CONFIG =====================
CONFIG = {
    "BASE_CCY": "KRW",
    "MARKETS": ["KRW-BTC", "KRW-ETH", "KRW-XRP"],
    "TIMEFRAME": "minute240",
    "HISTORY_COUNT": 400,
    "DRY_RUN": True,
    "FEE": 0.0005,
    "SLIPPAGE": 0.0000,
    "SLEEP_SEC": 5,
    "score_threshold": 5,
    "min_hold_period": 4,
    "position_size": 0.4,
    "stop_loss_atr_mult": 2.0,
    "take_profit_atr_mult": 4.0,
    "ema_long_span": 50,
    "MIN_KRW_BAL": 20000,
    "MIN_ORDER_KRW": 5000,
    "MAX_RETRY": 3,
    "START_STAGGER_SEC": 2,
}

# 코인별 파라미터 JSON 경로
COIN_PARAM_FILE = "/home/john/dev_ws/crypto/trade/coin_params.json"

STATE_DIR = "multi_states"
LOG_DIR = "logs"
os.makedirs(STATE_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

# ===================== LOAD COIN CONFIGS =====================
def load_coin_configs(path: str):
    if not os.path.exists(path):
        print(f"No {path} found. Using default CONFIG for all markets.")
        return {}
    with open(path, "r") as f:
        try:
            data = json.load(f)
            if not isinstance(data, dict):
                raise ValueError("coin_params.json must contain a dict")
            return data
        except Exception as e:
            print(f"Failed to parse {path}: {e}")
            return {}

COIN_CONFIGS = load_coin_configs(COIN_PARAM_FILE)

# ===================== UTILITIES =====================
TZ = pytz.timezone("Asia/Seoul")

def now_kst() -> str:
    return datetime.now(TZ).isoformat(timespec="seconds")

# Retry decorator

def retry(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        delay = 1
        for i in range(CONFIG["MAX_RETRY"]):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                print(f"[{now_kst()}] Retry {i+1}/{CONFIG['MAX_RETRY']} failed in {func.__name__}: {e}")
                time.sleep(delay)
                delay = min(delay * 2, 8)
        raise RuntimeError(f"All retries failed for {func.__name__}")
    return wrapper

# Telegram notify (선택)

def notify(msg: str):
    token = os.getenv("TELEGRAM_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        return
    try:
        requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            data={"chat_id": chat_id, "text": msg},
            timeout=5,
        )
    except Exception as e:
        print(f"Telegram notify failed: {e}")

# CSV logger — 단일 버전과 동일한 컬럼 유지 권장

def log_trade_csv(market: str, action: str, price: float, qty: float,
                  pnl_pct: Optional[float]=None, cum_pct: Optional[float]=None,
                  cum_krw: Optional[float]=None, balance: Optional[float]=None,
                  extra: Optional[dict]=None):
    path = os.path.join(LOG_DIR, f"trades_{market.replace('-', '_')}.csv")
    is_new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if is_new:
            w.writerow(["ts", "action", "price", "qty", "pnl_%", "cum_%", "cum_krw", "balance", "extra"])
        w.writerow([now_kst(), action, price, qty, pnl_pct, cum_pct, cum_krw, balance, json.dumps(extra or {}, ensure_ascii=False)])

# ===================== UPBIT WRAPPERS =====================
@retry
def fetch_ohlcv(market: str, timeframe: str, count: int) -> pd.DataFrame:
    df = pyupbit.get_ohlcv(market, interval=timeframe, count=count)
    if df is None or df.empty:
        raise RuntimeError("Failed to fetch OHLCV.")
    df = df.copy()
    df.index = pd.to_datetime(df.index).tz_localize(None)
    return df

@retry
def get_current_price_safe(market: str) -> float:
    px = pyupbit.get_current_price(market)
    if px is None:
        raise RuntimeError("current price None")
    return float(px)

@retry
def get_order_safe(upbit, uuid: str):
    return upbit.get_order(uuid)

@retry
def cancel_order_safe(upbit, uuid: str):
    return upbit.cancel_order(uuid)

@retry
def krw_balance(upbit):
    if CONFIG["DRY_RUN"]:
        # DRY_RUN 모드에서는 가상의 원화 잔고를 리턴 (예: 100만 원)
        return 1_000_000.0
    try:
        return float(upbit.get_balance("KRW"))
    except Exception as e:
        print(f"[{now_kst()}] krw_balance error: {e}")
        return 0.0

@retry
def coin_balance(upbit, coin: str):
    if CONFIG["DRY_RUN"]:
        # DRY_RUN 모드에서는 항상 보유량 0으로 가정
        return 0.0
    try:
        return float(upbit.get_balance(coin))
    except Exception as e:
        print(f"[{now_kst()}] coin_balance error: {e}")
        return 0.0

@retry
def place_buy_market(upbit, market: str, krw_amount: float, dry_run=True):
    if dry_run:
        print(f"[DRY] BUY {market} KRW {krw_amount:.0f}")
        return {"uuid": "dry-buy", "trades": [], "price": None}
    try:
        return upbit.buy_market_order(market, krw_amount)
    except Exception as e:
        print(f"[{now_kst()}] buy_market error: {e}")
        return None

@retry
def place_sell_market(upbit, market: str, volume: float, dry_run=True):
    if dry_run:
        print(f"[DRY] SELL {market} VOL {volume}")
        return {"uuid": "dry-sell", "trades": [], "price": None}
    try:
        return upbit.sell_market_order(market, volume)
    except Exception as e:
        print(f"[{now_kst()}] sell_market error: {e}")
        return None

# ===================== CORE LOGIC =====================
TIMEFRAME_SECONDS = {
    "minute1": 60, "minute3": 180, "minute5": 300, "minute10": 600,
    "minute15": 900, "minute30": 1800, "minute60": 3600, "minute240": 14400,
    "day": 86400
}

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
    cumulative_pnl_pct: float = 0.0
    cumulative_pnl_krw: float = 0.0
    last_balance: float = 0.0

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

# 안전한 체결 확인: 재주문 없음

def ensure_order_filled(upbit, uuid: str, market: str, is_buy=True, dry_run=True, timeout_sec: int = 15) -> bool:
    if dry_run:
        return True
    t0 = time.time()
    try:
        while time.time() - t0 < timeout_sec:
            od = get_order_safe(upbit, uuid)
            if od and od.get("state") == "done":
                return True
            if od and od.get("state") == "wait":
                time.sleep(1.5)
            else:
                break
        try:
            cancel_order_safe(upbit, uuid)
        except Exception as e:
            print(f"Cancel failed: {e}")
        notify(f"[{market}] Order {uuid} not filled in time — canceled.")
    except Exception as e:
        print(f"ensure_order_filled error: {e}")
    return False

# 지표/신호 계산

def compute_signal_df(df: pd.DataFrame, params: dict) -> pd.DataFrame:
    df = df.copy()
    df["EMA_long_filter"] = calculate_ema(df, params["ema_long_span"])
    df["ATR"] = calculate_atr(df)
    sig = generate_long_signal(df, score_threshold=params["score_threshold"])
    for col in ["EMA_long_filter", "ATR"]:
        if col not in sig.columns:
            sig[col] = df[col]
    return sig

def is_bull_filter_ok(row) -> bool:
    return float(row["close"]) >= float(row["EMA_long_filter"]) if not pd.isna(row["EMA_long_filter"]) else False

# 마켓에서 코인 심볼 추출

def coin_from_market(market: str) -> str:
    return market.split("-")[1]

# ===================== WORKER =====================
def worker(market: str):
    load_dotenv()
    access = os.getenv("UPBIT_ACCESS")
    secret = os.getenv("UPBIT_SECRET")
    if not access or not secret:
        raise RuntimeError("Please set UPBIT_ACCESS and UPBIT_SECRET in .env or environment.")
    upbit = pyupbit.Upbit(access, secret)

    # 코인별 파라미터 적용 (외부 JSON)
    params = CONFIG.copy()
    if market in COIN_CONFIGS:
        params.update(COIN_CONFIGS[market])

    state_path = os.path.join(STATE_DIR, f"state_{market.replace('-', '_')}.json")
    st = PositionState.load(state_path)

    print(f"[{now_kst()}] Worker started for {market}. DRY_RUN={CONFIG['DRY_RUN']} | Params={{{', '.join(f'{k}={v}' for k,v in params.items() if k in ['ema_long_span','score_threshold','stop_loss_atr_mult','take_profit_atr_mult'])}}}")

    tf_sec = TIMEFRAME_SECONDS.get(CONFIG["TIMEFRAME"], CONFIG["SLEEP_SEC"])

    while True:
        try:
            df = fetch_ohlcv(market, CONFIG["TIMEFRAME"], CONFIG["HISTORY_COUNT"])
            last_idx = df.index[-1]
            last_ts = int(pd.Timestamp(last_idx).value // 10**6)
            now_sec = int(time.time())
            next_candle_eta = int(last_idx.timestamp() + tf_sec - now_sec)

            if st.last_candle_ts == last_ts:
                sleep_for = CONFIG["SLEEP_SEC"] if next_candle_eta < 60 else min(max(next_candle_eta//4, 30), 120)
                time.sleep(sleep_for)
                continue

            sig = compute_signal_df(df, params)

            # --- 닫힌 봉/진행 봉 분리 ---
            if len(sig) < 2:
                time.sleep(CONFIG["SLEEP_SEC"])
                continue

            # use_next_bar_fill 플래그(코인별 파라미터에서 우선)
            use_next_fill = bool(params.get("use_next_bar_fill", False))

            # 신호 판정은 "닫힌 봉" 기준(= prev_row)
            prev_row = sig.iloc[-2]
            curr_row = sig.iloc[-1]  # 다음 봉(진입 체결가로 사용)
            prev_close = float(prev_row["close"]) if not pd.isna(prev_row["close"]) else None
            prev_atr   = float(prev_row["ATR"]) if not pd.isna(prev_row["ATR"]) else None
            bull_ok    = is_bull_filter_ok(prev_row)
            prev_sig   = int(prev_row.get("signal", 0))
            coin       = coin_from_market(market)

            # 코인별 파라미터 우선 적용(없으면 CONFIG fallback)
            pos_size = float(params.get("position_size", CONFIG["position_size"]))
            sl_mult  = float(params.get("stop_loss_atr_mult", CONFIG["stop_loss_atr_mult"]))
            tp_mult  = float(params.get("take_profit_atr_mult", CONFIG["take_profit_atr_mult"]))
            min_hold = int(params.get("min_hold_period", CONFIG["min_hold_period"]))
            fee      = float(params.get("fee", CONFIG["FEE"]))
            slip     = float(params.get("slippage", CONFIG["SLIPPAGE"]))

            # ===== 진입 로직 =====
            if st.position == 0:
                if bull_ok and prev_sig == 1 and prev_atr and prev_atr > 0:
                    krw = krw_balance(upbit)
                    if krw is None:
                        time.sleep(CONFIG["SLEEP_SEC"])
                        continue
                    if krw >= CONFIG["MIN_KRW_BAL"]:
                        buy_krw = max(CONFIG["MIN_ORDER_KRW"], krw * pos_size)

                        # 체결가: use_next_bar_fill=True면 다음 봉 시가, 아니면 현재가
                        if use_next_fill and not pd.isna(curr_row.get("open")):
                            entry = float(curr_row.get("open"))
                        else:
                            entry = get_current_price_safe(market)

                        sl = entry - sl_mult * prev_atr
                        tp = entry + tp_mult * prev_atr

                        order = place_buy_market(upbit, market, buy_krw, CONFIG["DRY_RUN"])
                        uuid  = order.get("uuid")
                        ok    = ensure_order_filled(upbit, uuid, market, True, CONFIG["DRY_RUN"]) if uuid else True

                        # 체결 수량
                        filled_qty = None
                        if order.get("trades"):
                            try:
                                filled_qty = sum(float(t.get("volume", 0)) for t in order.get("trades", []))
                            except Exception:
                                filled_qty = None
                        if filled_qty is None:
                            filled_qty = coin_balance(upbit, coin) if not CONFIG["DRY_RUN"] else 0.0

                        if ok:
                            st.position = 1
                            st.entry_price = entry
                            st.entry_time = now_kst()
                            st.entry_index_ts = last_ts
                            st.stop_loss = sl
                            st.take_profit = tp
                            st.bars_held = 0
                            log_trade_csv(market, "BUY", entry, filled_qty, extra={"uuid": uuid, "krw_used": buy_krw})
                            notify(f"[{market}] ENTER LONG @ {entry:.2f}, SL={sl:.2f}, TP={tp:.2f}")

            # ===== 청산 로직 =====
            else:
                st.bars_held += 1
                try:
                    cur = get_current_price_safe(market)
                except Exception:
                    cur = float(curr_row["close"]) if not pd.isna(curr_row["close"]) else None

                reason = None
                # EMA 필터/신호는 '닫힌 봉(prev_row)' 기준
                if not bull_ok:
                    reason = "EMA filter"
                elif st.stop_loss and cur and cur <= st.stop_loss:
                    reason = "STOP"
                elif st.take_profit and cur and cur >= st.take_profit:
                    reason = "TAKE"
                elif st.bars_held >= min_hold and int(prev_row.get("signal", 0)) != 1:
                    reason = "Signal off"

                if reason and cur:
                    qty = coin_balance(upbit, coin) if not CONFIG["DRY_RUN"] else 0.0
                    if qty > 0 or CONFIG["DRY_RUN"]:
                        order = place_sell_market(upbit, market, qty, CONFIG["DRY_RUN"])
                        uuid  = order.get("uuid")
                        ok    = ensure_order_filled(upbit, uuid, market, False, CONFIG["DRY_RUN"]) if uuid else True

                        filled_qty = None
                        if order.get("trades"):
                            try:
                                filled_qty = sum(float(t.get("volume", 0)) for t in order.get("trades", []))
                            except Exception:
                                filled_qty = None
                        if filled_qty is None:
                            filled_qty = qty

                        # 수수료·슬리피지(편도 수수료 가정) 반영
                        effective_entry = st.entry_price * (1 + slip) * (1 + fee)
                        effective_exit  = cur            * (1 - slip) * (1 - fee)
                        pnl_pct = (effective_exit / effective_entry - 1.0) * 100.0
                        pnl_krw = (effective_exit - effective_entry) * (filled_qty or 0.0)

                        balance = krw_balance(upbit) if not CONFIG["DRY_RUN"] else st.last_balance
                        st.cumulative_pnl_pct += pnl_pct
                        st.cumulative_pnl_krw += pnl_krw
                        st.last_balance = balance if balance is not None else st.last_balance

                        log_trade_csv(market, "SELL", cur, filled_qty, pnl_pct, pnl_krw, st.last_balance, extra={"uuid": uuid, "reason": reason})
                        notify(f"[{market}] EXIT {reason} @ {cur:.2f} | PnL={pnl_pct:.2f}% ({pnl_krw:.0f} KRW) | Cum={st.cumulative_pnl_pct:.2f}% | Bal={st.last_balance:.0f} KRW")

                        # 포지션 리셋
                        st.position = 0
                        st.entry_price = st.stop_loss = st.take_profit = None
                        st.bars_held = 0


            st.last_candle_ts = last_ts
            st.save(state_path)

            if next_candle_eta > 300:
                time.sleep(min(max(next_candle_eta//6, 30), 180))
            else:
                time.sleep(CONFIG["SLEEP_SEC"])

        except KeyboardInterrupt:
            print(f"[{now_kst()}] Interrupted {market}")
            break
        except Exception as e:
            print(f"[{now_kst()}] ERROR @ {market}: {e}")
            traceback.print_exc()
            notify(f"[{market}] ERROR: {e}")
            time.sleep(3)

# ===================== MAIN =====================

def main():
    load_dotenv()
    markets: List[str] = CONFIG["MARKETS"]
    print(f"[{now_kst()}] Multi trader started. DRY_RUN={CONFIG['DRY_RUN']} | Markets={markets}")

    from multiprocessing import Process
    procs = []
    for i, m in enumerate(markets):
        p = Process(target=worker, args=(m,), daemon=False)
        p.start()
        procs.append(p)
        time.sleep(CONFIG["START_STAGGER_SEC"])

    for p in procs:
        p.join()

if __name__ == "__main__":
    main()
