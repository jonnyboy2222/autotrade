# wf_to_params.py
# 목적: 슬라이딩 워크-포워드(Train 24m, Val 6m, Step 3m)로 그리드서치 수행
#  - 각 창에서 Train Sharpe 최대 파라미터 선별 → 같은 파라미터로 Val 성과 기록
#  - 창들의 best params를 숫자=중위수(정수형은 반올림), 불리언=최빈값으로 집계
#  - coin_params.json 저장
#  - 최종 테스트(OOS)는 back_tester.py에서 수행

import os
import json
import itertools
import warnings
from collections import Counter
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

# back_tester의 엔진 재사용(전략 동일성 보장)
from back_tester import (
    load_upbit_candle_csv, slice_by_date, backtest_long_with_sl_tp
)

# ============== 사용자 설정(파일 내부 변수) ==============
CSV_DIR      = "/home/john/dev_ws/crypto/back_test/data"
INTERVAL_TAG = "4h_full"                    # 파일명 규칙
MARKETS      = ["KRW-BTC", "KRW-ETH", "KRW-XRP"]

# WF 창 설정
TRAIN_MONTHS = 24
VAL_MONTHS   = 6
STEP_MONTHS  = 3

# 최적화 전체 기간(룩어헤드 방지 컷오프)
WF_START = "2019-01-01"
WF_END   = "2025-09-30"

OUT_PARAMS_PATH = "./coin_params.json"

# Grid(실전 파라미터 키 그대로)
GRID = {
    'score_threshold':        [3, 4, 5, 6],
    'min_hold_period':        [1, 2, 3, 4],
    'position_size':          [0.2, 0.3, 0.4],          # Sharpe엔 영향 제한적이지만 포함
    'stop_loss_atr_mult':     [1.5, 2.0, 2.5],
    'take_profit_atr_mult':   [3.0, 4.0, 5.0],
    'fee':                    [0.0005],                 # 고정
    'slippage':               [0.0, 0.0002],
    'ema_long_span':          [40, 50, 60, 80],
    'use_next_bar_fill':      [False, True],            # 체결 방식
}
# =========================================================


def _csv_path_for(market: str) -> str:
    return os.path.join(CSV_DIR, f"{market}_{INTERVAL_TAG}.csv")

def _month_add(ts: pd.Timestamp, months: int) -> pd.Timestamp:
    y = ts.year + (ts.month - 1 + months)//12
    m = (ts.month - 1 + months)%12 + 1
    # 말일 보정
    dmax = [31, 29 if (y%4==0 and (y%100!=0 or y%400==0)) else 28, 31,30,31,30,31,31,30,31,30,31][m-1]
    d = min(ts.day, dmax)
    return pd.Timestamp(y, m, d, ts.hour, ts.minute, ts.second)

def _gen_windows(start: str, end: str, train_m: int, val_m: int, step_m: int) -> List[Tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp, pd.Timestamp]]:
    s = pd.Timestamp(start); e = pd.Timestamp(end)
    out = []
    tr_s = s
    while True:
        tr_e = _month_add(tr_s, train_m) - pd.Timedelta(seconds=1)
        va_s = _month_add(tr_s, train_m)
        va_e = _month_add(va_s, val_m) - pd.Timedelta(seconds=1)
        if va_e > e: break
        out.append((tr_s, tr_e, va_s, va_e))
        tr_s = _month_add(tr_s, step_m)
    return out

def _cartesian(grid: Dict) -> List[Dict]:
    keys = list(grid.keys())
    vals = [grid[k] for k in keys]
    combos = []
    for tup in itertools.product(*vals):
        combos.append({k:v for k,v in zip(keys, tup)})
    return combos

def _aggregate_params(best_list: List[Dict]) -> Dict:
    if not best_list: return {}
    keys = best_list[0].keys()
    out = {}
    for k in keys:
        vs = [d[k] for d in best_list]
        # 불리언은 최빈, 수치는 중위수(정수형 반올림)
        if isinstance(vs[0], bool):
            cnt = Counter(vs)
            out[k] = cnt.most_common(1)[0][0]
        elif isinstance(vs[0], (int, float, np.floating)):
            med = float(np.median(vs))
            if k in ['min_hold_period', 'ema_long_span', 'score_threshold']:
                out[k] = int(round(med))
            else:
                out[k] = med
        else:
            cnt = Counter(vs)
            out[k] = cnt.most_common(1)[0][0]
    return out

def _refined_grid_search(df_train: pd.DataFrame, df_val: pd.DataFrame, grid: Dict):
    combos = _cartesian(grid)
    best_p, best_sr = None, -1e9
    for p in combos:
        tr = backtest_long_with_sl_tp(df_train, p)
        sr = tr['risk_metrics']['Sharpe Ratio']
        if sr > best_sr:
            best_sr = sr
            best_p = p
    # 검증 성과(로그용)
    va = backtest_long_with_sl_tp(df_val, best_p)
    return best_p, va['risk_metrics']

def run_wf_optimization():
    out_params = {}
    for market in MARKETS:
        csv_path = _csv_path_for(market)
        if not os.path.exists(csv_path):
            warnings.warn(f"{csv_path} 없음 — {market} 건너뜀.")
            continue

        df = load_upbit_candle_csv(csv_path)
        df = slice_by_date(df, WF_START, WF_END)
        if df.empty:
            warnings.warn(f"{market}: WF 범위 데이터 없음 — 건너뜀.")
            continue

        wins = _gen_windows(WF_START, WF_END, TRAIN_MONTHS, VAL_MONTHS, STEP_MONTHS)
        if not wins:
            warnings.warn(f"{market}: 창 생성 실패(기간 짧음) — 건너뜀.")
            continue

        per_win_best, logs = [], []
        for (tr_s, tr_e, va_s, va_e) in wins:
            df_tr = slice_by_date(df, str(tr_s), str(tr_e))
            df_va = slice_by_date(df, str(va_s), str(va_e))
            if df_tr.empty or df_va.empty: 
                continue
            bp, vrisk = _refined_grid_search(df_tr, df_va, GRID)
            per_win_best.append(bp)
            logs.append({
                "train": [str(tr_s), str(tr_e)],
                "val":   [str(va_s), str(va_e)],
                "best_params": bp,
                "val_risk": vrisk
            })

        if not per_win_best:
            warnings.warn(f"{market}: 최적화 결과 없음 — 건너뜀.")
            continue

        agg = _aggregate_params(per_win_best)
        out_params[market] = agg

        # 창별 로그(optional)
        mdir = f"./wf_logs/{market.replace('-','_')}"
        os.makedirs(mdir, exist_ok=True)
        with open(os.path.join(mdir, "val_windows.json"), "w", encoding="utf-8") as f:
            json.dump(logs, f, ensure_ascii=False, indent=2)

    if not out_params:
        raise RuntimeError("최적화 결과가 비었습니다. GRID/기간/데이터를 확인하세요.")

    with open(OUT_PARAMS_PATH, "w", encoding="utf-8") as f:
        json.dump(out_params, f, ensure_ascii=False, indent=2)

    print(f"[완료] {OUT_PARAMS_PATH} 저장")
    return out_params


if __name__ == "__main__":
    run_wf_optimization()
