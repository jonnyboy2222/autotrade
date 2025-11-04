import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import itertools
import os
import mplfinance as mpf
from fpdf import FPDF
import seaborn as sns
import tempfile
from contextlib import ExitStack
from fpdf.enums import XPos, YPos
from joblib import Parallel, delayed
from contextlib import contextmanager
import joblib

# --- 지표 계산 함수들 ---

def calculate_ema(df, span):
    return df['close'].ewm(span=span, adjust=False).mean()

def calculate_macd(df, fast=12, slow=26, signal=9):
    ema_fast = calculate_ema(df, fast)
    ema_slow = calculate_ema(df, slow)
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    hist = macd_line - signal_line
    return macd_line, signal_line, hist

def calculate_adx(df, n=14):
    high, low, close = df['high'], df['low'], df['close']
    up = high.diff(); down = -low.diff()
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)
    tr = pd.concat([(high-low), (high-close.shift()).abs(), (low-close.shift()).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1/n, adjust=False).mean()
    plus_di = 100 * pd.Series(plus_dm, index=df.index).ewm(alpha=1/n, adjust=False).mean() / atr
    minus_di = 100 * pd.Series(minus_dm, index=df.index).ewm(alpha=1/n, adjust=False).mean() / atr
    dx = (100 * (abs(plus_di - minus_di) / (plus_di + minus_di))).replace([np.inf, -np.inf], np.nan)
    adx = dx.ewm(alpha=1/n, adjust=False).mean()
    return adx.fillna(0)

def calculate_atr(df, n=14):
    high, low, close = df['high'], df['low'], df['close']
    tr = pd.concat([(high-low), (high-close.shift()).abs(), (low-close.shift()).abs()], axis=1).max(axis=1)
    # Wilder 방식
    atr = tr.ewm(alpha=1/n, adjust=False).mean()
    return atr  # bfill/ffill 지양 (엔트리 전에는 NaN이면 진입 유보)

def calculate_rsi(df, n=14):
    delta = df['close'].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    # Wilder smoothing
    avg_gain = gain.ewm(alpha=1/n, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/n, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi.fillna(50)

def adaptive_rsi_thresholds(rsi_series, window=50):
    rsi_std = rsi_series.rolling(window).std()
    overbought = 70 + 0.5 * rsi_std
    oversold = 30 - 0.5 * rsi_std
    return overbought.fillna(70), oversold.fillna(30)

def calculate_bollinger_mid(df, window=20):
    return df['close'].rolling(window).mean()

def calculate_volume_spike(df, window=20, multiplier=1.5):
    vol_mean = df['volume'].rolling(window).mean()
    return df['volume'] > vol_mean * multiplier

# --- 리스크 지표 계산 함수 ---
def calculate_risk_metrics(equity_curve, trades, trade_log, start_date, end_date, price_df):
    equity_curve = np.array(equity_curve)
    peak = np.maximum.accumulate(equity_curve)
    dd = (equity_curve - peak) / peak

    # per-bar 단순수익률
    returns = np.diff(equity_curve) / equity_curve[:-1]
    total_return = float(equity_curve[-1] - 1)

    # 연환산 계수: 인덱스 기간 기반으로 바 수 추정
    span_years = (end_date - start_date).total_seconds() / (365.25*24*3600)
    bars_per_year = (len(returns) / span_years) if span_years > 0 else 0
    ann_factor = np.sqrt(bars_per_year) if bars_per_year > 0 else np.nan

    # CAGR
    cagr = (equity_curve[-1] / equity_curve[0])**(1/span_years) - 1 if span_years > 0 else np.nan

    # Sharpe / Sortino / Calmar
    ret_std = np.std(returns)
    downside = returns[returns < 0]
    sharpe = (np.mean(returns) / ret_std * ann_factor) if ret_std > 0 and not np.isnan(ann_factor) else 0.0
    sortino = (np.mean(returns) / np.std(downside) * ann_factor) if len(downside) and np.std(downside) > 0 and not np.isnan(ann_factor) else 0.0
    calmar = (total_return / abs(dd.min())) if dd.min() != 0 else np.nan

    # 승패/수익성
    avg_win = np.mean([t for t in trades if t > 0]) if any(t > 0 for t in trades) else 0.0
    avg_loss = abs(np.mean([t for t in trades if t < 0])) if any(t < 0 for t in trades) else 0.0
    profit_factor = (sum(t for t in trades if t > 0) / abs(sum(t for t in trades if t < 0))) if any(t < 0 for t in trades) else np.nan
    win_rate = (np.sum(np.array(trades) > 0) / len(trades)) if len(trades) else 0.0

    # 연속 승패
    max_consec_wins = max_consec_losses = cur_wins = cur_losses = 0
    for t in trades:
        if t > 0: cur_wins, cur_losses = cur_wins+1, 0
        elif t < 0: cur_losses, cur_wins = cur_losses+1, 0
        else: cur_wins = cur_losses = 0
        max_consec_wins = max(max_consec_wins, cur_wins)
        max_consec_losses = max(max_consec_losses, cur_losses)

    # MFE / MAE (가격 데이터에서 직접 산출)
    mfe_list, mae_list = [], []
    if not trade_log.empty:
        for _, tr in trade_log.iterrows():
            entry_time, exit_time = tr["Entry Time"], tr["Exit Time"]
            entry_price = tr["Entry Price"]
            if entry_time in price_df.index and exit_time in price_df.index:
                seg = price_df.loc[entry_time:exit_time]["close"]
                if len(seg):
                    mfe_list.append((seg.max() - entry_price) / entry_price)
                    mae_list.append((seg.min() - entry_price) / entry_price)

    return {
        "Total Return": total_return,
        "CAGR": cagr,
        "Sharpe Ratio": float(sharpe),
        "Sortino Ratio": float(sortino),
        "Calmar Ratio": float(calmar),
        "Max Drawdown": float(dd.min()),
        "Avg Win": float(avg_win),
        "Avg Loss": float(avg_loss),
        "Profit Factor": float(profit_factor) if not np.isnan(profit_factor) else np.nan,
        "Win Rate": float(win_rate),
        "Max Consecutive Wins": int(max_consec_wins),
        "Max Consecutive Losses": int(max_consec_losses),
        "Avg MFE": float(np.mean(mfe_list)) if mfe_list else np.nan,
        "Avg MAE": float(np.mean(mae_list)) if mae_list else np.nan
    }


# 보조 유틸
def ema_slope(series, span=26, lookback=3):
    ema = series.ewm(span=span, adjust=False).mean()
    return ema.diff(lookback) / lookback  # 단순 기울기 근사

def rolling_atr_quantile(atr_series, window=200, q=0.2):
    return atr_series.rolling(window).quantile(q)

def calculate_atr_short(df, n=7):
    high, low, close = df['high'], df['low'], df['close']
    tr = pd.concat([(high-low), (high-close.shift()).abs(), (low-close.shift()).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1/n, adjust=False).mean()

def true_range_series(df):
    high, low, close = df['high'], df['low'], df['close']
    return pd.concat([(high-low), (high-close.shift()).abs(), (low-close.shift()).abs()], axis=1).max(axis=1)




# --- 신호 생성 함수 ---

def generate_long_signal(df, score_threshold=4, 
                         adx_gate=25, 
                         ema_slope_span=26, ema_slope_min=0.0,  # 게이트1: 추세 기울기
                         atr_gate_window=200, atr_gate_q=0.2      # 게이트2: 변동성 분위수
                         ):
    df = df.copy()
    
    # 지표 계산
    df['EMA_short'] = calculate_ema(df, 12)
    df['EMA_long'] = calculate_ema(df, 26)
    df['MACD'], df['MACD_signal'], _ = calculate_macd(df)
    df['ADX'] = calculate_adx(df)
    df['ATR'] = calculate_atr(df)
    df['RSI'] = calculate_rsi(df)
    df['BB_mid'] = calculate_bollinger_mid(df)
    df['Volume_Spike'] = calculate_volume_spike(df)
    df['RSI_overbought'], _ = adaptive_rsi_thresholds(df['RSI'])

    # 레인지/저변동 게이트
    df['EMA_slope'] = ema_slope(df['close'], span=ema_slope_span, lookback=3)
    df['ATR_q'] = rolling_atr_quantile(df['ATR'], window=atr_gate_window, q=atr_gate_q)
    df['gate_ok'] = (
        (df['ADX'] >= adx_gate) &
        (df['EMA_slope'] >= ema_slope_min) &
        (df['ATR'] >= df['ATR_q'])
    )

    # 점수 초기화
    df['score'] = 0

    # EMA 조건: 단기 EMA > 장기 EMA
    df.loc[df['EMA_short'] > df['EMA_long'], 'score'] += 1
    
    # MACD 조건: MACD > signal
    df.loc[df['MACD'] > df['MACD_signal'], 'score'] += 1
    
    # ADX 조건: ADX > 25
    df.loc[df['ADX'] > 25, 'score'] += 1
    
    # RSI 조건: RSI < adaptive 과매수 임계
    df.loc[df['RSI'] < df['RSI_overbought'], 'score'] += 1
    
    # 가격 > 볼린저 중간선
    df.loc[df['close'] > df['BB_mid'], 'score'] += 1
    
    # 거래량 급증
    df.loc[df['Volume_Spike'], 'score'] += 1
    
    # 신호 생성
    df['signal'] = ((df['score'] >= score_threshold) & (df['gate_ok'])).astype(int)
    
    return df

# --- 백테스트 함수 ---
def backtest_long_with_sl_tp(df, params):
    """
    롱 포지션 기반 백테스트 함수 (안전 완전판)
    - 진입: generate_long_signal() 조건 만족 시
    - 청산: 손절/익절 도달 or 최소 보유 기간 경과 후 신호 종료 or EMA_long 필터 하회
    - 수익률/리포트: 거래 로그(순익), 월별 수익률, 종합 리스크 지표
    """
    # --- 준비 ---
    df = df.copy()
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index)
    df.index = df.index.tz_localize(None)

    # --- 파라미터 ---
    min_hold_period = params.get('min_hold_period', 1)
    position_size   = params.get('position_size', 0.3)
    sl_mult         = params.get('stop_loss_atr_mult', 1.5)
    tp_mult         = params.get('take_profit_atr_mult', 3.0)
    fee             = params.get('fee', 0.0005)       # 왕복
    slip            = params.get('slippage', 0.0)     # 추가 불리움(%)
    use_next_fill   = params.get('use_next_bar_fill', False)

    # --- ATR/트리거/트레일링 옵션 ---
    atr_short_n     = params.get('atr_short_period', 7)
    tr_spike_k      = params.get('tr_spike_k', 2.5)  # TR이 장기 ATR의 k배 이상이면 급등 인식
    use_trailing    = params.get('use_trailing_stop', True)
    trail_mult      = params.get('trailing_atr_mult', 1.5)
    adaptive_params = params.get('use_adaptive_params', True)  # 레짐별 동적 파라미터

    # --- 상태 변수 ---
    position = 0                # 0 = flat, 1 = long
    entry_price = None
    entry_index = None
    entry_time  = None
    stop_loss = None
    take_profit = None

    trades = []                 # 각 거래의 순익(비율) * position_size
    trade_log = []              # 상세 로그
    equity = [1.0]              # 초기자본 1.0


    # 지표
    df['EMA_long_filter'] = calculate_ema(df, params['ema_long_span'])
    df['ATR'] = calculate_atr(df)
    df['ATR_S'] = calculate_atr_short(df, n=atr_short_n)  # 단기 ATR
    df['TR']    = true_range_series(df)       # TR 시계열

    # 시그널
    signal_df = generate_long_signal(df, score_threshold=params['score_threshold'])
    # (안전) 시그널 인덱스도 시계열/naive 보장
    if not isinstance(signal_df.index, pd.DatetimeIndex):
        signal_df.index = pd.to_datetime(signal_df.index)
    signal_df.index = signal_df.index.tz_localize(None)


    # --- 시뮬레이션 ---
    for i in range(len(signal_df)):
        row = signal_df.iloc[i]
        cur_time  = row.name
        cur_price = row['close']

        # 1) 약세장 필터: EMA_long 하회 시 포지션 강제 청산 & 신규 진입 금지
        if row['close'] < row['EMA_long_filter']:
            if position == 1:
                gross_ret = (cur_price - entry_price) / entry_price
                net_ret   = gross_ret - fee - slip
                trades.append(net_ret * eff_position_size)
                trade_log.append({
                    "Entry Time": entry_time,
                    "Exit Time":  cur_time,
                    "Entry Price": entry_price,
                    "Exit Price":  cur_price,
                    "PnL (%)":     net_ret * 100,
                    "Holding Period": i - entry_index,
                    "Position Size": eff_position_size
                })
                position = 0
                entry_price = entry_time = entry_index = None
                stop_loss = take_profit = None
                equity.append(equity[-1] * (1 + net_ret * eff_position_size))
            else:
                equity.append(equity[-1])
            continue  # 이 바에서는 더 이상 처리 없음

        # 2) 진입
        if position == 0 and row.get('signal', 0) == 1:
            if use_next_fill and (i + 1) < len(signal_df):
                fill_row   = signal_df.iloc[i + 1]
                fill_time  = fill_row.name
                fill_price = fill_row['open']
                atr_val_L  = fill_row['ATR']
                atr_val_S  = fill_row['ATR_S']
            else:
                fill_row   = row
                fill_time  = cur_time
                fill_price = cur_price
                atr_val_L  = row['ATR']
                atr_val_S  = row['ATR_S']

            # ATR 가드
            if pd.isna(atr_val_L) or atr_val_L == 0:
                equity.append(equity[-1]); continue

            # 레짐에 따른 적응형 파라미터(선택)
            if adaptive_params:
                # 강추세(ADX 높고 변동성 상위)일수록 임계 낮추고 포지션/TP 확대
                strong_trend = (row['ADX'] >= 30) and (row['ATR'] >= row.get('ATR_q', row['ATR']))
                if strong_trend:
                    eff_sl_mult, eff_tp_mult, eff_pos = max(1.0, sl_mult-0.2), tp_mult+0.5, min(0.5, position_size+0.1)
                else:
                    eff_sl_mult, eff_tp_mult, eff_pos = sl_mult, tp_mult, position_size
            else:
                eff_sl_mult, eff_tp_mult, eff_pos = sl_mult, tp_mult, position_size

            # 진입 확정
            position    = 1
            entry_price = fill_price
            entry_time  = fill_time
            entry_index = i if not use_next_fill else (i + 1)
            stop_loss   = entry_price - eff_sl_mult * atr_val_L      # 기본은 장기 ATR 기준
            take_profit = entry_price + eff_tp_mult * atr_val_L
            peak_price  = entry_price                                # NEW: 트레일링용
            eff_position_size = eff_pos
            equity.append(equity[-1]); continue

        # 3) 보유 중: 손절/익절/신호 종료(최소보유 충족) 체크
        if position == 1:
            holding_period = i - entry_index

            # 급등(큰 봉) 트리거 발생 시 SL/TP 즉시 리셋
            # 조건: 현재 TR이 장기 ATR의 k배 이상
            tr_now  = row['TR']
            atr_L   = row['ATR']
            atr_S   = row['ATR_S']
            if pd.notna(tr_now) and pd.notna(atr_L) and atr_L > 0 and (tr_now >= tr_spike_k * atr_L):
                # 변동성 급증에 맞춰 더 민감한 단기 ATR을 반영하여 폭 재설정
                stop_loss   = max(stop_loss, cur_price - sl_mult * atr_S)
                take_profit = cur_price + tp_mult * atr_S

            # ATR 트레일링 스탑(익절 보호 & 손실 제한)
            if use_trailing:
                peak_price = max(peak_price, cur_price)
                trail_stop = peak_price - trail_mult * atr_S  # 단기 ATR 기반 추세 추종
                stop_loss  = max(stop_loss, trail_stop)

            # 손절
            if (stop_loss is not None) and (cur_price <= stop_loss):
                gross_ret = (cur_price - entry_price) / entry_price
                net_ret   = gross_ret - fee - slip
                trades.append(net_ret * eff_position_size)
                trade_log.append({
                    "Entry Time": entry_time,
                    "Exit Time":  cur_time,
                    "Entry Price": entry_price,
                    "Exit Price":  cur_price,
                    "PnL (%)":     net_ret * 100,
                    "Holding Period": holding_period,
                    "Position Size": eff_position_size
                })
                position = 0
                entry_price = entry_time = entry_index = None
                stop_loss = take_profit = None
                equity.append(equity[-1] * (1 + net_ret * eff_position_size))
                continue

            # 익절
            if (take_profit is not None) and (cur_price >= take_profit):
                gross_ret = (cur_price - entry_price) / entry_price
                net_ret   = gross_ret - fee - slip
                trades.append(net_ret * eff_position_size)
                trade_log.append({
                    "Entry Time": entry_time,
                    "Exit Time":  cur_time,
                    "Entry Price": entry_price,
                    "Exit Price":  cur_price,
                    "PnL (%)":     net_ret * 100,
                    "Holding Period": holding_period,
                    "Position Size": eff_position_size
                })
                position = 0
                entry_price = entry_time = entry_index = None
                stop_loss = take_profit = None
                equity.append(equity[-1] * (1 + net_ret * eff_position_size))
                continue

            # 최소 보유기간 충족 이후 시그널 OFF면 청산
            if (holding_period >= min_hold_period) and (row.get('signal', 0) == 0):
                gross_ret = (cur_price - entry_price) / entry_price
                net_ret   = gross_ret - fee - slip
                trades.append(net_ret * eff_position_size)
                trade_log.append({
                    "Entry Time": entry_time,
                    "Exit Time":  cur_time,
                    "Entry Price": entry_price,
                    "Exit Price":  cur_price,
                    "PnL (%)":     net_ret * 100,
                    "Holding Period": holding_period,
                    "Position Size": eff_position_size
                })
                position = 0
                entry_price = entry_time = entry_index = None
                stop_loss = take_profit = None
                equity.append(equity[-1] * (1 + net_ret * eff_position_size))
                continue

        # 4) 기본 에쿼티 갱신(한 바에 반드시 1회 append)
        #    - 실현손익만 반영(보유 중에는 flat 유지; MTM 원하면 여기서 가격 변동 반영 옵션을 넣으세요)
        if position == 0:
            equity.append(equity[-1])
        else:
            equity.append(equity[-1])

    # --- 결과 집계 ---
    results_df = pd.DataFrame(trade_log)
    start_date = signal_df.index[0]
    end_date   = signal_df.index[-1]

    # per-bar 수익률 시리즈 (길이 정합: len(equity)=len(signal_df)+1 가정)
    equity_arr = np.asarray(equity, dtype=float)
    returns    = np.diff(equity_arr) / equity_arr[:-1]
    # index 길이 정확히 맞춤
    ret_index  = signal_df.index[:len(returns)]
    ret_series = pd.Series(returns, index=ret_index)

    # 월별 수익률 (복리)
    monthly_returns = ret_series.add(1).resample('ME').prod().sub(1)

    # 리스크 지표
    risk_metrics = calculate_risk_metrics(equity_arr, trades, results_df, start_date, end_date, df)
    
    return {
        'params': params,
        'equity_curve': equity_arr,
        'trade_log': results_df,
        'risk_metrics': risk_metrics,
        'monthly_returns': monthly_returns
    }



def max_drawdown(equity_curve):
    equity_curve = np.array(equity_curve)
    peak = np.maximum.accumulate(equity_curve)
    dd = (equity_curve - peak) / peak
    return dd.min()


# --- CSV 로드 함수 ---

def load_upbit_candle_csv(path):
    df = pd.read_csv(path)
    if 'datetime' in df.columns:
        df['datetime'] = pd.to_datetime(df['datetime'])
        df.set_index('datetime', inplace=True)
    elif 'timestamp' in df.columns:
        df['datetime'] = pd.to_datetime(df['timestamp'], unit='ms')
        df.set_index('datetime', inplace=True)
    else:
        raise ValueError("CSV에 'datetime' 또는 'timestamp' 컬럼이 필요합니다.")
    df = df.sort_index()
    return df

@contextmanager
def tqdm_joblib(tqdm_object):
    class TqdmBatchCallback(joblib.parallel.BatchCompletionCallBack):
        def __call__(self, *args, **kwargs):
            tqdm_object.update(n=self.batch_size)
            return super().__call__(*args, **kwargs)
    old_cb = joblib.parallel.BatchCompletionCallBack
    joblib.parallel.BatchCompletionCallBack = TqdmBatchCallback
    try:
        yield tqdm_object
    finally:
        joblib.parallel.BatchCompletionCallBack = old_cb
        tqdm_object.close()


# --- 정밀 그리드 서치 정의 ---
def refined_grid_search(df, base_grid, n_jobs=8):
    best_result, best_params = None, None
    all_results = []

    keys = list(base_grid.keys())
    combos = [dict(zip(keys, combo)) for combo in itertools.product(*[base_grid[k] for k in keys])]

    # tqdm은 여기서만 사용 → 전체 조합 진행률 표시
    with tqdm_joblib(tqdm(total=len(combos), desc=f"Grid Search ({len(combos)} combos)")):
        results = Parallel(n_jobs=n_jobs, batch_size="auto")(
            delayed(backtest_long_with_sl_tp)(df, params) for params in combos
        )

    for params, result in zip(combos, results):
        all_results.append(result)
        cur_sharpe = result['risk_metrics']['Sharpe Ratio']
        if best_result is None or cur_sharpe > best_result['risk_metrics']['Sharpe Ratio']:
            best_result, best_params = result, params

    print("\n=== Grid Search Complete ===")
    print("Best Params:", best_params)
    print("Best Sharpe Ratio:", best_result['risk_metrics']['Sharpe Ratio'])

    return best_params, best_result, all_results


# --- 여러 코인 순회 백테스트 실행 ---
def multi_coin_backtest(csv_files, refined_param_grid, output_dir="multi_results",
                        make_pdf=True, trade_charts_limit=5, save_best_csv=False):
    os.makedirs(output_dir, exist_ok=True)
    rows, per_symbol_best = [], {}
    for csv_path in csv_files:
        symbol = os.path.splitext(os.path.basename(csv_path))[0].replace('-', '_')
        df = load_upbit_candle_csv(csv_path)
        best_params, best_result, _ = refined_grid_search(df, refined_param_grid)

        if make_pdf:
            generate_pdf_report(symbol, best_result, df,
                                output_path=os.path.join(output_dir, f"{symbol}_report.pdf"),
                                trade_charts_limit=trade_charts_limit)
        if save_best_csv:
            best_result['trade_log'].to_csv(os.path.join(output_dir, f"{symbol}_trade_log.csv"), index=False)
            best_result['monthly_returns'].to_csv(os.path.join(output_dir, f"{symbol}_monthly_returns.csv"))

        m = best_result['risk_metrics']; num_trades = len(best_result['trade_log'])
        rows.append({"symbol": symbol, **best_params,
                     "total_return": m['Total Return'], "sharpe": m['Sharpe Ratio'],
                     "max_drawdown": m['Max Drawdown'], "win_rate": m['Win Rate'],
                     "num_trades": num_trades})
        per_symbol_best[symbol] = best_result
    return pd.DataFrame(rows), per_symbol_best



def generate_pdf_report(symbol, results, df, output_path="report.pdf", trade_charts_limit=5):
    """
    안전 확장형 PDF 리포트:
    - 기존 기능 + Rolling CAGR, 전체 진입/청산 오버레이, PnL 분포, Buy&Hold 비교
    - 인덱스·길이 불일치, NaN 방어 로직 추가
    """
    trade_log = results.get('trade_log', pd.DataFrame())
    monthly_returns = results.get('monthly_returns', pd.Series(dtype=float))
    risk_metrics = results.get('risk_metrics', {})
    equity_curve = np.array(results.get('equity_curve', []), dtype=float)

    # 데이터 방어
    if len(equity_curve) == 0 or df.empty:
        print(f"[경고] {symbol} 데이터가 비어있어 PDF 리포트를 생성하지 않습니다.")
        return

    # 인덱스 안전 처리
    df = df.copy()
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index)

    if not trade_log.empty:
        trade_log['Entry Time'] = pd.to_datetime(trade_log['Entry Time']).dt.tz_localize(None)
        trade_log['Exit Time'] = pd.to_datetime(trade_log['Exit Time']).dt.tz_localize(None)

    with ExitStack() as stack:
        tmpdir = stack.enter_context(tempfile.TemporaryDirectory())
        def tmp(name): return os.path.join(tmpdir, name)

        # 1) Equity Curve
        plt.figure(figsize=(10,5))
        plot_len = min(len(df.index), len(equity_curve))
        plt.plot(df.index[:plot_len], equity_curve[:plot_len])
        plt.title(f"{symbol} Equity Curve")
        plt.xlabel("Date"); plt.ylabel("Portfolio Value"); plt.grid(True)
        eq_img = tmp(f"{symbol}_equity.png")
        plt.savefig(eq_img, dpi=150, bbox_inches="tight"); plt.close()

        # 2) Drawdown
        peak = np.maximum.accumulate(equity_curve)
        dd = (equity_curve - peak) / peak
        plt.figure(figsize=(10,3))
        plot_len = min(len(df.index), len(dd))
        plt.plot(df.index[:plot_len], dd[:plot_len])
        plt.title(f"{symbol} Drawdown"); plt.grid(True)
        dd_img = tmp(f"{symbol}_drawdown.png")
        plt.savefig(dd_img, dpi=150, bbox_inches="tight"); plt.close()

        # 3) Monthly heatmap
        hm_img = None
        if not monthly_returns.empty:
            mdf = monthly_returns.to_frame(name="Return").copy()
            mdf.index = pd.to_datetime(mdf.index)
            mdf["Year"] = mdf.index.year; mdf["Month"] = mdf.index.month
            pivot = mdf.pivot(index="Year", columns="Month", values="Return")
            plt.figure(figsize=(8,4))
            sns.heatmap(pivot, annot=True, fmt=".2%", center=0, cmap="RdYlGn")
            hm_img = tmp(f"{symbol}_monthly_heatmap.png")
            plt.title(f"{symbol} Monthly Returns")
            plt.savefig(hm_img, dpi=150, bbox_inches="tight"); plt.close()

        # 4) Rolling CAGR
        rcagr_img = None
        if len(equity_curve) > 1:
            idx_days = (df.index[:len(equity_curve)-1] - df.index[0]).days / 365.25
            rolling_cagr = np.full(len(equity_curve)-1, np.nan, dtype=float)

            valid_mask = idx_days > 0
            rolling_cagr[valid_mask] = (
                equity_curve[1:][valid_mask] / equity_curve[0]
            ) ** (1 / idx_days[valid_mask]) - 1

            plt.figure(figsize=(10, 3))
            plot_len = min(len(df.index), len(rolling_cagr))
            plt.plot(df.index[:plot_len], rolling_cagr[:plot_len], label="Rolling CAGR")
            if "CAGR" in risk_metrics:
                plt.axhline(y=risk_metrics["CAGR"], color='r', linestyle='--', label="Final CAGR")
            plt.legend(); plt.grid(True)
            rcagr_img = tmp(f"{symbol}_rolling_cagr.png")
            plt.savefig(rcagr_img, dpi=150, bbox_inches="tight"); plt.close()

        # 5) 전체 진입/청산 오버레이
        overlay_img = None
        if not trade_log.empty:
            plt.figure(figsize=(12,5))
            plot_len = len(df.index)
            plt.plot(df.index[:plot_len], df['close'][:plot_len], label='Close Price', alpha=0.7)
            plt.scatter(trade_log['Entry Time'], trade_log['Entry Price'], marker='^', c='g', label='Entry', s=60)
            plt.scatter(trade_log['Exit Time'], trade_log['Exit Price'], marker='v', c='r', label='Exit', s=60)
            plt.title(f"{symbol} All Entries & Exits")
            plt.legend(); plt.grid(True)
            overlay_img = tmp(f"{symbol}_overlay.png")
            plt.savefig(overlay_img, dpi=150, bbox_inches="tight"); plt.close()

        # 6) 거래당 PnL 히스토그램
        pnlhist_img = None
        if not trade_log.empty and "PnL (%)" in trade_log:
            plt.figure(figsize=(8,4))
            plt.hist(trade_log["PnL (%)"], bins=20, color='skyblue', edgecolor='black')
            plt.axvline(0, color='red', linestyle='--')
            plt.title("Trade PnL Distribution (%)")
            plt.xlabel("PnL (%)"); plt.ylabel("Frequency")
            pnlhist_img = tmp(f"{symbol}_pnl_hist.png")
            plt.savefig(pnlhist_img, dpi=150, bbox_inches="tight"); plt.close()

        # 7) 벤치마크(Buy & Hold) 비교
        bh_img = None
        if "close" in df:
            bh_curve = (df['close'] / df['close'].iloc[0]) * equity_curve[0]
            plot_len = min(len(df.index), len(equity_curve))
            plt.figure(figsize=(10,4))
            plt.plot(df.index[:plot_len], equity_curve[:plot_len], label='Strategy', color='blue')
            plt.plot(df.index[:plot_len], bh_curve[:plot_len], label='Buy & Hold', color='orange', linestyle='--')
            plt.legend(); plt.grid(True); plt.title(f"{symbol} vs Buy & Hold")
            bh_img = tmp(f"{symbol}_bh_compare.png")
            plt.savefig(bh_img, dpi=150, bbox_inches="tight"); plt.close()

        # === PDF 조립 ===
        pdf = FPDF(); pdf.set_auto_page_break(auto=True, margin=15)
        pdf.add_page()
        pdf.set_font("helvetica", 'B', 16)
        pdf.cell(0, 10, f"Backtest Report - {symbol}", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

        pdf.set_font("helvetica", '', 12)
        pdf.cell(0, 10, "Performance Metrics", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        for k, v in risk_metrics.items():
            if isinstance(v, (int,float)) and not np.isnan(v):
                pdf.cell(0, 8, f"{k}: {v:.4f}", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            else:
                pdf.cell(0, 8, f"{k}: {v}", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

        def add_img(title, path, w=170):
            if path and os.path.exists(path):
                pdf.ln(5); pdf.cell(0, 10, title, new_x=XPos.LMARGIN, new_y=YPos.NEXT); pdf.image(path, w=w)

        add_img("Equity Curve", eq_img)
        add_img("Drawdown", dd_img)
        add_img("Monthly Returns Heatmap", hm_img, w=150)
        add_img("Rolling CAGR", rcagr_img)
        add_img("All Entries & Exits", overlay_img)
        add_img("Trade PnL Distribution", pnlhist_img, w=150)
        add_img("Strategy vs Buy & Hold", bh_img)

        # 샘플 거래 페이지
        if not trade_log.empty:
            pdf.add_page()
            show_n = min(trade_charts_limit, len(trade_log))
            pdf.cell(0, 10, f"Sample Trade Details (First {show_n} Trades)", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

            bar_delta = (df.index.to_series().diff().median())
            if pd.isna(bar_delta): bar_delta = pd.Timedelta(hours=1)

            for i, (_, tr) in enumerate(trade_log.head(show_n).iterrows(), start=1):
                e0 = tr['Entry Time'] - 5*bar_delta
                e1 = tr['Exit Time'] + 5*bar_delta
                seg = df.loc[(df.index >= e0) & (df.index <= e1)]
                if seg.empty:
                    continue
                pdf.set_font("helvetica", 'B', 12)
                pdf.cell(0, 8, f"Trade #{i}", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
                pdf.set_font("helvetica", '', 10)
                pdf.cell(0, 6, f"Entry: {tr['Entry Time']} @ {tr['Entry Price']}", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
                pdf.cell(0, 6, f"Exit : {tr['Exit Time']} @ {tr['Exit Price']}", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
                pdf.cell(0, 6, f"PnL  : {tr['PnL (%)']:.2f}%", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
                ap = [
                    mpf.make_addplot(
                        pd.Series(
                            [tr['Entry Price'] if t == tr['Entry Time'] else np.nan for t in seg.index],
                            index=seg.index
                        ),
                        type='scatter', marker='^', color='g', markersize=80
                    ),
                    mpf.make_addplot(
                        pd.Series(
                            [tr['Exit Price'] if t == tr['Exit Time'] else np.nan for t in seg.index],
                            index=seg.index
                        ),
                        type='scatter', marker='v', color='r', markersize=80
                    ),
                ]
                chart_path = tmp(f"{symbol}_trade_{i}.png")
                mpf.plot(seg, type='candle', style='charles', addplot=ap,
                         title=f"{symbol} Trade #{i}", savefig=chart_path)
                pdf.image(chart_path, w=160); pdf.ln(5)

        pdf.output(output_path)
        print(f"[완료] PDF 리포트 저장: {output_path}")







# --- 실행 예시 ---
if __name__ == "__main__":
    # CSV 목록 (비트코인/이더리움/XRP)
    csvs = [
        "/home/john/dev_ws/crypto/back_test/data/KRW-BTC_4h_full.csv", 
        "/home/john/dev_ws/crypto/back_test/data/KRW-ETH_4h_full.csv", 
        "/home/john/dev_ws/crypto/back_test/data/KRW-XRP_4h_full.csv"
        ]

    # 더 정밀한 탐색 범위
    refined_param_grid = {
        "score_threshold": [4, 5],
        "min_hold_period": [2, 3],
        "position_size": [0.2, 0.3],
        "stop_loss_atr_mult": [1.5, 2.0],
        "take_profit_atr_mult": [3.0, 4.0],
        "ema_long_span": [40, 50],
        
        "atr_short_period": [7, 9],
        "tr_spike_k": [2.0, 2.5],
        "use_trailing_stop": [True],
        "trailing_atr_mult": [1.2, 1.5],
        "use_adaptive_params": [True, False]
    }

    # summary_df = multi_coin_backtest(csvs, refined_param_grid, output_dir="multi_results")
    # summary_df.to_csv("multi_coin_summary.csv", index=False)
    # print("\n=== Summary ===")
    # print(summary_df)

    for csv_path in csvs:
        symbol = os.path.splitext(os.path.basename(csv_path))[0].replace('-', '_')
        print(f"\n=== Backtesting {symbol} ===")
        df = load_upbit_candle_csv(csv_path)

        best_params, best_result, all_results = refined_grid_search(df, refined_param_grid)

        # 결과 CSV 저장
        best_result['trade_log'].to_csv(f"{symbol}_trade_log.csv", index=False)
        best_result['monthly_returns'].to_csv(f"{symbol}_monthly_returns.csv")

        # PDF 생성 (거래별 차트 포함)
        generate_pdf_report(symbol, best_result, df, output_path=f"{symbol}_report.pdf", trade_charts_limit=5)
