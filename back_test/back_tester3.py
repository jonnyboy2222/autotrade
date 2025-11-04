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
from datetime import timedelta
import random
import optuna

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
    atr = tr.ewm(alpha=1/n, adjust=False).mean()
    return atr

def calculate_rsi(df, n=14):
    delta = df['close'].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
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

    returns = np.diff(equity_curve) / equity_curve[:-1]
    total_return = float(equity_curve[-1] - 1)

    span_years = (end_date - start_date).total_seconds() / (365.25*24*3600)
    bars_per_year = (len(returns) / span_years) if span_years > 0 else 0
    ann_factor = np.sqrt(bars_per_year) if bars_per_year > 0 else np.nan

    cagr = (equity_curve[-1] / equity_curve[0])**(1/span_years) - 1 if span_years > 0 else np.nan

    ret_std = np.std(returns)
    downside = returns[returns < 0]
    sharpe = (np.mean(returns) / ret_std * ann_factor) if ret_std > 0 and not np.isnan(ann_factor) else 0.0
    sortino = (np.mean(returns) / np.std(downside) * ann_factor) if len(downside) and np.std(downside) > 0 and not np.isnan(ann_factor) else 0.0
    calmar = (total_return / abs(dd.min())) if dd.min() != 0 else np.nan

    avg_win = np.mean([t for t in trades if t > 0]) if any(t > 0 for t in trades) else 0.0
    avg_loss = abs(np.mean([t for t in trades if t < 0])) if any(t < 0 for t in trades) else 0.0
    profit_factor = (sum(t for t in trades if t > 0) / abs(sum(t for t in trades if t < 0))) if any(t < 0 for t in trades) else np.nan
    win_rate = (np.sum(np.array(trades) > 0) / len(trades)) if len(trades) else 0.0

    max_consec_wins = max_consec_losses = cur_wins = cur_losses = 0
    for t in trades:
        if t > 0: cur_wins, cur_losses = cur_wins+1, 0
        elif t < 0: cur_losses, cur_wins = cur_losses+1, 0
        else: cur_wins = cur_losses = 0
        max_consec_wins = max(max_consec_wins, cur_wins)
        max_consec_losses = max(max_consec_losses, cur_losses)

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


# --- 신호 생성 함수 ---

def generate_long_signal(df, score_threshold=4, ema_long_span=50):
    df = df.copy()
    df['EMA_short'] = calculate_ema(df, 12)
    df['EMA_long'] = calculate_ema(df, 26)
    # 필터용 EMA(long)
    df['EMA_long_filter'] = calculate_ema(df, ema_long_span)
    # 기울기(절대 퍼센트 변화)
    df['EMA_long_slope'] = (df['EMA_long_filter'] - df['EMA_long_filter'].shift(1)) / df['EMA_long_filter'].shift(1)

    df['MACD'], df['MACD_signal'], _ = calculate_macd(df)
    df['ADX'] = calculate_adx(df)
    df['ATR'] = calculate_atr(df)
    df['RSI'] = calculate_rsi(df)
    df['BB_mid'] = calculate_bollinger_mid(df)
    df['Volume_Spike'] = calculate_volume_spike(df)
    df['RSI_overbought'], _ = adaptive_rsi_thresholds(df['RSI'])

    df['ATR_ratio'] = df['ATR'] / df['close']

    df['score'] = 0
    df.loc[df['EMA_short'] > df['EMA_long'], 'score'] += 1
    df.loc[df['MACD'] > df['MACD_signal'], 'score'] += 1
    df.loc[df['ADX'] > 25, 'score'] += 1
    df.loc[df['RSI'] < df['RSI_overbought'], 'score'] += 1
    df.loc[df['close'] > df['BB_mid'], 'score'] += 1
    df.loc[df['Volume_Spike'], 'score'] += 1

    df['signal'] = (df['score'] >= score_threshold).astype(int)
    return df

# --- 백테스트 함수 (개선 적용) ---

def backtest_long_with_sl_tp(df, params):
    """
    하이브리드 롱 전략 백테스트
    - 변동성/추세 필터(완화형)
    - 동적 TP (EMA 기울기 기반)
    - 완화형 트레일링 스탑 (익절 구간 진입 후 발동)
    - 연속 손실 제한 시 거래 쿨다운
    """
    df = df.copy()
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index)
    df.index = df.index.tz_localize(None)

    # --- 파라미터 로드 ---
    score_threshold   = params.get('score_threshold', 5)
    ema_long_span     = params.get('ema_long_span', 50)
    min_hold_period   = params.get('min_hold_period', 2)
    position_size     = params.get('position_size', 0.2)

    base_sl_mult      = params.get('stop_loss_atr_mult', 1.2)
    base_tp_mult      = params.get('take_profit_atr_mult', 4.0)

    dynamic_tp        = params.get('dynamic_tp', True)
    tp_slope_gain     = params.get('tp_slope_gain', 1.0)
    tp_mult_min       = params.get('tp_mult_min', 2.5)
    tp_mult_max       = params.get('tp_mult_max', 8.0)

    trail_start_mult  = params.get('trail_start_mult', 1.0)   # 이익이 ATR*start 이상일 때 트레일 시작
    trail_mult        = params.get('trail_mult', 1.5)         # 트레일 폭 (ATR * trail_mult)

    atr_threshold_low = params.get('atr_threshold_low', 0.002) # ATR/Price 비율 하한(예: 0.2%)
    slope_min         = params.get('slope_min', 0.0005)        # EMA slope 절댓값 하한

    max_consec_losses = params.get('max_consec_losses', 5)
    loss_cooldown_hrs = params.get('loss_cooldown_hours', 12)

    fee               = params.get('fee', 0.0005)
    slip              = params.get('slippage', 0.0)
    use_next_fill     = params.get('use_next_bar_fill', False)

    # --- 시그널 계산 ---
    signal_df = generate_long_signal(df, score_threshold=score_threshold, ema_long_span=ema_long_span)
    if not isinstance(signal_df.index, pd.DatetimeIndex):
        signal_df.index = pd.to_datetime(signal_df.index)
    signal_df.index = signal_df.index.tz_localize(None)

    position = 0
    entry_price = None
    entry_index = None
    entry_time  = None
    stop_loss   = None
    take_profit = None
    trailing_stop = None

    trades = []
    trade_log = []
    equity = [1.0]

    consecutive_losses = 0
    cooldown_until = None

    for i in range(len(signal_df)):
        row = signal_df.iloc[i]
        cur_time  = row.name
        cur_price = row['close']

        # 쿨다운 체크
        if cooldown_until is not None and cur_time < cooldown_until:
            # 포지션 보유 중이면 강제청산 규칙만 적용
            if position == 1:
                # 약세장 필터: EMA_long 하회 시 강제청산
                if cur_price < row['EMA_long_filter']:
                    gross_ret = (cur_price - entry_price) / entry_price
                    net_ret   = gross_ret - fee - slip
                    trades.append(net_ret * position_size)
                    trade_log.append({
                        "Entry Time": entry_time,
                        "Exit Time":  cur_time,
                        "Entry Price": entry_price,
                        "Exit Price":  cur_price,
                        "PnL (%)":     net_ret * 100,
                        "Holding Period": i - entry_index
                    })
                    if net_ret < 0:
                        consecutive_losses += 1
                    else:
                        consecutive_losses = 0
                    position = 0
                    entry_price = entry_time = entry_index = None
                    stop_loss = take_profit = trailing_stop = None
                    equity.append(equity[-1] * (1 + net_ret * position_size))
                else:
                    equity.append(equity[-1])
            else:
                equity.append(equity[-1])
            continue

        # 약세장 필터: EMA_long 하회 시 포지션 강제청산 & 신규 진입 금지
        if cur_price < row['EMA_long_filter']:
            if position == 1:
                gross_ret = (cur_price - entry_price) / entry_price
                net_ret   = gross_ret - fee - slip
                trades.append(net_ret * position_size)
                trade_log.append({
                    "Entry Time": entry_time,
                    "Exit Time":  cur_time,
                    "Entry Price": entry_price,
                    "Exit Price":  cur_price,
                    "PnL (%)":     net_ret * 100,
                    "Holding Period": i - entry_index
                })
                if net_ret < 0:
                    consecutive_losses += 1
                else:
                    consecutive_losses = 0
                position = 0
                entry_price = entry_time = entry_index = None
                stop_loss = take_profit = trailing_stop = None
                equity.append(equity[-1] * (1 + net_ret * position_size))
            else:
                equity.append(equity[-1])
            continue

        # 진입
        if position == 0 and row.get('signal', 0) == 1:
            # 추가 필터(완화형): 변동성 하한 & 추세 기울기 하한
            if (pd.isna(row['ATR_ratio']) or row['ATR_ratio'] < atr_threshold_low) or \
               (pd.isna(row['EMA_long_slope']) or abs(row['EMA_long_slope']) < slope_min):
                equity.append(equity[-1])
                continue

            if use_next_fill and (i + 1) < len(signal_df):
                fill_row   = signal_df.iloc[i + 1]
                fill_time  = fill_row.name
                fill_price = fill_row['open']
                atr_val    = fill_row['ATR']
                ema_slope  = fill_row['EMA_long_slope']
            else:
                fill_row   = row
                fill_time  = cur_time
                fill_price = cur_price
                atr_val    = row['ATR']
                ema_slope  = row['EMA_long_slope']

            if pd.isna(atr_val) or atr_val == 0 or pd.isna(ema_slope):
                equity.append(equity[-1])
                continue

            # 동적 TP 계산
            eff_tp_mult = base_tp_mult
            if dynamic_tp:
                eff_tp_mult = base_tp_mult * (1 + tp_slope_gain * abs(ema_slope))
                eff_tp_mult = max(tp_mult_min, min(tp_mult_max, eff_tp_mult))

            # 진입 확정
            position    = 1
            entry_price = fill_price
            entry_time  = fill_time
            entry_index = i if not use_next_fill else (i + 1)
            stop_loss   = entry_price - base_sl_mult * atr_val
            take_profit = entry_price + eff_tp_mult * atr_val
            trailing_stop = None

            equity.append(equity[-1])
            continue

        # 보유 중 처리
        if position == 1:
            holding_period = i - entry_index
            atr_now = row['ATR']

            # 트레일링 스탑 시작 조건: 현재 이익이 ATR*trail_start_mult 초과
            if atr_now is not None and not pd.isna(atr_now):
                if (cur_price - entry_price) > atr_now * trail_start_mult:
                    new_trail = cur_price - atr_now * trail_mult
                    trailing_stop = max(trailing_stop, new_trail) if trailing_stop is not None else new_trail

            # 손절 체크
            if (stop_loss is not None) and (cur_price <= stop_loss):
                gross_ret = (cur_price - entry_price) / entry_price
                net_ret   = gross_ret - fee - slip
                trades.append(net_ret * position_size)
                trade_log.append({
                    "Entry Time": entry_time,
                    "Exit Time":  cur_time,
                    "Entry Price": entry_price,
                    "Exit Price":  cur_price,
                    "PnL (%)":     net_ret * 100,
                    "Holding Period": holding_period
                })
                consecutive_losses = consecutive_losses + 1 if net_ret < 0 else 0
                if consecutive_losses >= max_consec_losses:
                    cooldown_until = cur_time + timedelta(hours=loss_cooldown_hrs)
                position = 0
                entry_price = entry_time = entry_index = None
                stop_loss = take_profit = trailing_stop = None
                equity.append(equity[-1] * (1 + net_ret * position_size))
                continue

            # 트레일링 스탑 체크
            if (trailing_stop is not None) and (cur_price <= trailing_stop):
                gross_ret = (cur_price - entry_price) / entry_price
                net_ret   = gross_ret - fee - slip
                trades.append(net_ret * position_size)
                trade_log.append({
                    "Entry Time": entry_time,
                    "Exit Time":  cur_time,
                    "Entry Price": entry_price,
                    "Exit Price":  cur_price,
                    "PnL (%)":     net_ret * 100,
                    "Holding Period": holding_period
                })
                consecutive_losses = consecutive_losses + 1 if net_ret < 0 else 0
                if consecutive_losses >= max_consec_losses:
                    cooldown_until = cur_time + timedelta(hours=loss_cooldown_hrs)
                position = 0
                entry_price = entry_time = entry_index = None
                stop_loss = take_profit = trailing_stop = None
                equity.append(equity[-1] * (1 + net_ret * position_size))
                continue

            # 익절 체크
            if (take_profit is not None) and (cur_price >= take_profit):
                gross_ret = (cur_price - entry_price) / entry_price
                net_ret   = gross_ret - fee - slip
                trades.append(net_ret * position_size)
                trade_log.append({
                    "Entry Time": entry_time,
                    "Exit Time":  cur_time,
                    "Entry Price": entry_price,
                    "Exit Price":  cur_price,
                    "PnL (%)":     net_ret * 100,
                    "Holding Period": holding_period
                })
                consecutive_losses = 0 if net_ret >= 0 else (consecutive_losses + 1)
                if consecutive_losses >= max_consec_losses:
                    cooldown_until = cur_time + timedelta(hours=loss_cooldown_hrs)
                position = 0
                entry_price = entry_time = entry_index = None
                stop_loss = take_profit = trailing_stop = None
                equity.append(equity[-1] * (1 + net_ret * position_size))
                continue

            # 최소 보유기간 이후 신호 종료 시 청산
            if (holding_period >= min_hold_period) and (row.get('signal', 0) == 0):
                gross_ret = (cur_price - entry_price) / entry_price
                net_ret   = gross_ret - fee - slip
                trades.append(net_ret * position_size)
                trade_log.append({
                    "Entry Time": entry_time,
                    "Exit Time":  cur_time,
                    "Entry Price": entry_price,
                    "Exit Price":  cur_price,
                    "PnL (%)":     net_ret * 100,
                    "Holding Period": holding_period
                })
                consecutive_losses = consecutive_losses + 1 if net_ret < 0 else 0
                if consecutive_losses >= max_consec_losses:
                    cooldown_until = cur_time + timedelta(hours=loss_cooldown_hrs)
                position = 0
                entry_price = entry_time = entry_index = None
                stop_loss = take_profit = trailing_stop = None
                equity.append(equity[-1] * (1 + net_ret * position_size))
                continue

        # 기본 에쿼티 갱신
        equity.append(equity[-1])

    # 결과 집계
    results_df = pd.DataFrame(trade_log)
    start_date = signal_df.index[0]
    end_date   = signal_df.index[-1]

    equity_arr = np.asarray(equity, dtype=float)
    returns    = np.diff(equity_arr) / equity_arr[:-1]
    ret_index  = signal_df.index[:len(returns)]
    ret_series = pd.Series(returns, index=ret_index)
    monthly_returns = ret_series.add(1).resample('ME').prod().sub(1)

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

# --- 정밀 그리드 서치 ---
def refined_grid_search(df, base_grid, n_jobs=8, score_key='Sharpe Ratio', sample_size=2000):
    best_result, best_params = None, None
    all_results = []

    keys = list(base_grid.keys())
    combos = [dict(zip(keys, combo)) for combo in itertools.product(*[base_grid[k] for k in keys])]

    # 전체에서 sample_size 만큼만 랜덤 샘플링
    if sample_size < len(combos):
        sample_combos = random.sample(combos, sample_size)
    else:
        sample_combos = combos  # 전체가 sample_size 이하라면 그냥 다 돌림

    with tqdm_joblib(tqdm(total=len(sample_combos), desc=f"Grid Search ({len(sample_combos)} sample combos)")):
        results = Parallel(n_jobs=n_jobs, batch_size="auto")(
            delayed(backtest_long_with_sl_tp)(df, params) for params in sample_combos
        )

    for params, result in zip(sample_combos, results):
        all_results.append(result)

    # Sharpe Ratio 기준 최적 선택
    best_idx = np.argmax([r['risk_metrics'].get(score_key, -np.inf) for r in results])
    best_result = results[best_idx]
    best_params = sample_combos[best_idx]   # 샘플에서 고름

    print("\n=== Grid Search Complete ===")
    print("Best Params:", best_params)
    print(f"Best {score_key}:", best_result['risk_metrics'].get(score_key))

    return best_params, best_result, all_results

# --- Optuna 기반 하이퍼파라미터 탐색 ---
def objective(trial, df, base_grid, score_key="Sharpe Ratio"):
    params = {}
    for key, values in base_grid.items():
        if isinstance(values[0], (int, float)) and len(set(values)) > 2:
            # 연속형 숫자 → uniform 샘플링
            low, high = min(values), max(values)
            if isinstance(values[0], int):
                params[key] = trial.suggest_int(key, low, high)
            else:
                params[key] = trial.suggest_float(key, low, high)
        else:
            # 이산형 파라미터 → categorical
            params[key] = trial.suggest_categorical(key, values)

    result = backtest_long_with_sl_tp(df, params)
    metric = result["risk_metrics"].get(score_key, -1e9)
    return metric

def optuna_search(df, base_grid, score_key="Sharpe Ratio", n_trials=500):
    study = optuna.create_study(direction="maximize", pruner=optuna.pruners.MedianPruner())
    study.optimize(lambda trial: objective(trial, df, base_grid, score_key), n_trials=n_trials, n_jobs=8)

    print("\n=== Optuna Search Complete ===")
    print("Best Params:", study.best_params)
    print(f"Best {score_key}:", study.best_value)

    best_result = backtest_long_with_sl_tp(df, study.best_params)
    return study.best_params, best_result, study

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
    trade_log = results.get('trade_log', pd.DataFrame())
    monthly_returns = results.get('monthly_returns', pd.Series(dtype=float))
    risk_metrics = results.get('risk_metrics', {})
    equity_curve = np.array(results.get('equity_curve', []), dtype=float)

    if len(equity_curve) == 0 or df.empty:
        print(f"[경고] {symbol} 데이터가 비어있어 PDF 리포트를 생성하지 않습니다.")
        return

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

        # 7) 벤치마크 비교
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


if __name__ == "__main__":
    csvs = [
        "/home/john/dev_ws/crypto/back_test/data/KRW-BTC_1h_full.csv",
        "/home/john/dev_ws/crypto/back_test/data/KRW-ETH_1h_full.csv",
        "/home/john/dev_ws/crypto/back_test/data/KRW-XRP_1h_full.csv"
    ]

    # 개선 파라미터 포함 그리드 (MDD↓ & PF↑를 노린 범위)
    # refined_param_grid = {
    #     'score_threshold': [5,6,7],
    #     'min_hold_period': [2,3],
    #     'position_size': [0.15, 0.2, 0.25],
    #     'stop_loss_atr_mult': [1.0, 1.2, 1.5],
    #     'take_profit_atr_mult': [3.0, 4.0, 5.0],
    #     'ema_long_span': [50, 60, 70],
    #     # 개선 항목
    #     'dynamic_tp': [True],
    #     'tp_slope_gain': [0.5, 1.0, 1.5],
    #     'tp_mult_min': [2.5],
    #     'tp_mult_max': [6.0, 8.0],
    #     'trail_start_mult': [0.8, 1.0, 1.2],
    #     'trail_mult': [1.2, 1.5, 1.8],
    #     'atr_threshold_low': [0.0015, 0.002, 0.003],
    #     'slope_min': [0.0003, 0.0005, 0.0008],
    #     'max_consec_losses': [4,5,6],
    #     'loss_cooldown_hours': [8,12,24],
    # }

    refined_param_grid = {
        'score_threshold': [5,6,7],
        'min_hold_period': [2,3],
        'position_size': [0.15, 0.2, 0.25],
        'stop_loss_atr_mult': [1.0, 1.2, 1.5],
        'take_profit_atr_mult': [3.0, 4.0, 5.0],
        'ema_long_span': [50, 60, 70],
        # 개선 항목
        'dynamic_tp': [True],
        'tp_slope_gain': [0.5, 1.0, 1.5],
        'tp_mult_min': [2.5],
        'tp_mult_max': [6.0, 8.0],
        'trail_start_mult': [0.8, 1.0, 1.2],
        'trail_mult': [1.2, 1.5, 1.8],
        'atr_threshold_low': [0.0015, 0.002, 0.003],
        'slope_min': [0.0003, 0.0005, 0.0008],
        'max_consec_losses': [4,5,6],
        'loss_cooldown_hours': [8,12,24],
    }

    # 실행 예시: BTC만 테스트하고 PDF 생성
    for csv_path in csvs:
        symbol = os.path.splitext(os.path.basename(csv_path))[0].replace('-', '_')
        print(f"\n=== Backtesting {symbol} ===")
        df = load_upbit_candle_csv(csv_path)

        # === (옵션 1) 랜덤/그리드 서치 ===
        # best_params, best_result, _ = refined_grid_search(df, refined_param_grid, score_key='Sharpe Ratio')

        # === (옵션 2) Optuna 서치 ===
        best_params, best_result, study = optuna_search(df, refined_param_grid, score_key="Sharpe Ratio", n_trials=500)

        best_result['trade_log'].to_csv(f"{symbol}_trade_log.csv", index=False)
        best_result['monthly_returns'].to_csv(f"{symbol}_monthly_returns.csv")
        generate_pdf_report(symbol, best_result, df, output_path=f"{symbol}_report.pdf", trade_charts_limit=5)
