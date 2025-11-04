import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import itertools

# === 지표/전략 함수 (앞서 정의한 것들) ===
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
    high = df['high']
    low = df['low']
    close = df['close']
    up = high.diff()
    down = low.shift(1) - low
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)
    tr1 = high - low
    tr2 = abs(high - close.shift())
    tr3 = abs(low - close.shift())
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(n).mean()
    plus_di = 100 * pd.Series(plus_dm).rolling(n).sum() / atr
    minus_di = 100 * pd.Series(minus_dm).rolling(n).sum() / atr
    dx = 100 * (abs(plus_di - minus_di) / (plus_di + minus_di))
    adx = dx.rolling(n).mean()
    return adx.fillna(0)

def calculate_atr(df, n=14):
    high = df['high']
    low = df['low']
    close = df['close']
    tr1 = high - low
    tr2 = abs(high - close.shift())
    tr3 = abs(low - close.shift())
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(n).mean()
    return atr.bfill()

def calculate_rsi(df, n=14):
    delta = df['close'].diff()
    gain = delta.clip(lower=0).rolling(n).mean()
    loss = (-delta.clip(upper=0)).rolling(n).mean()
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    return rsi.fillna(0)

def adaptive_rsi_thresholds(rsi_series, window=50):
    rsi_std = rsi_series.rolling(window).std()
    overbought = 70 + 0.5 * rsi_std
    oversold = 30 - 0.5 * rsi_std
    return overbought.fillna(70), oversold.fillna(30)

def calculate_bollinger_mid(df, window=20):
    return df['close'].rolling(window).mean().bfill()

def calculate_volume_spike(df, window=20, multiplier=1.5):
    vol_mean = df['volume'].rolling(window).mean()
    return df['volume'] > vol_mean * multiplier

def generate_long_signal(df, score_threshold=4):
    df = df.copy()
    df['EMA_short'] = calculate_ema(df, 12)
    df['EMA_long'] = calculate_ema(df, 26)
    df['MACD'], df['MACD_signal'], _ = calculate_macd(df)
    df['ADX'] = calculate_adx(df)
    df['ATR'] = calculate_atr(df)
    df['RSI'] = calculate_rsi(df)
    df['BB_mid'] = calculate_bollinger_mid(df)
    df['Volume_Spike'] = calculate_volume_spike(df)
    df['RSI_overbought'], _ = adaptive_rsi_thresholds(df['RSI'])

    df['score'] = 0
    df.loc[df['EMA_short'] > df['EMA_long'], 'score'] += 1
    df.loc[df['MACD'] > df['MACD_signal'], 'score'] += 1
    df.loc[df['ADX'] > 25, 'score'] += 1
    df.loc[df['RSI'] < df['RSI_overbought'], 'score'] += 1
    df.loc[df['close'] > df['BB_mid'], 'score'] += 1
    df.loc[df['Volume_Spike'], 'score'] += 1

    df['signal'] = (df['score'] >= score_threshold).astype(int)
    return df

def max_drawdown(series):
    arr = np.array(series)
    peak = np.maximum.accumulate(arr)
    dd = (arr - peak) / peak
    return dd.min()

# --- 종목별 백테스트 (수수료 + 슬리피지 포함) ---
def backtest_single(df, params, capital=1.0, allocation=1.0, fee=0.0005, slippage=0.001):
    """
    fee: 거래 수수료 비율 (예: 0.0005 = 0.05%)
    slippage: 체결 시 불리한 가격 비율 (예: 0.001 = 0.1%)
    allocation: 포트폴리오 내 이 종목에 배정된 자본 비중
    capital: 전체 기준 자본 (예: 1)
    """
    df = df.copy()
    # 약세장 필터용 long EMA
    df['EMA_long_filter'] = calculate_ema(df, params['ema_long_span'])
    df['ATR'] = calculate_atr(df)
    signal_df = generate_long_signal(df, score_threshold=params['score_threshold'])

    position = 0
    entry_price = 0
    entry_index = 0
    stop_loss = 0
    take_profit = 0

    # 자본은 종목 배분 * 전체 자본
    base_capital = capital * allocation
    equity_curve = []
    cash = base_capital
    position_size_frac = params['position_size']  # 내부 전략 비중
    exposure_per_trade = base_capital * position_size_frac

    trade_returns = []

    for i in range(1, len(signal_df)):
        row = signal_df.iloc[i]
        price = row['close']
        # 약세장 필터
        if price < row['EMA_long_filter']:
            if position == 1:
                # 청산: 불리한 slippage 적용 (매도 price * (1 - slippage))
                exit_price = price * (1 - slippage)
                ret = (exit_price - entry_price) / entry_price
                # 수수료: 매수+매도
                total_fee = exposure_per_trade * fee * 2
                pnl = exposure_per_trade * ret - total_fee
                cash += exposure_per_trade + pnl
                trade_returns.append(pnl / base_capital)
                position = 0
            equity_curve.append(cash + (position * price if position else 0))
            continue

        # Entry
        if position == 0 and row['signal'] == 1:
            # 매수 가격에 slippage 불리하게: price * (1 + slippage)
            entry_price = price * (1 + slippage)
            position = 1
            entry_index = i
            atr = row['ATR']
            stop_loss = entry_price - params['stop_loss_atr_mult'] * atr
            take_profit = entry_price + params['take_profit_atr_mult'] * atr
            # 현금 차감: exposure_per_trade + 수수료
            buy_cost = exposure_per_trade
            fee_paid = buy_cost * fee  # 매수 수수료
            cash -= (buy_cost + fee_paid)
            equity_curve.append(cash + (exposure_per_trade))  # 보수적으로
            continue

        # 보유 중
        if position == 1:
            current_price = price
            # 손절/익절 기준 (slippage: 매도 시에도 불리)
            exit_price = current_price * (1 - slippage)
            ret = (exit_price - entry_price) / entry_price

            # 손절
            if current_price <= stop_loss:
                total_fee = exposure_per_trade * fee  # 청산 수수료
                pnl = exposure_per_trade * ret - total_fee
                cash += exposure_per_trade + pnl
                trade_returns.append(pnl / base_capital)
                position = 0
                equity_curve.append(cash)
                continue

            # 익절
            if current_price >= take_profit:
                total_fee = exposure_per_trade * fee
                pnl = exposure_per_trade * ret - total_fee
                cash += exposure_per_trade + pnl
                trade_returns.append(pnl / base_capital)
                position = 0
                equity_curve.append(cash)
                continue

            # signal 꺼지고 최소 보유기간 체크
            holding_period = i - entry_index
            if holding_period >= params['min_hold_period'] and row['signal'] == 0:
                total_fee = exposure_per_trade * fee
                pnl = exposure_per_trade * ret - total_fee
                cash += exposure_per_trade + pnl
                trade_returns.append(pnl / base_capital)
                position = 0
                equity_curve.append(cash)
                continue

        equity_curve.append(cash + (exposure_per_trade if position else 0))

    # 정리
    equity_arr = np.array(equity_curve)
    # 위험 대비 수익
    period_returns = np.diff(equity_arr) / equity_arr[:-1]
    sharpe = (np.mean(period_returns) / np.std(period_returns + 1e-12)) * np.sqrt(365) if np.std(period_returns) > 0 else 0
    total_return = (equity_arr[-1] / base_capital) - 1
    max_dd = max_drawdown(equity_arr)
    win_rate = np.sum(np.array(trade_returns) > 0) / len(trade_returns) if trade_returns else 0

    return {
        'equity_curve': equity_arr,
        'total_return': total_return,
        'sharpe': sharpe,
        'max_drawdown': max_dd,
        'win_rate': win_rate,
        'num_trades': len(trade_returns),
        'params': params,
        'trade_returns': trade_returns
    }

# --- 포트폴리오 종합 --- 
def portfolio_backtest(csv_map, best_params_map, allocations, fee=0.0005, slippage=0.001):
    """
    csv_map: {symbol: csv_path}
    best_params_map: {symbol: params_dict}
    allocations: {symbol: weight} weights sum to 1
    """
    aggregated_equity = None
    per_symbol_res = {}
    for symbol, csv_path in csv_map.items():
        df = pd.read_csv(csv_path)
        if 'datetime' in df.columns:
            df['datetime'] = pd.to_datetime(df['datetime'])
            df.set_index('datetime', inplace=True)
        df = df[['open','high','low','close','volume']].astype(float)

        params = best_params_map[symbol]
        res = backtest_single(df, params,
                              capital=1.0,
                              allocation=allocations[symbol],
                              fee=fee,
                              slippage=slippage)
        per_symbol_res[symbol] = res
        # 포트폴리오 equity: 가중합 (같은 시점 alignment 안됐으면 간단히 재샘플)
        equity = res['equity_curve'] * allocations[symbol]
        if aggregated_equity is None:
            aggregated_equity = equity
        else:
            # 길이가 다를 수 있으니 짧은 쪽 기준
            min_len = min(len(aggregated_equity), len(equity))
            aggregated_equity = aggregated_equity[:min_len] + equity[:min_len]

    # 포트폴리오 지표
    eq = np.array(aggregated_equity)
    period_returns = np.diff(eq) / eq[:-1]
    sharpe = (np.mean(period_returns) / np.std(period_returns + 1e-12)) * np.sqrt(365)
    total_return = eq[-1] - 1
    max_dd = max_drawdown(eq)
    # 합산 승률: 단순 가중 평균
    win_rate = np.mean([per_symbol_res[s]['win_rate'] for s in per_symbol_res])
    num_trades = sum(per_symbol_res[s]['num_trades'] for s in per_symbol_res)

    portfolio_result = {
        'equity_curve': eq,
        'total_return': total_return,
        'sharpe': sharpe,
        'max_drawdown': max_dd,
        'win_rate': win_rate,
        'num_trades': num_trades,
        'per_symbol': per_symbol_res
    }
    return portfolio_result

# === 시각화 ===
def plot_portfolio(result, prefix="portfolio"):
    eq = result['equity_curve']
    plt.figure(figsize=(12,5))
    plt.plot(eq, label="Portfolio Equity")
    plt.title("Portfolio Equity Curve")
    plt.grid(True)
    plt.legend()
    os.makedirs("results", exist_ok=True)
    plt.savefig(f"results/{prefix}_equity.png")
    plt.close()

    peak = np.maximum.accumulate(eq)
    dd = (eq - peak) / peak
    plt.figure(figsize=(12,3))
    plt.plot(dd, label="Drawdown", color="red")
    plt.title("Portfolio Drawdown")
    plt.grid(True)
    plt.savefig(f"results/{prefix}_drawdown.png")
    plt.close()

# === 실행 예시 ===
if __name__ == "__main__":
    # CSV와 최적 파라미터 세트 (multi_coin_summary 결과 기반)
    csv_map = {
        'KRW_BTC_1h_full': "/home/john/dev_ws/crypto/back_test/data/KRW-BTC_1h_full.csv",
        'KRW_ETH_1h_full': "/home/john/dev_ws/crypto/back_test/data/KRW-ETH_1h.csv",
        'KRW_XRP_1h_full': "/home/john/dev_ws/crypto/back_test/data/KRW-XRP_1h.csv",
    }
    best_params_map = {
        'KRW_BTC_1h_full': {'score_threshold': 4, 'min_hold_period': 4, 'position_size': 0.3,
                            'stop_loss_atr_mult': 2.5, 'take_profit_atr_mult': 3.0, 'ema_long_span': 40},
        'KRW_ETH_1h_full': {'score_threshold': 4, 'min_hold_period': 4, 'position_size': 0.3,
                            'stop_loss_atr_mult': 2.5, 'take_profit_atr_mult': 3.0, 'ema_long_span': 40},
        'KRW_XRP_1h_full': {'score_threshold': 4, 'min_hold_period': 4, 'position_size': 0.4,
                            'stop_loss_atr_mult': 2.5, 'take_profit_atr_mult': 3.0, 'ema_long_span': 40},
    }

    # 포트폴리오 배분 (예: BTC 50%, ETH 30%, XRP 20%)
    allocations = {
        'KRW_BTC_1h_full': 0.5,
        'KRW_ETH_1h_full': 0.3,
        'KRW_XRP_1h_full': 0.2,
    }

    # 수수료 0.05% + 슬리피지 0.1%
    fee = 0.0005
    slippage = 0.001

    portfolio = portfolio_backtest(csv_map, best_params_map, allocations, fee=fee, slippage=slippage)

    # 출력
    print("=== Portfolio Result ===")
    print(f"Total Return: {portfolio['total_return']*100:.2f}%")
    print(f"Sharpe: {portfolio['sharpe']:.3f}")
    print(f"Max Drawdown: {portfolio['max_drawdown']*100:.2f}%")
    print(f"Win Rate (avg): {portfolio['win_rate']*100:.2f}%")
    print(f"Total Trades: {portfolio['num_trades']}")

    plot_portfolio(portfolio, prefix="multi_coin_portfolio")
    print("Saved portfolio plots under results/")
