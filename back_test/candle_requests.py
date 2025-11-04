import time
import pandas as pd
import requests
from tqdm import tqdm

def upbit_candles_request(market: str, interval: str, count: int = 200, to: str = None):
    url = f"https://api.upbit.com/v1/candles/{interval}"
    headers = {"Accept": "application/json"}
    params = {"market": market, "count": count}
    if to:
        params["to"] = to
    resp = requests.get(url, headers=headers, params=params)

    # rate limit / temporary block handling
    if resp.status_code in (429, 418):
        backoff = 1.0
        print(f"[WARN] Rate limited ({resp.status_code}), backing off {backoff}s")
        time.sleep(backoff)
        return upbit_candles_request(market, interval, count, to)

    resp.raise_for_status()

    # adaptive throttle: if sec allowance low, sleep a bit
    remaining_req = resp.headers.get("Remaining-Req", "")
    try:
        # format example: "group=default; min=1800; sec=29"
        parts = [p.strip() for p in remaining_req.split(";")]
        sec_allow = 0
        for part in parts:
            if part.startswith("sec="):
                sec_allow = int(part.split("=")[1])
        if sec_allow <= 1:
            time.sleep(0.4)  # 거의 다 썼다면 잠깐 쉬기
    except Exception:
        pass  # 파싱 실패해도 무시

    return resp.json()

def fetch_all_history_rest(market: str,
                           interval: str = "minutes/60",
                           pause_sec: float = 0.2,
                           max_candles: int | None = None):
    """
    가능한 오래된 과거 캔들을 전부 가져온다. 
    max_candles를 지정하면 그만큼만 (safety), None이면 끝까지.
    """
    all_df = []
    to = None
    fetched = 0
    pbar = None
    # If max_candles is known, use tqdm with total; else indeterminate
    if max_candles:
        pbar = tqdm(total=max_candles, desc=f"Fetching {market} {interval}", unit="candle")
    else:
        pbar = tqdm(desc=f"Fetching {market} {interval}", unit="batch")

    while True:
        batch = min(200, max_candles - fetched) if max_candles else 200
        data = upbit_candles_request(market, interval, count=batch, to=to)
        if not data:
            break
        df = pd.DataFrame(data)
        df.rename(columns={
            "candle_date_time_kst": "datetime",
            "opening_price": "open",
            "high_price": "high",
            "low_price": "low",
            "trade_price": "close",
            "candle_acc_trade_volume": "volume"
        }, inplace=True)
        df["datetime"] = pd.to_datetime(df["datetime"])
        df.set_index("datetime", inplace=True)
        df = df[["open", "high", "low", "close", "volume"]].sort_index()

        # append and update progress
        all_df.append(df)
        batch_len = len(df)
        fetched += batch_len
        if max_candles:
            pbar.update(batch_len)
        else:
            pbar.update(1)  # one batch

        # prepare next 'to' as one ms before oldest in this batch
        oldest = df.index[0]
        to = (oldest - pd.Timedelta(milliseconds=1)).strftime("%Y-%m-%dT%H:%M:%SZ")

        time.sleep(pause_sec)

        # stop conditions
        if max_candles and fetched >= max_candles:
            break
        if batch_len < batch:
            # fewer than requested means we've reached the earliest available
            break

    pbar.close()

    if not all_df:
        return pd.DataFrame()
    full = pd.concat(all_df)
    full = full[~full.index.duplicated(keep="first")].sort_index()
    return full

def save_csv(df: pd.DataFrame, filename: str):
    df.to_csv(filename)
    print(f"Saved {len(df)} rows to {filename}")



symbols = ["KRW-WAVES", "KRW-CYBER", "KRW-STRIKE"]
for sym in symbols:
    df = fetch_all_history_rest(sym, interval="minutes/240")
    save_csv(df, f"/home/john/dev_ws/crypto/back_test/data/{sym}_4h_full.csv")