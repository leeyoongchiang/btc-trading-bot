import requests
import pandas as pd
import numpy as np
import time
import os
from datetime import datetime, timedelta
from backtesting import Backtest, Strategy
from backtesting.lib import crossover

# ──────────────────────────────────────────────
#  DATA FETCHER  (Binance public API, no key needed)
# ──────────────────────────────────────────────

CACHE_FILE = "btc_5m_5y.parquet"

def fetch_binance_data():
    if os.path.exists(CACHE_FILE):
        print(f"Loading cached data from {CACHE_FILE} ...")
        df = pd.read_parquet(CACHE_FILE)
        print(f"Loaded {len(df):,} candles  ({df.index[0]}  to  {df.index[-1]})\n")
        return df

    print("Downloading 5 years of BTC/USDT 5-min candles from Binance ...")
    print("This will take a few minutes — data is cached after the first run.\n")

    url = "https://api.binance.com/api/v3/klines"
    end_ms   = int(datetime.utcnow().timestamp() * 1000)
    start_ms = int((datetime.utcnow() - timedelta(days=365 * 5)).timestamp() * 1000)

    rows = []
    current = start_ms

    while current < end_ms:
        resp = requests.get(url, params={
            "symbol":    "BTCUSDT",
            "interval":  "5m",
            "startTime": current,
            "endTime":   end_ms,
            "limit":     1000,
        }, timeout=30)
        resp.raise_for_status()
        batch = resp.json()
        if not batch:
            break
        rows.extend(batch)
        current = batch[-1][0] + 1
        print(f"  {len(rows):>9,} candles fetched ...", end="\r")
        time.sleep(0.08)          # stay well under Binance rate limit

    df = pd.DataFrame(rows, columns=[
        "timestamp","open","high","low","close","volume",
        "close_time","quote_vol","trades","taker_base","taker_quote","ignore"
    ])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
    df.set_index("timestamp", inplace=True)
    df = df[["open","high","low","close","volume"]].astype(float)
    df.columns = ["Open","High","Low","Close","Volume"]

    df.to_parquet(CACHE_FILE)
    print(f"\nSaved {len(df):,} candles to {CACHE_FILE}\n")
    return df


# ──────────────────────────────────────────────
#  RSI HELPER
# ──────────────────────────────────────────────

def rsi(series, period=14):
    series = pd.Series(series)
    delta = series.diff()
    gain  = delta.clip(lower=0)
    loss  = (-delta).clip(lower=0)
    avg_g = gain.ewm(com=period - 1, adjust=False).mean()
    avg_l = loss.ewm(com=period - 1, adjust=False).mean()
    rs    = avg_g / avg_l
    return 100 - (100 / (1 + rs))


# ──────────────────────────────────────────────
#  STRATEGY
# ──────────────────────────────────────────────

class RSIStrategy(Strategy):
    rsi_period    = 14
    rsi_oversold  = 30
    rsi_overbought = 70

    def init(self):
        self.rsi_line = self.I(rsi, self.data.Close, self.rsi_period)

    def next(self):
        # BUY  — RSI crosses UP through oversold (30)
        if crossover(self.rsi_line, self.rsi_oversold):
            if not self.position:
                self.buy(size=0.99)   # use 99% of available equity

        # SELL — RSI crosses DOWN through overbought (70)
        elif crossover(self.rsi_overbought, self.rsi_line):
            if self.position:
                self.position.close()


# ──────────────────────────────────────────────
#  MAIN
# ──────────────────────────────────────────────

if __name__ == "__main__":
    df = fetch_binance_data()

    print("Running RSI backtest on BTC/USDT 5-min  (5 years) ...")
    bt = Backtest(
        df,
        RSIStrategy,
        cash        = 100_000,  # starting capital $100,000
        commission  = 0.001,    # 0.1 % per trade (Binance standard)
        exclusive_orders = True,
    )

    results = bt.run()

    print("\n" + "="*50)
    print("         BTC RSI BACKTEST RESULTS")
    print("="*50)
    metrics = [
        ("Start",              results["Start"]),
        ("End",                results["End"]),
        ("Duration",           results["Duration"]),
        ("Starting Capital",   "$100,000"),
        ("Final Equity",       f"${results['Equity Final [$]']:,.2f}"),
        ("Return",             f"{results['Return [%]']:.2f}%"),
        ("Buy & Hold Return",  f"{results['Buy & Hold Return [%]']:.2f}%"),
        ("Max Drawdown",       f"{results['Max. Drawdown [%]']:.2f}%"),
        ("Total Trades",       results["# Trades"]),
        ("Win Rate",           f"{results['Win Rate [%]']:.2f}%"),
        ("Profit Factor",      f"{results['Profit Factor']:.2f}"),
        ("Sharpe Ratio",       f"{results['Sharpe Ratio']:.2f}"),
    ]
    for label, value in metrics:
        print(f"  {label:<22} {value}")
    print("="*50)
    print("\nOpening interactive chart ...")
    bt.plot()
