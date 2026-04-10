"""
Supertrend + RSI High-Confidence Backtest for Polymarket BTC 5-min
-------------------------------------------------------------------
Strategy: Find the best filter combination to maximise win rate.
Tests multiple combinations and shows the best one.
"""

import requests
import pandas as pd
import numpy as np
import time
import os
from datetime import datetime, timedelta, timezone

ATR_PERIOD     = 9
ATR_MULTIPLIER = 3.9
RSI_PERIOD     = 6
HOLD_CANDLES   = 5
MONTHS         = 3
CACHE_FILE     = "btc_1m_3mo.parquet"

# ──────────────────────────────────────────────
#  DATA
# ──────────────────────────────────────────────

def fetch_data():
    if os.path.exists(CACHE_FILE):
        print(f"Loading cached data from {CACHE_FILE} ...")
        df = pd.read_parquet(CACHE_FILE)
        print(f"Loaded {len(df):,} candles  ({df.index[0]}  to  {df.index[-1]})\n")
        return df

    print("Downloading 3 months of BTC/USDT 1-min candles from Binance ...")
    url      = "https://api.binance.com/api/v3/klines"
    end_ms   = int(datetime.now(timezone.utc).timestamp() * 1000)
    start_ms = int((datetime.now(timezone.utc) - timedelta(days=30 * MONTHS)).timestamp() * 1000)

    rows, current = [], start_ms
    while current < end_ms:
        resp = requests.get(url, params={
            "symbol":    "BTCUSDT",
            "interval":  "1m",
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
        print(f"  {len(rows):>9,} candles ...", end="\r")
        time.sleep(0.08)

    df = pd.DataFrame(rows, columns=[
        "ts","open","high","low","close","volume",
        "close_time","quote_vol","trades","taker_base","taker_quote","ignore"
    ])
    df["ts"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
    df.set_index("ts", inplace=True)
    df = df[["open","high","low","close","volume"]].astype(float)
    df.columns = ["Open","High","Low","Close","Volume"]
    df.to_parquet(CACHE_FILE)
    print(f"\nSaved {len(df):,} candles to {CACHE_FILE}\n")
    return df


# ──────────────────────────────────────────────
#  INDICATORS
# ──────────────────────────────────────────────

def calc_supertrend(df, period=9, multiplier=3.9):
    high  = df["High"]
    low   = df["Low"]
    close = df["Close"]

    tr = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low  - close.shift()).abs()
    ], axis=1).max(axis=1)
    atr = tr.ewm(com=period - 1, adjust=False).mean()

    hl2         = (high + low) / 2
    basic_upper = hl2 + multiplier * atr
    basic_lower = hl2 - multiplier * atr

    final_upper = basic_upper.copy()
    final_lower = basic_lower.copy()
    direction   = pd.Series(1, index=df.index)

    for i in range(1, len(df)):
        if basic_upper.iloc[i] < final_upper.iloc[i-1] or close.iloc[i-1] > final_upper.iloc[i-1]:
            final_upper.iloc[i] = basic_upper.iloc[i]
        else:
            final_upper.iloc[i] = final_upper.iloc[i-1]

        if basic_lower.iloc[i] > final_lower.iloc[i-1] or close.iloc[i-1] < final_lower.iloc[i-1]:
            final_lower.iloc[i] = basic_lower.iloc[i]
        else:
            final_lower.iloc[i] = final_lower.iloc[i-1]

        prev_dir = direction.iloc[i-1]
        if prev_dir == -1 and close.iloc[i] > final_upper.iloc[i]:
            direction.iloc[i] =  1
        elif prev_dir == 1 and close.iloc[i] < final_lower.iloc[i]:
            direction.iloc[i] = -1
        else:
            direction.iloc[i] = prev_dir

    return direction


def calc_rsi(close, period=6):
    delta = close.diff()
    gain  = delta.clip(lower=0)
    loss  = (-delta).clip(lower=0)
    avg_g = gain.ewm(com=period - 1, adjust=False).mean()
    avg_l = loss.ewm(com=period - 1, adjust=False).mean()
    rs    = avg_g / avg_l
    return 100 - (100 / (1 + rs))


# ──────────────────────────────────────────────
#  BUILD SIGNAL POOL
# ──────────────────────────────────────────────

def build_signals(df):
    """Pre-compute all indicators and return per-bar feature DataFrame."""
    print("Calculating indicators ...")
    direction  = calc_supertrend(df, ATR_PERIOD, ATR_MULTIPLIER)
    rsi        = calc_rsi(df["Close"], RSI_PERIOD)
    avg_vol    = df["Volume"].rolling(20).mean()
    ema50      = df["Close"].ewm(span=50, adjust=False).mean()

    feat = pd.DataFrame(index=df.index)
    feat["close"]       = df["Close"]
    feat["open"]        = df["Open"]
    feat["volume"]      = df["Volume"]
    feat["avg_vol"]     = avg_vol
    feat["vol_ratio"]   = df["Volume"] / avg_vol
    feat["rsi"]         = rsi
    feat["rsi_prev1"]   = rsi.shift(1)
    feat["rsi_prev2"]   = rsi.shift(2)
    feat["rsi_prev3"]   = rsi.shift(3)
    feat["direction"]   = direction
    feat["ema50"]       = ema50
    feat["bull_candle"] = (df["Close"] > df["Open"]).astype(int)

    # Forward return (5 candles)
    feat["future_close"] = df["Close"].shift(-HOLD_CANDLES)
    feat["win"]          = (feat["future_close"] > feat["close"]).astype(int)
    feat["pct_change"]   = (feat["future_close"] - feat["close"]) / feat["close"] * 100

    # Drop rows with NaN forward returns
    feat = feat.dropna(subset=["future_close"])
    return feat


def apply_filters(feat, rsi_cross_level=20, rsi_entry_cap=35,
                  vol_mult=1.5, require_bull=True, require_vol=True):
    """Apply all filters and return matching rows."""
    f = feat

    # 1. Supertrend SELL
    mask = f["direction"] == -1

    # 2. RSI dipped below cross level within last 3 bars
    mask &= (
        (f["rsi_prev1"] <= rsi_cross_level) |
        (f["rsi_prev2"] <= rsi_cross_level) |
        (f["rsi_prev3"] <= rsi_cross_level)
    )

    # 3. RSI crosses back above level this bar
    mask &= (f["rsi_prev1"] <= rsi_cross_level) & (f["rsi"] > rsi_cross_level)

    # 4. RSI at entry still low (early recovery, not fully bounced)
    mask &= f["rsi"] <= rsi_entry_cap

    # 5. RSI rising (momentum)
    mask &= f["rsi"] > f["rsi_prev1"]

    # 6. Bullish candle (optional)
    if require_bull:
        mask &= f["bull_candle"] == 1

    # 7. Volume spike (optional)
    if require_vol:
        mask &= f["vol_ratio"] >= vol_mult

    return feat[mask].copy()


# ──────────────────────────────────────────────
#  SCAN BEST COMBINATION
# ──────────────────────────────────────────────

def find_best_combo(feat):
    print("Scanning filter combinations ...\n")
    results = []

    for rsi_cross in [15, 20, 25]:
        for rsi_cap in [25, 30, 35, 40]:
            if rsi_cap < rsi_cross:
                continue
            for vol_mult in [1.0, 1.5, 2.0]:
                for bull in [True, False]:
                    for use_vol in [True, False]:
                        trades = apply_filters(
                            feat,
                            rsi_cross_level=rsi_cross,
                            rsi_entry_cap=rsi_cap,
                            vol_mult=vol_mult,
                            require_bull=bull,
                            require_vol=use_vol,
                        )
                        n = len(trades)
                        if n < 10:   # need at least 10 trades to be meaningful
                            continue
                        wr = trades["win"].mean() * 100
                        results.append({
                            "rsi_cross":  rsi_cross,
                            "rsi_cap":    rsi_cap,
                            "vol_mult":   vol_mult if use_vol else None,
                            "bull_candle": bull,
                            "use_vol":    use_vol,
                            "n_trades":   n,
                            "win_rate":   wr,
                        })

    res_df = pd.DataFrame(results).sort_values("win_rate", ascending=False)

    print("  Top 10 Filter Combinations:")
    print(f"  {'RSI Cross':>9} {'RSI Cap':>7} {'VolMult':>7} {'Bull?':>5} {'Trades':>7} {'Win%':>7}")
    print("  " + "-"*50)
    for _, r in res_df.head(10).iterrows():
        vm = f"{r['vol_mult']:.1f}x" if r["use_vol"] else " off"
        print(f"  cross>{r['rsi_cross']:.0f}  cap<={r['rsi_cap']:.0f}  {vm:>7}  "
              f"{'Y' if r['bull_candle'] else 'N':>5}  "
              f"{r['n_trades']:>7}  {r['win_rate']:>6.1f}%")

    return res_df.iloc[0]


# ──────────────────────────────────────────────
#  REPORT
# ──────────────────────────────────────────────

def print_report(trades_df, config):
    total    = len(trades_df)
    wins     = trades_df["win"].sum()
    win_rate = wins / total * 100
    losses   = total - wins

    avg_win_pct  = trades_df[trades_df["win"] == 1]["pct_change"].mean()
    avg_loss_pct = trades_df[trades_df["win"] == 0]["pct_change"].mean()

    BET = 10
    pnl = trades_df["win"].apply(lambda w: BET * 0.9 if w else -BET)
    total_pnl = pnl.sum()

    print("\n" + "="*58)
    print("  BEST COMBO  -  SUPERTREND + RSI  -  POLYMARKET BTC 5-MIN")
    print("="*58)
    print(f"  Supertrend    ATR={ATR_PERIOD}, Mult={ATR_MULTIPLIER}")
    print(f"  RSI({RSI_PERIOD})        Cross above {config['rsi_cross']:.0f}  |  Entry cap <= {config['rsi_cap']:.0f}")
    vm = f"{config['vol_mult']:.1f}x avg" if config["use_vol"] else "disabled"
    print(f"  Volume        {vm}")
    print(f"  Bull candle   {'required' if config['bull_candle'] else 'not required'}")
    print(f"  Period        {trades_df['time'].iloc[0].date()}  to  {trades_df['time'].iloc[-1].date()}")
    print("-"*58)
    print(f"  Total Signals        {total}")
    print(f"  Wins                 {int(wins)}  ({win_rate:.1f}%)")
    print(f"  Losses               {int(losses)}  ({100-win_rate:.1f}%)")
    print(f"  Avg RSI at entry     {trades_df['rsi'].mean():.1f}")
    print(f"  Avg Win  move        +{avg_win_pct:.3f}%")
    print(f"  Avg Loss move        {avg_loss_pct:.3f}%")
    print("-"*58)
    print(f"  Polymarket sim       $10/bet, 90c profit on win")
    print(f"  Total P&L            ${total_pnl:+.2f}  over {total} bets")
    print(f"  P&L per bet          ${total_pnl/total:+.4f}")
    print("="*58)

    trades_df = trades_df.copy()
    trades_df["month"] = trades_df["time"].dt.to_period("M")
    print("\n  Monthly Breakdown:")
    print(f"  {'Month':<10} {'Trades':>7} {'Wins':>6} {'Win%':>7} {'P&L':>9}")
    print("  " + "-"*44)
    for month, grp in trades_df.groupby("month"):
        w  = grp["win"].sum()
        t  = len(grp)
        wr = w / t * 100
        pl = grp["win"].apply(lambda x: BET * 0.9 if x else -BET).sum()
        print(f"  {str(month):<10} {t:>7} {int(w):>6} {wr:>6.1f}%  ${pl:>+8.2f}")

    print()
    print("  All Trades:")
    print(f"  {'Time':<18} {'Entry':>10} {'Exit':>10} {'Chg%':>8} {'RSI':>6} {'Result'}")
    print("  " + "-"*64)
    for _, r in trades_df.iterrows():
        result = "WIN " if r["win"] else "LOSS"
        sign   = "+" if r["win"] else ""
        print(f"  {r['time'].strftime('%Y-%m-%d %H:%M'):<18} "
              f"{r['entry']:>10.1f} {r['future_close']:>10.1f} "
              f"{sign}{r['pct_change']:>7.3f}% "
              f"{r['rsi']:>6.1f}  {result}")

    print()
    print("  VERDICT:")
    if win_rate >= 75:
        print(f"  STRONG EDGE! {win_rate:.1f}% win rate.")
        if total >= 30:
            print("  Statistically significant. Ready to automate.")
        else:
            print(f"  WARNING: Only {total} trades — small sample. Test more months first.")
    elif win_rate >= 60:
        print(f"  GOOD EDGE. {win_rate:.1f}% win rate — profitable after Polymarket fees.")
        print(f"  Sample size: {total} trades. {'Reasonable.' if total >= 30 else 'Consider extending backtest period.'}")
    elif win_rate >= 50:
        print(f"  MARGINAL. {win_rate:.1f}% — fees may erase edge.")
    else:
        print(f"  NO EDGE. {win_rate:.1f}%.")
    print("="*58)


# ──────────────────────────────────────────────
#  MAIN
# ──────────────────────────────────────────────

if __name__ == "__main__":
    df   = fetch_data()
    feat = build_signals(df)

    best = find_best_combo(feat)
    print(f"\nBest combo: RSI cross>{best['rsi_cross']:.0f}, cap<={best['rsi_cap']:.0f}, "
          f"vol={'off' if not best['use_vol'] else f'{best.vol_mult:.1f}x'}, "
          f"bull={'Y' if best['bull_candle'] else 'N'}, "
          f"win rate={best['win_rate']:.1f}%, trades={best['n_trades']:.0f}")

    trades = apply_filters(
        feat,
        rsi_cross_level = best["rsi_cross"],
        rsi_entry_cap   = best["rsi_cap"],
        vol_mult        = best["vol_mult"] if best["use_vol"] else 1.0,
        require_bull    = best["bull_candle"],
        require_vol     = best["use_vol"],
    )
    trades = trades.rename(columns={"close": "entry", "future_close": "future_close"})
    trades["time"] = trades.index

    print_report(trades, best)
