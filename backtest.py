"""
5-year walk-forward backtest of the 4H POI detector (Otto, Dec 18 2026).

Honest by construction:
  - At every closed 4H candle t, run detector.detect() on ONLY the last WINDOW candles up to t,
    exactly what the live scanner sees. Nothing after t is used to find or grade a zone.
  - A zone is tradeable once its C3 has closed and it has >= 1 confluence (same as an alert).
  - Entry: limit at the zone's near edge on the first touch (candle t+1). Gap into the zone fills at the open.
  - Stop: beyond the far edge (+ cost). One trade per zone.
  - Same-candle stop and target: the stop is assumed to hit first. Targets are not counted on the entry candle.
  - Costs (spread + slippage) are charged on every trade, in R.

Exits tested from the same entry (each one its own column):
  lq      hold to the 4H liquidity the move away made (highest high / lowest low between the zone and the touch)
  mid     50% of that leg (halfway from the entry to the 4H liquidity)
  r1 r15 r2 r3   fixed 1R, 1.5R, 2R, 3R
  *_h     the same exit with half the stop (results in R of the smaller stop)
Plus max R (until the original stop or 30 candles = 5 trading days) and MAE, like the Notion journals.

Usage: python backtest.py EUR_USD [--years 5] [--out results]
"""
from __future__ import annotations

import argparse
import json
import lzma
import struct
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

import detector as d

WINDOW = 500          # candles the live scanner looks at
HOLD = 60             # max candles in a trade (10 trading days) before closing at market
MAXR_BARS = 30        # Max R / MAE window, like the journals (5 trading days)

# Dukascopy instruments and price scale.
INST = {
    "EUR_USD": ("EURUSD", 100000), "GBP_USD": ("GBPUSD", 100000), "USD_CAD": ("USDCAD", 100000),
    "XAU_USD": ("XAUUSD", 1000), "GER40": ("DEUIDXEUR", 1000), "US500": ("USA500IDXUSD", 1000),
    "US100": ("USATECHIDXUSD", 1000),
}
# Round-trip cost (spread + slippage) in price units.
COST = {"EUR_USD": 0.00012, "GBP_USD": 0.00015, "USD_CAD": 0.00018, "XAU_USD": 0.35,
        "GER40": 2.0, "US500": 0.6, "US100": 2.0}
EXITS = ["lq", "mid", "r1", "r15", "r2", "r3"]
FIXED = {"r1": 1.0, "r15": 1.5, "r2": 2.0, "r3": 3.0}


# ---------- data ----------

def _get(path: str) -> bytes:
    for attempt in range(4):
        try:
            r = requests.get(f"https://datafeed.dukascopy.com/datafeed/{path}", timeout=(10, 40),
                             headers={"User-Agent": "Mozilla/5.0"})
            if r.status_code == 200:
                return r.content
            if r.status_code == 404:
                return b""
        except requests.RequestException:
            pass
        time.sleep(2 + attempt * 2)
    return b""


def _rows(blob: bytes, t0: pd.Timestamp, scale: int) -> list[tuple]:
    if not blob:
        return []
    raw = lzma.decompress(blob)
    out = []
    for i in range(0, len(raw), 24):
        sec, o, c, lo, hi, vol = struct.unpack(">5if", raw[i:i + 24])
        if vol > 0:
            out.append((t0 + pd.Timedelta(seconds=sec), o / scale, hi / scale, lo / scale, c / scale))
    return out


def fetch_hourly(symbol: str, years: float) -> pd.DataFrame:
    inst, scale = INST[symbol]
    now = pd.Timestamp.now(tz="UTC")
    m = (now - pd.Timedelta(days=int(365.25 * years) + 120)).replace(day=1).normalize()   # + warm-up for the window
    this_month = now.replace(day=1).normalize()
    rows = []
    while m < this_month:
        blob = _get(f"{inst}/{m.year}/{m.month - 1:02d}/BID_candles_hour_1.bi5")
        if blob:
            rows += _rows(blob, m, scale)
        else:
            d0 = m
            while d0.month == m.month:
                rows += _rows(_get(f"{inst}/{d0.year}/{d0.month - 1:02d}/{d0.day:02d}/BID_candles_min_1.bi5"), d0, scale)
                d0 += pd.Timedelta(days=1)
        m = (m + pd.Timedelta(days=32)).replace(day=1)
    d0 = this_month
    while d0 <= now:
        rows += _rows(_get(f"{inst}/{d0.year}/{d0.month - 1:02d}/{d0.day:02d}/BID_candles_min_1.bi5"), d0, scale)
        d0 += pd.Timedelta(days=1)
    if not rows:
        raise RuntimeError(f"no Dukascopy data for {symbol}")
    df = pd.DataFrame(rows, columns=["time", "open", "high", "low", "close"]).set_index("time").sort_index()
    df = df[~df.index.duplicated()]
    return df.resample("1h").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()


def to_4h(h1: pd.DataFrame) -> pd.DataFrame:
    """Same New York-aligned 4H candles as the live scanner (scanner.to_4h), without the 500-candle cut."""
    ny = h1.index.tz_convert("America/New_York").tz_localize(None)
    h1 = h1.set_axis(ny)
    wd, hr = h1.index.dayofweek, h1.index.hour
    h1 = h1[~((wd == 5) | ((wd == 4) & (hr >= 17)) | ((wd == 6) & (hr < 17)))]
    out = h1.resample("4h", offset="1h").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    now = pd.Timestamp.now(tz="America/New_York").tz_localize(None)
    out = out[out.index + pd.Timedelta(hours=4) <= now]
    out.index = out.index.tz_localize("America/New_York", ambiguous=False, nonexistent="shift_forward")
    return out


# ---------- simulation ----------

def run_exit(h, l, c, e, direction, entry, stop, target, last):
    """Result in R of this stop (no costs). Stop first on a shared candle; no target on the entry candle."""
    risk = abs(entry - stop)
    for j in range(e, last + 1):
        if (l[j] <= stop) if direction > 0 else (h[j] >= stop):
            return -1.0, j, "stop"
        if j > e and target is not None and ((h[j] >= target) if direction > 0 else (l[j] <= target)):
            return direction * (target - entry) / risk, j, "target"
    return direction * (c[last] - entry) / risk, last, "time"


def backtest(symbol: str, df: pd.DataFrame, start: pd.Timestamp) -> list[dict]:
    o, h, l, c = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    idx = df.index
    n = len(df)
    cost = COST[symbol]
    live: dict = {}          # key -> latest snapshot of an untouched, alertable zone
    done: set = set()
    trades = []
    t0 = max(WINDOW - 1, int(np.searchsorted(idx, start)))
    for t in range(t0, n - 1):
        base = t - WINDOW + 1
        win = df.iloc[base:t + 1]
        zones = d.detect(win)
        seen = set()
        for z in zones:
            if z.mitigated_idx is not None or z.score == 0 or z.end_idx + 2 > WINDOW - 1:
                continue
            key = (idx[base + z.idx], z.direction)
            if key in done:
                continue
            seen.add(key)
            a = base + z.end_idx + 1
            ext = h[a:t + 1].max() if z.direction == "bullish" else l[a:t + 1].min()
            live[key] = dict(top=z.top, bottom=z.bottom, dir=1 if z.direction == "bullish" else -1, ext=ext,
                             trend=z.trend, sweep=z.sweep, chain=z.chain, bos=z.bos, lq=z.lq, extreme=z.extreme,
                             size_atr=(z.top - z.bottom) / max(d.avg_range(win), 1e-12), formed=idx[base + z.end_idx + 2])
        for key in list(live):
            if key not in seen:          # no longer live in the scanner's view (aged out / changed)
                del live[key]
        e = t + 1
        for key, s in list(live.items()):
            dr = s["dir"]
            near, far = (s["top"], s["bottom"]) if dr > 0 else (s["bottom"], s["top"])
            touched = l[e] <= near if dr > 0 else h[e] >= near
            if not touched:
                continue
            del live[key]
            done.add(key)
            entry = min(o[e], near) if dr > 0 else max(o[e], near)
            stop = far - dr * cost / 2
            if (dr > 0 and entry <= stop) or (dr < 0 and entry >= stop):
                continue                     # gapped through the whole zone
            risk = abs(entry - stop)
            half = entry - dr * risk / 2
            last = min(n - 1, e + HOLD)
            targets = {"lq": s["ext"], "mid": entry + (s["ext"] - entry) / 2}
            for k, r in FIXED.items():
                targets[k] = entry + dr * r * risk
            row = dict(symbol=symbol, time=str(idx[e]), year=idx[e].year, hour=idx[e].hour, dow=idx[e].dayofweek,
                       dir="long" if dr > 0 else "short", trend=s["trend"], sweep=s["sweep"], chain=s["chain"],
                       bos=s["bos"], lq_front=s["lq"], extreme=s["extreme"], size_atr=round(s["size_atr"], 2),
                       entry=entry, stop=stop, risk=risk, cost_r=round(cost / risk, 4), formed=str(s["formed"]))
            lq_r = dr * (s["ext"] - entry) / risk
            row["lq_dist_r"] = round(lq_r, 2)
            for name, tgt in targets.items():
                valid = dr * (tgt - entry) > 0
                for suf, st in (("", stop), ("_h", half)):
                    if not valid:
                        row[name + suf] = None
                        continue
                    r, j, why = run_exit(h, l, c, e, dr, entry, st, tgt, last)
                    rr = abs(entry - st)
                    row[name + suf] = round(r - cost / rr, 3)
                    if suf == "":
                        row[name + "_why"] = why
            # Max R / MAE over 5 trading days or until the original stop
            mx, mae = 0.0, 0.0
            for j in range(e, min(n, e + MAXR_BARS)):
                fav = (h[j] - entry) if dr > 0 else (entry - l[j])
                adv = (entry - l[j]) if dr > 0 else (h[j] - entry)
                mae = max(mae, adv / risk)
                if mae >= 1:
                    break
                mx = max(mx, fav / risk)
            row["max_r"], row["mae"] = round(mx, 2), round(min(mae, 1.0), 2)
            trades.append(row)
    return trades


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("symbol")
    ap.add_argument("--years", type=float, default=5)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    t = time.time()
    h1 = fetch_hourly(a.symbol, a.years)
    df = to_4h(h1)
    print(f"{a.symbol}: {len(h1)} 1H -> {len(df)} 4H candles, {df.index[0]} to {df.index[-1]}, "
          f"close range {df['close'].min():.5g}-{df['close'].max():.5g} ({time.time() - t:.0f}s)", flush=True)
    start = df.index[-1] - pd.Timedelta(days=int(365.25 * a.years))
    trades = backtest(a.symbol, df, start)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(trades).to_csv(out / f"{a.symbol}.csv", index=False)
    df.to_csv(out / f"{a.symbol}_4h.csv.gz", compression="gzip")
    print(f"{a.symbol}: {len(trades)} trades in {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    sys.exit(main())
