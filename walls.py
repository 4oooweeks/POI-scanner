"""
Weekly expected-range walls ("IV walls"), Dec 13 (Otto).

Not a strategy: a location filter for the 4H POIs. Each FX week (Sunday 17:00 New York open)
gets walls at the weekly open +/- 1 sigma (~68%) and +/- 1.65 sigma (~90%) of the expected
weekly move. Every alert says how far its zone sits from the weekly open in sigmas, so the
journal can test whether POIs beyond the 90% wall beat the rest.

Volatility source per market:
  IV  implied vol where a free daily index exists (gold: Cboe ^GVZ via Yahoo), scaled by
      sqrt(5/252): quoted vol counts weekends, but price barely moves on a weekend.
  RV  everything else: realised vol from the last 4 weeks of 4H closes, scaled to one
      trading week (30 4H candles). No free implied vol exists for spot FX majors.
Containment (68% / 90%) assumes normal returns; FX has fat tails, so check it in the journal.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

WALL_1 = 1.0          # ~68% wall
WALL_90 = 1.65        # ~90% wall
RV_CANDLES = 120      # 4H candles used for realised vol (about 4 FX weeks)
CANDLES_PER_WEEK = 30 # 5 trading days x 6 4H candles
IV_INDEX = {"XAU_USD": "^GVZ"}   # Cboe Gold ETF Volatility Index, daily, in percent


@dataclass
class Walls:
    symbol: str
    anchor: float           # weekly open (Sunday 17:00 New York)
    anchor_time: pd.Timestamp
    move: float             # 1-sigma expected weekly move, in price
    source: str             # "IV" or "RV"
    vol: float              # annualised vol used, e.g. 0.075
    last: float
    week_high: float
    week_low: float

    def level(self, k: float) -> float:
        return self.anchor + k * self.move

    def sigma(self, price: float) -> float:
        """Signed distance from the weekly open, in sigmas of the weekly move."""
        return (price - self.anchor) / self.move if self.move else 0.0

    def zone_sigma(self, direction: str, bottom: float, top: float) -> float:
        """Sigma of the zone's near edge (where a limit order fills first)."""
        return self.sigma(bottom if direction == "bearish" else top)


def week_anchor(df: pd.DataFrame) -> tuple[pd.Timestamp, float]:
    """Open of the first 4H candle of the current FX week (Sunday 17:00 New York)."""
    ny = df.index.tz_convert("America/New_York")
    last = ny[-1]
    # most recent Sunday 17:00 at or before the last candle
    start = (last - pd.Timedelta(days=(last.weekday() + 1) % 7)).normalize() + pd.Timedelta(hours=17)
    if start > last:
        start -= pd.Timedelta(days=7)
    pos = int(np.searchsorted(ny, start))
    pos = min(pos, len(df) - 1)
    return df.index[pos], float(df["open"].iloc[pos])


def realised_vol(df: pd.DataFrame) -> float:
    """Annualised (252 trading days) vol from 4H log returns."""
    r = np.log(df["close"].astype(float)).diff().dropna().tail(RV_CANDLES)
    return float(r.std() * math.sqrt(CANDLES_PER_WEEK / 5 * 252))


def implied_vol(symbol: str) -> float | None:
    """Latest daily close of the symbol's implied-vol index, as a fraction. None if unavailable."""
    ticker = IV_INDEX.get(symbol)
    if not ticker:
        return None
    try:
        import yfinance as yf
        v = float(yf.Ticker(ticker).history(period="10d")["Close"].dropna().iloc[-1]) / 100
    except Exception as e:
        print(f"[walls] {symbol}: {ticker} unavailable ({e}), using realised vol")
        return None
    return v if 0.02 < v < 1.5 else None


def weekly_walls(symbol: str, df: pd.DataFrame, iv: float | None = None) -> Walls:
    t0, anchor = week_anchor(df)
    if iv is None:
        iv = implied_vol(symbol)
    source, vol = ("IV", iv) if iv else ("RV", realised_vol(df))
    move = anchor * vol * math.sqrt(5 / 252)
    wk = df.loc[t0:]
    return Walls(symbol, anchor, t0, move, source, vol, float(df["close"].iloc[-1]),
                 float(wk["high"].max()), float(wk["low"].min()))


def zone_tag(w: Walls, direction: str, bottom: float, top: float) -> str:
    """One caption line, e.g. 'Weekly range: zone at +1.8σ (beyond 90% wall)'."""
    s = w.zone_sigma(direction, bottom, top)
    where = ("beyond 90% wall" if abs(s) >= WALL_90 else
             "between 1σ and 90% wall" if abs(s) >= WALL_1 else "inside 1σ")
    return f"Weekly range: zone at {s:+.1f}σ ({where}, {w.source})"


def brief_line(w: Walls, fmt) -> str:
    return (f"{w.symbol.replace('_', '')} {w.source} {w.vol:.1%} · open {fmt(w.anchor)}\n"
            f"  90%: {fmt(w.level(-WALL_90))} – {fmt(w.level(WALL_90))}\n"
            f"  1σ:  {fmt(w.level(-WALL_1))} – {fmt(w.level(WALL_1))}\n"
            f"  now {w.sigma(w.last):+.1f}σ · week high {w.sigma(w.week_high):+.1f}σ / low {w.sigma(w.week_low):+.1f}σ")


def brief_text(walls: list[Walls], fmt) -> str:
    return "Weekly expected range\n" + "\n".join(brief_line(w, fmt) for w in walls)
