"""Daily Kronos forecasts for Edge Lab's Desk page (the '20-day forecast' signal).

Kronos (github.com/shiyu-coder/Kronos) is a model trained only on candles. For each pair it reads
the last ~400 daily candles and draws several possible 20-day paths; Edge Lab shows the middle path
and the spread between paths (a wide spread = low confidence). No fundamentals, no news.
Runs on GitHub Actions (CPU) and posts to Edge Lab with the EDGELAB_URL / EDGELAB_KEY secrets.
"""
from __future__ import annotations

import os
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import yfinance as yf

sys.path.insert(0, os.environ.get("KRONOS_DIR", "Kronos"))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model import Kronos, KronosPredictor, KronosTokenizer  # noqa: E402
import edgelab  # noqa: E402

PAIRS = {"EUR/USD": "EURUSD=X", "GBP/USD": "GBPUSD=X", "USD/JPY": "JPY=X", "USD/CAD": "CAD=X", "USD/CHF": "CHF=X",
         "AUD/USD": "AUDUSD=X", "NZD/USD": "NZDUSD=X", "XAU/USD": "GC=F", "GER40": "^GDAXI", "US100": "NQ=F"}
MODEL = os.environ.get("KRONOS_MODEL", "NeoQuasar/Kronos-small")
TOKENIZER = os.environ.get("KRONOS_TOKENIZER", "NeoQuasar/Kronos-Tokenizer-base")
HORIZON, PATHS, LOOKBACK = 20, int(os.environ.get("KRONOS_PATHS", "5")), 400


def candles(ticker: str) -> pd.DataFrame:
    df = yf.Ticker(ticker).history(period="3y", interval="1d", auto_adjust=False)
    df = df.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]].dropna()
    df.index = pd.to_datetime(df.index).tz_localize(None)
    return df.tail(LOOKBACK)


def main() -> None:
    tok = KronosTokenizer.from_pretrained(TOKENIZER)
    mdl = Kronos.from_pretrained(MODEL)
    try:
        pred = KronosPredictor(mdl, tok, device="cpu", max_context=512)
    except TypeError:
        pred = KronosPredictor(mdl, tok, max_context=512)
    only = [p.strip() for p in os.environ.get("PAIRS", "").split(",") if p.strip()]
    out = {}
    for pair, ticker in PAIRS.items():
        if only and pair not in only:
            continue
        try:
            df = candles(ticker)
            if len(df) < 120:
                raise ValueError(f"only {len(df)} candles")
            x_ts = pd.Series(df.index)
            y_ts = pd.Series(pd.bdate_range(df.index[-1] + pd.Timedelta(days=1), periods=HORIZON))
            paths = []
            for _ in range(PATHS):   # one path per call, so we see the spread (sample_count averages paths)
                f = pred.predict(df=df.reset_index(drop=True), x_timestamp=x_ts, y_timestamp=y_ts,
                                 pred_len=HORIZON, T=1.0, top_p=0.9, sample_count=1, verbose=False)
                paths.append(f["close"].to_numpy(dtype=float))
            P = np.vstack(paths)
            q = lambda p: [round(float(v), 6) for v in np.percentile(P, p, axis=0)]
            out[pair] = {"asof": df.index[-1].strftime("%Y-%m-%d"), "last": float(df["close"].iloc[-1]),
                         "dates": [d.strftime("%Y-%m-%d") for d in y_ts], "p10": q(10), "p50": q(50), "p90": q(90),
                         "samples": PATHS}
            chg = out[pair]["p50"][-1] / out[pair]["last"] - 1
            print(f"{pair}: middle path {chg:+.2%} in {HORIZON} days")
        except Exception as e:  # one pair failing must not stop the others
            print(f"{pair}: skipped ({e})")
    if not out:
        sys.exit("No forecasts made")
    ok = edgelab.post({"type": "forecast", "model": MODEL.split("/")[-1], "at": datetime.now(timezone.utc).isoformat(), "forecasts": out})
    print("sent to Edge Lab" if ok else "NOT sent to Edge Lab (check EDGELAB_URL / EDGELAB_KEY secrets)")


if __name__ == "__main__":
    main()
