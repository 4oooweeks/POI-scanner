"""
Run the detector on a 4H CSV and draw the zones.

  python run.py EURUSD_4H.csv [--from 2026-11-10] [--to 2026-12-05]

CSV: a TradingView export (columns time, open, high, low, close) works as is.
Writes <name>_zones.png and prints every zone with its confluences.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import mplfinance as mpf
import pandas as pd

import detector as d


def load(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    t = df["time"]
    df.index = pd.to_datetime(t, unit="s", utc=True) if pd.api.types.is_numeric_dtype(t) else pd.to_datetime(t, utc=True)
    df.index = df.index.tz_convert("America/New_York")  # same clock as Otto's TradingView charts
    return df[["open", "high", "low", "close"]].astype(float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--from", dest="start")
    ap.add_argument("--to", dest="end")
    a = ap.parse_args()

    df = load(a.csv)
    zones = d.detect(df)
    view = df.loc[a.start:a.end] if (a.start or a.end) else df.tail(150)

    shown = [z for z in zones if z.score >= 1 and view.index[0] <= z.time <= view.index[-1]]
    for z in shown:
        state = "LIVE" if z.mitigated_idx is None else f"mitigated {df.index[z.mitigated_idx]:%Y-%m-%d %H:%M}"
        print(f"{z.time:%Y-%m-%d %H:%M}  {z.direction:8s} refined {z.bottom:.5f}-{z.top:.5f}  "
              f"range {z.range_bottom:.5f}-{z.range_top:.5f}  "
              f"{z.score}/3 {', '.join(z.confluences):18s} {state}")
        for n in z.notes:
            print("      ", n)

    for z, kind, dist in d.alerts(df, zones):
        top, bot = (z.range_top, z.range_bottom) if kind == "range" else (z.top, z.bottom)
        print(f"ALERT ({kind}): {z.direction} {bot:.5f}-{top:.5f} from {z.time:%d %b %H:%M}, "
              f"{dist:.1f} candles away, {', '.join(z.confluences)}")

    # draw zones as shaded boxes from C1 to mitigation (or chart end)
    fills = []
    for z in shown:
        end = df.index[z.mitigated_idx] if z.mitigated_idx is not None else view.index[-1]
        where = (view.index >= z.time) & (view.index <= end)
        col = "#c0392b" if z.direction == "bearish" else "#1e8449"
        fills.append(dict(y1=z.range_bottom, y2=z.range_top, where=where, alpha=0.12, color=col))
        fills.append(dict(y1=z.bottom, y2=z.top, where=where, alpha=0.35, color=col))
    out = Path(a.csv).with_suffix("").name + "_zones.png"
    fig, axes = mpf.plot(view, type="candle", style="yahoo", fill_between=fills or None,
                         figsize=(18, 9), title=Path(a.csv).stem, returnfig=True)
    ax = axes[0]
    short = {"sweep": "S", "chain": "C", "BOS": "B"}
    for z in shown:
        x = view.index.get_loc(z.time)
        y = z.range_top if z.direction == "bearish" else z.range_bottom
        ax.annotate(f"{z.time:%d %b %H:%M} {''.join(short[c] for c in z.confluences)}",
                    (x, y), xytext=(0, 4 if z.direction == "bearish" else -10),
                    textcoords="offset points", fontsize=7)
    fig.savefig(out, dpi=110, bbox_inches="tight")
    print("chart:", out)


if __name__ == "__main__":
    main()
