"""
POI Scanner - Phase 3: hourly scan + Telegram alerts.

Runs on GitHub Actions just after every 4H candle close (New York time 17, 21, 01, 05, 09, 13):
  - 4H run (minor): a SILENT Telegram alert, with chart picture, for every NEW range/refined alert.
  - Daily run at the 17:00 NY daily close (main): one briefing listing every live zone in range,
    to prepare the next day, then the new-alert pictures as usual.
  Each alert picture goes out once; state.json remembers what was sent.

Secrets (GitHub repo -> Settings -> Secrets and variables -> Actions):
  TWELVEDATA_KEY     free API key from twelvedata.com (price data)
  OANDA_TOKEN        optional alternative price feed (OANDA v20 API token)
  TELEGRAM_TOKEN     token from @BotFather
  TELEGRAM_CHAT_ID   optional: found automatically after you message your bot

Test without internet:  python scanner.py --csv EURUSD.csv --symbol EUR_USD --dry-run
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import mplfinance as mpf
import pandas as pd
import requests

import detector as d

HERE = Path(__file__).parent
STATE_FILE = HERE / "state.json"
OANDA_URL = os.environ.get("OANDA_URL", "https://api-fxpractice.oanda.com")
CANDLES = 500  # about 4 months of 4H candles


# ---------- data ----------

def fetch_oanda(symbol: str, token: str) -> pd.DataFrame:
    """Closed 4H mid candles, aligned like TradingView (day starts 17:00 New York)."""
    r = requests.get(
        f"{OANDA_URL}/v3/instruments/{symbol}/candles",
        headers={"Authorization": f"Bearer {token}"},
        params={"granularity": "H4", "count": CANDLES, "price": "M",
                "alignmentTimezone": "America/New_York", "dailyAlignment": 17},
        timeout=30,
    )
    r.raise_for_status()
    rows = [
        (c["time"], float(c["mid"]["o"]), float(c["mid"]["h"]), float(c["mid"]["l"]), float(c["mid"]["c"]))
        for c in r.json()["candles"] if c["complete"]
    ]
    df = pd.DataFrame(rows, columns=["time", "open", "high", "low", "close"])
    df.index = pd.to_datetime(df.pop("time"), utc=True).dt.tz_convert("America/New_York")
    return df


TD_URL = "https://api.twelvedata.com/time_series"


def to_4h(h1: pd.DataFrame, now: pd.Timestamp | None = None) -> pd.DataFrame:
    """Build 4H candles from 1H candles, aligned like TradingView/OANDA:
    New York wall-clock bins 17-21, 21-01, 01-05, 05-09, 09-13, 13-17. Unfinished last candle dropped."""
    ny = h1.index.tz_convert("America/New_York").tz_localize(None)  # wall clock handles summer/winter time
    h1 = h1.set_axis(ny)
    # FX is closed Fri 17:00 to Sun 17:00 New York: drop any stray weekend ticks so candles match TradingView
    wd, hr = h1.index.dayofweek, h1.index.hour
    h1 = h1[~((wd == 5) | ((wd == 4) & (hr >= 17)) | ((wd == 6) & (hr < 17)))]
    out = h1.resample("4h", offset="1h").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    now = (now or pd.Timestamp.now(tz="America/New_York")).tz_convert("America/New_York").tz_localize(None)
    out = out[out.index + pd.Timedelta(hours=4) <= now]
    out.index = out.index.tz_localize("America/New_York", ambiguous=False, nonexistent="shift_forward")
    return out.tail(CANDLES)


def fetch_twelvedata(symbol: str, key: str) -> pd.DataFrame:
    """1H candles from Twelve Data, turned into New York-aligned 4H candles."""
    r = requests.get(TD_URL, params={
        "symbol": symbol.replace("_", "/"), "interval": "1h", "outputsize": 5000,
        "timezone": "UTC", "order": "asc", "apikey": key}, timeout=30)
    r.raise_for_status()
    j = r.json()
    if j.get("status") != "ok":
        raise RuntimeError(j.get("message", j))
    df = pd.DataFrame(j["values"])
    df.index = pd.to_datetime(df.pop("datetime")).dt.tz_localize("UTC")
    return to_4h(df[["open", "high", "low", "close"]].astype(float))


def load_csv(path: str) -> pd.DataFrame:
    import run
    return run.load(path)


# ---------- telegram ----------

def telegram_chat_id(token: str) -> str:
    cid = os.environ.get("TELEGRAM_CHAT_ID")
    if cid:
        return cid
    me = requests.get(f"https://api.telegram.org/bot{token}/getMe", timeout=30).json()
    if not me.get("ok"):
        sys.exit(f"Telegram refused TELEGRAM_TOKEN ({me.get('description')}). Re-copy the token from @BotFather.")
    print(f"Telegram bot: @{me['result']['username']}")
    r = requests.get(f"https://api.telegram.org/bot{token}/getUpdates", timeout=30).json()
    if not r.get("ok"):
        sys.exit(f"Telegram getUpdates failed: {r.get('description')}")
    for upd in reversed(r.get("result", [])):
        msg = upd.get("message") or upd.get("channel_post")
        if msg:
            return str(msg["chat"]["id"])
    sys.exit(f"No chat found: send @{me['result']['username']} a message in Telegram, then run again.")


def send_photo(token: str, chat_id: str, caption: str, png: Path, silent: bool) -> None:
    with open(png, "rb") as f:
        r = requests.post(f"https://api.telegram.org/bot{token}/sendPhoto",
                          data={"chat_id": chat_id, "caption": caption, "parse_mode": "HTML",
                                "disable_notification": silent},
                          files={"photo": f}, timeout=60)
    r.raise_for_status()


def send_text(token: str, chat_id: str, text: str) -> None:
    r = requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                      data={"chat_id": chat_id, "text": text, "parse_mode": "HTML"}, timeout=60)
    r.raise_for_status()


# ---------- alert text + chart ----------

def fmt(x: float) -> str:
    return f"{x:.5f}" if x < 20 else f"{x:,.2f}"


def caption(symbol: str, z: d.Zone, kind: str, dist: float, last: float) -> str:
    top, bot = (z.range_top, z.range_bottom) if kind == "range" else (z.top, z.bottom)
    side = "SUPPLY (bearish)" if z.direction == "bearish" else "DEMAND (bullish)"
    where = "price is INSIDE" if dist == 0 else f"{dist:.1f} avg 4H candles away"
    return (
        f"<b>{symbol.replace('_', '')} 4H {kind.upper()} zone</b>\n"
        f"{side}\n"
        f"Zone: {fmt(bot)} - {fmt(top)}\n"
        f"Refined: {fmt(z.bottom)} - {fmt(z.top)} | Range: {fmt(z.range_bottom)} - {fmt(z.range_top)}\n"
        f"Formed: {z.time:%d %b %H:%M} NY\n"
        f"Confluences {z.score}/3: {', '.join(z.confluences)}\n"
        f"Price {fmt(last)}, {where}"
    )


def chart(df: pd.DataFrame, z: d.Zone, symbol: str, out: Path) -> Path:
    view = df.iloc[max(0, z.idx - 40):]
    if len(view) > 160:
        view = df.tail(160)
    col = "#c0392b" if z.direction == "bearish" else "#1e8449"
    where = view.index >= z.time
    fills = [dict(y1=z.range_bottom, y2=z.range_top, where=where, alpha=0.12, color=col),
             dict(y1=z.bottom, y2=z.top, where=where, alpha=0.35, color=col)]
    mpf.plot(view, type="candle", style="yahoo", fill_between=fills, figsize=(12, 6),
             title=f"{symbol.replace('_', '')} 4H  {z.direction} zone {z.time:%d %b %H:%M}",
             savefig=dict(fname=out, dpi=100, bbox_inches="tight"))
    return out


# ---------- state ----------

def load_state() -> dict:
    return json.loads(STATE_FILE.read_text()) if STATE_FILE.exists() else {}


def save_state(state: dict) -> None:
    STATE_FILE.write_text(json.dumps(state, indent=1, sort_keys=True))


def alert_key(symbol: str, z: d.Zone, kind: str) -> str:
    return f"{symbol}|{z.time.isoformat()}|{z.direction}|{kind}"


# ---------- schedule ----------

CLOSE_HOURS_NY = {17, 21, 1, 5, 9, 13}   # 4H candle closes, New York time
DAILY_CLOSE_NY = 17


def run_kind(now: datetime | None = None) -> str | None:
    """'daily', '4h' or None (not just after a 4H close). GitHub runs the job at :05 of
    the UTC hours that match NY closes in both summer and winter time; this picks the right ones."""
    ny = (now or datetime.now(timezone.utc)).astimezone(pd.Timestamp.now(tz="America/New_York").tz)
    if ny.hour not in CLOSE_HOURS_NY or ny.minute > 50:
        return None
    # FX is shut from Friday 17:00 to Sunday 17:00 NY; first close of the week is Sunday 21:00
    if ny.weekday() == 5 or (ny.weekday() == 6 and ny.hour < 21):
        return None
    return "daily" if ny.hour == DAILY_CLOSE_NY else "4h"


def briefing(rows: list[tuple[str, d.Zone, str, float]]) -> str:
    if not rows:
        return "<b>Daily POI briefing</b>\nNo live zones within range for tomorrow."
    lines = ["<b>Daily POI briefing</b> (zones within 5 avg 4H candles)"]
    for sym, z, kind, dist in sorted(rows, key=lambda r: (-r[1].score, r[3])):
        top, bot = (z.range_top, z.range_bottom) if kind == "range" else (z.top, z.bottom)
        side = "supply" if z.direction == "bearish" else "demand"
        lines.append(f"• {sym.replace('_', '')} {side} {kind} {fmt(bot)}-{fmt(top)}, "
                     f"{z.score}/3 {'+'.join(z.confluences)}, {dist:.1f} away")
    return "\n".join(lines)


# ---------- main ----------

def scan(symbol: str, df: pd.DataFrame, state: dict, send) -> int:
    zones = d.detect(df)
    last = float(df["close"].iloc[-1])
    sent = 0
    for z, kind, dist in d.alerts(df, zones):
        key = alert_key(symbol, z, kind)
        if key in state:
            continue
        text = caption(symbol, z, kind, dist, last)
        png = chart(df, z, symbol, Path(f"/tmp/{symbol}_{z.idx}_{kind}.png"))
        send(text, png)
        state[key] = datetime.now(timezone.utc).isoformat(timespec="minutes")
        sent += 1
    return sent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", help="test on a TradingView CSV instead of live prices")
    ap.add_argument("--symbol", default="TEST")
    ap.add_argument("--dry-run", action="store_true", help="print alerts, send nothing, save nothing")
    ap.add_argument("--kind", choices=["auto", "daily", "4h"], default="auto")
    a = ap.parse_args()

    kind = run_kind() if a.kind == "auto" else a.kind
    if kind is None:
        print("Not just after a 4H close in New York time: nothing to do.")
        return
    silent = kind == "4h"

    if a.dry_run:
        def send(text, png):
            print("-" * 40, f"\n{text}\n[chart: {png}]")
        def say(text):
            print("=" * 40, f"\n{text}")
    else:
        token = os.environ["TELEGRAM_TOKEN"]
        chat = telegram_chat_id(token)
        def send(text, png):
            send_photo(token, chat, text, png, silent)
        def say(text):
            send_text(token, chat, text)

    state = {} if a.dry_run else load_state()
    if a.csv:
        markets = [(a.symbol, load_csv(a.csv))]
    else:
        names = [s.split("#")[0].strip() for s in (HERE / "markets.txt").read_text().splitlines()]
        td_key = os.environ.get("TWELVEDATA_KEY")
        if td_key:
            fetch = lambda s: fetch_twelvedata(s, td_key)
        else:
            fetch = lambda s: fetch_oanda(s, os.environ["OANDA_TOKEN"])
        markets = []
        for i, s in enumerate(filter(None, names)):
            if td_key and i:
                time.sleep(8)  # free plan: 8 requests a minute
            try:
                df = fetch(s)
                markets.append((s, df))
                print(f"{s}: {len(df)} candles, last {df.index[-1]}; "
                      f"weekend candles: {int(((df.index.dayofweek == 5) | (df.index.dayofweek == 6) & (df.index.hour < 17)).sum())}")
            except Exception as e:  # one bad market must not stop the others
                print(f"{s}: could not download ({e})")

    if kind == "daily":
        say(briefing([(s, z, k, dist) for s, df in markets for z, k, dist in d.alerts(df)]))
    total = sum(scan(s, df, state, send) for s, df in markets)
    print(f"{kind} run: {len(markets)} markets scanned, {total} new alerts")
    if not a.dry_run:
        save_state(state)


if __name__ == "__main__":
    main()
