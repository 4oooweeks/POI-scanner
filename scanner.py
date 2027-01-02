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
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import mplfinance as mpf

import edgelab
import learn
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


def to_4h(h1: pd.DataFrame, now: pd.Timestamp | None = None, calendar: str = "ny") -> pd.DataFrame:
    """Build 4H candles from 1H candles, aligned like TradingView/OANDA:
    New York wall-clock bins 17-21, 21-01, 01-05, 05-09, 09-13, 13-17. Unfinished last candle dropped."""
    if calendar == "utc":  # crypto: trades 24/7, TradingView 4H candles start at 00:00 UTC
        utc = h1.index.tz_convert("UTC").tz_localize(None)
        out = h1.set_axis(utc).resample("4h").agg(
            {"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
        now = (now or pd.Timestamp.now(tz="UTC")).tz_convert("UTC").tz_localize(None)
        out = out[out.index + pd.Timedelta(hours=4) <= now]
        out.index = out.index.tz_localize("UTC")
        return out.tail(CANDLES)
    ny = h1.index.tz_convert("America/New_York").tz_localize(None)  # wall clock handles summer/winter time
    h1 = h1.set_axis(ny)
    # FX is closed Fri 17:00 to Sun 17:00 New York: drop any stray weekend ticks so candles match TradingView
    wd, hr = h1.index.day_of_week, h1.index.hour
    h1 = h1[~((wd == 5) | ((wd == 4) & (hr >= 17)) | ((wd == 6) & (hr < 17)))]
    # Jan 2 (Otto, GBPJPY spike): Christmas and New Year's Day sessions are junk on free feeds; FXCM has no candles
    sess = (h1.index + pd.Timedelta(hours=7))
    h1 = h1[~(((sess.month == 12) & (sess.day == 25)) | ((sess.month == 1) & (sess.day == 1)))]
    out = h1.resample("4h", offset="1h").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    now = (now or pd.Timestamp.now(tz="America/New_York")).tz_convert("America/New_York").tz_localize(None)
    out = out[out.index + pd.Timedelta(hours=4) <= now]
    out.index = out.index.tz_localize("America/New_York", ambiguous=False, nonexistent="shift_forward")
    return out.tail(CANDLES)


COINBASE = {"BTC_USD", "ETH_USD", "XRP_USD", "SOL_USD", "DOGE_USD", "ADA_USD", "LINK_USD", "AVAX_USD"}   # BNB, TRX: not on Coinbase


def fetch_coinbase(symbol: str, hours: int = 2100) -> pd.DataFrame:
    """Dec 30 (Otto): crypto from Coinbase, the feed his crypto charts use. Free public API, no key.
    1H candles (max 300 per request), turned into UTC-aligned 4H candles like TradingView."""
    import time as _t
    end = pd.Timestamp.now(tz="UTC").floor("h")
    rows = []
    while hours > 0:
        n = min(300, hours)
        start = end - pd.Timedelta(hours=n)
        r = requests.get(f"https://api.exchange.coinbase.com/products/{symbol.replace('_', '-')}/candles",
                         params={"granularity": 3600, "start": start.isoformat(), "end": end.isoformat()},
                         headers={"User-Agent": "poi-scanner"}, timeout=30)
        r.raise_for_status()
        rows += r.json()   # [time, low, high, open, close, volume], newest first
        end, hours = start, hours - n
        _t.sleep(0.2)
    if not rows:
        raise RuntimeError(f"Coinbase: no candles for {symbol}")
    df = pd.DataFrame(rows, columns=["time", "low", "high", "open", "close", "volume"]).drop_duplicates("time")
    df.index = pd.to_datetime(df.pop("time"), unit="s", utc=True)
    return to_4h(df[["open", "high", "low", "close"]].astype(float).sort_index(), calendar="utc")


def fetch_twelvedata(symbol: str, key: str, calendar: str = "ny") -> pd.DataFrame:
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
    if os.environ.get("EXPORT_DIR"):
        Path(os.environ["EXPORT_DIR"]).mkdir(parents=True, exist_ok=True)
        df.to_csv(Path(os.environ["EXPORT_DIR"]) / f"{symbol}_1h.csv")
    return to_4h(df[["open", "high", "low", "close"]].astype(float), calendar=calendar)


# FXCM (Dec 26, Otto): his broker. Zones, wicks and mitigation should match the chart he trades on.
# Socket REST API: open a socket.io session (polling handshake is enough), then call the REST endpoints
# with "Bearer <session id><token>". A demo-account token works (Trading Station Web > Token Management).
FXCM_HOST = os.environ.get("FXCM_HOST") or "https://api-demo.fxcm.com"
_FXCM: dict = {}


def _fxcm_session(token: str) -> tuple[str, dict]:
    if _FXCM.get("sid"):
        return _FXCM["sid"], _FXCM["offers"]
    r = requests.get(f"{FXCM_HOST}/socket.io/", params={"EIO": 3, "transport": "polling", "access_token": token}, timeout=30)
    r.raise_for_status()
    m = re.search(r'"sid"\s*:\s*"([^"]+)"', r.text)
    if not m:
        raise RuntimeError(f"FXCM handshake: no session id ({r.text[:120]})")
    sid = m.group(1)
    h = {"Authorization": f"Bearer {sid}{token}", "Accept": "application/json"}
    o = requests.get(f"{FXCM_HOST}/trading/get_model", params={"models": "Offer"}, headers=h, timeout=30)
    o.raise_for_status()
    offers = {x["currency"].replace("/", "_"): x["offerId"] for x in o.json().get("offers", [])}
    if not offers:
        raise RuntimeError("FXCM: no offers returned (token not active?)")
    _FXCM.update(sid=sid, offers=offers, headers=h)
    return sid, offers


def fetch_fxcm(symbol: str, token: str) -> pd.DataFrame:
    """1H bid candles from FXCM (what its TradingView feed shows), turned into New York-aligned 4H candles."""
    _, offers = _fxcm_session(token)
    if symbol not in offers:
        raise RuntimeError(f"FXCM has no {symbol}")
    r = requests.get(f"{FXCM_HOST}/candles/{offers[symbol]}/H1", params={"num": 2000}, headers=_FXCM["headers"], timeout=60)
    r.raise_for_status()
    rows = r.json().get("candles") or []
    if not rows:
        raise RuntimeError(f"FXCM: no candles for {symbol}")
    # [time, bidopen, bidclose, bidhigh, bidlow, askopen, askclose, askhigh, asklow, tickqty]
    df = pd.DataFrame([(c[0], c[1], c[3], c[4], c[2]) for c in rows], columns=["time", "open", "high", "low", "close"])
    df.index = pd.to_datetime(df.pop("time"), unit="s", utc=True)
    return to_4h(df.astype(float).sort_index())


# Indices: Twelve Data's free plan has none, so use Yahoo futures (trade ~23h like CFDs).
# GER40: no free 24h feed, so the cash DAX (09:00-17:30 Frankfurt) is used; overnight moves show as gaps.
YAHOO = {"US500": "ES=F", "US100": "NQ=F", "US30": "YM=F", "GER40": "^GDAXI"}


def fetch_yahoo(symbol: str) -> pd.DataFrame:
    import yfinance as yf
    h1 = yf.Ticker(YAHOO[symbol]).history(period="180d", interval="1h", auto_adjust=False)
    if h1.empty:
        raise RuntimeError("Yahoo returned no data")
    h1 = h1.rename(columns=str.lower)[["open", "high", "low", "close"]].astype(float)
    return to_4h(h1, calendar="ny")


# Index CFDs from Dukascopy's free datafeed: ~23h a day like your broker's CFDs.
DUKA = {"GER40": "DEUIDXEUR", "US500": "USA500IDXUSD", "US100": "USATECHIDXUSD", "US30": "USA30IDXUSD"}
DUKA_DAYS = 130


_DUKA_DEADLINE = [0.0]


def _duka_get(path: str) -> bytes:
    """One Dukascopy file (LZMA). Empty bytes when missing. Gives up fast when the feed is down,
    so a slow feed can never hold up the FX or crypto alerts."""
    if time.time() > _DUKA_DEADLINE[0]:
        raise RuntimeError("Dukascopy too slow, skipped this run")
    for attempt in range(2):
        try:
            r = requests.get(f"https://datafeed.dukascopy.com/datafeed/{path}", timeout=(5, 15),
                             headers={"User-Agent": "Mozilla/5.0"})
            if r.status_code == 200:
                return r.content
            if r.status_code == 404:
                return b""
        except requests.ConnectTimeout:
            raise RuntimeError("Dukascopy not reachable, skipped this run")
        except requests.RequestException:
            pass
        time.sleep(1)
    return b""


def _duka_rows(blob: bytes, t0: pd.Timestamp, scale: int) -> list[tuple]:
    import lzma, struct
    if not blob:
        return []
    raw = lzma.decompress(blob)
    out = []
    for i in range(0, len(raw), 24):
        sec, o, c, lo, hi, vol = struct.unpack(">5if", raw[i:i + 24])
        if vol > 0:  # no volume = market closed, skip the flat filler candles
            out.append((t0 + pd.Timedelta(seconds=sec), o / scale, hi / scale, lo / scale, c / scale))
    return out


def fetch_dukascopy(symbol: str) -> pd.DataFrame:
    """Hourly candles: monthly files for past months, daily minute files for this month."""
    inst = DUKA[symbol]
    _DUKA_DEADLINE[0] = time.time() + 120  # at most 2 minutes per market
    now = pd.Timestamp.now(tz="UTC")
    rows = []
    month0 = (now - pd.Timedelta(days=DUKA_DAYS)).replace(day=1).normalize()
    m = month0
    this_month = now.replace(day=1).normalize()
    while m < this_month:
        blob = _duka_get(f"{inst}/{m.year}/{m.month - 1:02d}/BID_candles_hour_1.bi5")
        if blob:
            rows += _duka_rows(blob, m, 1000)
        else:  # monthly file not ready: fall back to that month's daily files
            d0 = m
            while d0.month == m.month:
                rows += _duka_rows(_duka_get(f"{inst}/{d0.year}/{d0.month - 1:02d}/{d0.day:02d}/BID_candles_min_1.bi5"), d0, 1000)
                d0 += pd.Timedelta(days=1)
        m = (m + pd.Timedelta(days=32)).replace(day=1)
    d0 = this_month
    while d0 <= now:
        rows += _duka_rows(_duka_get(f"{inst}/{d0.year}/{d0.month - 1:02d}/{d0.day:02d}/BID_candles_min_1.bi5"), d0, 1000)
        d0 += pd.Timedelta(days=1)
    if not rows:
        raise RuntimeError("Dukascopy returned no data")
    df = pd.DataFrame(rows, columns=["time", "open", "high", "low", "close"]).set_index("time").sort_index()
    h1 = df.resample("1h").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    return to_4h(h1, calendar="ny")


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


SYDNEY = "Australia/Sydney"


def today_sydney():
    from zoneinfo import ZoneInfo
    return datetime.now(ZoneInfo(SYDNEY)).date()


def date_header(day) -> str:
    """Dec 11 (Otto): 'POIs for 11th of December' before the charts."""
    n = day.day
    suf = "th" if 11 <= n % 100 <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"POIs for {n}{suf} of {day:%B}"


def send_photo(token: str, chat_id: str, caption: str, png: Path, silent: bool) -> None:
    with open(png, "rb") as f:
        r = requests.post(f"https://api.telegram.org/bot{token}/sendPhoto",
                          data={"chat_id": chat_id, "caption": caption, "disable_notification": silent},
                          files={"photo": f}, timeout=60)
    if not r.ok:
        raise RuntimeError(f"Telegram sendPhoto failed: {r.text}")


def send_album(token: str, chat_id: str, items: list[tuple[str, Path]]) -> None:
    """Charts as Telegram albums (10 per album), each captioned with the pair only."""
    for i in range(0, len(items), 10):
        chunk = items[i:i + 10]
        if len(chunk) == 1:
            send_photo(token, chat_id, chunk[0][0], chunk[0][1], False)
            continue
        media = [{"type": "photo", "media": f"attach://p{j}", "caption": cap} for j, (cap, _) in enumerate(chunk)]
        for attempt in range(3):
            if i or attempt:
                time.sleep(4)   # Telegram allows ~20 photos a minute per chat
            files = {f"p{j}": open(png, "rb") for j, (_, png) in enumerate(chunk)}
            try:
                r = requests.post(f"https://api.telegram.org/bot{token}/sendMediaGroup",
                                  data={"chat_id": chat_id, "media": json.dumps(media)}, files=files, timeout=120)
            finally:
                for f in files.values():
                    f.close()
            if r.status_code != 429:
                break
            time.sleep(r.json().get("parameters", {}).get("retry_after", 30))
        if not r.ok:
            raise RuntimeError(f"Telegram sendMediaGroup failed: {r.text}")


def send_text(token: str, chat_id: str, text: str, silent: bool = False) -> None:
    chunks, cur = [], ""
    for line in text.splitlines():  # Telegram limit is 4096 characters per message
        if len(cur) + len(line) + 1 > 4000:
            chunks.append(cur)
            cur = ""
        cur += line + "\n"
    chunks.append(cur)
    for c in filter(str.strip, chunks):
        r = requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                          data={"chat_id": chat_id, "text": c, "disable_notification": silent}, timeout=60)
        if not r.ok:
            raise RuntimeError(f"Telegram sendMessage failed: {r.text}")


# ---------- alert text + chart ----------

def fmt(x: float) -> str:
    return f"{x:.5f}" if x < 20 else f"{x:,.2f}"


def caption(symbol: str, z: d.Zone, kind: str, dist: float, last: float) -> str:
    return f"{symbol.replace('_', '')} 4H POI spotted."


# Otto's TradingView colours (Dec 8): white background, navy bearish bodies, white bullish bodies
# with navy outline and wicks, light grey zone boxes.
NAVY = "#001964"   # Dec 26 (Otto): bearish candles #001964 (was #0c3299)
WICK, EDGE = "#000000", "#000000"   # Dec 31 (Otto): black wicks and outlines, like his TradingView
GRID, AXIS_TXT, FRAME = "#f0f3fa", "#787b86", "#e0e3eb"   # TradingView light theme
STYLE = mpf.make_mpf_style(
    base_mpf_style="default",
    marketcolors=mpf.make_marketcolors(up="#ffffff", down=NAVY, edge={"up": EDGE, "down": EDGE}, wick=WICK, ohlc=NAVY),
    facecolor="#ffffff", figcolor="#ffffff", edgecolor=FRAME, gridstyle="", y_on_right=True,
    rc={"axes.labelcolor": AXIS_TXT, "xtick.color": AXIS_TXT, "ytick.color": AXIS_TXT, "axes.edgecolor": FRAME,
        "text.color": "#131722", "font.size": 10, "font.family": "DejaVu Sans", "axes.linewidth": 0.8},
)
ZONE_GREY = "#9ea3ad"
# Dec 31 (Otto: "the charts still look really bad"): the same colours as his TradingView indicator
DEMAND, SUPPLY = "#089981", "#f23645"
DEMAND_LINE, SUPPLY_LINE = "#089981", "#f23645"
GRADE_TXT = {"A+": "pro trend · chain · sweep or flip", "A": "pro trend · chain", "B": "pro trend", "C": "counter trend"}


PRO_FILL, PRO_EDGE = "#dcf2e2", "#6cc28a"   # Dec 11 (Otto): pro-trend zones green, counter-trend grey
BOX_FILL, BOX_EDGE, LINE_GREY, X_RED, LABEL_GREY = "#f2f2f4", "#c9ccd3", "#8c9199", "#b22833", "#4a4f57"


def decimals(symbol: str, price: float) -> int:
    s = symbol.upper()
    if "JPY" in s:
        return 3
    if s.startswith("XAU") or s in ("US500", "US100", "US30", "GER40"):
        return 2 if s.startswith("XAU") else 1
    if "_" in s and len(s) == 7 and not s.endswith("USD") or s in ("EUR_USD", "GBP_USD", "AUD_USD", "NZD_USD"):
        return 5
    return 2 if price >= 100 else 4 if price >= 1 else 5


def tv_dress(ax, view: pd.DataFrame, symbol: str, right: int) -> None:
    """Dec 26 (Otto: screenshots too blank): TradingView look. Symbol header with the last candle's OHLC,
    price scale on the right, light grid, dates along the bottom, dotted last-price line with its price tag."""
    from matplotlib.ticker import FuncFormatter, MaxNLocator
    last, prev = view.iloc[-1], view.iloc[-2]
    dp = decimals(symbol, float(last["close"]))
    f = lambda v: f"{v:,.{dp}f}"
    ax.yaxis.set_major_locator(MaxNLocator(nbins=9))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f(v)))
    ax.tick_params(axis="both", length=0, labelsize=9, colors=AXIS_TXT, pad=6)
    for side in ("top", "left"):
        ax.spines[side].set_visible(False)
    ch = float(last["close"] - prev["close"])
    col = "#089981" if ch >= 0 else "#f23645"
    name = symbol.replace("_", "")
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + (hi - lo) * 0.13)   # headroom so the header never sits on the candles
    ax.text(0.006, 0.985, f"{name} · 4H", transform=ax.transAxes, ha="left", va="top",
                   fontsize=13, fontweight="bold", color="#131722", zorder=6)
    c = float(last["close"])
    ax.axhline(c, color="#131722", lw=0.8, ls=(0, (1, 2)), zorder=2)   # Dec 26 (Otto): black, not red/green
    ax.annotate(f(c), xy=(1, c), xycoords=("axes fraction", "data"), xytext=(4, 0), textcoords="offset points",
                ha="left", va="center", fontsize=9, color="#ffffff", fontweight="bold", annotation_clip=False,
                bbox={"boxstyle": "square,pad=0.3", "fc": "#131722", "ec": "#131722"}, zorder=7)
    ax.text(0.995, 0.012, "Omentis · POI scanner", transform=ax.transAxes, ha="right", va="bottom",
            fontsize=8, color="#b2b5be", zorder=6)


def chart(df: pd.DataFrame, zones, symbol: str, out: Path) -> Path:
    """One chart of the pair with every given zone, drawn like Otto's TradingView charts (Dec 10):
    grey 4H boxes, the liquidity each zone swept (line + red x), the zone it chains from
    (lighter grey box up to where price reached it) and LQ resting in front (line + red x)."""
    from matplotlib.patches import Rectangle
    zones = [zones] if isinstance(zones, d.Zone) else list(zones)
    first = min([z.idx for z in zones] + [z.chain_from.idx for z in zones if z.chain_from is not None]
                + [z.sweep_idx for z in zones if z.sweep])
    view = df.iloc[max(0, min(first - 8, len(df) - 90)):].tail(140)   # Dec 31: fewer, wider candles
    off = len(df) - len(view)                 # df position -> chart x
    x = lambda i: max(i - off, 0)
    right = len(view) + max(8, len(view) // 6)  # empty space on the right, like TradingView
    fig, axes = mpf.plot(view, type="candle", style=STYLE, figsize=(12, 7), ylabel="", returnfig=True,
                         xlim=(-1, right), datetime_format="%d %b", xrotation=0, tight_layout=True,
                         scale_padding={"left": 0.25, "right": 0.9, "top": 0.6, "bottom": 0.5})
    ax = axes[0]
    # Dec 30 (Otto: US100 zone not on the chart): zoom out so every zone and its range box is in view
    zlo = min([view["low"].min()] + [min(z.bottom, z.range_bottom) for z in zones])
    zhi = max([view["high"].max()] + [max(z.top, z.range_top) for z in zones])
    pad = (zhi - zlo) * 0.05
    ax.set_ylim(zlo - pad, zhi + pad)
    tv_dress(ax, view, symbol, right)
    span = view["high"].max() - view["low"].min()

    def box(i0, i1, lo, hi, col, alpha=1.0, label=None, z=0):
        ax.add_patch(Rectangle((x(i0) - 0.5, lo), x(i1) - x(i0) + 0.5, hi - lo, facecolor=col, edgecolor=col,
                               lw=0.9, alpha=alpha, zorder=z))
        ax.add_patch(Rectangle((x(i0) - 0.5, lo), x(i1) - x(i0) + 0.5, hi - lo, facecolor="none", edgecolor=col,
                               lw=0.9, alpha=min(1, alpha * 6), zorder=z))
        if label:
            ax.text(x(i1) - 1, (lo + hi) / 2, label, ha="right", va="center", fontsize=10, fontweight="bold",
                    color=col, alpha=0.9, zorder=3)

    def liq(i0, i1, price, below):
        ax.plot([x(i0), x(i1)], [price, price], color=LINE_GREY, lw=0.8, zorder=2)
        ax.text((x(i0) + x(i1)) / 2, price + (-1 if below else 1) * span * 0.012, "x", color=X_RED,
                ha="center", va="top" if below else "bottom", fontsize=9, style="italic", zorder=3)

    dp = decimals(symbol, float(view["close"].iloc[-1]))
    def tag(price, text, col):   # a price tag on the right scale, like TradingView
        ax.annotate(text, xy=(1, price), xycoords=("axes fraction", "data"), xytext=(4, 0), textcoords="offset points",
                    ha="left", va="center", fontsize=8.5, color="#ffffff", fontweight="bold", annotation_clip=False,
                    bbox={"boxstyle": "square,pad=0.3", "fc": col, "ec": col}, zorder=8)

    end = len(df) + max(6, len(view) // 8)
    zones = sorted(zones, key=lambda q: q.idx)   # Dec 11 (Otto): newest zone drawn on top, never hidden by an older one
    best = max(zones, key=lambda q: ({"A+": 4, "A": 3, "B": 2, "C": 1}[d.grade(q)], q.idx))
    for rank, z in enumerate(zones):
        bear = z.direction == "bearish"
        col = DEMAND if not bear else SUPPLY
        if z.chain_from is not None:
            o = z.chain_from
            box(o.idx, max(z.chain_touch, o.idx + 1), o.bottom, o.top, "#9ea3ad", alpha=0.12)
        if z.sweep and z.sweep_at >= 0:
            liq(z.sweep_idx, z.sweep_at, z.sweep_price, below=not bear)
        if z.lq and z.lq_idx >= 0:
            liq(z.lq_idx, min(len(df) - 1, z.lq_idx + 12), z.lq_price, below=not bear)
        box(min(z.idx, z.extreme_idx if z.extreme_idx is not None else z.idx), end, z.bottom, z.top, col,
            alpha=0.10 if z is best else 0.07, label="4H", z=0.1 + rank * 0.01)
    # Dec 31 (Otto: Omentis suggests TP and SL): the best zone's plan, solid lines from the zone to the right edge
    try:
        p = d.trade_plan(df, best)
        a0 = x(best.idx)
        for price, col, txt, w in ((p["sl"], SUPPLY_LINE, "SL", 1.4), (p["tp"], DEMAND_LINE, "TP", 1.4), (p["entry"], "#131722", "Entry", 0.9)):
            if price is None:
                continue
            ax.plot([a0, x(end)], [price, price], color=col, lw=w, zorder=4)
            tag(price, f"{txt} {price:,.{dp}f}", col)
        if p["tp"] is not None and p["rr"] is not None:
            ax.text(x(end) - 1, p["tp"], f"{p['rr']:.1f}R", ha="right", va="bottom" if best.direction == "bullish" else "top",
                    fontsize=9.5, fontweight="bold", color=DEMAND_LINE, zorder=5)
        g = d.grade(best)
        ax.text(0.006, 0.93, f"{g}  {'Long' if best.direction == 'bullish' else 'Short'}  ·  {GRADE_TXT[g]}", transform=ax.transAxes,
                ha="left", va="top", fontsize=10, fontweight="bold", color=DEMAND_LINE if g in ("A+", "A") else "#787b86", zorder=6)
    except Exception as e:
        print(f"[chart] {symbol}: no trade plan ({e})")
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor="#ffffff", pad_inches=0.15)
    import matplotlib.pyplot as plt
    plt.close(fig)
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


def run_kind_crypto(now: datetime | None = None) -> str | None:
    """Crypto 4H candles close at 00, 04, 08, 12, 16, 20 UTC, every day. Daily close = 00:00 UTC."""
    u = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    if u.hour % 4 or u.minute > 50:
        return None
    return "daily" if u.hour == 0 else "4h"


def latest_close(calendar: str, now: datetime | None = None) -> tuple[datetime, str] | None:
    """The most recent 4H close for this calendar (within the last 4 hours) and its kind.
    GitHub often starts scheduled runs up to an hour late, or skips one; the scanner therefore
    processes the latest close it hasn't handled yet instead of needing to start on time."""
    now = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    hour = now.replace(minute=0, second=0, microsecond=0)
    for back in range(4):
        t = hour - pd.Timedelta(hours=back)
        k = run_kind_crypto(t) if calendar == "utc" else run_kind(t)
        if k:
            return t, k
    return None


BRIEF_HOUR_NY = 0      # Dec 23 (Otto): notifications at midnight New York, never earlier
BRIEF_WINDOW_H = 6     # GitHub cron starts late or drops runs: later backup runs may still send until 06:00 NY


def brief_day(calendar: str, now: datetime | None = None) -> str | None:
    """The New York date whose midnight batch is due now, or None. Never before 00:00 NY.
    FX/indices: Monday to Friday NY dates (markets shut on the weekend); crypto: every day."""
    ny = (now or datetime.now(timezone.utc)).astimezone(pd.Timestamp.now(tz="America/New_York").tz)
    if not (BRIEF_HOUR_NY <= ny.hour < BRIEF_HOUR_NY + BRIEF_WINDOW_H):
        return None
    if calendar != "utc" and ny.weekday() >= 5:
        return None
    return ny.date().isoformat()


# group -> (Telegram token secret, calendar)
GROUPS = {
    "fx": ("TELEGRAM_TOKEN", "ny"),
    "indices": ("TELEGRAM_TOKEN", "ny"),          # same "CFD POI scanner" bot as FX
    "crypto": ("TELEGRAM_TOKEN_CRYPTO", "utc"),
    "side": ("TELEGRAM_TOKEN_CRYPTO", "ny"),       # Dec 11 (Otto): other FX pairs moved to the crypto bot
}
# Side feed: buzzes, no daily album, only sweep + chain zones. Falls back to the main bot
# (captions start with "Side") until a TELEGRAM_TOKEN_SIDE secret exists.
SIDE_GROUPS = {"side", "crypto"}   # Dec 11: the crypto bot shows "pairs of interest" = sweep + chain zones
SIDE_FALLBACK = "TELEGRAM_TOKEN"


def side_zone(z: d.Zone) -> bool:
    """Side and crypto feeds: same zones as the main feed. Dec 30 (Otto): removed the Dec 10 sweep + chain only
    rule, it hid his AUDJPY, XRP and ETH zones (LQ in front + pro trend). The scanner's learning ranks them now."""
    return True


def read_markets(path: Path = HERE / "markets.txt") -> dict[str, list[str]]:
    """markets.txt: [fx] / [indices] / [crypto] headers, one market per line, # = off."""
    groups: dict[str, list[str]] = {}
    cur = "fx"
    for line in path.read_text().splitlines():
        line = line.split("#")[0].strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            cur = line[1:-1].strip().lower()
            continue
        groups.setdefault(cur, []).append(line)
    return groups


GREETING = "Hi Otto, here are your POIs of interest today"
HP_CONFLUENCES = {"sweep", "chain", "LQ"}   # LQ in front added Dec 9 (Otto: HP confluence)


def pair_groups(items: list[tuple[str, Path]]) -> list[tuple[str, list]]:
    """Charts grouped for one Telegram message each: EURxxx, then xxxUSD, then the rest."""
    groups = {"EUR": [], "USD": [], "Other": []}
    for cap, png in items:
        key = "EUR" if cap.startswith("EUR") else "USD" if cap.endswith("USD") else "Other"
        groups[key].append((cap, png))
    return [(k, v) for k, v in groups.items() if v]


HP_SET = ("sweep", "chain", "LQ")


def hp_rank(zones, df: pd.DataFrame | None = None) -> tuple:
    """Dec 11 (Otto): charts go out from most HP to least HP. A pair ranks by its best zone:
    not too large, then HP confluences (sweep, chain, LQ in front), then pro-trend, then all confluences, then nearest."""
    last = float(df["close"].iloc[-1]) if df is not None else 0.0
    rng = d.avg_range(df) if df is not None else 1.0
    def key(z):
        dist = max((z.bottom - last) if z.direction == "bearish" else (last - z.top), 0.0) / rng if df is not None else 0
        # Dec 26: zones still too large after refining go last
        return (not z.large, sum(c in HP_SET for c in z.confluences), z.trend == "pro", z.score, -dist)
    return max(key(z) for z in zones)


def tier(z) -> int:
    """Dec 30 (Otto): cleanest first. Backtests: pro trend + sweep + chain won 80% (+1.76R).
    3 = pro trend + sweep + chain, 2 = pro trend + sweep or chain, 1 = the rest, 0 = still too large."""
    if z.large:
        return 0
    if z.trend == "pro" and z.sweep and z.chain:
        return 3
    if z.trend == "pro" and (z.sweep or z.chain):
        return 2
    return 1


TIER_TAG = {3: "A+ ", 2: "A ", 1: "", 0: ""}


MAX_PER_CHART = 2   # Dec 30 (Otto): 2 zones max per chart
PER_SIDE = 2   # Otto, Dec 10: up to 2 supply zones above and 2 demand zones below


def daily_pois(df: pd.DataFrame) -> list[d.Zone]:
    """Otto's POIs of interest (rules from his Dec 9 ground-truth charts): zones with a confluence
    that price has not traded past (far edge), on the right side of price or price inside,
    the nearest PER_SIDE on each side within PROXIMITY_CANDLES avg 4H ranges of price; swing-extreme zones first."""
    last = float(df["close"].iloc[-1])
    rng = d.avg_range(df)
    out = []
    for z in d.detect(df):
        if z.score == 0 or z.mitigated_idx is not None or z.invalid_idx is not None or z.used_idx is not None or z.end_idx + 2 > len(df) - 1:   # Dec 11 (Otto): unmitigated only   # C3 closed = zone exists
            continue
        if (z.direction == "bearish" and z.top < last) or (z.direction == "bullish" and z.bottom > last):
            continue
        dist = max((z.bottom - last) if z.direction == "bearish" else (last - z.top), 0.0)
        if dist > d.PROXIMITY_CANDLES * rng:   # Dec 14 (Otto's review): far zones are "valid but irrelevant for the day"
            continue
        out.append((dist, z))
    pick = []
    for side in ("bearish", "bullish"):
        near = sorted((o for o in out if o[1].direction == side), key=lambda o: o[0])[:PER_SIDE]
        pick += [z for _, z in sorted(near, key=lambda o: (not o[1].extreme, o[0]))]
    return pick


def nearest(df: pd.DataFrame) -> list[tuple[d.Zone, float]]:
    """Every live zone (untouched, >= 1 confluence) with its distance in average 4H candles, any distance."""
    rng = d.avg_range(df)
    last = float(df["close"].iloc[-1])
    out = []
    for z in d.detect(df):
        if z.mitigated_idx is not None or z.score == 0 or z.end_idx + 2 >= len(df) - 1:
            continue
        dist = (last - z.top) if z.direction == "bullish" else (z.bottom - last)
        out.append((z, max(dist, 0.0) / rng))
    return out


def closest_text(rows: list[tuple[str, d.Zone, float]], n: int = 10) -> str:
    if not rows:
        return "Closest POIs\nNo live zones."
    lines = ["Closest POIs to price"]
    for i, (sym, z, dist) in enumerate(sorted(rows, key=lambda r: r[2])[:n], 1):
        side = "supply" if z.direction == "bearish" else "demand"
        where = "price inside" if dist == 0 else f"{dist:.1f} candles away"
        lines.append(f"{i}. {sym.replace('_', '')} {side} {fmt(z.bottom)}-{fmt(z.top)} · {where}")
    return "\n".join(lines)


# With an OANDA token, FX and indices use OANDA itself: same prices as Otto's TradingView OANDA charts.
OANDA_NAMES = {"GER40": "DE30_EUR", "US500": "SPX500_USD", "US100": "NAS100_USD", "US30": "US30_USD"}


def fetch_market(symbol: str, group: str, calendar: str, td_key: str | None) -> pd.DataFrame:
    # Dec 30: FXCM candles fetched by fxcm_fetch.py (ForexConnect, Otto's demo login), same feed as his charts
    fdir = Path(os.environ.get("FXCM_DIR", "fxcm"))
    if group in ("fx", "side") and (fdir / f"{symbol}.csv").exists():
        try:
            df = pd.read_csv(fdir / f"{symbol}.csv")
            df.index = pd.to_datetime(df.pop("time"), utc=True)
            if len(df) > 200:
                return to_4h(df.astype(float).sort_index())
        except Exception as e:
            print(f"[{group}] {symbol}: FXCM file unreadable ({e}), using backup feed")
    fxcm = os.environ.get("FXCM_TOKEN")
    if fxcm and group in ("fx", "side"):
        try:
            return fetch_fxcm(symbol, fxcm)
        except Exception as e:
            print(f"[{group}] {symbol}: FXCM failed ({e}), using backup feed")
    oanda = os.environ.get("OANDA_TOKEN")
    if oanda and group in ("fx", "indices", "side"):
        try:
            return fetch_oanda(OANDA_NAMES.get(symbol, symbol), oanda)
        except Exception as e:
            print(f"[{group}] {symbol}: OANDA failed ({e}), using backup feed")
    # US indices: Dukascopy has never answered from GitHub's servers (60 of 60 runs), and Otto reads
    # indices on the futures chart anyway, so Yahoo futures (ES, NQ, YM) are the main feed now.
    if symbol in YAHOO and symbol != "GER40":
        return fetch_yahoo(symbol)
    if symbol in DUKA:
        try:
            return fetch_dukascopy(symbol)
        except Exception as e:
            if symbol not in YAHOO or symbol == "GER40":  # cash DAX doesn't match CFD charts: no fallback
                raise
            print(f"[{group}] {symbol}: Dukascopy failed ({e}), using Yahoo futures")
            return fetch_yahoo(symbol)
    if symbol in YAHOO:
        return fetch_yahoo(symbol)
    if group == "crypto" and symbol in COINBASE:
        try:
            return fetch_coinbase(symbol)
        except Exception as e:
            print(f"[crypto] {symbol}: Coinbase failed ({e}), using Twelve Data")
    return fetch_twelvedata(symbol, td_key, calendar)


# ---------- main ----------

MODEL = learn.Model([])   # replaced in main() by one trained on Otto's calls in Omentis


BARS_DIR = HERE / "bars_out"


def save_bars(symbol: str, df: pd.DataFrame) -> None:
    """Jan 2 (Otto: "often pairs don't load" in Omentis): every scan writes each market's last 400 4H candles
    (the exact candles the zones come from). The workflow force-pushes them to the repo's `bars` branch, and
    Omentis draws them straight away while it fetches the newest prices."""
    try:
        BARS_DIR.mkdir(exist_ok=True)
        x = df.tail(400)
        key = re.sub(r"[^A-Z0-9]", "", symbol.upper())
        r = lambda col: [round(float(v), 6) for v in x[col]]
        (BARS_DIR / f"{key}.json").write_text(json.dumps({"t": [int(v) // 10**6 for v in x.index.asi8], "o": r("open"), "h": r("high"), "l": r("low"), "c": r("close")}, separators=(",", ":")))
    except Exception as e:   # never stops the scan
        print(f"[bars] {symbol}: {e}")


def scored(zs: list[dict], group: str) -> list[dict]:
    """Tag each zone with its group and the model's take probability ("fit"); None until the model is active."""
    for z in zs:
        z["group"] = group
        z["fit"] = None if MODEL.prob(z) is None else round(MODEL.prob(z), 3)
        z["rank"] = None if MODEL.rank(z) is None else round(MODEL.rank(z), 3)   # learned from your watchlist order
    return zs


def zinfo(symbol: str, zones, df: pd.DataFrame) -> list[dict]:
    """Zone details for Omentis (direction, trend, confluences, refined/large), so the review screen can show them."""
    last, rng = float(df["close"].iloc[-1]), d.avg_range(df)
    stack = d.trend_stack(df)   # Dec 31: weekly, daily and 4H trend, for sorting by how clear the trend is
    out = []
    for z in zones:
        dist = max((z.bottom - last) if z.direction == "bearish" else (last - z.top), 0.0) / rng
        x = edgelab.zone_dict(symbol, z, dist)
        x.update(refined=bool(z.refined), large=bool(z.large), height=round((z.top - z.bottom) / rng, 2))
        x.update(trend=d.trend_score(stack, z.direction), tf={k: stack[k] for k in ("w", "d", "h4")}, streak=stack["streak"])
        out.append(x)
    return out


def scan(symbol: str, df: pd.DataFrame, state: dict, send, side: bool = False) -> int:
    zones = d.detect(df)
    last = float(df["close"].iloc[-1])
    sent, new = 0, []
    for z, kind, dist in d.alerts(df, zones):
        if side and not side_zone(z):
            continue
        key = alert_key(symbol, z, kind)
        if key in state:
            continue
        text = caption(symbol, z, kind, dist, last)
        top, bot = (z.range_top, z.range_bottom) if kind == "range" else (z.top, z.bottom)
        print(f"ALERT,{symbol.replace('_', '')},{z.time:%Y-%m-%d %H:%M},"
              f"{'demand' if z.direction == 'bullish' else 'supply'},{kind},{fmt(bot)},{fmt(top)},"
              f"{'+'.join(z.confluences)},{dist:.1f},"
              f"{(z.top - z.bottom) / (df['high'] - df['low']).rolling(d.ATR_PERIOD, min_periods=1).mean().iloc[z.idx]:.2f}")
        if os.environ.get("CHART_DIR"):   # review mode: one chart per zone, named for the ratings page
            out_dir = Path(os.environ["CHART_DIR"])
            out_dir.mkdir(parents=True, exist_ok=True)
            send(text, chart(df, z, symbol, out_dir / f"{symbol}_{z.time:%Y%m%d_%H%M}_{z.direction}_{kind}.png"))
        else:
            new.append(z)
        state[key] = datetime.now(timezone.utc).isoformat(timespec="minutes")
        sent += 1
    if new:   # Otto (Dec 8): one image per pair with all its new zones, never the same chart twice
        send(("Side · " if side else "") + caption(symbol, new[0], "", 0, last), chart(df, new, symbol, Path(f"/tmp/{symbol}_alerts.png")), zinfo(symbol, new, df))
    return sent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", help="test on a TradingView CSV instead of live prices")
    ap.add_argument("--symbol", default="TEST")
    ap.add_argument("--dry-run", action="store_true", help="print alerts, send nothing, save nothing")
    ap.add_argument("--kind", choices=["auto", "daily", "4h", "closest"], default="auto")
    ap.add_argument("--only", help="run one group only: fx, indices, crypto or side")
    a = ap.parse_args()
    global MODEL
    MODEL = learn.load() if not a.dry_run or os.environ.get("EDGELAB_URL") else learn.Model([])
    print(f"[learn] {MODEL.n} calls ({MODEL.takes} take, {MODEL.skips} skip), {len(MODEL.missed)} missed; "
          f"{'active' if MODEL.active else 'not active yet'}{', quiet mode on' if MODEL.quiet else ''}"
          f"{'' if MODEL.agree is None else f', agrees with you {MODEL.agree:.0%}'}")
    if edgelab.enabled() and not a.dry_run:
        edgelab.post({"type": "learn", **MODEL.summary()})

    if a.csv:  # offline test
        df = load_csv(a.csv)
        for z, k, dist in d.alerts(df):
            print(caption(a.symbol, z, k, dist, 0), z.time, k)
        return

    state = {} if a.dry_run else load_state()
    td_key = os.environ.get("TWELVEDATA_KEY")
    chat_env = os.environ.get("TELEGRAM_CHAT_ID")
    calls = 0
    pending = {}   # bot secret -> today's briefing charts, sent after all its groups are scanned
    for group, symbols in read_markets().items():
        if a.only and group not in a.only.split(","):
            continue
        if group not in GROUPS:
            print(f"[{group}] unknown group, skipped")
            continue
        secret, calendar = GROUPS[group]
        close_key = None
        if a.kind != "auto":
            kind = a.kind
        else:
            day = brief_day(calendar)   # Dec 23 (Otto): one batch a day at midnight NY, nothing after 4H closes
            done = state.setdefault("_brief", {}) if not a.dry_run else {}
            if day is None or done.get(group) == day:
                print(f"[{group}] midnight NY batch not due (or already sent): skipped")
                continue
            close_key, kind = day, "daily"
            print(f"[{group}] midnight NY batch for {day}")
        side = group in SIDE_GROUPS
        # Dec 31 (Otto): "I no longer want to use Telegram". Everything goes to Omentis; Telegram stays off.
        token = None
        to_edgelab = edgelab.enabled() and not a.dry_run
        if not token and not a.dry_run and not to_edgelab:
            print(f"[{group}] no {secret} secret and no Edge Lab secrets yet: skipped")
            continue
        silent = False   # Dec 21 (Otto): every alert buzzes, main watchlist included (was: main 4H alerts silent)
        if a.dry_run:
            send = lambda text, png, zones=None, g=group: print("-", text, png, [(x["dir"], x["kind"], x["tags"], x.get("refined"), x.get("fit")) for x in scored(zones or [], g)])
            say = lambda text: print("=", text)
        else:
            # Dec 14 (Otto): alerts go to Edge Lab (push to iPhone/Mac); Telegram only while its token is set.
            chat = (chat_env or telegram_chat_id(token)) if token else None
            def send(text, png, zones=None, t=token, c=chat, q=silent, g=group):
                zones = scored(zones or [], g)
                quiet = q or MODEL.low_odds(zones)   # Dec 26: learned from Otto's calls, low-odds charts arrive without a buzz
                if to_edgelab:
                    edgelab.alert(g, text, png, quiet, zones)
                if t:
                    send_photo(t, c, text, png, q)
            def say(text, t=token, c=chat, g=group):
                if to_edgelab:
                    edgelab.briefing(g, text)
                if t:
                    send_text(t, c, text)

        markets = []
        for s in symbols:
            uses_td = not ((os.environ.get("OANDA_TOKEN") and group in ("fx", "indices", "side")) or (os.environ.get("FXCM_TOKEN") and group in ("fx", "side"))) and s not in YAHOO and s not in DUKA and not (group == "crypto" and s in COINBASE)
            if td_key and calls and uses_td:
                time.sleep(8)  # free plan: 8 requests a minute
            calls += 1
            try:
                df = fetch_market(s, group, calendar, td_key)
                edgelab.remember(s, df)
                save_bars(s, df)
                markets.append((s, df))
                print(f"[{group}] {s}: {len(df)} candles, last {df.index[-1]}, close {df['close'].iloc[-1]}")
            except Exception as e:  # one bad market must not stop the others
                print(f"[{group}] {s}: could not download ({e})")

        if os.environ.get("EXPORT_DIR"):  # debugging: save the candles the scanner saw
            out = Path(os.environ["EXPORT_DIR"]); out.mkdir(parents=True, exist_ok=True)
            for s_, df_ in markets:
                df_.to_csv(out / f"{s_}.csv")
        if kind == "closest":  # on request: ranked list + charts of the 3 nearest, nothing marked as sent
            rows = [(s, z, dist) for s, df in markets for z, dist in nearest(df) if not side or side_zone(z)]
            text = closest_text(rows)
            print(text)
            say(text)
            frames = dict(markets)
            ranked = sorted(rows, key=lambda r: r[2])
            if len(markets) <= 5:  # small group (indices): nearest zone of EVERY market
                pick = [next(r for r in ranked if r[0] == m) for m, _ in markets if any(r[0] == m for r in ranked)]
            else:
                pick = ranked[:3]
            by_pair = {}
            for s, z, dist in pick:
                by_pair.setdefault(s, []).append(z)
            for s, zs in by_pair.items():
                send(f"{s.replace('_', '')} 4H POI", chart(frames[s], zs, s, Path(f"/tmp/closest_{s}.png")), zinfo(s, zs, frames[s]))
            print(f"[{group}] closest: {len(rows)} live zones listed")
            continue
        if kind == "daily":  # Otto (Dec 8/11): date line + one chart per pair, most HP first, per bot
            try:
                frames = dict(markets)
                picks = [(s, z, "refined") for s, df in markets for z in daily_pois(df) if not side or side_zone(z)]
                by_pair = {}
                for s, z, _ in picks:   # one chart per pair with all its zones
                    by_pair.setdefault(s, []).append(z)
                for s in by_pair:   # Dec 30 (Otto): 2 zones max per chart, cleanest first, then nearest
                    last, rng = float(frames[s]["close"].iloc[-1]), d.avg_range(frames[s])
                    far = lambda z: max((z.bottom - last) if z.direction == "bearish" else (last - z.top), 0.0) / rng
                    by_pair[s] = sorted(by_pair[s], key=lambda z: (-tier(z), -sum(c in HP_SET for c in z.confluences), far(z)))[:MAX_PER_CHART]
                picks = [(s, z, k) for s, z, k in picks if z in by_pair.get(s, [])]
                bot = pending.setdefault(secret, {"token": token, "chat": None if a.dry_run else chat, "items": [], "groups": set()})
                bot["groups"].add(group)
                for s, zs in by_pair.items():   # Dec 26: once it has learned from Otto's calls, his likely takes go first
                    info = scored(zinfo(s, zs, frames[s]), group)
                    best = max([z["fit"] for z in info if z["fit"] is not None] or [0.0])
                    t = max(tier(z) for z in zs)   # Dec 30 (Otto): cleanest zones first, then the model's likely takes
                    for x, z in zip(info, zs):
                        x["tier"] = tier(z)
                    bot["items"].append(((t, best) + hp_rank(zs, frames[s]), TIER_TAG[t] + s.replace("_", ""), chart(frames[s], zs, s, Path(f"/tmp/brief_{s}.png")), info))
                for s, z, k in picks:   # already shown today: don't send them again as alerts
                    state[alert_key(s, z, k)] = datetime.now(timezone.utc).isoformat(timespec="minutes")
            except Exception as e:  # a failed briefing must not stop the alerts
                print(f"[{group}] briefing not built: {e}")
        total = sum(scan(s, df, state, send, side) for s, df in markets)
        if to_edgelab:   # live zones for Edge Lab's Desk page (drawn on its charts)
            try:
                edgelab.snapshot(group, [(s, z, dist) for s, df in markets for z, dist in nearest(df) if not side or side_zone(z)])
            except Exception as e:
                print(f"[{group}] Edge Lab snapshot not sent: {e}")
        print(f"[{group}] {kind} run: {len(markets)} markets scanned, {total} new alerts")
        if close_key and not a.dry_run:
            state["_brief"][group] = close_key
    for secret, bot in pending.items():   # each bot's briefing in one go, across its groups
        ranked = sorted(bot["items"], key=lambda t: t[0], reverse=True)
        items = [(cap, png) for _, cap, png, _ in ranked]
        if not items:
            continue
        day = today_sydney().isoformat()
        if edgelab.enabled() and not a.dry_run:   # Edge Lab: each chart stored quietly, one push for the briefing
            g = ",".join(sorted(bot.get("groups", []))) or "fx"
            for _, cap, png, zs in ranked:
                edgelab.alert(g, cap, png, True, zs)
            edgelab.briefing(g, f"{date_header(today_sydney())}\n{len(items)} pairs with HP 4H POIs: " + ", ".join(cap for cap, _ in items[:12]))
        if not bot["token"]:
            continue
        try:
            if a.dry_run:
                print("=", date_header(today_sydney()), "\nalbum", [cap for cap, _ in items])
                continue
            if state.get("_header_day", {}).get(secret) != day:   # one date line a day per chat
                send_text(bot["token"], bot["chat"], date_header(today_sydney()))
                state.setdefault("_header_day", {})[secret] = day
            send_album(bot["token"], bot["chat"], items)
        except Exception as e:
            print(f"[{secret}] briefing not sent: {e}")
    if not a.dry_run:
        save_state(state)


if __name__ == "__main__":
    main()
