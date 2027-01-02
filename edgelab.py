"""Edge Lab bridge: sends the scanner's alerts, charts and live zones to Otto's Edge Lab app,
which stores them in Notion and pushes them to his iPhone and Mac.

Needs two GitHub secrets (copy both from Edge Lab > Notifications > Setup):
  EDGELAB_URL   e.g. https://your-site.vercel.app/api/scanner
  EDGELAB_KEY   the scanner key shown there
Without them nothing is sent here and the scanner behaves as before. Never raises: a failed post
is printed and the scan carries on.
"""
from __future__ import annotations

import base64
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

import detector as d


def enabled() -> bool:
    return bool(os.environ.get("EDGELAB_URL") and os.environ.get("EDGELAB_KEY"))


def post(payload: dict) -> bool:
    if not enabled():
        return False
    for attempt in range(3):
        try:
            r = requests.post(os.environ["EDGELAB_URL"], json=payload, timeout=60,
                              headers={"x-scanner-key": os.environ["EDGELAB_KEY"]})
            if r.ok:
                return True
            print(f"[edgelab] {payload.get('type')} -> {r.status_code}: {r.text[:200]}")
            if r.status_code < 500:
                return False
        except requests.RequestException as e:
            print(f"[edgelab] {payload.get('type')} failed: {e}")
        time.sleep(3 * (attempt + 1))
    return False


def _b64(png: Path | None) -> str | None:
    try:
        return base64.b64encode(Path(png).read_bytes()).decode() if png else None
    except OSError:
        return None


def symbol_of(text: str) -> str:
    """Captions start with the symbol, e.g. 'EURUSD 4H POI spotted.' or 'Side · GBPCHF 4H POI'."""
    words = [w for w in text.replace("Side · ", "").split() if w not in ("A+", "A", "B", "C")]   # Dec 31: skip the grade tag
    return words[0] if words else ""


def alert(group: str, text: str, png: Path | None, silent: bool, zones: list[dict] | None = None) -> bool:
    now = datetime.now(timezone.utc).isoformat(timespec="minutes")
    sym = symbol_of(text)
    z0 = (zones or [{}])[0]
    return post({"type": "alert", "group": group, "symbol": sym, "caption": text, "silent": silent,
                 "dir": {"bearish": "Short", "bullish": "Long"}.get(z0.get("dir"), ""), "zones": zones or [],
                 "key": f"{group}|{Path(png).name if png else sym}|{now}", "chart": _b64(png)})


def briefing(group: str, text: str) -> bool:
    now = datetime.now(timezone.utc).isoformat(timespec="minutes")
    return post({"type": "briefing", "group": group, "text": text, "key": f"briefing|{group}|{now}"})


def zone_dict(symbol: str, z, dist: float) -> dict:
    tags = [name for name, on in (("sweep", z.sweep), ("chain", z.chain), ("bos", z.bos),
                                  ("extreme", z.extreme), ("lq", z.lq), ("flip", z.flip),
                                  ("first chain", z.first_chain)) if on]
    return {"symbol": symbol, "dir": z.direction, "lo": float(z.bottom), "hi": float(z.top),
            "t": z.time.isoformat() if hasattr(z.time, "isoformat") else str(z.time),
            "from": _from(symbol, z),
            "kind": (z.trend or "") + (" trend" if z.trend else ""), "tags": tags,
            "dist": round(float(dist), 2), "grade": d.grade(z), **(_plan(symbol, z))}


_DF = {}   # symbol -> candles of the current scan, so zone_dict can price a trade plan


def remember(symbol: str, df) -> None:
    _DF[symbol] = df


def _from(symbol: str, z):
    """Dec 31 (Otto, AUDCAD: "should be marked back a little"): the box starts at the candle that made the zone's
    extreme (the swing high/low) when that candle is earlier than C1, like his TradingView boxes."""
    df = _DF.get(symbol)
    i = min(z.idx, z.extreme_idx) if z.extreme_idx is not None else z.idx
    if getattr(z, "start_idx", None) is not None:   # Jan 2 (ETH): a whole-pullback zone starts at the pullback
        i = min(i, z.start_idx)
    if df is None or not (0 <= i < len(df)):
        return None
    t = df.index[i]
    return t.isoformat() if hasattr(t, "isoformat") else str(t)


def _plan(symbol: str, z) -> dict:
    df = _DF.get(symbol)
    if df is None:
        return {}
    try:
        return d.trade_plan(df, z)
    except Exception:
        return {}


def snapshot(group: str, rows: list[tuple[str, object, float]]) -> bool:
    """rows: (symbol, zone, distance in average 4H candles) for every live zone in the group."""
    return post({"type": "snapshot", "group": group, "at": datetime.now(timezone.utc).isoformat(),
                 "zones": [zone_dict(s, z, dist) for s, z, dist in rows][:400]})
