"""
POI Scanner - Phase 2 detector.

Finds 4H zones per Otto's spec v1:
  - Zone   = candle C1 (wick to wick) of a standard 3-candle FVG.  REQUIRED.
  - Confluences (need >= 1 to alert): sweep, chain, BOS.
  - Zone is dead once any later candle touches it (mitigated).
  - Alert when price is within PROXIMITY_CANDLES average 4H ranges of the zone.

Input: a pandas DataFrame of 4H candles with columns open, high, low, close
and a datetime index, oldest first.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

# ---- Settings (every number here is one Otto can change) ----
PROXIMITY_CANDLES = 5      # alert distance, in average 4H candle ranges
ATR_PERIOD = 14            # candles used for the average range
LIQ_FRACTAL = 2            # candles each side that make a liquidity high/low (for sweeps)
MIN_ZONE_RATIO = 0.8  # Dec 7 review: zones under 0.8x avg 4H candle were mostly invalid ("too minor")
CHAIN_TOLERANCE = 0.1      # "touch" for chains allows this x average range (feeds differ by a pip or two)
LQ_NEAR = 1.0              # Dec 9 (Otto): LQ in front must rest "near" the zone edge: within this x avg 4H range
SWEEP_WINDOW = 2
RANGE_LOOKBACK = 3         # range zone reaches back to the last opposite swing within this many candles
MAX_ZONE_RATIO = 2.0       # Dec 26 (Otto): zones taller than this x avg 4H range are too large: refine to the cleaner zone inside
RANGE_MAX = 3.0            # a range zone taller than this x average range is not a base: keep refined only           # the sweep can be made by C1 or up to this many candles before it


@dataclass
class Zone:
    idx: int                 # position of C1 (first candle of the move)
    time: pd.Timestamp
    direction: str           # "bullish" (demand) or "bearish" (supply)
    top: float
    bottom: float
    end_idx: int = -1        # last C1 when several gaps form back to back
    range_top: float = 0.0   # range zone (refined zone + the push into it)
    range_bottom: float = 0.0
    mitigated_idx: int | None = None
    sweep: bool = False
    chain: bool = False
    bos: bool = False
    extreme: bool = False    # sits at a structural swing high/low (Otto, Dec 10: the cleaner zones)
    extreme_idx: int | None = None   # candle of that swing extreme
    refined: bool = False    # Dec 26: cut down from a zone that was too large
    large: bool = False      # still too large after refining (ranked last)
    used_idx: int | None = None   # Dec 11 (Otto): touched, then price ran past the leg's low/high = job done
    trend: str | None = None   # Dec 11 (Otto): 'pro' or 'counter' vs the daily trend (green vs grey on charts)
    invalid_idx: int | None = None   # price traded past the far edge (Otto, Dec 10: only this kills a zone)
    sweep_idx: int = -1      # the liquidity high/low the zone swept (for the chart)
    sweep_price: float = 0.0
    sweep_at: int = -1       # candle that took it
    chain_from: "Zone | None" = None   # earlier zone this one chains from
    chain_touch: int = -1    # candle where price reached that earlier zone
    lq: bool = False         # liquidity resting in front of the zone (Dec 9, HP confluence)
    flip: bool = False       # Jan 2 (Otto, ETH): sits on an earlier opposite zone that price broke through
    first_chain: bool = False
    start_idx: int | None = None   # Jan 2 (ETH): where the box starts when it covers a whole pullback   # Jan 2 (Otto): chains off a zone that wasn't itself a chain (the cleanest)
    adjacent: bool = False   # Dec 31: formed 1-2 candles after an earlier same-side zone = chains off it
    hidden: bool = False     # Dec 31 (Otto): an older zone a newer one chained from; only the newer is shown
    lq_idx: int = -1
    lq_price: float = 0.0
    notes: list[str] = field(default_factory=list)

    @property
    def confluences(self) -> list[str]:
        return [n for n, ok in (("sweep", self.sweep), ("chain", self.chain), ("flip", self.flip), ("BOS", self.bos),
                                         ("LQ", self.lq)) if ok]

    @property
    def score(self) -> int:
        return len(self.confluences)


# ---------- building blocks ----------

def find_fvg_zones(df: pd.DataFrame) -> list[Zone]:
    """Standard 3-candle FVG. Zone = C1's full range."""
    h, l = df["high"].to_numpy(), df["low"].to_numpy()
    zones = []
    for i in range(len(df) - 2):
        if l[i + 2] > h[i]:
            zones.append(Zone(i, df.index[i], "bullish", h[i], l[i]))
        elif h[i + 2] < l[i]:
            zones.append(Zone(i, df.index[i], "bearish", h[i], l[i]))
    return zones


def merge_stacked(zones: list[Zone]) -> list[Zone]:
    """Dec 31 (Otto, USDCAD): a zone whose C1 forms 2-3 candles after an earlier same-side zone AND trades back
    into it chains off it: the newer zone keeps its own candle (no swing extension), the older one is hidden.
    Gaps stacked back to back with no overlap (one clean push) are still one zone anchored on the first candle."""
    out: list[Zone] = []
    for z in zones:
        z.end_idx = z.idx
        prev = next((p for p in reversed(out) if p.direction == z.direction and 0 < z.idx - p.end_idx <= 3), None)
        # a chain needs a pullback: the newer C1 forms after the older gap's C2 (2-3 candles on) and trades back into it
        touching = prev is not None and z.idx - prev.end_idx >= 2 and z.bottom <= prev.top and z.top >= prev.bottom
        if touching:
            # the newer C1 traded back into the older zone: it chains off it
            z.adjacent = z.chain = True
            z.chain_from = prev
            prev.hidden = True
            out.append(z)
        elif prev is not None and z.idx == prev.end_idx + 1:
            # pure displacement (gaps stacked with no overlap): still one zone, anchored on the first candle
            prev.end_idx = z.idx
            if z.direction == "bearish":
                prev.top = max(prev.top, z.top)
            else:
                prev.bottom = min(prev.bottom, z.bottom)
        else:
            out.append(z)
    return out


def add_edges(df: pd.DataFrame, zones: list[Zone], liq) -> None:
    """Refined zone: its outer edge must be the trade's invalidation, so it also
    covers the wick of the gap candle (e.g. a long lower wick on a big green candle).
    Range zone: the refined zone plus the push into it, back to the last opposite
    swing within RANGE_LOOKBACK candles (e.g. the two candles before the 19 Nov supply)."""
    h, l = df["high"].to_numpy(), df["low"].to_numpy()
    rng = (df["high"] - df["low"]).rolling(ATR_PERIOD, min_periods=1).mean().to_numpy()
    for z in zones:
        g = min(z.end_idx + 1, len(df) - 1)          # the candle that opens the gap
        # Dec 31 (Otto, USDCAD Dec 9 + Dec 29): demand = C1 high down to the gap candle's (C2) wick low;
        # supply = C1 low up to C2's wick high. C1's own far wick is not part of it.
        if z.direction == "bearish":
            t = h[z.idx + 1:g + 1].max() if g > z.idx else z.top
            if t > z.bottom:
                z.top = t
        else:
            b = l[z.idx + 1:g + 1].min() if g > z.idx else z.bottom
            if b < z.top:
                z.bottom = b
        z.range_top, z.range_bottom = z.top, z.bottom
        want = "low" if z.direction == "bearish" else "high"
        cands = [k for (k, s, _) in liq if s == want and z.idx - RANGE_LOOKBACK <= k < z.idx]
        if cands:
            k = cands[-1]
            if z.direction == "bearish":
                z.range_bottom = min(z.bottom, l[k:z.idx + 1].min())
            else:
                z.range_top = max(z.top, h[k:z.idx + 1].max())
            if z.range_top - z.range_bottom > RANGE_MAX * rng[z.idx]:
                z.range_top, z.range_bottom = z.top, z.bottom


EXTREME_TOL = 4   # swing extreme may be up to this many candles before C1 (Dec 10: USDCAD 23 Nov box sat 3 back)


def extend_to_extreme(df: pd.DataFrame, zones: list[Zone], swings) -> None:
    """Otto's box runs up to the swing high (supply) / down to the swing low (demand) that
    started the leg. Zones at such a swing are marked extreme. The swing must still be the
    start of the same leg: no opposite swing between it and C1."""
    for z in zones:
        if z.adjacent:
            continue
        kind = "high" if z.direction == "bearish" else "low"
        opp = "low" if kind == "high" else "high"
        s = [x for x in swings if x[2] == kind and z.idx - EXTREME_TOL <= x[0] <= z.end_idx + 1
             and not any(y[2] == opp and x[0] < y[0] < z.idx for y in swings)]
        if not s:
            continue
        z.extreme = True
        z.extreme_idx = min(x[0] for x in s)
        if kind == "high":
            z.top = max(z.top, max(x[3] for x in s))
            z.range_top = max(z.range_top, z.top)
        else:
            z.bottom = min(z.bottom, min(x[3] for x in s))
            z.range_bottom = min(z.range_bottom, z.bottom)


def extend_to_last_opposite(df: pd.DataFrame, zones: list[Zone]) -> None:
    """Jan 2 (Otto, LINKUSD: "the zone should have covered the low of the last bullish candle"): a supply zone's
    bottom reaches the low of the last bullish candle before the drop (from the swing high to C1); a demand
    zone's top reaches the high of the last bearish candle before the rally."""
    o, c, h, l = (df[k].to_numpy() for k in ("open", "close", "high", "low"))
    for z in zones:
        if z.adjacent or not z.extreme or z.extreme_idx is None:
            continue   # only zones at a swing extreme: the candle that made the high/low opens the leg
        start = z.extreme_idx
        bear = z.direction == "bearish"
        js = [j for j in range(max(start, 0), z.idx) if (c[j] > o[j] if bear else c[j] < o[j])]
        if not js:
            continue
        j = js[-1]
        if bear and l[j] < z.bottom:
            z.bottom = float(l[j]); z.range_bottom = min(z.range_bottom, z.bottom)
        elif not bear and h[j] > z.top:
            z.top = float(h[j]); z.range_top = max(z.range_top, z.top)


INTERNAL_TOL = 0   # Dec 11 (XAUUSD) was 2. Dec 31 (Otto, USDCAD Dec 29): the zone does NOT reach back to a pullback low before C1


def extend_to_internal(df: pd.DataFrame, zones: list[Zone], liq) -> None:
    """Zones not at a 4H swing extreme still run to the 2/2 fractal high (supply) / low (demand) of the
    pullback they formed at, within INTERNAL_TOL candles of C1. Not marked extreme."""
    for z in zones:
        if z.extreme or z.adjacent:
            continue
        kind = "high" if z.direction == "bearish" else "low"
        s = [x for x in liq if x[1] == kind and z.idx - INTERNAL_TOL <= x[0] <= z.end_idx + 1]
        if not s:
            continue
        z.extreme_idx = min(x[0] for x in s)
        if kind == "high":
            z.top = max(z.top, max(x[2] for x in s))
        else:
            z.bottom = min(z.bottom, min(x[2] for x in s))


def refine_large(df: pd.DataFrame, zones: list[Zone]) -> None:
    """Dec 26 (Otto, EURJPY / ETHUSD): a zone taller than MAX_ZONE_RATIO x avg 4H range is too large to trade,
    but there is often a cleaner, smaller zone inside it. Try, in order:
      1. the candle that made the zone's extreme (supply: highest high), from its far wick to the zone's edge,
         so the invalidation stays where it was;
      2. the first candle of the move (the FVG candle) on its own.
    The first one between MIN_ZONE_RATIO and MAX_ZONE_RATIO x avg range becomes the zone; the big box is kept
    as the range zone. If none fits, the zone stays as it is and is marked large."""
    h, l = df["high"].to_numpy(), df["low"].to_numpy()
    rng = (df["high"] - df["low"]).rolling(ATR_PERIOD, min_periods=1).mean().to_numpy()
    for z in zones:
        r = rng[z.idx]
        if z.top - z.bottom <= MAX_ZONE_RATIO * r:
            continue
        a = z.extreme_idx if z.extreme_idx is not None else z.idx
        span = range(min(a, z.idx), min(z.end_idx + 1, len(df) - 1) + 1)
        if z.direction == "bearish":
            k = max(span, key=lambda j: h[j])
            cands = [(l[z.idx], z.top), (l[k], z.top)]
        else:
            k = min(span, key=lambda j: l[j])
            cands = [(z.bottom, h[z.idx]), (z.bottom, h[k])]
        # Dec 31 (Otto, USDCAD): never cut off the extreme wick. Keep it, pull in the other edge (C1 first)
        for bot, top in cands:
            if MIN_ZONE_RATIO * r <= top - bot <= MAX_ZONE_RATIO * r and z.bottom <= bot < top <= z.top:
                z.range_top, z.range_bottom = max(z.range_top, z.top), min(z.range_bottom, z.bottom)
                z.top, z.bottom, z.refined = top, bot, True
                z.notes.append("refined from a larger zone")
                break
        else:
            z.large = True


def mark_invalidation(df: pd.DataFrame, zones: list[Zone]) -> None:
    """Dead once price trades past the far edge, even by a tick: above a supply zone's top,
    below a demand zone's bottom. Wicks into the zone do not kill it."""
    h, l = df["high"].to_numpy(), df["low"].to_numpy()
    for z in zones:
        for j in range(z.end_idx + 3, len(df)):
            if (h[j] > z.top) if z.direction == "bearish" else (l[j] < z.bottom):
                z.invalid_idx = j
                break


def dedupe_same_leg(zones: list[Zone]) -> list[Zone]:
    """Dec 29 (Otto, LINKUSD: "marked up as two supplies when there is only 1"). Several gaps in one leg
    each get extended to the same swing extreme (and refined to the same candle), giving copies of one zone.
    Same direction + same extreme candle + overlapping boxes = one zone: keep the first (origin of the move)."""
    out: list[Zone] = []
    for z in sorted(zones, key=lambda z: z.idx):
        if not z.adjacent and any(o.direction == z.direction and o.extreme_idx is not None and o.extreme_idx == z.extreme_idx
               and min(o.top, z.top) > max(o.bottom, z.bottom) for o in out):
            continue
        out.append(z)
    return out


def widen_small_chains(df: pd.DataFrame, zones: list[Zone], swings) -> None:
    """Jan 2 (Otto, ETHUSD Jan 1 supply 1575-1628): a zone too thin to keep, at a swing extreme, whose pullback
    rallied into an earlier same-side zone (a chain), is marked over the whole pullback: from the swing that
    started it to the extreme. Only if that stays under MAX_ZONE_RATIO."""
    h, l = df["high"].to_numpy(), df["low"].to_numpy()
    rng = (df["high"] - df["low"]).rolling(ATR_PERIOD, min_periods=1).mean().to_numpy()
    for z in zones:
        r = rng[z.idx]
        if z.adjacent or not z.extreme or (z.top - z.bottom) >= MIN_ZONE_RATIO * r:
            continue
        # never let a widened thin zone replace a real zone of the same leg (USDCAD Nov 5)
        if any(o is not z and o.direction == z.direction and o.extreme_idx == z.extreme_idx and
               (o.top - o.bottom) >= MIN_ZONE_RATIO * rng[o.idx] for o in zones):
            continue
        bear = z.direction == "bearish"
        starts = [sw for sw in swings if sw[2] == ("low" if bear else "high") and sw[0] < z.idx]
        if not starts:
            continue
        a = starts[-1][0]
        edge = float(l[a]) if bear else float(h[a])
        if (z.top - edge if bear else edge - z.bottom) > MAX_ZONE_RATIO * r:
            continue
        tol = CHAIN_TOLERANCE * r
        hit = any(o is not z and o.direction == z.direction and o.idx < a and
                  (h[a:z.idx + 1].max() >= o.bottom - tol if bear else l[a:z.idx + 1].min() <= o.top + tol)
                  for o in zones)
        if not hit:
            continue
        if bear:
            z.bottom = min(z.bottom, edge); z.range_bottom = min(z.range_bottom, z.bottom)
        else:
            z.top = max(z.top, edge); z.range_top = max(z.range_top, z.top)
        z.start_idx = a
        z.notes.append("marked over the whole pullback into the earlier zone")


def drop_small(df: pd.DataFrame, zones: list[Zone]) -> list[Zone]:
    rng = (df["high"] - df["low"]).rolling(ATR_PERIOD, min_periods=1).mean().to_numpy()
    return [z for z in zones if (z.top - z.bottom) >= MIN_ZONE_RATIO * rng[z.idx]]


MITIGATION_DEPTH = 0.0   # Dec 30 PM (Otto, ETH chart): "if it's been mitigated with a single wick it's over". Was 0.5 earlier that day


def mark_mitigation(df: pd.DataFrame, zones: list[Zone]) -> None:
    """A zone is mitigated by the first candle after C3 that trades MITIGATION_DEPTH into it, measured from the edge
    price meets first (top of a bullish zone, bottom of a bearish one). Depth 0 = any wick into the zone.
    Dec 31 fix: bullish depth was measured from the bottom, so a demand zone needed a full-depth wick (USDCAD)."""
    h, l = df["high"].to_numpy(), df["low"].to_numpy()
    for z in zones:
        hgt = z.top - z.bottom
        mid = z.bottom + hgt * MITIGATION_DEPTH if z.direction == "bearish" else z.top - hgt * MITIGATION_DEPTH
        for j in range(z.end_idx + 3, len(df)):
            deep = (h[j] >= mid and l[j] <= z.top) if z.direction == "bearish" else (l[j] <= mid and h[j] >= z.bottom)
            if deep:
                z.mitigated_idx = j
                break


def structure_swings(df: pd.DataFrame) -> list[tuple[int, int, str, float]]:
    """
    Body-close fractal structure (proposed rule, awaiting Otto's confirmation).

    Up-leg: the highest candle so far is the candidate swing high. It is confirmed
    once a later candle's BODY closes below that candle's LOW. Down-leg mirrors it.
    Returns (swing_idx, confirmed_idx, "high"/"low", price).
    """
    h, l, c = df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    swings = []
    looking_for = "high"
    ext = 0  # index of current extreme candle
    for j in range(1, len(df)):
        if looking_for == "high":
            if h[j] >= h[ext]:
                ext = j
            elif c[j] < l[ext]:
                swings.append((ext, j, "high", h[ext]))
                looking_for, ext = "low", j
        else:
            if l[j] <= l[ext]:
                ext = j
            elif c[j] > h[ext]:
                swings.append((ext, j, "low", l[ext]))
                looking_for, ext = "high", j
    return swings


LIQ_LEFT = 1   # Dec 14 (Otto, CADCHF 3 Dec low): a pullback low right after an impulse candle is liquidity too


def liquidity_levels(df: pd.DataFrame, n: int = LIQ_FRACTAL, left: int | None = None) -> list[tuple[int, str, float]]:
    """Fractal highs and lows = resting liquidity: `left` candles before (default LIQ_LEFT), n after."""
    left = LIQ_LEFT if left is None else left
    h, l = df["high"].to_numpy(), df["low"].to_numpy()
    out = []
    for i in range(left, len(df) - n):
        win_h, win_l = h[i - left:i + n + 1], l[i - left:i + n + 1]
        if h[i] == win_h.max():
            out.append((i, "high", h[i]))
        if l[i] == win_l.min():
            out.append((i, "low", l[i]))
    return out


# ---------- confluences ----------

def mark_sweeps(df: pd.DataFrame, zones: list[Zone], liq) -> None:
    """Bearish zone: C1 (or one of the SWEEP_WINDOW candles leading into it) trades
    above a liquidity high that was still untaken before that run-up. A body close
    beyond still counts, because the FVG move proves the reversal.
    Bullish mirrors with lows."""
    h, l = df["high"].to_numpy(), df["low"].to_numpy()
    for z in zones:
        i = min(z.idx, z.extreme_idx if z.extreme_idx is not None else z.idx)   # sweep can be made at the swing extreme
        w = max(0, i - SWEEP_WINDOW)
        side = "high" if z.direction == "bearish" else "low"
        for (k, s, price) in reversed(liq):
            # level must be confirmed (n candles to its right) before C1, and older than the run-up
            if s != side or k + LIQ_FRACTAL >= i or k >= w:
                continue
            between = slice(k + 1, w)
            if side == "high":
                untaken = h[between].max(initial=-1e18) < price
                if untaken and h[w:z.end_idx + 1].max() > price:
                    z.sweep = True
                    z.sweep_idx, z.sweep_price = k, price
                    z.sweep_at = w + int((h[w:z.end_idx + 1] > price).argmax())
                    z.notes.append(f"swept high {price:.5f} from {df.index[k]:%Y-%m-%d %H:%M}")
                    break
            else:
                untaken = l[between].min(initial=1e18) > price
                if untaken and l[w:z.end_idx + 1].min() < price:
                    z.sweep = True
                    z.sweep_idx, z.sweep_price = k, price
                    z.sweep_at = w + int((l[w:z.end_idx + 1] < price).argmax())
                    z.notes.append(f"swept low {price:.5f} from {df.index[k]:%Y-%m-%d %H:%M}")
                    break


def mark_lq_front(df: pd.DataFrame, zones: list[Zone], liq) -> None:
    """Otto, Dec 9: price builds liquidity in front of the zone, sweeps it, then mitigates the zone.
    Bearish zone: a fractal high that formed after the zone (in the leg away or the pullback),
    BELOW the zone and within LQ_NEAR average ranges of its bottom, before the zone was mitigated.
    Bullish mirrors with fractal lows above the zone."""
    rng = (df["high"] - df["low"]).rolling(ATR_PERIOD, min_periods=1).mean().to_numpy()
    for z in zones:
        side = "high" if z.direction == "bearish" else "low"
        stop = z.mitigated_idx if z.mitigated_idx is not None else len(df)
        best = None
        for (k, s, price) in liq:
            if s != side or k <= z.end_idx + 2 or k + LIQ_FRACTAL >= stop:
                continue
            gap = (z.bottom - price) if side == "high" else (price - z.top)
            if 0 < gap <= LQ_NEAR * rng[k] and (best is None or gap < best[0]):
                best = (gap, k, price)
        if best:
            z.lq, z.lq_idx, z.lq_price = True, best[1], best[2]
            z.notes.append(f"LQ in front at {best[2]:.5f} from {df.index[best[1]]:%Y-%m-%d %H:%M}")


def mark_bos(df: pd.DataFrame, zones: list[Zone], swings) -> None:
    """Bearish zone: after C1, before the zone is mitigated, a 4H body closes
    below the last confirmed swing low known at C1. Bullish mirrors."""
    c = df["close"].to_numpy()
    for z in zones:
        want = "low" if z.direction == "bearish" else "high"
        known = [s for s in swings if s[2] == want and s[1] <= z.idx]
        if not known:
            continue
        level = known[-1][3]
        end = z.mitigated_idx if z.mitigated_idx is not None else len(df)
        for j in range(z.idx + 1, end):
            if (z.direction == "bearish" and c[j] < level) or (z.direction == "bullish" and c[j] > level):
                z.bos = True
                z.notes.append(f"BOS close {c[j]:.5f} past {level:.5f} at {df.index[j]:%Y-%m-%d %H:%M}")
                break


def mark_chains(df: pd.DataFrame, zones: list[Zone], swings) -> None:
    """New zone forms where price pulled back into an earlier same-direction zone
    (any age): during the pullback that built the new zone (from the last swing
    extreme up to the new zone's C2) price reached the old zone, and the two zones
    touch or overlap, and the old zone held (price never went past its far edge). Both "reach"
    and "touch" allow CHAIN_TOLERANCE x avg range."""
    h, l = df["high"].to_numpy(), df["low"].to_numpy()
    rng = (df["high"] - df["low"]).rolling(ATR_PERIOD, min_periods=1).mean().to_numpy()
    for z in zones:
        tol = CHAIN_TOLERANCE * rng[z.idx]
        start_side = "low" if z.direction == "bearish" else "high"
        starts = [sw[0] for sw in swings if sw[2] == start_side and sw[0] < z.idx]
        a = starts[-1] if starts else 0
        b = min(z.end_idx + 2, len(df))
        for old in zones:
            if old is z or old.direction != z.direction or old.idx >= z.idx:
                continue
            # Jan 2 (Otto, ETH): a tapped (mitigated) zone can still be chained off; only one that already did
            # its job (price ran past its leg) before the pullback started can't
            if old.used_idx is not None and old.used_idx < a:
                continue
            if z.direction == "bearish":
                reached = h[a:b].max() >= old.bottom - tol
            else:
                reached = l[a:b].min() <= old.top + tol
            touching = z.bottom <= old.top + tol and z.top >= old.bottom - tol
            # Dec 11 (Otto, CADJPY): the new zone must REACT off the old one. If price traded through
            # the old zone's far edge while building it, the old zone broke: no chain.
            a2 = max(a, old.end_idx + 3)   # only price after the old zone existed can break it
            held = a2 < b and (old.invalid_idx is None or old.invalid_idx >= b) and \
                ((h[a2:b].max() <= old.top) if z.direction == "bearish" else (l[a2:b].min() >= old.bottom))   # any tick through = broken
            if reached and touching and held:
                z.chain = True
                z.chain_from = old
                z.first_chain = not old.chain
                old.hidden = True
                hit = (h[a:b] >= old.bottom - tol) if z.direction == "bearish" else (l[a:b] <= old.top + tol)
                z.chain_touch = a + int(hit.argmax())
                z.notes.append(f"chains with zone from {old.time:%Y-%m-%d %H:%M}")
                break


FLIP_WINDOW = 30   # the break must be recent: within 30 4H candles (~5 trading days) before the new zone


def mark_flips(zones: list[Zone], df: pd.DataFrame | None = None) -> None:
    """Jan 2 (Otto, ETHUSD: "Chain + FLIP which makes it HP"): a zone that forms on top of an earlier zone of the
    opposite side which price had already broken through (past its far edge). Broken demand becomes supply and
    vice versa."""
    for z in zones:
        for o in zones:
            if o.direction == z.direction or o.idx >= z.idx or o.invalid_idx is None or o.invalid_idx > z.idx \
                    or z.idx - o.invalid_idx > FLIP_WINDOW:
                continue
            if df is not None:   # broken by a CLOSE past the far edge, not just a wick
                c = df["close"].to_numpy()[o.invalid_idx:z.idx + 1]
                if not ((c < o.bottom).any() if o.direction == "bullish" else (c > o.top).any()):
                    continue
            if z.bottom <= o.top and z.top >= o.bottom:
                z.flip = True
                z.notes.append(f"flips the {o.direction} zone from {o.time:%Y-%m-%d %H:%M}")
                break


def to_daily(df: pd.DataFrame) -> pd.DataFrame:
    """Daily candles from 4H: NY-calendar days close at 17:00 New York (FX/CFD), others at 00:00 UTC.
    The day still forming is left out."""
    tz = str(getattr(df.index, "tz", "") or "")
    shift = pd.Timedelta("17h") if "New_York" in tz else pd.Timedelta(0)   # DST-safe: local wall clock
    key = (df.index - shift).tz_localize(None).normalize() + (pd.Timedelta("1D") if shift else pd.Timedelta(0))   # label = trading day
    day = df.groupby(key).agg({"open": "first", "high": "max", "low": "min", "close": "last"})
    step = df.index[1] - df.index[0] if len(df) > 1 else pd.Timedelta("4h")
    if len(day) and (df.index[-1] + step - shift).tz_localize(None).normalize() == (df.index[-1] - shift).tz_localize(None).normalize():   # last day still forming
        day = day.iloc[:-1]
    return day


PULLBACK_MIN = 1.0   # Dec 11 (Otto's XAUUSD): a dealing-range low/high only counts once price has pulled
                     # back at least this x the average daily range from it (a 1-candle blip is not structure)


def internal_structure(day: pd.DataFrame) -> list[tuple[int, str, float, int, int]]:
    """Daily internal structure (Otto, Dec 11; basic SMC). Body closes only, wicks never break.
    Bearish: the strong high holds. The range low is the lowest candle since the last break; it is
    formed once price pulls back PULLBACK_MIN x avg daily range from it. A close below the lowest low
    since then (a wick lower moves the level, it doesn't break it) is a BOS, and the highest candle of
    that pullback becomes the new strong high. Only a close above the strong high flips it bullish;
    the lowest candle of the range becomes the strong low. Bullish mirrors.
    Returns events (index, trend after, strong level, strong candle, candle of the level that broke)."""
    h, l, c = day["high"].to_numpy(), day["low"].to_numpy(), day["close"].to_numpy()
    atr = (day["high"] - day["low"]).rolling(ATR_PERIOD, min_periods=1).mean().to_numpy()
    trend, strong, strong_i = None, None, None
    lo_i = hi_i = 0                      # where the current range low / high was made
    lo_ok = hi_ok = False                # formed: price pulled back far enough from it
    out = []
    for j in range(1, len(day)):
        lo_lvl_i = lo_i + int(l[lo_i:j].argmin())   # wicks lower move the level
        hi_lvl_i = hi_i + int(h[hi_i:j].argmax())
        if trend == "bearish" and c[j] > strong or trend is None and hi_ok and c[j] > h[hi_lvl_i]:
            brk = strong_i if trend == "bearish" else hi_lvl_i
            k = lo_i + int(l[lo_i:j + 1].argmin()) if trend == "bearish" else int(l[:j + 1].argmin())   # strong low = lowest of the range
            trend, strong, strong_i = "bullish", l[k], k
            out.append((j, trend, strong, k, brk))
            hi_i, hi_ok, lo_i, lo_ok = j, False, k, True
            continue
        if trend == "bullish" and c[j] < strong or trend is None and lo_ok and c[j] < l[lo_lvl_i]:
            brk = strong_i if trend == "bullish" else lo_lvl_i
            k = hi_i + int(h[hi_i:j + 1].argmax()) if trend == "bullish" else int(h[:j + 1].argmax())
            trend, strong, strong_i = "bearish", h[k], k
            out.append((j, trend, strong, k, brk))
            lo_i, lo_ok, hi_i, hi_ok = j, False, k, True
            continue
        if trend == "bearish" and lo_ok and c[j] < l[lo_lvl_i]:          # BOS down
            k = lo_i + 1 + int(h[lo_i + 1:j + 1].argmax())   # top of the pullback
            strong, strong_i = h[k], k
            out.append((j, trend, strong, k, lo_lvl_i))
            lo_i, lo_ok, hi_i = j, False, k
            continue
        if trend == "bullish" and hi_ok and c[j] > h[hi_lvl_i]:          # BOS up
            k = hi_i + 1 + int(l[hi_i + 1:j + 1].argmin())
            strong, strong_i = l[k], k
            out.append((j, trend, strong, k, hi_lvl_i))
            hi_i, hi_ok, lo_i = j, False, k
            continue
        if not lo_ok:
            if l[j] <= l[lo_i]:
                lo_i = j
            elif h[lo_i + 1:j + 1].max() - l[lo_i] >= PULLBACK_MIN * atr[j]:
                lo_ok = True
        if not hi_ok:
            if h[j] >= h[hi_i]:
                hi_i = j
            elif h[hi_i] - l[hi_i + 1:j + 1].min() >= PULLBACK_MIN * atr[j]:
                hi_ok = True
    return out


BIAS_DAYS = 63   # ~3 months of daily candles


def bias_3m(day: pd.DataFrame) -> str | None:
    """Jan 2 (Otto, TRX: "if you just zoom out you can tell we've been bearish recently"). Over the last 3 months:
    bearish when the low came after the high and price is still in the lower half of that range; bullish mirrors.
    Otherwise None (e.g. price has won back half the fall), and internal structure decides."""
    d = day.tail(BIAS_DAYS)
    if len(d) < 20:
        return None
    hi_i, lo_i = int(d["high"].to_numpy().argmax()), int(d["low"].to_numpy().argmin())
    mid, last = (d["high"].max() + d["low"].min()) / 2, float(d["close"].iloc[-1])
    if lo_i > hi_i and last < mid:
        return "bearish"
    if hi_i > lo_i and last > mid:
        return "bullish"
    return None


def daily_trend(df: pd.DataFrame) -> str | None:
    """The 3-month bias first, then daily INTERNAL structure (Otto, Dec 11) when the 3 months are mixed."""
    day = to_daily(df[["open", "high", "low", "close"]].astype(float))
    b = bias_3m(day)
    if b:
        return b
    ev = internal_structure(day) if len(day) >= 5 else []
    return ev[-1][1] if ev else None


def _trend_of(bars: pd.DataFrame) -> tuple[str | None, int]:
    """Last internal-structure trend on these bars, and how many breaks in a row went that way."""
    ev = internal_structure(bars) if len(bars) >= 5 else []
    if not ev:
        return None, 0
    t, n = ev[-1][1], 0
    for e in reversed(ev):
        if e[1] != t:
            break
        n += 1
    return t, n


def trend_stack(df: pd.DataFrame) -> dict:
    """Dec 31 (Otto: "factor in overall trend", USDCAD longs: "trend is so freaking clear"): weekly, daily and
    4H internal structure, plus how many daily breaks in a row went the same way."""
    o = df[["open", "high", "low", "close"]].astype(float)
    day = to_daily(o)
    wk = day.resample("W-FRI").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    w, _ = _trend_of(wk)
    dd, streak = _trend_of(day)
    b = bias_3m(day)
    if b and b != dd:   # Jan 2: the 3-month picture overrides a short bounce; no "clean streak" point then
        dd, streak = b, 0
    h4, _ = _trend_of(o)
    return {"w": w, "d": dd, "h4": h4, "streak": streak}


def trend_score(stack: dict, direction: str) -> int:
    """0-4: one point for each of weekly, daily and 4H pointing the zone's way, one more for a clean daily
    trend (2+ breaks in a row the zone's way)."""
    s = sum(stack.get(k) == direction for k in ("w", "d", "h4"))
    return s + int(stack.get("d") == direction and stack.get("streak", 0) >= 2)


USED_AWAY = 3.0   # the move away before the touch must be at least this x avg 4H range


def mark_used(df: pd.DataFrame, zones: list[Zone]) -> None:
    """Dec 11 (Otto, EURUSD 1 Dec supply): a zone that got mitigated and then did its job is no
    longer of interest. Job done = after the first touch, a 4H body closes past the extreme the
    move away made before price came back (supply: below the lowest low between the zone and the touch)."""
    l, h, c = df["low"].to_numpy(), df["high"].to_numpy(), df["close"].to_numpy()
    rng = (df["high"] - df["low"]).rolling(ATR_PERIOD, min_periods=1).mean().to_numpy()
    for z in zones:
        m = z.mitigated_idx
        if m is None or m <= z.end_idx + 2:
            continue
        a = z.end_idx + 1
        target = l[a:m].min() if z.direction == "bearish" else h[a:m].max()
        away = (z.bottom - target) if z.direction == "bearish" else (target - z.top)
        if away < USED_AWAY * rng[z.idx]:   # a small dip and straight back is not a finished trade idea
            continue
        for j in range(m, len(df)):
            if (c[j] < target) if z.direction == "bearish" else (c[j] > target):
                z.used_idx = j
                break


# ---------- main entry points ----------

def detect(df: pd.DataFrame) -> list[Zone]:
    df = df[["open", "high", "low", "close"]].astype(float)
    liq = liquidity_levels(df)
    zones = merge_stacked(find_fvg_zones(df))
    add_edges(df, zones, liq)
    swings = structure_swings(df)
    extend_to_extreme(df, zones, swings)
    extend_to_internal(df, zones, liq)
    refine_large(df, zones)
    extend_to_last_opposite(df, zones)
    widen_small_chains(df, zones, swings)
    zones = drop_small(df, zones)          # Dec 31 (USDCAD Nov 5): drop minor zones BEFORE deduping, so a minor
    zones = dedupe_same_leg(zones)         # first zone can't knock out the real one of the same leg
    mark_invalidation(df, zones)
    mark_mitigation(df, zones)
    mark_used(df, zones)
    mark_sweeps(df, zones, liq)
    mark_lq_front(df, zones, liq)
    swings = structure_swings(df)
    mark_bos(df, zones, swings)
    mark_chains(df, zones, swings)
    mark_flips(zones, df)
    t = daily_trend(df)
    for z in zones:
        z.trend = None if t is None else ("pro" if z.direction == t else "counter")
    return [z for z in zones if not z.hidden]


def avg_range(df: pd.DataFrame, period: int = ATR_PERIOD) -> float:
    return float((df["high"] - df["low"]).tail(period).mean())


# Dec 7 review (Otto): range alerts were 14/20 invalid, 0 high probability -> refined only.
SEND_RANGE_ALERTS = False


def alerts(df: pd.DataFrame, zones: list[Zone] | None = None) -> list[tuple[Zone, str, float]]:
    """Live zones (refined zone not yet touched) with >= 1 confluence.
    Two separate alerts per zone, each when price is within PROXIMITY_CANDLES average
    4H ranges of that zone's near edge:
      "range"   - the range zone (earliest warning)
      "refined" - the refined zone
    When a zone has no separate range (range == refined) only "refined" is sent.
    Returns (zone, kind, distance in average candles; 0 = already inside)."""
    zones = detect(df) if zones is None else zones
    rng = avg_range(df)
    last = float(df["close"].iloc[-1])
    out = []
    for z in zones:
        if z.mitigated_idx is not None or z.score == 0 or z.end_idx + 2 >= len(df) - 1:
            continue
        edges = [("refined", z.top, z.bottom)]
        if SEND_RANGE_ALERTS and (z.range_top, z.range_bottom) != (z.top, z.bottom):
            edges.insert(0, ("range", z.range_top, z.range_bottom))
        for kind, top, bottom in edges:
            dist = (last - top) if z.direction == "bullish" else (bottom - last)
            if dist <= PROXIMITY_CANDLES * rng:   # negative = already inside
                out.append((z, kind, max(dist, 0.0) / rng))
    return out


# ---------- trade plan (Dec 31, Otto: Omentis suggests TP and SL for every zone) ----------
MIN_RR = 1.5          # demo rules: skip a target closer than 1.5R
SL_BUFFER = 0.0       # Jan 2 (Otto): "it shouldn't include a small buffer": stop exactly at the far edge (was 0.05x avg range)


def trade_plan(df: pd.DataFrame, z: Zone) -> dict:
    """Entry at the near edge, stop just beyond the far edge, target at the nearest untaken 4H liquidity
    (fractal high for longs, fractal low for shorts) at least MIN_RR away. tp None = no clean target."""
    h, l = df["high"].to_numpy(), df["low"].to_numpy()
    buf = SL_BUFFER * avg_range(df)
    bull = z.direction == "bullish"
    entry = z.top if bull else z.bottom
    sl = (z.bottom - buf) if bull else (z.top + buf)
    risk = abs(entry - sl)
    tp, rr = None, None
    if risk > 0:
        cands = []
        for k, side, p in liquidity_levels(df):
            if side != ("high" if bull else "low") or k <= z.idx:
                continue
            after_h, after_l = h[k + 1:], l[k + 1:]
            untaken = (after_h.max() < p) if bull and len(after_h) else (after_l.min() > p) if len(after_l) else True
            r = ((p - entry) if bull else (entry - p)) / risk
            if untaken and r >= MIN_RR:
                cands.append((r, p))
        if cands:
            rr, tp = min(cands)
    return {"entry": float(entry), "sl": float(sl), "tp": None if tp is None else float(tp),
            "rr": None if rr is None else round(float(rr), 2)}


def grade(z: Zone) -> str:
    """Dec 31: the buckets from Otto's backtests. A+ = pro trend + sweep + chain, A = pro trend + chain,
    B = pro trend, C = counter trend or still too large. Jan 2 (Otto, ETH): chain + flip is A+ too
    ("double confluence"); not in the backtests yet."""
    if z.large or z.trend != "pro":
        return "C"
    if z.chain and (z.sweep or z.flip):
        return "A+"
    return "A" if z.chain else "B"
