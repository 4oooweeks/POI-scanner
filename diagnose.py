"""
Why did the scanner miss a zone? (Dec 26, Otto's missed AUDJPY / USDCHF supplies.)

  python diagnose.py "AUD_JPY:bearish:105.932:106.312;USD_CHF:bearish:0.86360:0.86575"

For each zone you marked (symbol, direction, bottom, top) it downloads the same 4H candles the scanner uses,
runs every detection step, and says where your zone dropped out:
  no 3-candle gap at that level · merged into a bigger zone · too small · mitigated · invalidated · used up ·
  no confluence · side-feed filter (needs sweep AND chain) · too far from price.
"""
from __future__ import annotations

import os
import sys

import pandas as pd

import detector as d
import scanner


def overlaps(z, lo, hi):
    return z.bottom <= hi and z.top >= lo


def when(df, i):
    return "never" if i is None else f"{df.index[i]:%d %b %H:%M}"


def check(symbol: str, direction: str, lo: float, hi: float, group: str = "side") -> str:
    df = scanner.fetch_market(symbol, group, "utc" if group == "crypto" else "ny", os.environ.get("TWELVEDATA_KEY"))
    df = df[["open", "high", "low", "close"]].astype(float)
    rng = (df["high"] - df["low"]).rolling(d.ATR_PERIOD, min_periods=1).mean().to_numpy()
    out = [f"== {symbol} {direction} {lo}-{hi} (last close {df['close'].iloc[-1]:.5g}, avg 4H range {d.avg_range(df):.5g})"]

    # the detection steps, in order, like detect()
    liq = d.liquidity_levels(df)
    raw = [z for z in d.find_fvg_zones(df) if z.direction == direction]
    zones = d.merge_stacked(d.find_fvg_zones(df))
    d.add_edges(df, zones, liq)
    swings = d.structure_swings(df)
    d.extend_to_extreme(df, zones, swings)
    d.extend_to_internal(df, zones, liq)
    d.refine_large(df, zones)
    mine = [z for z in zones if z.direction == direction and (overlaps(z, lo, hi) or (z.range_bottom <= hi and z.range_top >= lo))]
    if not mine:
        near = sorted((z for z in zones if z.direction == direction), key=lambda z: min(abs(z.bottom - hi), abs(z.top - lo)))[:3]
        raw_here = [z for z in raw if overlaps(z, lo, hi)]
        out.append("NOT FOUND: no zone overlaps your box after the zone-building steps.")
        out.append(f"  3-candle gaps (FVG) at that level before merging: {len(raw_here)}"
                   + ("" if raw_here else "  -> no FVG formed there: the zone isn't a gap-based zone, so rule 1 (C1 of an FVG) can't see it"))
        for z in near:
            out.append(f"  nearest {direction} zone: {z.bottom:.5g}-{z.top:.5g} from {when(df, z.idx)}")
        return "\n".join(out)
    allz = d.drop_small(df, zones)   # the rest of detect(), on every zone (chains need the earlier zones too)
    d.mark_invalidation(df, allz); d.mark_mitigation(df, allz); d.mark_used(df, allz)
    d.mark_sweeps(df, allz, liq); d.mark_lq_front(df, allz, liq)
    sw = d.structure_swings(df); d.mark_bos(df, allz, sw); d.mark_chains(df, allz, sw)
    kept = [z for z in mine if z in allz]
    t = d.daily_trend(df)
    last = float(df["close"].iloc[-1]); ar = d.avg_range(df)
    for z in mine:
        h = (z.top - z.bottom) / rng[z.idx]
        line = f"FOUND {z.bottom:.5g}-{z.top:.5g} (C1 {when(df, z.idx)}, {h:.2f}x avg range{', refined' if z.refined else ''}{', still large' if z.large else ''})"
        if z not in kept:
            out.append(line + f"\n  DROPPED: too small (< {d.MIN_ZONE_RATIO}x avg range)")
            continue
        z.trend = None if t is None else ("pro" if z.direction == t else "counter")
        dist = ((z.bottom - last) if direction == "bearish" else (last - z.top)) / ar
        why = []
        if z.mitigated_idx is not None: why.append(f"mitigated {when(df, z.mitigated_idx)} (first touch kills it for alerts)")
        if z.invalid_idx is not None: why.append(f"invalidated {when(df, z.invalid_idx)}")
        if z.used_idx is not None: why.append(f"used up {when(df, z.used_idx)}")
        if z.score == 0: why.append("no confluence (sweep / chain / BOS / LQ)")
        if group in scanner.SIDE_GROUPS and not scanner.side_zone(z): why.append(f"side feed needs sweep AND chain (sweep={z.sweep}, chain={z.chain})")
        if dist > d.PROXIMITY_CANDLES: why.append(f"{dist:.1f} avg ranges away (alerts start at {d.PROXIMITY_CANDLES})")
        out.append(line + f"\n  confluences: {', '.join(z.confluences) or 'none'} · trend: {z.trend} · {max(dist, 0):.1f} ranges away"
                   + ("\n  REJECTED: " + "; ".join(why) if why else "\n  PASSES every rule: it should have been alerted (check state.json: already sent earlier?)"))
    return "\n".join(out)


if __name__ == "__main__":
    q = sys.argv[1] if len(sys.argv) > 1 else ""
    for part in [p for p in q.split(";") if p.strip()]:
        bits = part.strip().split(":")
        sym, direction, a, b = bits[0], bits[1], float(bits[2]), float(bits[3])
        group = bits[4] if len(bits) > 4 else "side"
        try:
            print(check(sym, direction, min(a, b), max(a, b), group), flush=True)
        except Exception as e:
            print(f"== {sym}: could not check ({e})", flush=True)
