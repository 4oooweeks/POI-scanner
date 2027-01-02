"""
Learns from Otto's reviews in Omentis (Dec 26): every zone he calls Take or Skip trains a small model of
"would Otto take this zone?". The scanner then

  - ranks charts by that probability (best first),
  - sends charts where every zone looks like a skip without a buzz, once the model has enough calls
    (they still arrive, so he keeps reviewing them and the model can't drift into a blind spot),
  - reports what it learned (Lab > Scanner zones): how many calls, how often it agrees with him,
    and which features push him to take or skip.

Model: logistic regression with strong L2, on features the scanner already has per zone. Small and honest:
until MIN_CALLS calls (with both takes and skips) it stays switched off and changes nothing.
Missed zones (ones he logged himself) are counted and reported; they can't train the model because the
scanner never saw them, so they go to the weekly rule review instead.
"""
from __future__ import annotations

import os

import numpy as np
import requests

MIN_CALLS = 40      # calls before the model ranks anything
MIN_EACH = 8        # ...with at least this many takes and this many skips
QUIET_CALLS = 80    # calls before low-odds charts stop buzzing
QUIET_BELOW = 0.15  # take probability under which a zone counts as low odds
L2 = 1.0

FEATURES = ["pro trend", "sweep", "chain", "flip", "first chain", "LQ in front", "BOS", "extreme", "refined", "still large",
            "zone height", "distance", "trend score", "main watchlist", "side FX", "crypto"]


def features(z: dict) -> list[float]:
    tags = set(z.get("tags") or [])
    g = str(z.get("group") or "")
    return [
        1.0 if str(z.get("kind", "")).startswith("pro") else 0.0,
        1.0 if "sweep" in tags else 0.0,
        1.0 if "chain" in tags else 0.0,
        1.0 if "flip" in tags else 0.0,
        1.0 if "first chain" in tags else 0.0,
        1.0 if "lq" in tags else 0.0,
        1.0 if "bos" in tags else 0.0,
        1.0 if "extreme" in tags else 0.0,
        1.0 if z.get("refined") else 0.0,
        1.0 if z.get("large") else 0.0,
        min(float(z.get("height") or 1.0), 4.0) / 2.0,
        min(float(z.get("dist") or 0.0), 10.0) / 5.0,
        float(z.get("trend") or 0) / 4.0,
        1.0 if ("fx" in g.split(",") or "indices" in g.split(",")) else 0.0,
        1.0 if "side" in g.split(",") else 0.0,
        1.0 if "crypto" in g.split(",") else 0.0,
    ]


def fit(X: np.ndarray, y: np.ndarray, l2: float = L2, steps: int = 400) -> np.ndarray:
    """Logistic regression by Newton steps (intercept unpenalised). Returns weights, intercept last."""
    A = np.hstack([X, np.ones((len(X), 1))])
    w = np.zeros(A.shape[1])
    R = np.eye(A.shape[1]) * l2
    R[-1, -1] = 0.0
    for _ in range(steps):
        p = 1 / (1 + np.exp(-A @ w))
        g = A.T @ (p - y) + R @ w
        H = A.T @ (A * (p * (1 - p))[:, None]) + R + np.eye(A.shape[1]) * 1e-6
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-7:
            break
    return w


def predict(w: np.ndarray, X: np.ndarray) -> np.ndarray:
    A = np.hstack([X, np.ones((len(X), 1))])
    return 1 / (1 + np.exp(-A @ w))


MIN_ORDERS = 5     # days you reordered the watchlist before your order ranks anything


def pairs_of(orders: list[dict]) -> list[tuple[list[float], list[float], str]]:
    """Dec 31 (Otto: rearrange the watchlist so the scanner learns): every reorder says "this pair above that one".
    One ranking per day (the latest); each pair of rows becomes one preference."""
    out = []
    for o in orders:
        rows = [r for r in o.get("order") or [] if isinstance(r, dict)]
        for i in range(len(rows)):
            for j in range(i + 1, len(rows)):
                out.append((features(rows[i]), features(rows[j]), str(o.get("day") or "")))
    return out


class Ranker:
    """Learns your watchlist order: logistic regression on feature differences (higher row minus lower row)."""
    def __init__(self, orders: list[dict]):
        P = pairs_of(orders)
        self.days = len({d for *_, d in P}) if P else 0
        self.pairs = len(P)
        self.active = self.days >= MIN_ORDERS
        self.w = None
        self.agree = None
        if self.active:
            D = np.array([np.subtract(a, b) for a, b, _ in P])
            X, y = np.vstack([D, -D]), np.r_[np.ones(len(D)), np.zeros(len(D))]
            self.w = fit(X, y)
            # honest agreement: leave one day out, how many of that day's "A above B" calls it gets right
            days = [d for *_, d in P]; hits = tot = 0
            for day in set(days):
                m = np.array([x != day for x in days])
                if m.all() or not m.any():
                    continue
                wi = fit(np.vstack([D[m], -D[m]]), np.r_[np.ones(m.sum()), np.zeros(m.sum())], steps=60)
                hits += int((predict(wi, D[~m]) >= 0.5).sum()); tot += int((~m).sum())
            self.agree = hits / tot if tot else None

    def score(self, z: dict) -> float | None:
        if not self.active:
            return None
        return float(np.dot(self.w[:-1], features(z)))

    def summary(self) -> dict:
        out = {"days": self.days, "pairs": self.pairs, "active": self.active, "need": MIN_ORDERS,
               "agree": None if self.agree is None else round(self.agree, 3), "weights": []}
        if self.active:
            out["weights"] = sorted(([f, round(float(v), 2)] for f, v in zip(FEATURES, self.w[:-1])), key=lambda t: -abs(t[1]))[:6]
        return out


class Model:
    def __init__(self, reviews: list[dict], orders: list[dict] | None = None):
        self.reviews = reviews
        self.ranker = Ranker(orders or [])
        calls = [r for r in reviews if not r.get("missed") and r.get("review") in ("Take", "Skip")]
        self.missed = [r for r in reviews if r.get("missed")]
        self.n = len(calls)
        self.takes = sum(r["review"] == "Take" for r in calls)
        self.skips = self.n - self.takes
        self.active = self.n >= MIN_CALLS and self.takes >= MIN_EACH and self.skips >= MIN_EACH
        self.quiet = self.active and self.n >= QUIET_CALLS
        self.w = None
        self.agree = None
        if self.active:
            X = np.array([features(r) for r in calls])
            y = np.array([1.0 if r["review"] == "Take" else 0.0 for r in calls])
            self.w = fit(X, y)
            # honest agreement: leave-one-out is cheap at this size
            hits = 0
            for i in range(len(y)):
                m = np.ones(len(y), bool); m[i] = False
                wi = fit(X[m], y[m], steps=60)
                hits += int((predict(wi, X[i:i + 1])[0] >= 0.5) == (y[i] == 1))
            self.agree = hits / len(y)
        reasons: dict[str, int] = {}
        for r in calls:
            if r["review"] == "Skip":
                for x in r.get("reasons") or []:
                    reasons[x] = reasons.get(x, 0) + 1
        self.skip_reasons = sorted(reasons.items(), key=lambda t: -t[1])[:5]

    def rank(self, z: dict) -> float | None:
        return self.ranker.score(z)

    def prob(self, z: dict) -> float | None:
        if not self.active:
            return None
        return float(predict(self.w, np.array([features(z)]))[0])

    def low_odds(self, zs: list[dict]) -> bool:
        """True when every zone on a chart looks like a skip (and the model has earned the right to say so)."""
        ps = [z.get("fit") for z in zs]
        return self.quiet and bool(ps) and all(p is not None and p < QUIET_BELOW for p in ps)

    def summary(self) -> dict:
        out = {"n": self.n, "takes": self.takes, "skips": self.skips, "missed": len(self.missed),
               "active": self.active, "quiet": self.quiet, "need": MIN_CALLS, "needEach": MIN_EACH,
               "quietAt": QUIET_CALLS, "agree": None if self.agree is None else round(self.agree, 3),
               "skipReasons": self.skip_reasons, "weights": [], "order": self.ranker.summary()}
        if self.active:
            out["weights"] = sorted(([f, round(float(v), 2)] for f, v in zip(FEATURES, self.w[:-1])), key=lambda t: -abs(t[1]))[:8]
        return out


def load() -> Model:
    """Your calls from Omentis. No connection (or no Omentis secrets) = an empty model that changes nothing."""
    url, key = os.environ.get("EDGELAB_URL"), os.environ.get("EDGELAB_KEY")
    if not (url and key):
        return Model([])
    try:
        r = requests.get(url, headers={"x-scanner-key": key}, timeout=60)
        r.raise_for_status()
        j = r.json()
        return Model(j.get("reviews") or [], j.get("orders") or [])
    except Exception as e:  # learning must never stop the scanner
        print(f"[learn] reviews not loaded: {e}")
        return Model([])
