"""TJR 2026 day-trading model, made mechanical for QQQ/SPY (stand-ins for NQ/ES futures).

Rules (from TJR's "My UPDATED Day Trading Strategy (2026)"), and how each is coded here:

1. Liquidity levels: previous regular-session high/low and today's premarket high/low
   (08:00-09:30 ET on Alpaca's IEX feed). Asia/London levels don't exist for ETFs; the
   1H/4H levels are left out, as in the TradingView version.
2. Sweep: between 09:30 and the alignment cutoff (10:20 ET), a 1-minute bar trades through
   a level. A sweep of a high sets up a short; a sweep of a low sets up a long.
3. 5-minute shift: after the sweep, a CLOSED 5-minute bar either breaks structure against
   the sweep (closes beyond the last confirmed 5m swing point) or inverts a 5m fair value
   gap (closes through the far side of an FVG pointing the sweep's way).
4. Alignment (SMT filter): the other index must also show a 5m shift the same way, by the
   cutoff. If the two aren't aligned by 10:20 ET, nothing is traded that day.
5. Retrace: price comes back into the displacement leg's equilibrium (50%) or fills a 5m
   FVG left by the leg. A new extreme beyond the sweep cancels the setup.
6. Entry: a 1-minute break of structure in the trade direction after the retrace, filled at
   the next 1m open. Stop: beyond the retrace's extreme (approximates his "second high").
7. Targets: half at the nearest liquidity level (at least 1R away, else 1R), then the stop
   goes to break-even; the rest at the next level (at least 2R, else 3R). Anything still
   open is closed at 15:55 ET. One trade per day; no premarket trading.

Shorts are coded once; longs reuse the same code on price-mirrored bars (high <-> -low).
All decisions use bars that have closed, and swing points only once they are confirmed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import time as dtime

import numpy as np
import pandas as pd

NY = "America/New_York"
RTH_OPEN, RTH_CLOSE = dtime(9, 30), dtime(16, 0)
PREMARKET_FROM = dtime(4, 0)


@dataclass
class TJRParams:
    cutoff: dtime = dtime(10, 20)        # sweep, 5m shift and alignment must all happen by now
    entry_deadline: dtime = dtime(11, 30)  # no new entries after this
    flat_by: dtime = dtime(15, 55)       # close anything still open
    swing5: int = 2                      # 5m fractal: bars on each side
    swing1: int = 1                      # 1m fractal: bars on each side
    tp1_min_r: float = 1.0
    tp2_min_r: float = 2.0
    tp2_default_r: float = 3.0
    stop_buffer: float = 0.01            # $ beyond the retrace extreme
    # Variants (defaults = the rules as described above)
    shifts: tuple = ("5m BOS", "5m iFVG")  # which 5m shift types count
    sweep_after_min: int = 0             # ignore sweeps in the first N minutes after the open
    stop_mode: str = "retrace"           # "retrace" extreme, or "sweep" extreme (wider)
    min_risk_pct: float = 0.0            # skip setups whose stop is closer than this % of price
    targets: str = "liquidity"           # "liquidity" (partial then BE) or "fixed" (all out at fixed_r)
    fixed_r: float = 2.0
    need_alignment: bool = True          # require the other index to shift too


@dataclass
class Setup:
    """One trade plan, in mirrored ("short") coordinates: profit when price falls."""
    side: int                     # -1 short, +1 long (in real prices)
    sweep_time: pd.Timestamp
    level_name: str
    shift_time: pd.Timestamp
    shift_kind: str
    entry_time: pd.Timestamp      # bar whose open is the fill
    entry: float
    stop: float
    tp1: float
    tp2: float
    notes: dict = field(default_factory=dict)


def to_ny(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.index = pd.to_datetime(out.index, utc=True).tz_convert(NY)
    return out


def mirror(df: pd.DataFrame) -> pd.DataFrame:
    """Price-flip so a long setup reads like a short one."""
    return pd.DataFrame({"open": -df["open"], "high": -df["low"], "low": -df["high"],
                         "close": -df["close"], "volume": df["volume"]}, index=df.index)


def resample5(df1: pd.DataFrame) -> pd.DataFrame:
    """5-minute bars labelled by their CLOSE time (09:30-09:35 -> 09:35)."""
    r = df1.resample("5min", label="right", closed="left", origin="start_day")
    out = pd.DataFrame({"open": r["open"].first(), "high": r["high"].max(),
                        "low": r["low"].min(), "close": r["close"].last()}).dropna()
    return out


def swing_lows(low: np.ndarray, n: int) -> np.ndarray:
    """Bool array: low[i] is a fractal swing low (lowest of n bars each side). Known at i+n."""
    out = np.zeros(len(low), bool)
    for i in range(n, len(low) - n):
        w = low[i - n:i + n + 1]
        out[i] = low[i] == w.min() and (w == low[i]).sum() == 1
    return out


def shift_down(b5: pd.DataFrame, after: pd.Timestamp, until: pd.Timestamp, n: int,
               kinds=("5m BOS", "5m iFVG")):
    """First closed 5m bar in (after, until] that turns bearish. Returns (time, kind) or None.

    BOS: close below the latest swing low confirmed before that bar.
    iFVG: close below the bottom of a bullish FVG formed in the last 6 bars.
    """
    if b5.empty:
        return None
    lo, hi, cl = b5["low"].to_numpy(), b5["high"].to_numpy(), b5["close"].to_numpy()
    sl = swing_lows(lo, n)
    idx = b5.index
    for k in range(len(b5)):
        t = idx[k]
        if t <= after or t > until:
            continue
        # latest swing low confirmed by bar k-1 (swing at j needs bars up to j+n <= k-1)
        js = [j for j in range(0, k - n) if sl[j]]
        if "5m BOS" in kinds and js and cl[k] < lo[js[-1]]:
            return t, "5m BOS"
        if "5m iFVG" in kinds:
            for j in range(max(2, k - 6), k):
                if lo[j] > hi[j - 2] and cl[k] < hi[j - 2]:
                    return t, "5m iFVG"
    return None


def _levels(prev_rth: pd.DataFrame | None, pre: pd.DataFrame) -> dict[str, float]:
    lv = {}
    if prev_rth is not None and not prev_rth.empty:
        lv["prev-day high"] = float(prev_rth["high"].max())
        lv["prev-day low"] = float(prev_rth["low"].min())
    if not pre.empty:
        lv["premarket high"] = float(pre["high"].max())
        lv["premarket low"] = float(pre["low"].min())
    return lv


def find_short(day1: pd.DataFrame, other1: pd.DataFrame, lv_hi: dict[str, float],
               lv_lo: dict[str, float], p: TJRParams) -> Setup | None:
    """Short setup on one day's RTH 1m bars (already mirrored for longs).

    lv_hi: levels above (buy-side liquidity to sweep); lv_lo: levels below (targets).
    """
    if day1.empty or not lv_hi:
        return None
    d = day1.index[0].normalize()
    cutoff = d + pd.Timedelta(hours=p.cutoff.hour, minutes=p.cutoff.minute)
    deadline = d + pd.Timedelta(hours=p.entry_deadline.hour, minutes=p.entry_deadline.minute)
    hi = day1["high"].to_numpy()
    idx = day1.index

    # 2. sweep: first 1m bar through any buy-side level (bar must close by the cutoff)
    sweep_i, level_name = None, None
    for i, t in enumerate(idx):
        if t + pd.Timedelta(minutes=1) > cutoff:
            break
        if t < d + pd.Timedelta(hours=9, minutes=30 + p.sweep_after_min):
            continue
        hit = [(v, nm) for nm, v in lv_hi.items() if hi[i] > v]
        if hit:
            sweep_i, level_name = i, max(hit)[1]
            break
    if sweep_i is None:
        return None
    sweep_t = idx[sweep_i]
    sweep_close = sweep_t + pd.Timedelta(minutes=1)

    # 3. 5m shift on this index, and 4. on the other index, both by the cutoff
    b5 = resample5(day1)
    s = shift_down(b5, sweep_close - pd.Timedelta(minutes=5), cutoff, p.swing5, p.shifts)
    if s is None:
        return None
    shift_t, shift_kind = s
    o5 = resample5(other1)
    if p.need_alignment and shift_down(o5, sweep_close - pd.Timedelta(minutes=20), cutoff, p.swing5) is None:
        return None

    # displacement leg from the sweep to the shift
    leg = day1[(idx >= sweep_t) & (idx < shift_t)]
    leg_high, leg_low = float(leg["high"].max()), float(leg["low"].min())
    eq = (leg_high + leg_low) / 2
    leg5 = b5[(b5.index > sweep_close) & (b5.index <= shift_t)]
    fvg_tops = []  # bearish 5m FVG: high[j] < low[j-2]; the gap's top is low[j-2]
    l5, h5 = b5["low"].to_numpy(), b5["high"].to_numpy()
    for j in range(2, len(b5)):
        if b5.index[j] in leg5.index and h5[j] < l5[j - 2]:
            fvg_tops.append(float(l5[j - 2]))
    zone = min([eq] + fvg_tops)  # first of equilibrium / FVG fill that price reaches

    # 5. retrace into the zone, then 6. a 1m BOS down
    after = day1[idx >= shift_t]
    a_hi, a_lo, a_cl = after["high"].to_numpy(), after["low"].to_numpy(), after["close"].to_numpy()
    a_idx = after.index
    retrace_i = None
    for i in range(len(after)):
        if a_idx[i] + pd.Timedelta(minutes=1) > deadline:
            return None
        if a_hi[i] > leg_high:
            return None  # new high beyond the sweep: setup failed
        if retrace_i is None:
            if a_hi[i] >= zone:
                retrace_i = i
            continue
        # 1m swing lows confirmed since the retrace began
        n = p.swing1
        lows = a_lo[retrace_i:i]
        js = [retrace_i + j for j in range(n, len(lows) - n)
              if lows[j] == lows[j - n:j + n + 1].min()]
        ref = a_lo[js[-1]] if js else None
        if ref is not None and a_cl[i] < ref:
            if i + 1 >= len(after):
                return None
            entry = float(after["open"].iloc[i + 1])
            stop = (leg_high if p.stop_mode == "sweep" else float(a_hi[retrace_i:i + 1].max())) + p.stop_buffer
            risk = stop - entry
            if risk <= 0 or risk < abs(entry) * p.min_risk_pct / 100:
                return None
            if p.targets == "fixed":
                tp = entry - p.fixed_r * risk
                return Setup(-1, sweep_t, level_name, shift_t, shift_kind, a_idx[i + 1],
                             entry, stop, tp, tp, {"zone": zone, "leg_high": leg_high, "leg_low": leg_low})
            below = sorted({v for v in list(lv_lo.values()) + [leg_low] if v < entry}, reverse=True)
            t1 = [v for v in below if entry - v >= p.tp1_min_r * risk]
            tp1 = t1[0] if t1 else entry - p.tp1_min_r * risk
            t2 = [v for v in below if v < tp1 and entry - v >= p.tp2_min_r * risk]
            # second target always beyond the first
            tp2 = t2[0] if t2 else min(entry - p.tp2_default_r * risk, tp1 - p.tp1_min_r * risk)
            return Setup(-1, sweep_t, level_name, shift_t, shift_kind, a_idx[i + 1],
                         entry, stop, tp1, tp2, {"zone": zone, "leg_high": leg_high, "leg_low": leg_low})
    return None


def split_days(df: pd.DataFrame) -> dict:
    """{date: that day's 1m bars} for NY-time data."""
    return {d: g for d, g in df.groupby(df.index.date)}


def rth(day_df: pd.DataFrame | None) -> pd.DataFrame | None:
    if day_df is None:
        return None
    t = day_df.index.time
    return day_df[(t >= RTH_OPEN) & (t < RTH_CLOSE)]


def premarket(day_df: pd.DataFrame) -> pd.DataFrame:
    t = day_df.index.time
    return day_df[(t >= PREMARKET_FROM) & (t < RTH_OPEN)]


def find_setup(prim_day: pd.DataFrame, other_day: pd.DataFrame | None,
               prim_prev_day: pd.DataFrame | None, p: TJRParams) -> Setup | None:
    """Earliest-entry setup (short or long) for one trading day, from that day's 1m bars."""
    if other_day is None:
        return None
    d1, o1 = rth(prim_day), rth(other_day)
    if d1.empty or o1.empty:
        return None
    lv = _levels(rth(prim_prev_day), premarket(prim_day))
    first_px = float(d1["open"].iloc[0])
    hi_lv = {k: v for k, v in lv.items() if v > first_px * 0.98}
    lo_lv = {k: v for k, v in lv.items() if v < first_px * 1.02}
    cands = []
    s = find_short(d1, o1, {k: v for k, v in hi_lv.items() if "high" in k},
                   {k: v for k, v in lo_lv.items() if "low" in k}, p)
    if s:
        cands.append(s)
    # long: mirror prices; lows become highs
    m1, mo = mirror(d1), mirror(o1)
    l = find_short(m1, mo, {k: -v for k, v in lo_lv.items() if "low" in k},
                   {k: -v for k, v in hi_lv.items() if "high" in k}, p)
    if l:
        l = Setup(1, l.sweep_time, l.level_name, l.shift_time, l.shift_kind, l.entry_time,
                  -l.entry, -l.stop, -l.tp1, -l.tp2,
                  {k: -v for k, v in l.notes.items()})
        cands.append(l)
    return min(cands, key=lambda x: x.entry_time) if cands else None
