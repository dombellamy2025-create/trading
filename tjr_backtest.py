"""Backtest of the TJR 2026 model (bot/strategies/tjr.py) on QQQ and SPY 1-minute bars.

    python tjr_backtest.py                 # QQQ traded, SPY as the confirming index (and the reverse)
    python tjr_backtest.py --refresh       # re-download 1m bars from Alpaca
    python tjr_backtest.py --slippage 0.0001

Fills (1m bars): entry at the open of the bar after the 1m BOS. Stop and targets are checked
intrabar on each later bar; if a bar touches both the stop and a target, the stop is assumed
to fill first (conservative). Slippage is applied against you on every fill.
Sizing: 1% of equity at risk to the stop, capped at 2x equity notional, whole shares.
Each symbol runs on its own $100k account; results are research only, not a promise.
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import time as dtime

import numpy as np
import pandas as pd

from bot.strategies.tjr import NY, TJRParams, find_setup, split_days, to_ny
from config import project_path

CAPITAL = 100_000.0
RISK = 0.01
MAX_NOTIONAL = 2.0


def load(sym: str, refresh: bool) -> pd.DataFrame:
    path = project_path(f"data/{sym}_1m.csv")
    if refresh or not os.path.exists(path):
        from bot.broker import AlpacaBroker
        from config import ALL_INSTRUMENTS, Settings
        inst = next(i for i in ALL_INSTRUMENTS if i.symbol == sym)
        AlpacaBroker(Settings()).bars(inst, 1, 190).to_csv(path)
    df = pd.read_csv(path, index_col=0)
    return to_ny(df)


def simulate(setup, day1: pd.DataFrame, equity: float, slip: float, p: TJRParams) -> dict | None:
    side = setup.side
    entry = setup.entry * (1 + slip * side)          # pay up on entry
    risk_ps = abs(setup.stop - setup.entry)
    qty = int(min(equity * RISK / risk_ps, equity * MAX_NOTIONAL / entry))
    if qty < 2:
        return None
    bars = day1[day1.index >= setup.entry_time]
    flat_t = bars.index[0].normalize() + pd.Timedelta(hours=p.flat_by.hour, minutes=p.flat_by.minute)
    stop, half, rest = setup.stop, qty // 2, qty - qty // 2
    open_qty, pnl, tp1_done, exits = qty, 0.0, False, []

    def fill(px, n, why, t):
        nonlocal pnl, open_qty
        px = px * (1 - slip * side)                  # give up on exit
        pnl += (px - entry) * n * side
        open_qty -= n
        exits.append((str(t), why, round(px, 2), n))

    for t, b in bars.iterrows():
        first = t == setup.entry_time
        if t >= flat_t:
            fill(b["open"], open_qty, "time 15:55", t)
            break
        hit_stop = (b["low"] <= stop) if side == 1 else (b["high"] >= stop)
        if hit_stop:
            px = stop if not ((side == 1 and b["open"] < stop) or (side == -1 and b["open"] > stop)) else b["open"]
            fill(px, open_qty, "break-even" if tp1_done else "stop", t)
            break
        if not tp1_done and ((side == 1 and b["high"] >= setup.tp1) or (side == -1 and b["low"] <= setup.tp1)):
            fill(setup.tp1, half, "TP1", t)
            tp1_done, stop = True, setup.entry      # stop to break-even
        if tp1_done and ((side == 1 and b["high"] >= setup.tp2) or (side == -1 and b["low"] <= setup.tp2)):
            fill(setup.tp2, open_qty, "TP2", t)
            break
    if open_qty > 0:
        fill(bars["close"].iloc[-1], open_qty, "day end", bars.index[-1])
    r = pnl / (risk_ps * qty)
    return {"date": str(setup.entry_time.date()), "side": "LONG" if side == 1 else "SHORT",
            "swept": setup.level_name, "sweep_time": str(setup.sweep_time.time()),
            "shift": setup.shift_kind, "entry_time": str(setup.entry_time.time()),
            "entry": round(setup.entry, 2), "stop": round(setup.stop, 2),
            "tp1": round(setup.tp1, 2), "tp2": round(setup.tp2, 2), "qty": qty,
            "pnl": round(pnl, 2), "r": round(r, 2), "exits": exits}


def run(prim: pd.DataFrame, other: pd.DataFrame, slip: float, p: TJRParams):
    pd_, od = split_days(prim), split_days(other)
    days = sorted(d for d in pd_ if not pd_[d].between_time("09:30", "15:59").empty)
    equity, trades, curve = CAPITAL, [], []
    for i, d in enumerate(days):
        s = find_setup(pd_[d], od.get(d), pd_[days[i - 1]] if i else None, p)
        if s:
            tr = simulate(s, pd_[d].between_time("09:30", "15:59"), equity, slip, p)
            if tr:
                equity += tr["pnl"]
                tr["equity"] = round(equity, 2)
                trades.append(tr)
        curve.append((str(d), equity))
    return trades, curve, len(days)


def stats(trades, curve, ndays):
    eq = pd.Series([c[1] for c in curve])
    dd = float((eq / eq.cummax() - 1).min()) if len(eq) else 0.0
    rs = [t["r"] for t in trades]
    wins = [t for t in trades if t["pnl"] > 0]
    gp = sum(t["pnl"] for t in wins)
    gl = -sum(t["pnl"] for t in trades if t["pnl"] < 0)
    daily = eq.pct_change().dropna()
    sharpe = float(daily.mean() / daily.std() * np.sqrt(252)) if daily.std() > 0 else 0.0
    return {"days": ndays, "trades": len(trades), "trade_days_pct": round(100 * len(trades) / max(ndays, 1), 1),
            "win_rate_pct": round(100 * len(wins) / len(trades), 1) if trades else 0,
            "avg_r": round(float(np.mean(rs)), 2) if rs else 0,
            "total_r": round(float(np.sum(rs)), 1) if rs else 0,
            "profit_factor": round(gp / gl, 2) if gl else None,
            "return_pct": round(100 * (eq.iloc[-1] / CAPITAL - 1), 2) if len(eq) else 0,
            "max_dd_pct": round(100 * dd, 2), "sharpe": round(sharpe, 2),
            "longs": sum(t["side"] == "LONG" for t in trades),
            "shorts": sum(t["side"] == "SHORT" for t in trades)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--slippage", type=float, default=0.0005)
    a = ap.parse_args()
    p = TJRParams()
    qqq, spy = load("QQQ", a.refresh), load("SPY", a.refresh)
    out = {}
    for name, prim, oth in (("QQQ (SPY confirms)", qqq, spy), ("SPY (QQQ confirms)", spy, qqq)):
        for slip in sorted({a.slippage, 0.0001}, reverse=True):
            trades, curve, n = run(prim, oth, slip, p)
            key = f"{name} @ {slip * 100:.2f}% slippage"
            out[key] = {"stats": stats(trades, curve, n), "trades": trades}
            print(f"\n{key}: {curve[0][0]} to {curve[-1][0]}")
            print("  " + json.dumps(out[key]["stats"]))
    with open(project_path("tjr_backtest_results.json"), "w") as f:
        json.dump(out, f, indent=1, default=str)


if __name__ == "__main__":
    main()
