#!/usr/bin/env python
"""Shared-wallet portfolio simulation.

ALL pairs trade from ONE account (one $budget), sizing each trade as a % of the
TOTAL current equity and pooling PnL. A single portfolio leverage cap limits how
much total notional can be open at once (so correlated pairs can't all open
full-size). Mirrors the single-pair engine's mechanics (ATR stop/TP, fees,
slippage, drawdown-scaled sizing, one-trade-per-run latch) but with shared cash.

Per-pair strategy + params come from reports/selection_<PAIR>.json.
"""
import argparse
import json
import math
import os
import sys
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from tradewind import indicators as ta  # noqa: E402
from tradewind.config import load_config  # noqa: E402
from tradewind.data import MarketDataFeed  # noqa: E402
from tradewind.backtest.runner import build_context, make_signal  # noqa: E402

# pair -> (ccxt exchange, perp symbol for backtest data)
SOURCES = {
    "BTC": ("binanceusdm", "BTC/USDT:USDT"),
    "ETH": ("binanceusdm", "ETH/USDT:USDT"),
    "SOL": ("binanceusdm", "SOL/USDT:USDT"),
    "HYPE": ("hyperliquid", "HYPE/USDC:USDC"),
}


def _floor(x, step):
    return math.floor(x / step) * step if step > 0 else x


def run_portfolio(pairs, budget, risk_pct, dd_sens, dd_floor, port_lev,
                  fee_t, fee_m, slip_bps, trail_mult):
    """pairs: list of dicts with symbol, df, sig, atr, stop_mult, rr, use_trail,
    size_step, min_notional."""
    slip = slip_bps / 1e4
    P = {p["symbol"]: p for p in pairs}
    look = {s: {ts: i for i, ts in enumerate(p["df"].index)} for s, p in P.items()}
    idx = sorted(set().union(*[p["df"].index for p in pairs]))
    cash = budget
    eq_high = budget
    st = {s: dict(pos=0, qty=0.0, fill=0.0, stop=0.0, tgt=0.0, atr=0.0, fees=0.0,
                  run=0, consumed=False, last=None, ein=None) for s in P}
    trades = []
    eqcurve = []

    def unreal():
        return sum(s["pos"] * s["qty"] * (s["last"] - s["fill"]) - s["fees"]
                   for s in st.values() if s["pos"] != 0 and s["last"] is not None)

    def open_notional():
        return sum(abs(s["qty"]) * s["fill"] for s in st.values() if s["pos"] != 0)

    def close(sym, price, reason, taker):
        nonlocal cash
        s = st[sym]
        fee = abs(s["qty"]) * price * (fee_t if taker else fee_m)
        pnl = s["pos"] * s["qty"] * (price - s["fill"]) - s["fees"] - fee
        cash += pnl
        trades.append(dict(symbol=sym, side=s["pos"], entry=s["fill"], exit=price,
                           pnl=pnl, reason=reason, t=s["ein"]))
        s.update(pos=0, qty=0.0)

    for t in idx:
        for sym, p in P.items():
            if t not in look[sym]:
                continue
            i = look[sym][t]
            if i == 0:
                continue
            df = p["df"]
            o = df["open"].iloc[i]; h = df["high"].iloc[i]; l = df["low"].iloc[i]; c = df["close"].iloc[i]
            desired = int(p["sig"].iloc[i - 1]); a = float(p["atr"].iloc[i - 1])
            s = st[sym]; s["last"] = c
            if desired != s["run"]:
                s["run"] = desired; s["consumed"] = False
            equity = cash + unreal()
            eq_high = max(eq_high, equity)
            # 1) signal exit / flip
            if s["pos"] != 0 and desired != s["pos"]:
                close(sym, o * (1 - slip * s["pos"]), "signal", True)
            # 2) entry (shared-equity sizing + portfolio exposure cap)
            if s["pos"] == 0 and desired != 0 and not s["consumed"] and np.isfinite(a) and a > 0:
                stop_dist = p["stop_mult"] * a
                eff = risk_pct
                if dd_sens > 0 and eq_high > 0:
                    dd = max(0.0, (eq_high - equity) / eq_high)
                    eff *= max(dd_floor, 1 - dd_sens * dd)
                qty = (equity * eff / 100.0) / stop_dist
                avail = equity * port_lev - open_notional()     # shared-wallet margin
                if qty * o > max(avail, 0):
                    qty = max(avail, 0) / o
                qty = _floor(qty, p["size_step"])
                if qty > 0 and qty * o >= p["min_notional"]:
                    fill = o * (1 + slip * desired)
                    s.update(pos=desired, qty=qty, fill=fill, atr=a,
                             fees=qty * fill * fee_t, ein=t)
                    s["stop"] = fill - desired * stop_dist
                    s["tgt"] = fill + desired * p["rr"] * stop_dist
                    cash -= s["fees"]
            # 3) intrabar stop / target (stop-first)
            if s["pos"] != 0:
                base = min(s["stop"], o) if s["pos"] > 0 else max(s["stop"], o)
                hs = (l <= s["stop"]) if s["pos"] > 0 else (h >= s["stop"])
                ht = (h >= s["tgt"]) if s["pos"] > 0 else (l <= s["tgt"])
                if hs:
                    close(sym, base * (1 - slip * s["pos"]), "stop", True); s["consumed"] = True
                elif ht:
                    close(sym, s["tgt"], "target", False); s["consumed"] = True
            # 4) trailing at close (in profit)
            if s["pos"] != 0 and p["use_trail"] and s["atr"] > 0:
                inp = (c > s["fill"]) if s["pos"] > 0 else (c < s["fill"])
                if inp:
                    tr = c - s["pos"] * trail_mult * s["atr"]
                    s["stop"] = max(s["stop"], tr) if s["pos"] > 0 else min(s["stop"], tr)
        eqcurve.append(cash + unreal())
    # close residuals
    for sym, s in st.items():
        if s["pos"] != 0 and s["last"] is not None:
            close(sym, s["last"] * (1 - slip * s["pos"]), "eod", True)
    eq = np.array(eqcurve) if eqcurve else np.array([budget])
    peak = np.maximum.accumulate(eq)
    maxdd = float((1 - eq / peak).max()) if len(eq) else 0.0
    return dict(final=cash, start=budget, ret=cash / budget - 1, maxdd=maxdd,
                trades=trades, n=len(trades), eq=eq)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=float, default=10000.0)
    ap.add_argument("--pairs", default="BTC,ETH,SOL,HYPE")
    ap.add_argument("--port-leverage", type=float, default=4.0)
    args = ap.parse_args()
    cfg = load_config()
    names = args.pairs.split(",")

    # reference held-out cut = last 30% of BTC's timeline
    btc_feed = MarketDataFeed(symbol="BTC/USDT:USDT", exchange_id="binanceusdm", cache_dir=cfg.data.cache_dir)
    btc4h = btc_feed.load("4h", bars=12000, refresh=False)
    cut_ts = btc4h.index[int(len(btc4h) * 0.70)]

    def build(sym_short, window):
        exid, sym = SOURCES[sym_short]
        f = MarketDataFeed(symbol=sym, exchange_id=exid, cache_dir=cfg.data.cache_dir)
        frames = {t: f.load(t, bars=(12000 if t == "4h" else 2500), refresh=False) for t in ("4h", "1d")}
        ctx = build_context(cfg, frames, primary_tf="4h", context_tfs=["1d"])
        sel = json.load(open(f"reports/selection_{sym_short}.json"))[0]
        e = sel["deploy_engine"]
        sig = make_signal(ctx, sel["strategy"], sel["deploy_params"])
        atr = ta.atr(ctx.df["high"], ctx.df["low"], ctx.df["close"], 14)
        df = ctx.df
        if window == "ho":
            mask = df.index >= cut_ts
            df, sig, atr = df[mask], sig[mask], atr[mask]
        return dict(symbol=sym_short, df=df, sig=sig, atr=atr,
                    stop_mult=e["atr_stop_mult"], rr=e["reward_risk"], use_trail=e.get("use_trailing", True),
                    size_step=cfg.exchange.size_step, min_notional=cfg.exchange.min_notional)

    for label, win in (("HELD-OUT (unseen 2024-2026)", "ho"), ("FULL HISTORY (HYPE from Dec-2024)", "full")):
        pairs = [build(n, win) for n in names]
        r = run_portfolio(pairs, args.budget, cfg.risk.risk_per_trade_pct, cfg.risk.dd_risk_sensitivity,
                          cfg.risk.dd_risk_floor, args.port_leverage, cfg.backtest.fee_taker,
                          cfg.backtest.fee_maker, cfg.backtest.slippage_bps, cfg.risk.trailing_atr_mult)
        # per-pair contribution
        bysym = {}
        for tr in r["trades"]:
            bysym.setdefault(tr["symbol"], 0.0)
            bysym[tr["symbol"]] += tr["pnl"]
        print(f"\n==== {label} | SHARED ${args.budget:,.0f} wallet | {args.port_leverage:.0f}x portfolio cap ====")
        for n in names:
            print(f"    {n:5s} net PnL ${bysym.get(n,0):+9,.0f}  ({sum(1 for tr in r['trades'] if tr['symbol']==n)} trades)")
        print(f"    PORTFOLIO  ${args.budget:,.0f} -> ${r['final']:,.0f}  ({r['ret']*100:+.1f}%)  maxDD {r['maxdd']*100:.1f}%  ({r['n']} trades)")


if __name__ == "__main__":
    main()
