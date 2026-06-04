"""FastAPI dashboard for the signal bot.

Read-only over the SQLite DB the agent writes (WAL allows concurrent access), so
this runs as its own process/container. Serves a self-contained HTML dashboard
that polls the JSON API. No live price calls here — the agent stamps the latest
price into DB state each cycle.
"""
from __future__ import annotations

import math
import os
from typing import Any

from fastapi import FastAPI
from fastapi.responses import HTMLResponse

from ..config import load_config
from ..storage import Database

_STATIC = os.path.join(os.path.dirname(__file__), "static")


def _clean(o: Any):
    if isinstance(o, float):
        return None if (math.isinf(o) or math.isnan(o)) else o
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_clean(v) for v in o]
    return o


def create_app(cfg=None) -> FastAPI:
    cfg = cfg or load_config()
    db = Database(cfg.storage.db_path)
    app = FastAPI(title="Tradewind dashboard")

    @app.get("/", response_class=HTMLResponse)
    def index():
        with open(os.path.join(_STATIC, "index.html")) as fh:
            return fh.read()

    @app.get("/api/state")
    def state():
        shared = cfg.execution.shared_wallet
        pairs = db.get_state("pairs") or [cfg.exchange.symbol]
        out_pairs, sum_eq, tot_pnl, tot_open, tot_unreal, tot_notional = [], 0.0, 0.0, 0, 0.0, 0.0
        for sym in pairs:
            st = db.get_state(f"agent:{sym}") or {}
            price = st.get("price")
            op = None
            opens = db.open_positions(sym)
            if opens:
                p = opens[0]
                ref = price or p["entry_price"]
                cur_notional = p["qty"] * ref
                op = {**p, "current_price": price, "current_notional": cur_notional,
                      "unrealized": p["side"] * p["qty"] * (ref - p["entry_price"])}
                tot_unreal += op["unrealized"]; tot_notional += cur_notional
            stt = db.stats(sym)
            sum_eq += st.get("equity") or cfg.execution.starting_equity
            tot_pnl += stt["total_pnl"]; tot_open += stt["open_positions"]
            out_pairs.append({"symbol": sym, "agent": st, "open_position": op, "stats": stt})
        if shared:   # ONE wallet: equity = shared cash + combined unrealized (don't sum pairs)
            cash = db.get_state("portfolio_cash")
            cash = float(cash) if cash is not None else cfg.execution.starting_equity
            port_eq = cash + tot_unreal
            port_pnl = port_eq - cfg.execution.starting_equity
        else:        # independent per-pair accounts -> sum them
            port_eq, port_pnl = sum_eq, tot_pnl
        max_lev = cfg.execution.portfolio_leverage if shared else cfg.risk.max_leverage
        return _clean({
            "mode": cfg.execution.mode, "timeframe": cfg.data.primary_timeframe, "shared_wallet": shared,
            "strategy": cfg.strategies.enabled[0] if cfg.strategies.enabled else None,
            "risk_pct": cfg.risk.risk_per_trade_pct, "starting_equity": cfg.execution.starting_equity,
            "pairs": out_pairs,
            "portfolio": {"equity": port_eq, "total_pnl": port_pnl, "open_positions": tot_open,
                          "n_pairs": len(out_pairs), "open_notional": tot_notional,
                          "leverage_used": (tot_notional / port_eq) if port_eq else 0.0,
                          "max_leverage": max_lev},
        })

    @app.get("/api/trades")
    def trades(symbol: str = None):
        return _clean(db.closed_trades(200, symbol=symbol))

    @app.get("/api/signals")
    def signals(symbol: str = None):
        return _clean(db.recent_signals(60, symbol=symbol))

    @app.get("/api/equity")
    def equity(symbol: str = None):
        return _clean(db.equity_curve(2000, symbol=symbol))

    @app.get("/api/stats")
    def stats(symbol: str = None):
        return _clean(db.stats(symbol=symbol))

    return app


app = create_app()


def serve(cfg, host: str = "0.0.0.0", port: int = 8000):
    import uvicorn
    import logging
    logging.getLogger("tradewind").info("Dashboard on http://%s:%d", host, port)
    uvicorn.run(create_app(cfg), host=host, port=port, log_level="warning")
