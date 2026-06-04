"""SQLite persistence for signals, positions and the equity curve.

One file, WAL mode, so the signal agent (writer) and the web UI (reader) can run
as separate processes/containers against the same DB safely. All times are stored
as UTC ISO strings; ordering uses the autoincrement id.
"""
from __future__ import annotations

import json
import os
import sqlite3
import threading
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

SCHEMA = """
CREATE TABLE IF NOT EXISTS positions (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    status      TEXT NOT NULL,              -- OPEN | CLOSED
    symbol      TEXT,
    side        INTEGER NOT NULL,           -- +1 long / -1 short
    qty         REAL NOT NULL,
    entry_price REAL NOT NULL,
    stop        REAL,
    take_profit REAL,
    leverage    INTEGER,
    notional    REAL,
    risk_amount REAL,
    strategy    TEXT,
    opened_at   TEXT NOT NULL,
    closed_at   TEXT,
    exit_price  REAL,
    pnl         REAL,
    exit_reason TEXT
);
CREATE TABLE IF NOT EXISTS signals (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at  TEXT NOT NULL,
    kind        TEXT NOT NULL,              -- ENTRY | EXIT
    symbol      TEXT,
    side        INTEGER,
    price       REAL,
    stop        REAL,
    take_profit REAL,
    qty         REAL,
    notional    REAL,
    leverage    INTEGER,
    risk_amount REAL,
    reason      TEXT,
    pnl         REAL,
    equity      REAL,
    strategy    TEXT,
    rationale   TEXT,
    position_id INTEGER
);
CREATE TABLE IF NOT EXISTS equity (
    id     INTEGER PRIMARY KEY AUTOINCREMENT,
    ts     TEXT NOT NULL,
    symbol TEXT,
    equity REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS state (
    key   TEXT PRIMARY KEY,
    value TEXT
);
"""


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


class Database:
    def __init__(self, path: str = "data/tradewind.db"):
        self.path = path
        d = os.path.dirname(path)
        if d:
            os.makedirs(d, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(path, check_same_thread=False, timeout=30)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA busy_timeout=30000;")
        with self._lock:
            self._conn.executescript(SCHEMA)
            self._conn.commit()

    # -- writes ------------------------------------------------------------- #
    def open_position(self, pos: Dict[str, Any], rationale: str = "") -> int:
        now = _utcnow()
        with self._lock:
            cur = self._conn.execute(
                """INSERT INTO positions
                   (status, symbol, side, qty, entry_price, stop, take_profit,
                    leverage, notional, risk_amount, strategy, opened_at)
                   VALUES ('OPEN',?,?,?,?,?,?,?,?,?,?,?)""",
                (pos.get("symbol"), pos["side"], pos["qty"], pos["entry_price"],
                 pos.get("stop"), pos.get("take_profit"), pos.get("leverage"),
                 pos.get("notional"), pos.get("risk_amount"), pos.get("strategy"), now),
            )
            pid = cur.lastrowid
            self._conn.execute(
                """INSERT INTO signals
                   (created_at, kind, symbol, side, price, stop, take_profit, qty,
                    notional, leverage, risk_amount, reason, strategy, rationale, position_id)
                   VALUES (?, 'ENTRY',?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (now, pos.get("symbol"), pos["side"], pos["entry_price"], pos.get("stop"),
                 pos.get("take_profit"), pos["qty"], pos.get("notional"), pos.get("leverage"),
                 pos.get("risk_amount"), pos.get("reason", "entry"), pos.get("strategy"),
                 rationale, pid),
            )
            self._conn.commit()
        return pid

    def close_position(self, pid: int, exit_price: float, pnl: float, reason: str,
                       equity: Optional[float] = None) -> None:
        now = _utcnow()
        with self._lock:
            row = self._conn.execute("SELECT * FROM positions WHERE id=?", (pid,)).fetchone()
            if row is None:
                return
            self._conn.execute(
                "UPDATE positions SET status='CLOSED', closed_at=?, exit_price=?, pnl=?, exit_reason=? WHERE id=?",
                (now, exit_price, pnl, reason, pid),
            )
            self._conn.execute(
                """INSERT INTO signals
                   (created_at, kind, symbol, side, price, qty, reason, pnl, equity, strategy, position_id)
                   VALUES (?, 'EXIT',?,?,?,?,?,?,?,?,?)""",
                (now, row["symbol"], row["side"], exit_price, row["qty"], reason, pnl,
                 equity, row["strategy"], pid),
            )
            self._conn.commit()

    def record_equity(self, equity: float, symbol: Optional[str] = None) -> None:
        with self._lock:
            self._conn.execute("INSERT INTO equity (ts, symbol, equity) VALUES (?,?,?)",
                               (_utcnow(), symbol, equity))
            self._conn.commit()

    def set_state(self, key: str, value: Any) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO state(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (key, json.dumps(value)),
            )
            self._conn.commit()

    # -- reads -------------------------------------------------------------- #
    def get_state(self, key: str, default=None):
        row = self._conn.execute("SELECT value FROM state WHERE key=?", (key,)).fetchone()
        return json.loads(row["value"]) if row else default

    def _where_symbol(self, base: str, symbol: Optional[str]):
        if symbol:
            return base + " AND symbol=?", (symbol,)
        return base, ()

    def open_positions(self, symbol: Optional[str] = None) -> List[dict]:
        q, p = self._where_symbol("SELECT * FROM positions WHERE status='OPEN'", symbol)
        rows = self._conn.execute(q + " ORDER BY id", p).fetchall()
        return [dict(r) for r in rows]

    def closed_trades(self, limit: int = 200, symbol: Optional[str] = None) -> List[dict]:
        q, p = self._where_symbol("SELECT * FROM positions WHERE status='CLOSED'", symbol)
        rows = self._conn.execute(q + " ORDER BY id DESC LIMIT ?", (*p, limit)).fetchall()
        return [dict(r) for r in rows]

    def recent_signals(self, limit: int = 50, symbol: Optional[str] = None) -> List[dict]:
        q, p = self._where_symbol("SELECT * FROM signals WHERE 1=1", symbol)
        rows = self._conn.execute(q + " ORDER BY id DESC LIMIT ?", (*p, limit)).fetchall()
        return [dict(r) for r in rows]

    def equity_curve(self, limit: int = 1000, symbol: Optional[str] = None) -> List[dict]:
        q, p = self._where_symbol("SELECT id, ts, equity FROM equity WHERE 1=1", symbol)
        rows = self._conn.execute(
            f"SELECT ts, equity FROM ({q} ORDER BY id DESC LIMIT ?) ORDER BY id", (*p, limit)
        ).fetchall()
        return [dict(r) for r in rows]

    def stats(self, symbol: Optional[str] = None) -> dict:
        closed = self.closed_trades(limit=100000, symbol=symbol)
        n = len(closed)
        wins = [t for t in closed if (t["pnl"] or 0) > 0]
        pnl = sum(t["pnl"] or 0 for t in closed)
        gross_w = sum(t["pnl"] for t in wins)
        gross_l = -sum(t["pnl"] for t in closed if (t["pnl"] or 0) < 0)
        sig_q, sig_p = self._where_symbol("SELECT COUNT(*) c FROM signals WHERE 1=1", symbol)
        return {
            "closed_trades": n,
            "open_positions": len(self.open_positions(symbol)),
            "win_rate": (len(wins) / n) if n else 0.0,
            "total_pnl": pnl,
            "profit_factor": (gross_w / gross_l) if gross_l > 0 else (float("inf") if gross_w > 0 else 0.0),
            "signals": self._conn.execute(sig_q, sig_p).fetchone()["c"],
        }

    def close(self):
        with self._lock:
            self._conn.close()


def new_db(cfg) -> Database:
    return Database(cfg.storage.db_path)
