"""Multi-pair coordinator — runs one ScalperAgent per configured pair.

Each pair is independent: its own data feed, exchange specs, notional account
(starting_equity), position tracking and DB rows (tagged by symbol). They share
one Database and one Telegram notifier. Pairs are evaluated sequentially each
cycle (fine for swing timeframes / a handful of pairs).
"""
from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from typing import List, Optional

from tradewind.data import MarketDataFeed
from tradewind.storage import Database
from tradewind.execution import SharedAccount
from .scalper import ScalperAgent, StrategySpec, load_specs_for

log = logging.getLogger("tradewind.agent")


class MultiPairAgent:
    def __init__(self, cfg, specs: List[StrategySpec], db, notifier, analyst=None):
        self.cfg = cfg
        self.db = db  # coordinator connection (for "pairs" + portfolio_cash)
        # one shared wallet across all pairs (or None -> independent per-pair accounts).
        # its own DB connection (accessed from parallel pair-threads, lock-guarded).
        self.account = (SharedAccount(Database(cfg.storage.db_path),
                                      cfg.execution.starting_equity, cfg.execution.portfolio_leverage)
                        if cfg.execution.shared_wallet else None)
        self.agents: List[ScalperAgent] = []
        for sym in cfg.exchange.pairs():
            feed = MarketDataFeed(symbol=sym, cache_dir=cfg.data.cache_dir,
                                  exchange_id=cfg.exchange.name)
            try:
                pair_spec = feed.specs()
            except Exception as e:
                log.warning("specs for %s failed (%s) — using defaults", sym, e)
                pair_spec = None
            # each pair gets its OWN DB connection (same file, WAL) so concurrent
            # per-pair threads never share a sqlite connection.
            pair_db = Database(cfg.storage.db_path)
            # per-pair strategy selection (selection_<BASE>.json), fallback to `specs`
            pair_specs = load_specs_for(cfg, sym) or specs
            self.agents.append(ScalperAgent(
                cfg, feed, pair_specs, analyst=analyst, db=pair_db, notifier=notifier,
                symbol=sym, pair_spec=pair_spec, account=self.account))
        db.set_state("pairs", [a.symbol for a in self.agents])
        wallet = (f"SHARED ${cfg.execution.starting_equity:,.0f} ({cfg.execution.portfolio_leverage:.0f}x cap)"
                  if self.account else f"per-pair ${cfg.execution.starting_equity:,.0f}")
        log.info("wallet: %s | risk %.0f%%/trade", wallet, cfg.risk.risk_per_trade_pct)
        for a in self.agents:
            log.info("  %-16s -> %s", a.symbol, a.specs[0].name if a.specs else "?")

    def _safe_step(self, agent):
        try:
            return agent.step()
        except Exception as e:
            log.exception("step %s failed: %s", agent.symbol, e)
            return {"symbol": agent.symbol, "error": str(e)}

    def step_all(self) -> list:
        # pairs are independent (own feed/broker/risk; DB is lock-guarded), so run
        # them concurrently — wall-clock ≈ the slowest pair, not the sum.
        if len(self.agents) == 1:
            return [self._safe_step(self.agents[0])]
        with ThreadPoolExecutor(max_workers=min(len(self.agents), 6)) as ex:
            return list(ex.map(self._safe_step, self.agents))

    def run(self, max_iters: Optional[int] = None, sleep: Optional[int] = None):
        sleep = sleep or self.cfg.agent.poll_seconds
        i = 0
        while max_iters is None or i < max_iters:
            try:
                self.step_all()
            except KeyboardInterrupt:
                break
            i += 1
            if max_iters is None or i < max_iters:
                time.sleep(sleep)
        log.info("MultiPairAgent stopped after %d cycles", i)
