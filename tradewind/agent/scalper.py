"""ScalperAgent — the live/paper decision loop tying the whole pipeline together:

    data feed -> indicators/MTF features -> selected strategies (ensemble)
    -> confluence gate -> risk sizing/guardrails -> AI confirmation -> broker.

Decisions act on CLOSED bars only; between bars the broker is polled so stops/
take-profits still trigger on ticks. Entries require a FRESH signal transition
(prevents immediate re-entry after a stop), pass the risk guardrails, and — when
ai.role is binding — survive the AI veto.
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from tradewind import indicators as ta
from tradewind.data import MarketDataFeed
from tradewind.features.mtf import mtf_trend, mtf_snapshot, confluence_filter, regime_filter, tf_minutes
from tradewind.features.trade_features import maturity_filter, ema50_200_spread
from tradewind.strategies import get_strategy
from tradewind.risk import RiskManager
from tradewind.execution import make_broker
from tradewind.execution.broker import Broker

log = logging.getLogger("tradewind.agent")

_DIR_WORD = {1: "long", -1: "short", 0: "flat"}


@dataclass
class StrategySpec:
    name: str
    params: dict = field(default_factory=dict)
    engine: dict = field(default_factory=dict)
    weight: float = 1.0


def selection_to_specs(selection: List[dict]) -> List[StrategySpec]:
    specs = []
    for r in selection:
        if r.get("error"):
            continue
        specs.append(
            StrategySpec(
                name=r["strategy"],
                params=r.get("deploy_params", {}),
                engine=r.get("deploy_engine", {}),
                weight=max(r.get("oos_score", 0.0), 0.0) + 1e-6,
            )
        )
    return specs


def load_specs_for(cfg, symbol: str) -> List[StrategySpec]:
    """Per-pair strategy selection: reports/selection_<BASE>.json (e.g. selection_ETH.json)
    if present, else the global reports/selection.json, else the config's enabled list."""
    import json
    from pathlib import Path
    base = symbol.split("/")[0].upper()
    for path in (Path(f"reports/selection_{base}.json"), Path("reports/selection.json")):
        if path.exists():
            try:
                specs = selection_to_specs(json.loads(path.read_text()))
                if specs:
                    return specs
            except Exception:
                pass
    return [StrategySpec(n, cfg.strategies.params.get(n, {})) for n in (cfg.strategies.enabled or [])]


class ScalperAgent:
    def __init__(
        self,
        cfg,
        feed: MarketDataFeed,
        specs: List[StrategySpec],
        broker: Optional[Broker] = None,
        analyst=None,
        db=None,
        notifier=None,
        symbol: Optional[str] = None,
        pair_spec: Optional[dict] = None,
        account=None,
    ):
        self.cfg = cfg
        self.feed = feed
        self.symbol = symbol or cfg.exchange.symbol
        self.account = account
        self.specs = specs or [StrategySpec(n, cfg.strategies.params.get(n, {}))
                               for n in (cfg.strategies.enabled or [])]
        self.primary_tf = cfg.data.primary_timeframe
        self.context_tfs = cfg.data.context_timeframes
        self.db = db
        strat_name = self.specs[0].name if self.specs else ""
        self.broker = broker or make_broker(cfg, self.feed.latest_price, db, notifier,
                                            strat_name, self.symbol, account)
        self.analyst = analyst
        self.risk = RiskManager(cfg, self.broker.get_equity())
        # apply per-pair exchange specs (ETH/SOL differ from BTC)
        self.tick_size = cfg.exchange.tick_size
        if pair_spec:
            self.risk.size_step = pair_spec.get("size_step", self.risk.size_step)
            self.risk.tick = pair_spec.get("tick_size", self.risk.tick)
            self.risk.min_notional = pair_spec.get("min_notional", self.risk.min_notional)
            self.risk.max_leverage = min(self.risk.max_leverage,
                                         int(pair_spec.get("max_leverage", self.risk.max_leverage)))
            self.tick_size = pair_spec.get("tick_size", self.tick_size)
        self.ensemble = cfg.signals.ensemble
        # For a single-strategy ("best") ensemble, adopt that strategy's optimized
        # stop/RR. For vote/weighted ensembles ONE position is managed, so use the
        # config's (validated) risk stop/RR rather than any single strategy's.
        top = self.specs[0] if self.specs else None
        if self.ensemble == "best" and top and top.engine:
            self.risk.atr_stop_mult = top.engine.get("atr_stop_mult", self.risk.atr_stop_mult)
            self.risk.reward_risk = top.engine.get("reward_risk", self.risk.reward_risk)
        self.min_votes = cfg.signals.min_votes
        self._last_bar_ts: Optional[pd.Timestamp] = None
        # signal-run latch (mirrors the backtest engine): one trade per contiguous
        # same-direction run; a protective exit consumes the run; a blocked/vetoed/
        # rejected entry does NOT (so it is retried while the signal persists).
        self._run_dir = 0
        self._consumed = False
        safe = self.symbol.replace("/", "_").replace(":", "_")
        sf = Path(cfg.agent.state_file)
        self.state_file = sf.with_name(f"{sf.stem}_{safe}{sf.suffix}")
        self.iters = 0

    # -- signal combination ------------------------------------------------- #
    def _combined_signal(self, frames: Dict[str, pd.DataFrame]) -> tuple[int, List[str], float, dict]:
        df = frames[self.primary_tf]
        conf_series = mtf_trend(frames, self.primary_tf, self.context_tfs)["confluence"]
        conf = float(conf_series.reindex(df.index).fillna(0.0).iloc[-1])

        s = self.cfg.signals
        ema_spread = ema50_200_spread(df) if getattr(s, "meta_filter", False) else None
        per_strat = {}
        for sp in self.specs:
            try:
                sig = get_strategy(sp.name, **sp.params).generate(df)
                if s.use_confluence:
                    sig = confluence_filter(sig, conf_series, s.confluence_min)
                if s.adx_min > 0 or s.atr_pct_min > 0 or s.atr_pct_max < 1.0:
                    sig = regime_filter(sig, df, s.adx_min, s.atr_pct_min, s.atr_pct_max)
                if ema_spread is not None:   # meta-labeling: skip over-extended entries
                    sig = maturity_filter(sig, ema_spread, s.meta_ema50_200_min, s.meta_ema50_200_max)
                per_strat[sp.name] = (int(sig.iloc[-1]), sp.weight)
            except Exception as e:
                log.warning("strategy %s failed: %s", sp.name, e)

        contributing = [n for n, (s, _) in per_strat.items() if s != 0]
        if self.ensemble == "best":
            direction = per_strat[self.specs[0].name][0] if self.specs and self.specs[0].name in per_strat else 0
        elif self.ensemble == "weighted":
            score = sum(s * w for s, w in per_strat.values())
            direction = 1 if score > 0 else -1 if score < 0 else 0
        else:  # vote
            net = sum(s for s, _ in per_strat.values())
            direction = 1 if net >= self.min_votes else -1 if net <= -self.min_votes else 0

        return direction, contributing, conf, {n: s for n, (s, _) in per_strat.items()}

    # -- one decision cycle ------------------------------------------------- #
    def step(self, refresh: bool = True) -> dict:
        self.iters += 1
        frames = self.feed.load_multi(
            self.cfg.data.timeframes, bars=self.cfg.data.history_bars, refresh=refresh
        )
        df = frames[self.primary_tf]
        now = datetime.now(timezone.utc)
        price = self.broker.mark_price()
        equity = self.broker.get_equity()

        # always process protective exits first (tick-driven). A protective exit
        # consumes the current signal run so we don't immediately re-open it.
        exit_fill = self.broker.poll(price)
        if exit_fill and exit_fill.ok and exit_fill.action == "close":
            self.risk.register_close(exit_fill.pnl, now, self.broker.get_equity())
            self._consumed = True
            log.info("EXIT %s pnl=$%.2f equity=$%.2f", exit_fill.reason, exit_fill.pnl, self.broker.get_equity())

        bar_ts = df.index[-1]
        new_bar = bar_ts != self._last_bar_ts
        decide = new_bar or not self.cfg.agent.decide_on_closed_bar_only
        result = {"ts": now.isoformat(), "bar": str(bar_ts), "price": price,
                  "equity": round(equity, 2), "new_bar": bool(new_bar), "action": "none"}
        if not decide:
            self._save_state(result)
            return result

        self._last_bar_ts = bar_ts
        direction, contributing, conf, per = self._combined_signal(frames)
        result.update({"signal": _DIR_WORD[direction], "confluence": round(conf, 3),
                       "strategies": contributing, "per_strategy": per})

        # re-arm the latch whenever the signal starts a new run (direction change)
        if direction != self._run_dir:
            self._run_dir = direction
            self._consumed = False

        pos = self.broker.get_position()

        # 1) exit / flip on signal change
        if pos is not None and direction != pos.side:
            fill = self.broker.close("signal", price)
            if fill.ok:
                self.risk.register_close(fill.pnl, now, self.broker.get_equity())
                result["action"] = "close"; result["pnl"] = round(fill.pnl, 2)
                log.info("SIGNAL CLOSE %s pnl=$%.2f", _DIR_WORD[pos.side], fill.pnl)
            pos = self.broker.get_position()

        # 2) entry: flat, signal active, run not yet consumed (retries blocked/vetoed)
        if pos is None and direction != 0 and not self._consumed:
            allowed, why = self.risk.can_open(now, self.broker.get_equity())
            if not allowed:
                result["action"] = "blocked"; result["reason"] = why
                log.info("ENTRY BLOCKED (%s): %s", _DIR_WORD[direction], why)
            else:
                atr = float(ta.atr(df["high"], df["low"], df["close"], 14).iloc[-1])
                cap = self.account.available_notional(self.symbol) if self.account else None
                plan = self.risk.size_position(direction, price, atr, self.broker.get_equity(),
                                               max_notional_cap=cap)
                if plan is None:
                    result["action"] = "skip"; result["reason"] = "sizing failed (min notional / atr)"
                else:
                    decision = self._ai_gate(frames, direction, contributing, conf, atr, plan, price)
                    result["ai"] = decision
                    if decision and decision.get("veto"):
                        result["action"] = "veto"; result["reason"] = decision.get("rationale")
                        log.info("AI VETO %s: %s", _DIR_WORD[direction], decision.get("rationale"))
                    else:
                        if decision:  # apply AI stop/rr suggestions if present
                            self._apply_ai_overrides(plan, decision, price, atr, direction)
                        # attach AI rationale to the published signal (if enabled)
                        if decision and self.cfg.notify.include_ai_note:
                            setattr(self.broker, "next_note", str(decision.get("rationale", ""))[:180])
                        fill = self.broker.open(plan)
                        if fill.ok:
                            result["action"] = "open"; result["plan"] = plan.as_dict()
                            log.info("OPEN %s qty=%.5f @~%.1f stop=%.1f tp=%.1f",
                                     _DIR_WORD[direction], plan.qty, price, plan.stop, plan.take_profit)
                        else:
                            result["action"] = "error"; result["reason"] = fill.reason

        result["risk"] = self.risk.status(self.broker.get_equity())
        self._save_state(result)
        return result

    # -- AI gate ------------------------------------------------------------ #
    def _ai_gate(self, frames, direction, contributing, conf, atr, plan, price) -> Optional[dict]:
        if not (self.analyst and self.cfg.ai.enabled):
            return None
        try:
            ctx = dict(
                symbol=self.symbol, price=price,
                funding=self.feed.funding_rate(), proposed_dir=direction,
                strategies=contributing, confluence=round(conf, 3), atr=round(atr, 1),
                stop=plan.stop, take_profit=plan.take_profit,
                snapshot=mtf_snapshot(frames),
            )
            return self.analyst.analyze(ctx).as_dict()
        except Exception as e:
            log.warning("AI gate error: %s", e)
            # fail-closed for binding roles
            return {"veto": self.cfg.ai.role in ("confirm", "lead"), "rationale": f"AI error: {e}"}

    def _apply_ai_overrides(self, plan, decision, price, atr, direction):
        sm = decision.get("stop_mult")
        rr = decision.get("rr")
        if sm and sm > 0:
            sd = sm * atr
            plan.stop = round((price - direction * sd) / self.tick_size) * self.tick_size
            plan.stop_distance = sd
        if rr and rr > 0:
            sd = plan.stop_distance
            plan.take_profit = round((price + direction * rr * sd) / self.tick_size) * self.tick_size

    # -- loop / state ------------------------------------------------------- #
    def run(self, max_iters: Optional[int] = None, sleep: Optional[int] = None):
        sleep = sleep or self.cfg.agent.poll_seconds
        log.info("ScalperAgent starting | mode=%s | strategies=%s | ensemble=%s",
                 self.broker.mode, [s.name for s in self.specs], self.ensemble)
        i = 0
        while max_iters is None or i < max_iters:
            try:
                r = self.step()
                log.debug("cycle %d: %s", i, r.get("action"))
            except KeyboardInterrupt:
                break
            except Exception as e:
                log.exception("step error: %s", e)
            i += 1
            if max_iters is None or i < max_iters:
                time.sleep(sleep)
        log.info("ScalperAgent stopped after %d cycles | equity=$%.2f", i, self.broker.get_equity())

    def _save_state(self, result: dict):
        try:
            pos = self.broker.get_position()
            snap = {
                "updated": result.get("ts"),
                "mode": self.broker.mode,
                "symbol": self.symbol,
                "timeframe": self.primary_tf,
                "strategy": self.specs[0].name if self.specs else None,
                "price": result.get("price"),
                "equity": round(self.broker.get_equity(), 2),
                "bar": result.get("bar"),
                "signal": result.get("signal"),
                "confluence": result.get("confluence"),
                "last_action": result.get("action"),
                "reason": result.get("reason"),
                "position": pos.as_dict() if pos else None,
                "risk": self.risk.status(self.broker.get_equity()),
            }
            # primary live-status store = the DB (read by the web UI); state.json is a backup
            if self.db is not None:
                self.db.set_state(f"agent:{self.symbol}", snap)
            self.state_file.parent.mkdir(parents=True, exist_ok=True)
            self.state_file.write_text(json.dumps(snap, indent=2, default=str))
        except Exception as e:  # pragma: no cover
            log.debug("state save failed: %s", e)
