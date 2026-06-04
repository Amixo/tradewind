"""AI analyst: multi-timeframe reasoning over indicator snapshots to confirm,
veto, or (in 'lead' mode) originate a scalp decision.

Roles (cfg.ai.role):
  confirm : strategies propose a direction; the AI confirms or VETOES it. A trade
            proceeds only if the AI agrees AND confidence >= ai.min_confidence.
  advise  : the AI opinion is logged but never blocks a trade.
  lead    : the AI chooses the direction; strategies are context.

Fail-closed: if the AI errors in 'confirm'/'lead' mode the proposed trade is
vetoed (safer to skip than to trade blind).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .client import AIClient, AIResponse

SYSTEM_PROMPT = """You are a disciplined crypto futures analyst for BTC perpetuals on Hyperliquid.
You receive the trade HORIZON/style, the primary timeframe, a multi-timeframe snapshot of technical indicators (already computed, causal — no future data), and a directional signal proposed by a backtested strategy. Your job is risk-first confirmation, not hype.

Principles (adapt to the stated horizon):
- For TREND-FOLLOWING / SWING entries (4h+): your default should be to CONFIRM trades that align with the higher-timeframe trend (confluence) and have momentum/ADX support. Trend systems make money by taking their entries and letting winners run — do NOT veto a sound with-trend entry just because it isn't perfect. Veto mainly when the entry clearly FIGHTS the higher-TF trend, is into obvious exhaustion/overextension against you, or the trend is absent (low ADX chop).
- For SCALPING entries (sub-15m): be stricter — costs eat marginal setups, so "flat/wait" is often right.
- Always: trade WITH the higher-timeframe trend; fade it only on strong, clear reversal evidence.
- Consider: trend alignment across timeframes, momentum (MACD/RSI/Stoch), volatility/ADX regime, location vs bands/VWAP, and whether the stop is sensible.

Respond in ENGLISH with ONLY a single JSON object, no prose, no markdown fences:
{"action":"long|short|flat","confidence":0.0-1.0,"agree_with_signal":true|false,"suggested_stop_mult":1.0-3.0,"suggested_rr":1.0-3.0,"rationale":"<=35 words","key_risk":"<=20 words"}
confidence is your probability the trade has positive expectancy. Be calibrated, not reflexively bearish on with-trend swing entries.

NOTE: on an already-backtested SYSTEMATIC strategy, prefer to confirm — empirically, vetoing its entries removes winners and degrades the edge. Veto only clearly bad setups."""


@dataclass
class AIDecision:
    action: str = "flat"          # long | short | flat
    confidence: float = 0.0
    agree: bool = False
    veto: bool = True
    rationale: str = ""
    key_risk: str = ""
    suggested_stop_mult: Optional[float] = None
    suggested_rr: Optional[float] = None
    raw: dict = field(default_factory=dict)
    error: Optional[str] = None

    def as_dict(self) -> dict:
        return {
            "action": self.action, "confidence": round(self.confidence, 3),
            "agree": self.agree, "veto": self.veto, "rationale": self.rationale,
            "key_risk": self.key_risk, "stop_mult": self.suggested_stop_mult,
            "rr": self.suggested_rr, "error": self.error,
        }


_DIR_WORD = {1: "long", -1: "short", 0: "flat"}


class AIAnalyst:
    def __init__(self, client: AIClient, cfg):
        self.client = client
        self.role = cfg.ai.role
        self.min_conf = cfg.ai.min_confidence

    def _build_user_prompt(self, ctx: dict) -> str:
        return (
            f"HORIZON: {ctx.get('horizon', 'swing trend-following')} on the "
            f"{ctx.get('primary_tf', '4h')} timeframe.\n"
            "MARKET CONTEXT\n"
            f"symbol: {ctx.get('symbol')}  price: {ctx.get('price')}  "
            f"funding_hourly: {ctx.get('funding')}\n"
            f"proposed_signal: {ctx.get('proposed_dir_word')} "
            f"(from strategies: {', '.join(ctx.get('strategies', [])) or 'n/a'})\n"
            f"htf_confluence: {ctx.get('confluence')}  "
            f"(>0 bullish / <0 bearish across timeframes)\n"
            f"atr(primary): {ctx.get('atr')}  planned_stop: {ctx.get('stop')}  "
            f"planned_take_profit: {ctx.get('take_profit')}\n\n"
            "MULTI-TIMEFRAME INDICATOR SNAPSHOT (latest closed bar per TF):\n"
            f"{json.dumps(ctx.get('snapshot', {}), separators=(',', ':'))}\n\n"
            f"QUESTION: The strategy ensemble proposes to go "
            f"{ctx.get('proposed_dir_word')}. "
            + (
                "Confirm or veto this scalp. "
                if self.role == "confirm"
                else "Decide the best scalp action independently. "
                if self.role == "lead"
                else "Give your independent read. "
            )
            + "Reply with ONLY the JSON object."
        )

    def analyze(self, ctx: dict) -> AIDecision:
        proposed_dir = int(ctx.get("proposed_dir", 0))
        ctx = {**ctx, "proposed_dir_word": _DIR_WORD.get(proposed_dir, "flat")}
        resp: AIResponse = self.client.complete(
            user=self._build_user_prompt(ctx), system=SYSTEM_PROMPT
        )
        if not resp.ok or not resp.json:
            # fail-closed for binding roles
            veto = self.role in ("confirm", "lead")
            return AIDecision(
                action="flat", confidence=0.0, agree=False, veto=veto,
                rationale="AI unavailable" if not resp.ok else "AI returned no JSON",
                error=resp.error or "no-json", raw={"text": resp.text[:300]},
            )

        d = resp.json
        action = str(d.get("action", "flat")).lower()
        if action not in ("long", "short", "flat"):
            action = "flat"
        conf = _safe_float(d.get("confidence"))
        conf = conf if conf is not None else 0.0
        ai_dir = {"long": 1, "short": -1, "flat": 0}[action]
        agree = ai_dir == proposed_dir and proposed_dir != 0

        if self.role == "advise":
            veto = False
        else:
            # confirm AND lead both require the AI to agree with the proposed
            # direction and clear the confidence bar. (True AI direction-origination
            # for 'lead' — acting when strategies are flat — is not yet wired, so
            # 'lead' currently behaves as a stricter 'confirm' that never trades
            # against the AI's own read.)
            veto = (not agree) or conf < self.min_conf

        return AIDecision(
            action=action,
            confidence=conf,
            agree=(ai_dir == proposed_dir and proposed_dir != 0),
            veto=veto,
            rationale=str(d.get("rationale", ""))[:200],
            key_risk=str(d.get("key_risk", ""))[:160],
            suggested_stop_mult=_safe_float(d.get("suggested_stop_mult")),
            suggested_rr=_safe_float(d.get("suggested_rr")),
            raw=d,
        )


def _safe_float(v):
    try:
        return float(v)
    except Exception:
        return None
