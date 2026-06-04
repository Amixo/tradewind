"""Telegram signal notifier (Bot API).

Posts formatted entry/exit/info messages to a chat. Designed to never raise into
the trading loop — a failed send is logged and swallowed. Set TELEGRAM_BOT_TOKEN
and TELEGRAM_CHAT_ID in the environment.
"""
from __future__ import annotations

import logging
from typing import Optional

import httpx

log = logging.getLogger("tradewind.notify")

_DIR = {1: "🟢 LONG", -1: "🔴 SHORT", 0: "⚪ FLAT"}


class TelegramNotifier:
    def __init__(self, bot_token: Optional[str], chat_id: Optional[str], enabled: bool = True):
        self.bot_token = bot_token
        self.chat_id = chat_id
        self.enabled = enabled and bool(bot_token) and bool(chat_id)
        if enabled and not self.enabled:
            log.warning("Telegram disabled — missing TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID")

    def send(self, text: str) -> bool:
        if not self.enabled:
            log.info("[telegram-off] %s", text.replace("\n", " | ")[:160])
            return False
        try:
            r = httpx.post(
                f"https://api.telegram.org/bot{self.bot_token}/sendMessage",
                json={"chat_id": self.chat_id, "text": text, "parse_mode": "HTML",
                      "disable_web_page_preview": True},
                timeout=15,
            )
            if r.status_code != 200:
                log.error("Telegram send failed %s: %s", r.status_code, r.text[:200])
                return False
            return True
        except Exception as e:  # never crash the loop on a notify error
            log.error("Telegram send error: %s", e)
            return False

    # -- formatted messages ------------------------------------------------- #
    def entry(self, *, symbol, side, price, stop, take_profit, qty, notional, leverage,
              risk_amount, strategy, equity, rationale: str = "") -> bool:
        rr = abs(take_profit - price) / abs(price - stop) if stop and price != stop else 0
        msg = (
            f"<b>📈 ENTRY SIGNAL — {_DIR.get(side)}</b>\n"
            f"<b>{symbol}</b>\n"
            f"Entry: <code>{price:,.1f}</code>\n"
            f"Stop:  <code>{stop:,.1f}</code>   TP: <code>{take_profit:,.1f}</code>  (RR {rr:.1f})\n"
            f"Size: <code>{qty:.5f}</code> BTC  (~${notional:,.0f}, {leverage}x)\n"
            f"Risk: <code>${risk_amount:,.0f}</code>   Equity: <code>${equity:,.0f}</code>\n"
            f"Strategy: {strategy}"
        )
        if rationale:
            msg += f"\n<i>AI: {rationale}</i>"
        return self.send(msg)

    def exit(self, *, symbol, side, exit_price, pnl, reason, equity, strategy) -> bool:
        emoji = "✅" if pnl >= 0 else "🛑"
        msg = (
            f"<b>{emoji} EXIT — {_DIR.get(side)}</b>\n"
            f"<b>{symbol}</b>\n"
            f"Exit: <code>{exit_price:,.1f}</code>   Reason: <b>{reason}</b>\n"
            f"PnL: <b>${pnl:+,.2f}</b>   Equity: <code>${equity:,.0f}</code>\n"
            f"Strategy: {strategy}"
        )
        return self.send(msg)

    def info(self, text: str) -> bool:
        return self.send(f"ℹ️ {text}")

    def health(self) -> bool:
        if not self.enabled:
            return False
        try:
            r = httpx.get(f"https://api.telegram.org/bot{self.bot_token}/getMe", timeout=10)
            return r.status_code == 200 and r.json().get("ok", False)
        except Exception:
            return False


def notifier_from_config(cfg) -> TelegramNotifier:
    return TelegramNotifier(cfg.notify.bot_token, cfg.notify.chat_id, cfg.notify.telegram_enabled)
