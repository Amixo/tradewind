"""Tradewind — AI-assisted multi-pair crypto swing-signal bot for Hyperliquid.

Does deep multi-timeframe analysis of several perpetuals, follows trends on the 4h
swing, sizes off a shared wallet with drawdown-scaled risk, and PUBLISHES signals
to Telegram while tracking positions in SQLite behind a web dashboard.

Pipeline:  data feed -> indicators/features -> per-pair strategy (walk-forward
           selected) -> meta-label filter -> risk manager -> AI analyst (advisory)
           -> signal broker (Telegram + DB).
"""

__version__ = "0.1.0"
