"""Typed configuration: loads config.yaml, overlays .env secrets/overrides.

Usage:
    from tradewind.config import load_config
    cfg = load_config()                 # reads ./config.yaml + ./.env
    cfg.exchange.symbol                  # "BTC/USDC:USDC"
    cfg.ai.auth_token                    # from env, never from yaml

Secrets (auth token, wallet, private key) live ONLY in environment / .env and
are attached onto the config objects after the yaml is parsed.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

try:
    from dotenv import load_dotenv
except Exception:  # pragma: no cover - dotenv optional
    def load_dotenv(*_a, **_k):  # type: ignore
        return False


# --------------------------------------------------------------------------- #
# Dataclasses mirroring config.yaml
# --------------------------------------------------------------------------- #
@dataclass
class ExchangeConfig:
    name: str = "hyperliquid"
    symbol: str = "BTC/USDC:USDC"          # primary (= symbols[0]); kept for back-compat
    symbols: List[str] = field(default_factory=list)  # all traded pairs (from PAIRS env)
    quote: str = "USDC"                    # used to expand bare tickers e.g. ETH -> ETH/USDC:USDC
    # default specs (BTC); real per-pair specs are fetched from ccxt at runtime
    tick_size: float = 1.0
    size_step: float = 0.00001
    min_notional: float = 10.0
    max_leverage: int = 40

    def pairs(self) -> List[str]:
        return self.symbols or [self.symbol]


@dataclass
class DataConfig:
    timeframes: List[str] = field(default_factory=lambda: ["1m", "5m", "15m", "1h"])
    primary_timeframe: str = "5m"
    context_timeframes: List[str] = field(default_factory=lambda: ["15m", "1h"])
    history_bars: int = 1500
    backtest_bars: int = 5000
    cache_dir: str = "data/cache"


@dataclass
class RiskConfig:
    account_equity: float = 1000.0
    risk_per_trade_pct: float = 1.0
    max_leverage: int = 5
    default_leverage: int = 3
    atr_stop_mult: float = 1.5
    reward_risk: float = 1.8
    use_trailing_stop: bool = True
    trailing_atr_mult: float = 1.2
    daily_max_drawdown_pct: float = 5.0
    kill_switch_drawdown_pct: float = 12.0
    max_concurrent_positions: int = 1
    max_trades_per_day: int = 25
    cooldown_losses: int = 3
    cooldown_minutes: int = 60
    min_rr_to_enter: float = 1.2
    max_position_notional_pct: float = 500.0   # hard cap on notional as % of EQUITY (500% = 5x)
    # advanced risk-budget sizing (use more of the DD budget, safely)
    dd_risk_sensitivity: float = 0.0   # >0: cut risk as drawdown deepens (e.g. 3.0)
    dd_risk_floor: float = 0.4         # floor for the drawdown risk multiplier
    target_atr_pct: float = 0.0        # >0: vol-target sizing toward this ATR/price


@dataclass
class BacktestConfig:
    initial_equity: float = 1000.0
    fee_taker: float = 0.00045
    fee_maker: float = 0.00015
    slippage_bps: float = 1.5
    funding_enabled: bool = True
    avg_funding_hourly: float = 0.00001   # ~1e-5/hr constant funding approximation
    leverage: int = 3
    allow_short: bool = True
    walkforward_train_bars: int = 2000
    walkforward_test_bars: int = 500
    walkforward_step_bars: int = 500
    selection_metric: str = "robust"
    min_trades: int = 20


@dataclass
class AIConfig:
    enabled: bool = True
    model: str = "claude-opus-4-7"
    max_tokens: int = 3000
    role: str = "confirm"            # confirm | advise | lead
    min_confidence: float = 0.58
    cache_minutes: int = 0
    timeout_seconds: int = 90
    # secrets / endpoint (from env)
    base_url: str = "https://unlimited.aiprimetech.io"
    auth_token: Optional[str] = None


@dataclass
class StrategiesConfig:
    enabled: List[str] = field(default_factory=list)
    params: Dict[str, Dict[str, Any]] = field(default_factory=dict)


@dataclass
class SignalsConfig:
    use_confluence: bool = True       # gate trades by higher-TF trend alignment
    confluence_min: float = 0.0       # require |confluence| strictly above this
    ensemble: str = "best"            # best | vote | weighted (how live agent combines strategies)
    min_votes: int = 2                # for ensemble=vote: net agreeing strategies needed
    # regime / volatility gate (skip chop & dead-vol bars where fees dominate)
    adx_min: float = 0.0              # only trade when ADX >= this (0 = off)
    atr_pct_min: float = 0.0          # only trade when ATR/price >= this (0 = off)
    atr_pct_max: float = 1.0          # skip implausible-vol bars above this
    # meta-labeling "avoid losing trades" filter (trend-maturity; OOS-validated)
    meta_filter: bool = True          # skip over-extended entries (EMA50 vs EMA200 stretched)
    meta_ema50_200_min: float = -0.0514
    meta_ema50_200_max: float = 1.0   # high side off by default


@dataclass
class ExecutionConfig:
    # signal = publish entry/exit signals to Telegram + track in the DB (no real orders).
    # paper  = same tracking, no Telegram (local testing).
    mode: str = "signal"            # signal | paper
    starting_equity: float = 1000.0  # notional wallet used to size signals & track PnL
    shared_wallet: bool = False     # True: all pairs share ONE wallet (size off combined equity)
    portfolio_leverage: float = 4.0  # cap on total open notional vs equity (shared mode)
    post_only: bool = False         # backtest cost-model only (maker entries)


@dataclass
class NotifyConfig:
    telegram_enabled: bool = True
    bot_token: Optional[str] = None   # from env TELEGRAM_BOT_TOKEN
    chat_id: Optional[str] = None     # from env TELEGRAM_CHAT_ID
    include_ai_note: bool = False     # attach the AI analyst's advisory read to signals


@dataclass
class StorageConfig:
    db_path: str = "data/tradewind.db"


@dataclass
class WebConfig:
    host: str = "0.0.0.0"
    port: int = 8000


@dataclass
class AgentConfig:
    poll_seconds: int = 20
    decide_on_closed_bar_only: bool = True
    log_dir: str = "runs"
    state_file: str = "runs/state.json"


@dataclass
class Config:
    exchange: ExchangeConfig = field(default_factory=ExchangeConfig)
    data: DataConfig = field(default_factory=DataConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    backtest: BacktestConfig = field(default_factory=BacktestConfig)
    ai: AIConfig = field(default_factory=AIConfig)
    strategies: StrategiesConfig = field(default_factory=StrategiesConfig)
    signals: SignalsConfig = field(default_factory=SignalsConfig)
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)
    notify: NotifyConfig = field(default_factory=NotifyConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)
    web: WebConfig = field(default_factory=WebConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    project_root: Path = field(default_factory=lambda: Path.cwd())

    def cache_path(self) -> Path:
        p = self.project_root / self.data.cache_dir
        p.mkdir(parents=True, exist_ok=True)
        return p


# --------------------------------------------------------------------------- #
# Loader
# --------------------------------------------------------------------------- #
def _from_dict(dc_type, data: Dict[str, Any]):
    """Build a dataclass from a dict, ignoring unknown keys (forward-compatible)."""
    if not is_dataclass(dc_type):
        return data
    known = {f.name for f in fields(dc_type)}
    kwargs = {k: v for k, v in (data or {}).items() if k in known}
    return dc_type(**kwargs)


def load_config(path: str | os.PathLike | None = None, env_file: str | None = ".env") -> Config:
    root = Path.cwd()
    cfg_path = Path(path) if path else root / "config.yaml"
    if env_file:
        load_dotenv(root / env_file, override=False)

    raw: Dict[str, Any] = {}
    if cfg_path.exists():
        with open(cfg_path, "r") as fh:
            raw = yaml.safe_load(fh) or {}

    cfg = Config(
        exchange=_from_dict(ExchangeConfig, raw.get("exchange", {})),
        data=_from_dict(DataConfig, raw.get("data", {})),
        risk=_from_dict(RiskConfig, raw.get("risk", {})),
        backtest=_from_dict(BacktestConfig, raw.get("backtest", {})),
        ai=_from_dict(AIConfig, raw.get("ai", {})),
        strategies=_from_dict(StrategiesConfig, raw.get("strategies", {})),
        signals=_from_dict(SignalsConfig, raw.get("signals", {})),
        execution=_from_dict(ExecutionConfig, raw.get("execution", {})),
        notify=_from_dict(NotifyConfig, raw.get("notify", {})),
        storage=_from_dict(StorageConfig, raw.get("storage", {})),
        web=_from_dict(WebConfig, raw.get("web", {})),
        agent=_from_dict(AgentConfig, raw.get("agent", {})),
        project_root=root,
    )

    # ---- overlay secrets / overrides from environment --------------------- #
    cfg.ai.base_url = os.getenv("ANTHROPIC_BASE_URL", cfg.ai.base_url)
    cfg.ai.auth_token = os.getenv("ANTHROPIC_AUTH_TOKEN") or os.getenv("ANTHROPIC_API_KEY")
    cfg.ai.model = os.getenv("TRADEWIND_AI_MODEL", cfg.ai.model)

    cfg.notify.bot_token = os.getenv("TELEGRAM_BOT_TOKEN") or cfg.notify.bot_token
    cfg.notify.chat_id = os.getenv("TELEGRAM_CHAT_ID") or cfg.notify.chat_id
    cfg.storage.db_path = os.getenv("TRADEWIND_DB_PATH", cfg.storage.db_path)

    # ---- traded pairs (PAIRS env: comma list; bare 'ETH' -> ETH/USDC:USDC) ---
    pairs_env = os.getenv("PAIRS", "").strip()
    if pairs_env:
        q = cfg.exchange.quote
        cfg.exchange.symbols = [
            p.strip() if "/" in p else f"{p.strip().upper()}/{q}:{q}"
            for p in pairs_env.split(",") if p.strip()
        ]
    if not cfg.exchange.symbols:
        cfg.exchange.symbols = [cfg.exchange.symbol]
    cfg.exchange.symbol = cfg.exchange.symbols[0]

    return cfg


if __name__ == "__main__":  # quick sanity check
    c = load_config()
    print("symbol:", c.exchange.symbol)
    print("timeframes:", c.data.timeframes)
    print("ai model:", c.ai.model, "| token set:", bool(c.ai.auth_token))
    print("risk/trade %:", c.risk.risk_per_trade_pct, "| max lev:", c.risk.max_leverage)
    print("mode:", c.execution.mode, "| db:", c.storage.db_path, "| telegram:", c.notify.telegram_enabled)
