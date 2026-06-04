"""Market data feed for Hyperliquid via ccxt.

Canonical OHLCV frame contract (used everywhere downstream):
    index : tz-aware UTC DatetimeIndex named "ts" (one row per *closed* bar)
    cols  : open, high, low, close, volume  (all float64)
    sorted ascending, de-duplicated, no gaps filled (gaps left as missing bars).

Features:
    - paginated history fetch (Hyperliquid caps ~5000 candles/request)
    - on-disk parquet cache with incremental top-up
    - multi-timeframe loading
    - funding-rate history (best effort)
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional

import ccxt
import pandas as pd

OHLCV_COLS = ["open", "high", "low", "close", "volume"]


def ohlcv_to_df(rows: List[list]) -> pd.DataFrame:
    """Convert ccxt OHLCV rows -> canonical frame."""
    if not rows:
        return pd.DataFrame(columns=OHLCV_COLS, index=pd.DatetimeIndex([], name="ts"))
    df = pd.DataFrame(rows, columns=["ts", *OHLCV_COLS])
    df["ts"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
    df = df.set_index("ts").astype(float)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df


class MarketDataFeed:
    def __init__(
        self,
        symbol: str = "BTC/USDC:USDC",
        cache_dir: str | Path = "data/cache",
        exchange_id: str = "hyperliquid",
        testnet: bool = False,
        exchange: Optional[ccxt.Exchange] = None,
    ):
        self.symbol = symbol
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        if exchange is not None:
            self.ex = exchange
        else:
            klass = getattr(ccxt, exchange_id)
            self.ex = klass({"enableRateLimit": True})
            if testnet and "test" in getattr(self.ex, "urls", {}):
                self.ex.set_sandbox_mode(True)
        self._markets_loaded = False

    # -- helpers ------------------------------------------------------------ #
    def _ensure_markets(self):
        if not self._markets_loaded:
            self.ex.load_markets()
            self._markets_loaded = True

    def _tf_ms(self, timeframe: str) -> int:
        return int(self.ex.parse_timeframe(timeframe) * 1000)

    def _cache_file(self, timeframe: str) -> Path:
        safe = self.symbol.replace("/", "_").replace(":", "_")
        return self.cache_dir / f"{self.ex.id}_{safe}_{timeframe}.parquet"

    # -- core fetch --------------------------------------------------------- #
    def fetch_ohlcv(
        self, timeframe: str = "5m", bars: int = 1500, since_ms: Optional[int] = None
    ) -> pd.DataFrame:
        """Fetch up to `bars` most-recent closed candles (paginated)."""
        self._ensure_markets()
        tf_ms = self._tf_ms(timeframe)
        now = self.ex.milliseconds()
        if since_ms is None:
            since_ms = now - (bars + 5) * tf_ms

        all_rows: List[list] = []
        cursor = since_ms
        guard = 0
        while cursor < now and guard < 200:
            guard += 1
            batch = self.ex.fetch_ohlcv(self.symbol, timeframe, since=cursor, limit=5000)
            if not batch:
                break
            all_rows.extend(batch)
            last_ts = batch[-1][0]
            if last_ts <= cursor:  # no forward progress
                break
            cursor = last_ts + tf_ms
            if len(batch) < 2:
                break
            time.sleep(getattr(self.ex, "rateLimit", 100) / 1000.0)

        df = ohlcv_to_df(all_rows)
        # Drop the still-forming last bar (its close isn't final yet)
        if len(df) and (now - int(df.index[-1].timestamp() * 1000)) < tf_ms:
            df = df.iloc[:-1]
        return df.tail(bars)

    def load(
        self, timeframe: str = "5m", bars: int = 1500, use_cache: bool = True, refresh: bool = True
    ) -> pd.DataFrame:
        """Load candles, using parquet cache with incremental top-up."""
        cache_file = self._cache_file(timeframe)
        cached = pd.DataFrame()
        if use_cache and cache_file.exists():
            try:
                cached = pd.read_parquet(cache_file)
                cached.index = pd.to_datetime(cached.index, utc=True)
            except Exception:
                cached = pd.DataFrame()

        if not refresh and len(cached) >= bars:
            return cached.tail(bars)

        tf_ms = self._tf_ms(timeframe)
        if len(cached):
            last_ms = int(cached.index[-1].timestamp() * 1000)
            fresh = self.fetch_ohlcv(timeframe, bars=bars, since_ms=last_ms - tf_ms)
            combined = pd.concat([cached, fresh])
            combined = combined[~combined.index.duplicated(keep="last")].sort_index()
        else:
            combined = self.fetch_ohlcv(timeframe, bars=max(bars, 1500))

        if use_cache and len(combined):
            try:
                combined.to_parquet(cache_file)
            except Exception:
                pass
        return combined.tail(bars)

    def load_multi(
        self, timeframes: List[str], bars: int = 1500, use_cache: bool = True, refresh: bool = True
    ) -> Dict[str, pd.DataFrame]:
        out: Dict[str, pd.DataFrame] = {}
        for tf in timeframes:
            out[tf] = self.load(tf, bars=bars, use_cache=use_cache, refresh=refresh)
        return out

    # -- live conveniences -------------------------------------------------- #
    def latest_price(self) -> float:
        self._ensure_markets()
        t = self.ex.fetch_ticker(self.symbol)
        return float(t.get("last") or t.get("close") or t["info"].get("markPx"))

    def order_book_top(self) -> Dict[str, float]:
        ob = self.ex.fetch_order_book(self.symbol, limit=5)
        bid = ob["bids"][0][0] if ob["bids"] else None
        ask = ob["asks"][0][0] if ob["asks"] else None
        return {"bid": bid, "ask": ask, "mid": (bid + ask) / 2 if bid and ask else None}

    def specs(self) -> Dict[str, float]:
        """Per-pair contract specs from ccxt market metadata (Hyperliquid uses
        TICK_SIZE precision, so precision values ARE the step sizes)."""
        self._ensure_markets()
        m = self.ex.market(self.symbol)
        prec = m.get("precision", {}) or {}
        limits = m.get("limits", {}) or {}
        lev = (limits.get("leverage", {}) or {}).get("max")
        return {
            "tick_size": float(prec.get("price") or 1.0),
            "size_step": float(prec.get("amount") or 0.00001),
            "min_notional": float((limits.get("cost", {}) or {}).get("min") or 10.0),
            "max_leverage": int(lev) if lev else 40,
        }

    def funding_rate(self) -> Optional[float]:
        """Current funding rate (best effort; Hyperliquid funds hourly)."""
        self._ensure_markets()
        try:
            fr = self.ex.fetch_funding_rate(self.symbol)
            return float(fr.get("fundingRate")) if fr.get("fundingRate") is not None else None
        except Exception:
            try:
                m = self.ex.market(self.symbol)
                f = m.get("info", {}).get("funding")
                return float(f) if f is not None else None
            except Exception:
                return None
