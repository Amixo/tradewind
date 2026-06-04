# Tradewind — AI-assisted crypto swing-signal bot (Telegram + dashboard)

A self-hosted bot that does deep multi-timeframe analysis of **multiple perpetuals**
(BTC, ETH, SOL… — set in `.env`), runs a **walk-forward-selected** trend strategy with
proper **risk management** and a **meta-labeling loss-avoidance filter**, and
**publishes trade signals to Telegram** (entry/exit with price, stop, take-profit and
size). It **does not place orders** — it tells *you* what it would do. Each pair runs
independently with its own position tracking in a **SQLite database**, shown on a live
**web dashboard**. Runs anywhere with **Docker**.

> ⚠️ **Disclaimer.** Trading is risky and this is **not financial advice**. The bot only
> emits *signals* — you decide whether to act. All performance numbers below are
> backtested / out-of-sample paper results, not a promise of future returns. Review
> everything yourself before risking real money.

## How it works

```
  Telegram  ◄── 📈 ENTRY / 🏁 EXIT signals ──┐
  Web UI    ◄── live status + history ──── SQLite DB
                                              ▲
  data feed → indicators → strategy → confluence gate → meta-filter
  (Hyperliquid/Binance)    (adx_di_trend, 4h)  (HTF trend)  (skip over-extended)
                                              │
                          risk-budget sizing (4% drawdown-scaled) → SignalBroker
                                              │              (tracks PnL, no real orders)
                          AI analyst (advisory note, optional) ──┘
```

## What the research found (honest summary)

This project started as a 5-minute **scalper**. Rigorous, regime-diverse, out-of-sample
testing (6 months of 5m data, walk-forward, real Hyperliquid costs) showed that
**textbook-indicator scalping is ≈break-even-to-negative after fees** — the −0.045% taker
fee on every entry/exit eats the small edge. That is the *correct* finding, not a bug: it
is why most retail scalpers lose.

So it was **pivoted to 4-hour swing trend-following**, where each trade captures 1–5%
moves and the fee drag becomes negligible. Validated on **5.5 years** of 4h data (Binance
history, Hyperliquid costs modeled), walk-forward:

- **`adx_di_trend` on 4h: 88% of out-of-sample folds profitable** over 5.5 years
  (*through* the 2022 bear, both directions), profit factor ~1.6, Sharpe ~0.9.
- **Risk-budget sizing is the genuine return lever** (drawdown-scaled %-risk; it's
  Sharpe-preserving leverage, not new edge). On a clean **held-out test** (params chosen
  only on 2020–2024, traded on the untouched 2024-10 → 2026-06 tail):

  | risk/trade | held-out (1.6y unseen) | maxDD | full 5.5y | Sharpe |
  |---|---|---|---|---|
  | 1% | +5.5% | 3.2% | +25% | 0.91 |
  | 3% | +12.8% | 8.6% | +74% | 0.87 |
  | **4% (default)** | **+14.9%** (with meta-filter: **+32%**) | 12% | **+97%** | 0.85 |

  With the meta-filter on (default), the deployed config returns **+25% held-out / +105%
  full-cycle** at 4% risk — beating buy-and-hold out-of-sample at a fraction of the drawdown.

- **Meta-labeling ("learn from the losing trades") works** — but only done right. A
  filter trained on 2021–2024 trades to skip **over-extended entries** (EMA50 stretched
  too far from EMA200 — where trend-followers buy tops / short bottoms) lifted held-out
  `adx_di_trend` from **+12.8% → +25.3%** *and cut drawdown 8.6% → 6.4%* (Sharpe 0.58 →
  1.06); full-cycle **+74% → +105%**. Deep ML models *overfit and failed* OOS — only
  the heavily-regularized / single-rule version generalized.

**Three honest lessons, all caught by the held-out test:**
1. *Bigger ensembles overfit.* A 22-strategy greedy "top-8 on train" pick did **worse**
   out-of-sample than one robust strategy. The durable edge is a *small* core.
2. *Use the risk budget.* The first cut risked only 1% (2.5% drawdown) — leaving ~3–5×
   of return unused. Drawdown-scaled 3% sizing roughly tripled return at a still-modest
   ~8% drawdown, and it **generalizes**.
3. *Systematic > discretionary.* A binding **AI veto HURT** the systematic edge
   (+12.8% → −3%, it cut winners) — so the AI is set to advisory. But a **systematic,
   regularized meta-filter** validated OOS *helped*. The difference is discipline +
   out-of-sample validation, not "more intelligence."

**Bottom line:** scalping = no durable edge after costs; **4h swing trend-following with
proper risk-budget sizing = a genuine, well-risk-managed edge** that beat buy-and-hold
out-of-sample at a fraction of BTC's drawdown. Default config is 4h swing. The 5m
scalping pipeline is intact for research (`--tf 5m`).

---

## Quick start (Docker)

```bash
cp .env.example .env            # add TELEGRAM_BOT_TOKEN + TELEGRAM_CHAT_ID, set PAIRS
docker compose up -d --build    # starts the signal bot + dashboard
# open http://localhost:8000
```

Two containers share one SQLite DB (WAL) over a bind-mounted `./data` volume:
- **signals** — the agent loop: for **each pair** fetch 4h/1d data → decide → post entry/exit to Telegram + record to the DB.
- **web** — the dashboard on `:8000` (a card per pair + portfolio totals).

### Pairs (`.env`)
```bash
PAIRS=BTC,ETH,SOL                       # bare tickers -> BTC/USDC:USDC, ETH/USDC:USDC, …
# PAIRS=BTC/USDC:USDC,ETH/USDC:USDC     # or full symbols
```
Each pair runs **independently**: its own data, exchange specs (tick/size are fetched
per pair — ETH/SOL differ from BTC), its own `starting_equity` notional account, and its
own position tracking. The same validated trend strategy (`adx_di_trend` + meta-filter +
4% sizing) is applied to every pair. *(The params were optimized on BTC; trend-following
params travel reasonably across liquid crypto, but you can re-optimize per pair with
`scripts/optimize_deep.py`.)*

**Get a Telegram bot:** message `@BotFather` → `/newbot` → copy the token. Then DM your
bot once and open `https://api.telegram.org/bot<TOKEN>/getUpdates` to read your `chat.id`.
Put both in `.env`. (No token? It still runs — signals are logged + stored in the DB and
shown on the dashboard.)

### A signal looks like
```
📈 ENTRY SIGNAL — 🟢 LONG   BTC/USDC:USDC
Entry: 67,250   Stop: 65,900   TP: 69,680  (RR 1.8)
Size: 0.059 BTC (~$3,970, 4x)   Risk: $400   Equity: $10,000
Strategy: adx_di_trend
```
On stop/take-profit/exit the bot posts a 🏁 EXIT with the realized PnL and updates the DB.

## Run locally (without Docker)

```bash
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
cp .env.example .env            # add Telegram creds

python -m tradewind health       # check data + AI + Telegram
python -m tradewind signal       # publish signals to Telegram + DB
python -m tradewind paper --once # one cycle, DB tracking only (no Telegram) — for testing
python -m tradewind web          # dashboard on :8000
```

The agent loads the deployed strategy from `reports/selection.json` (4h `adx_di_trend`),
applies the meta-filter + 4% drawdown-scaled sizing, and tracks a notional account
(`execution.starting_equity`) so the dashboard shows realistic PnL — **no real orders
are ever placed.**

## What's under the hood

- **Signal, don't execute** — the `SignalBroker` implements the broker interface but
  records to the DB + posts to Telegram instead of filling orders; it tracks notional
  PnL/equity and **persists open positions across restarts**.
- **The validated edge** — 4h `adx_di_trend` (88% of OOS folds profitable over 5.5y),
  a higher-TF **confluence** gate, the **meta-labeling** over-extension filter, and
  **risk-budget sizing** (4%, drawdown-scaled). All out-of-sample validated (above).
- **Honest backtester** — event engine with real costs (taker 0.045%), slippage, funding,
  leverage caps, no look-ahead; walk-forward optimizer ranks by OOS robustness.
- **AI (optional, advisory)** — Claude reads the MTF snapshot; set `notify.include_ai_note`
  to attach its commentary to signals. (A *binding* veto was tested and **hurt** the
  systematic edge, so it's advisory-only by default.)
- **Risk controls** — daily-drawdown halt, consecutive-loss cooldown, 15% kill-switch.

## Research / backtesting commands

```bash
python -m tradewind backtest --bars 5000        # rank strategies on cached data
python -m tradewind optimize --bars 5000        # walk-forward selection -> reports/selection.json
python -m tradewind analyze                     # one-shot AI read of the market
```

---

## How selection works

`optimize` runs, per strategy, a **walk-forward**: on each train window it grid-searches
the strategy params + a few engine knobs (`atr_stop_mult`, `reward_risk`,
`use_trailing`) and locks the best by a robust score; it then measures those params on
the *next unseen* test window. Strategies are ranked by **mean out-of-sample** score, so
a config that only looks good in-sample is correctly demoted. The deployed params are
the combo chosen most often across folds. Results are written to
`reports/selection.json`.

## Deep optimization & validation (research scripts)

`python -m tradewind` uses Hyperliquid's ~5000-candle history limit. For trustworthy,
regime-diverse optimization, these scripts pull **years** of BTC history from Binance
(price ~identical to Hyperliquid) and model Hyperliquid's costs:

```bash
# Walk-forward OOS over one configuration (timeframe + filters + cost model)
python scripts/optimize_deep.py --tf 4h --bars 12000           # the swing winner
python scripts/optimize_deep.py --tf 5m --adx-min 22 --maker   # scalping experiments
python scripts/optimize_deep.py --tf 4h --save reports/selection.json   # deploy params

# Clean held-out test: select on the first 70%, trade the ensemble on the unseen tail
python scripts/validate_holdout.py --tf 4h --split 0.70

# Accelerated paper replay through the live components (strategies+risk+broker+optional AI)
python scripts/paper_sim.py --bars 1500 --optimized --ai
```

The optimizer also supports a **regime/volatility filter** (`signals.adx_min`,
`signals.atr_pct_min`) and **maker-fee entries** (`execution.post_only`, a backtest cost
model — note: live post-only execution is not yet implemented, so live uses taker fees).

## Risk management

Sizing (single source of truth in `tradewind/risk/manager.py`, mirrored by the engine):

```
stop_distance = atr_stop_mult * ATR
qty           = (equity * risk_per_trade_pct/100) / stop_distance
              capped so notional ≤ equity * max_leverage, rounded to size_step,
              rejected if notional < $10 (exchange minimum)
take_profit   = entry ± reward_risk * stop_distance
```

Guardrails: **daily-drawdown halt** (default 5% of day-start equity stops new entries
for the day), **consecutive-loss cooldown** (3 losses → 60-min pause),
**max trades/day**, and a global **kill-switch** (12% total drawdown closes down).
All tunable in `config.yaml`.

## Configuration (`config.yaml`)

| Section | Key knobs |
|---|---|
| `exchange` | symbol, tick/size step, min notional (BTC specs) |
| `data` | timeframes (1h/4h/1d), primary/context TFs, bar counts |
| `risk` | risk %/trade (4%), drawdown-scaled sizing, ATR stop, reward:risk, daily-DD halt, 15% kill-switch, cooldown |
| `signals` | confluence gate, ensemble, **meta-filter** (over-extension avoidance) |
| `ai` | model, role (`advise` default), min confidence — advisory only |
| `execution` | `mode` (`signal`/`paper`), `starting_equity` (wallet), `shared_wallet` (all pairs share one wallet), `portfolio_leverage` (cap) |
| `notify` | `telegram_enabled`, `include_ai_note` (token/chat from `.env`) |
| `storage` / `web` | SQLite `db_path`, dashboard host/port |
| `agent` | poll seconds, closed-bar-only decisions |

## Project layout

```
tradewind/
  config.py            typed config + .env overlay
  data/feed.py         OHLCV feed (Hyperliquid live / Binance deep history)
  indicators/          hand-rolled TA (no pandas-ta/numpy2 breakage)
  features/            MTF confluence + trade_features (meta-labeling filter)
  strategies/          base contract + registry + strategy library
  backtest/            engine, metrics, runner, walk-forward optimizer
  risk/manager.py      sizing (drawdown-scaled) + guardrails
  ai/                  Claude client (proxy UA workaround) + advisory analyst
  execution/           broker ABC, PaperBroker, SignalBroker (Telegram + DB)
  storage/db.py        SQLite: positions, signals, equity
  notify/telegram.py   Telegram bot-API sender
  agent/scalper.py     the decision loop
  web/                 FastAPI dashboard (app.py + static/index.html)
  cli.py               command-line interface
scripts/               deep-optimization & validation research tools
Dockerfile, docker-compose.yml   two-service deploy (signals + web)
tests/                 pytest suite (offline, synthetic data)
```

## Testing

```bash
python -m pytest tests/ -q     # 91 tests
```

Covers indicators + no-look-ahead, engine PnL/short/stop/fees/one-trade-per-run, risk
sizing + every guardrail, the SignalBroker DB recording + restart persistence, metrics,
the confluence gate and the meta-filter.

## Adding a strategy

Drop a file in `tradewind/strategies/`, subclass `Strategy`, set a unique `name`,
implement `generate(df) -> pd.Series` returning a causal `{-1,0,1}` target-position
series, and decorate with `@register`. It's auto-discovered by backtest, optimize and
the live agent. See `strategies/ema_trend.py` for the template.
```
```

## License / use

Personal research tool. No warranty. You are solely responsible for any trades placed.
