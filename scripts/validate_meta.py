#!/usr/bin/env python
"""Validate the learned loss-avoidance filters on the DEPLOYED strategy.

The meta-labeling agents found their filters improved the POOLED trade book. The
real test: do they improve the deployed adx_di_trend strategy's $-return on the
HELD-OUT tail? Trains the meta-filter on data/trades_train.csv only, then applies
it to adx_di_trend entries on the unseen tail and compares $10k outcomes.
"""
import os
import sys
import warnings

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from tradewind.config import load_config  # noqa: E402
from tradewind.data import MarketDataFeed  # noqa: E402
from tradewind.backtest.runner import build_context, make_signal, evaluate, engine_with  # noqa: E402
from tradewind.features.mtf import trend_dir, align_htf  # noqa: E402
from tradewind.features.trade_features import feature_panel, side_relative  # noqa: E402

FEATS = ['adx','plus_di','minus_di','di_diff','atr_pct','rsi','macd_hist_n','stoch_k','stoch_d',
         'bb_pct_b','bb_width','ema20_dev','ema50_dev','ema200_dev','ema50_200','supertrend_dir',
         'vwap_dev','vol20','dist_hi','dist_lo','ret5','ret10','confluence','trend_1d','dow',
         'favor_di','favor_ema50','favor_ema200','favor_macd','favor_1d','favor_conf','favor_st','stoch_extreme']


def train_logistic():
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    tr = pd.read_csv("data/trades_train.csv")
    X = tr[FEATS].fillna(0).values; y = tr["win"].values
    sc = StandardScaler().fit(X)
    clf = LogisticRegression(penalty="l2", C=0.001, max_iter=5000).fit(sc.transform(X), y)
    return sc, clf


def entry_feats(prow, side):
    d = {k: float(prow.get(k, 0.0)) for k in FEATS}
    d.update(side_relative(prow, side))
    return d


def main():
    cfg = load_config()
    f = MarketDataFeed(symbol="BTC/USDT:USDT", exchange_id="binanceusdm", cache_dir=cfg.data.cache_dir)
    frames = {t: f.load(t, bars=b, refresh=False) for t,b in {"4h":12000,"1d":2000}.items()}
    ctx = build_context(cfg, frames, primary_tf="4h", context_tfs=["1d"])
    t1d = align_htf(ctx.df.index, trend_dir(frames["1d"]), "4h", "1d")
    panel = feature_panel(ctx.df, ctx.confluence, t1d)
    n=len(ctx.df); cut=int(n*0.70); idx=ctx.df.index
    import json
    top = json.loads(open("reports/selection.json").read())[0]
    e = top["deploy_engine"]
    base_sig = make_signal(ctx, "adx_di_trend", top["deploy_params"])
    sc, clf = train_logistic()

    def filtered(decide):
        sv = base_sig.to_numpy(); out = base_sig.copy(); run_dir=0; skip=False
        for i in range(cut, n):
            d=int(sv[i])
            if d!=run_dir:
                run_dir=d; skip=False
                if d!=0:
                    prow = panel.iloc[max(i-1,0)]
                    skip = not decide(prow, d)
            if run_dir!=0 and skip: out.iloc[i]=0
        return out

    keep_rule = lambda prow,d: prow.get("ema50_200",0) >= -0.0514
    def keep_logit(prow,d):
        x = np.array([[entry_feats(prow,d)[k] for k in FEATS]])
        return clf.predict_proba(sc.transform(x))[0,1] >= 0.3584
    keep_combo = lambda prow,d: keep_rule(prow,d) and keep_logit(prow,d)

    BUDGET=10000.0
    def run(sig):
        ec=engine_with(ctx.ec, initial_equity=BUDGET, risk_per_trade_pct=cfg.risk.risk_per_trade_pct,
                       dd_risk_sensitivity=cfg.risk.dd_risk_sensitivity, atr_stop_mult=e["atr_stop_mult"],
                       reward_risk=e["reward_risk"], use_trailing=True)
        return evaluate(ctx,"x",window=(cut,n),ec=ec,signal=sig).metrics()

    cands = {"NO FILTER (baseline)": base_sig,
             "ema50_200 rule": filtered(keep_rule),
             "logistic P(win)": filtered(keep_logit),
             "rule AND logistic": filtered(keep_combo)}
    bh = ctx.df.close.iloc[n-1]/ctx.df.close.iloc[cut]-1
    print(f"DEPLOYED adx_di_trend | held-out {idx[cut].date()}->{idx[n-1].date()} | $10,000 | buy&hold {bh*100:+.0f}%")
    print(f"  {'filter':22s} {'final$':>9s} {'return':>8s} {'maxDD':>7s} {'Sharpe':>7s} {'PF':>5s} {'trades':>6s} {'win':>4s}")
    for name,sig in cands.items():
        m=run(sig)
        print(f"  {name:22s} ${m['final_equity']:>8,.0f} {m['total_return']*100:>7.1f}% {m['max_drawdown']*100:>6.1f}% "
              f"{m['sharpe']:>7.2f} {m['profit_factor']:>5.2f} {m['n_trades']:>6} {m['win_rate']*100:>3.0f}%")


if __name__ == "__main__":
    main()
